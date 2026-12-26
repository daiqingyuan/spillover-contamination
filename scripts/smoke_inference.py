#!/usr/bin/env python3
"""Bounded synthetic Chronos-2 device smoke test; no research observations or scores.

Reviewed API:
https://github.com/amazon-science/chronos-forecasting/blob/
1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/pipeline.py

Example:
    python scripts/smoke_inference.py --model full --device mps --cpu-reference

Each invocation loads one pinned checkpoint. An optional CPU reference moves
that same model to CPU after the requested device run; it does not load another
checkpoint. A successful smoke test is not evidence about exposure effects.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


REVIEWED_SOURCE_COMMIT = "1224fafa91e1ecd6674f5204066b159e40b5e4a1"
MODELS = {
    "full": {
        "repo": "autogluon/chronos-2",
        "revision": "60088152a34e242427b44c3100014473a0157d53",
        "native_quantile_count": 21,
        "files": {
            "config.json": {
                "size_bytes": 1067,
                "sha256": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
                "git_blob": "f3207394965100a2aa18820b87da3d2bbad3b1f0",
            },
            "model.safetensors": {
                "size_bytes": 477930472,
                "sha256": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
            },
        },
    },
    "synth": {
        "repo": "autogluon/chronos-2-synth",
        "revision": "3607918a9fd027d5c465d8213e46b98e2c041cea",
        "native_quantile_count": 13,
        "files": {
            "config.json": {
                "size_bytes": 971,
                "sha256": "01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37",
                "git_blob": "c9073d0648f6e17bb6b7d6d109726128881b1654",
            },
            "model.safetensors": {
                "size_bytes": 475963368,
                "sha256": "920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e",
            },
        },
    },
}
PACKAGES = (
    "torch", "chronos-forecasting", "transformers", "accelerate", "numpy",
    "pandas", "einops", "huggingface-hub", "safetensors",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), default="full")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--cpu-reference", action="store_true")
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--prediction-length", type=int, default=14)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, help="New JSON path; existing logs are never overwritten")
    return parser.parse_args()


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_log(path: Path, report: dict[str, Any]) -> None:
    """Replace only this invocation's reserved log, atomically within a directory."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def pinned_local_snapshot(args: argparse.Namespace, report: dict[str, Any], path: Path) -> Path:
    """Fetch immutable files, verify their cache revision and content, then load locally.

    Expected weight hashes are the public LFS SHA-256 values from the exact
    revision API. Config SHA-256 values were computed from the pinned raw file
    after matching its Git blob hash against that API (verified 2026-11-04).
    No moving branch name or model-supplied private config field is trusted.
    """
    from huggingface_hub import hf_hub_download

    spec = MODELS[args.model]
    report["model"]["artifact_metadata_source"] = (
        f"https://huggingface.co/api/models/{spec['repo']}/revision/{spec['revision']}?blobs=true"
    )
    report["model"]["artifact_verification"] = {}
    snapshot: Path | None = None
    expected_cache_name = "models--" + spec["repo"].replace("/", "--")
    for filename, expected in spec["files"].items():
        report["stage"] = "resolve_pinned_artifact:" + filename
        write_log(path, report)
        cached = Path(hf_hub_download(
            repo_id=spec["repo"],
            filename=filename,
            revision=spec["revision"],
            token=False,
            local_files_only=args.local_files_only,
        )).absolute()
        # Keep the snapshot path before resolving the file symlink to a blob.
        candidate = cached.parent
        actual = {
            "snapshot_file": str(cached),
            "resolved_blob_file": str(cached.resolve()),
            "snapshot_revision": candidate.name,
            "expected_size_bytes": expected["size_bytes"],
            "expected_sha256": expected["sha256"],
            "verified": False,
        }
        report["model"]["artifact_verification"][filename] = actual
        if (
            candidate.name != spec["revision"]
            or candidate.parent.name != "snapshots"
            or candidate.parent.parent.name != expected_cache_name
            or cached.name != filename
        ):
            raise RuntimeError(f"Unexpected Hub cache revision/repository path for {filename}: {cached}")
        if snapshot is not None and candidate != snapshot:
            raise RuntimeError("Config and weights resolved to different snapshots")
        snapshot = candidate
        actual["size_bytes"] = cached.stat().st_size
        if actual["size_bytes"] != expected["size_bytes"]:
            raise RuntimeError(f"Pinned artifact size mismatch: {filename}")
        digest = hashlib.sha256()
        with cached.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual["sha256"] = digest.hexdigest()
        if actual["sha256"] != expected["sha256"]:
            raise RuntimeError(f"Pinned artifact SHA-256 mismatch: {filename}")
        if filename == "config.json":
            content = cached.read_bytes()
            git_blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            actual["git_blob"] = git_blob
            if git_blob != expected["git_blob"]:
                raise RuntimeError("Pinned config Git blob hash mismatch")
        actual["verified"] = True
        write_log(path, report)
    if snapshot is None:
        raise RuntimeError("No pinned checkpoint artifacts were resolved")
    report["model"]["verified_snapshot_directory"] = str(snapshot)
    report["model"]["version_verification"] = "pinned snapshot path plus expected content hashes"
    return snapshot


def synchronize(torch: Any, device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory_snapshot(torch: Any, device: str) -> dict[str, int]:
    if device == "mps":
        return {
            "allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
        }
    if device == "cuda":
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
    return {}


def assert_model_device_dtype(torch: Any, model: Any, device: str) -> dict[str, Any]:
    params = list(model.parameters())
    devices = sorted({str(p.device) for p in params})
    floating_dtypes = sorted({str(p.dtype) for p in params if p.is_floating_point()})
    if not params or any(p.device.type != device for p in params):
        raise RuntimeError(f"Requested {device}, but model parameter devices are {devices}")
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in params):
        raise RuntimeError(f"Expected float32 model weights, found {floating_dtypes}")
    return {"parameter_devices": devices, "floating_parameter_dtypes": floating_dtypes}


def infer_one(torch: Any, pipeline: Any, context: Any, args: argparse.Namespace, device: str):
    placement = assert_model_device_dtype(torch, pipeline.model, device)
    synchronize(torch, device)
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = pipeline.predict(
            inputs=[context],
            prediction_length=args.prediction_length,
            context_length=args.context_length,
            batch_size=1,
            cross_learning=False,
            limit_prediction_length=True,
        )
    synchronize(torch, device)
    elapsed = time.perf_counter() - start
    if not isinstance(outputs, list) or len(outputs) != 1:
        raise RuntimeError(f"Expected one-item output list, received {type(outputs).__name__}")
    native = outputs[0].detach().to(device="cpu", dtype=torch.float32)
    quantiles = [float(q) for q in pipeline.quantiles]
    expected_shape = [1, len(quantiles), args.prediction_length]
    if list(native.shape) != expected_shape:
        raise RuntimeError(f"Unexpected output shape {list(native.shape)}, expected {expected_shape}")
    if not bool(torch.isfinite(native).all()):
        raise RuntimeError("Forecast contains non-finite values")
    shared_levels = [0.1, 0.5, 0.9]
    indices = [quantiles.index(q) for q in shared_levels]
    # These are native quantiles in both models, so no interpolation is needed.
    shared = native[:, indices, :].clone()
    result = {
        "device_requested": device,
        **placement,
        "output_device": str(native.device),
        "native_shape": list(native.shape),
        "native_quantiles": quantiles,
        "shared_quantiles": shared_levels,
        "shared_shape": list(shared.shape),
        "shared_predictions": shared.tolist(),
        "all_finite": True,
        "wall_seconds_including_device_sync": elapsed,
        "memory": memory_snapshot(torch, device),
        "timing_scope": "one cold inference, including preprocessing; not a throughput benchmark",
    }
    return result, shared


def run(args: argparse.Namespace, report: dict[str, Any], path: Path) -> None:
    if not 16 <= args.context_length <= 512:
        raise ValueError("This bounded smoke script requires context length between 16 and 512")
    if not 1 <= args.prediction_length <= 64:
        raise ValueError("This bounded smoke script requires prediction length between 1 and 64")
    if args.device == "cpu" and args.cpu_reference:
        raise ValueError("--cpu-reference requires a primary mps or cuda run")

    # Read and control this flag before importing torch. Inference may not
    # silently become a CPU operation when the requested MPS kernel is absent.
    if args.device == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0"):
            raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0 for an MPS device check")
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    if args.local_files_only:
        # Also cover any upstream adapter-metadata probe that does not forward
        # local_files_only to the Hub. This only affects this child process.
        os.environ["HF_HUB_OFFLINE"] = "1"

    report["stage"] = "import_and_device_check"
    write_log(path, report)
    import torch
    from chronos import BaseChronosPipeline

    report["environment"]["packages"] = package_versions()
    report["environment"]["torch_version"] = torch.__version__
    report["environment"]["cuda_version"] = torch.version.cuda
    report["environment"]["mps_built"] = bool(torch.backends.mps.is_built())
    report["environment"]["mps_available"] = bool(torch.backends.mps.is_available())
    report["environment"]["cuda_available"] = bool(torch.cuda.is_available())
    report["environment"]["effective_mps_fallback"] = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    report["environment"]["effective_hub_offline"] = os.environ.get("HF_HUB_OFFLINE")
    write_log(path, report)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; no CPU fallback was attempted")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no CPU fallback was attempted")
    if args.device == "cuda":
        report["environment"]["cuda_device_name"] = torch.cuda.get_device_name(0)

    torch.manual_seed(20261104)
    torch.set_default_dtype(torch.float32)
    # Fixed non-research input: no network data, page identity or future target.
    values = [10.0 + 0.01 * t + math.sin(2.0 * math.pi * t / 7.0) for t in range(args.context_length)]
    context = torch.tensor(values, dtype=torch.float32, device="cpu")
    report["input"]["float32_sha256"] = hashlib.sha256(context.numpy().tobytes()).hexdigest()
    spec = MODELS[args.model]
    snapshot = pinned_local_snapshot(args, report, path)
    report["stage"] = "load_verified_local_checkpoint"
    write_log(path, report)
    start = time.perf_counter()
    pipeline = BaseChronosPipeline.from_pretrained(
        str(snapshot),
        device_map=args.device,
        torch_dtype=torch.float32,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )
    pipeline.model.eval()
    synchronize(torch, args.device)
    report["model"]["load_wall_seconds"] = time.perf_counter() - start
    report["model"]["pipeline_class"] = type(pipeline).__name__
    report["model"]["resolved_config_commit"] = getattr(pipeline.model.config, "_commit_hash", None)
    report["model"]["attention_implementation"] = getattr(pipeline.model.config, "_attn_implementation", None)
    report["model"]["native_quantiles"] = [float(q) for q in pipeline.quantiles]
    # A locally loaded config may have no private _commit_hash (e.g. in
    # transformers 5.22.1). Artifact hashes above establish the revision.
    # A populated, contradictory field still indicates a real mismatch.
    if report["model"]["resolved_config_commit"] not in (None, spec["revision"]):
        raise RuntimeError("Loaded config carries a commit conflicting with the verified artifacts")
    if len(pipeline.quantiles) != spec["native_quantile_count"]:
        raise RuntimeError("Pinned checkpoint native quantile count does not match the audit")
    if "cross_learning" not in inspect.signature(pipeline.predict).parameters:
        raise RuntimeError("Installed Chronos predict API does not expose cross_learning explicitly")
    module_path = Path(inspect.getfile(type(pipeline)))
    report["environment"]["installed_pipeline_file"] = str(module_path)
    report["environment"]["installed_pipeline_sha256"] = hashlib.sha256(module_path.read_bytes()).hexdigest()
    report["stage"] = "primary_inference"
    write_log(path, report)
    primary, primary_shared = infer_one(torch, pipeline, context, args, args.device)
    report["primary"] = primary
    report["stage"] = "primary_complete"
    write_log(path, report)

    if args.cpu_reference:
        report["stage"] = "cpu_reference"
        write_log(path, report)
        synchronize(torch, args.device)
        pipeline.model.to(device="cpu", dtype=torch.float32)
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
        elif args.device == "cuda":
            torch.cuda.empty_cache()
        reference, cpu_shared = infer_one(torch, pipeline, context, args, "cpu")
        delta = (primary_shared - cpu_shared).abs()
        report["cpu_reference"] = reference
        report["device_comparison"] = {
            "shared_quantiles": [0.1, 0.5, 0.9],
            "max_absolute_difference": float(delta.max()),
            "mean_absolute_difference": float(delta.mean()),
            "median_max_absolute_difference": float(delta[:, 1, :].max()),
            "interpretation": "numerical device comparison only; no scientific scores or equivalence claim",
        }
    report["stage"] = "complete"
    report["status"] = "passed"


def main() -> int:
    args = arguments()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    root = Path(__file__).resolve().parents[1]
    path = (args.output or root / "evidence" / "smoke" / f"{args.model}_{args.device}_{run_id}.json").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new path before any imports, model downloads or GPU work.
    try:
        with path.open("x"):
            pass
    except FileExistsError:
        print(f"Refusing to overwrite an existing log: {path}", file=sys.stderr)
        return 2
    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "started_at_utc": utc_now(),
        "status": "running",
        "stage": "initializing",
        "scope": "synthetic single-series smoke only; no research data, training, or forecast scoring",
        "reviewed_source_commit": REVIEWED_SOURCE_COMMIT,
        "model": {"selection": args.model, **MODELS[args.model]},
        "input": {
            "formula": "10 + 0.01*t + sin(2*pi*t/7), t=0,...,context_length-1",
            "context_length": args.context_length,
            "prediction_length": args.prediction_length,
            "batch_size": 1,
            "cross_learning": False,
            "dtype": "float32",
            "contains_research_data": False,
        },
        "settings": {
            "device": args.device,
            "cpu_reference": args.cpu_reference,
            "local_files_only": args.local_files_only,
            "trust_remote_code": False,
            "use_safetensors": True,
            "automatic_device_fallback": False,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": package_versions(),
            "initial_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        },
    }
    start = time.perf_counter()
    write_log(path, report)
    exit_code = 0
    try:
        run(args, report, path)
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = {
            "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
        }
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        report["finished_at_utc"] = utc_now()
        report["total_wall_seconds"] = time.perf_counter() - start
        write_log(path, report)
    print(json.dumps({"status": report["status"], "stage": report["stage"], "log": str(path)}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
