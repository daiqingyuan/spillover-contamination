"""Independently check the exact 07 v02 hardware-amended delivery and test an isolated extraction.

This does not execute notebook cells, download models, or run scientific fits.
The extracted test suite includes a tiny randomly initialized CPU interface test.
"""
import ast
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text())


def record(path):
    payload = path.read_bytes()
    return {"bytes": len(payload), "sha256": digest(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', default='evidence/CONFIRMATION_RELEASE_LOCAL_CHECK_v02.json')
    parser.add_argument('--test-log', default='evidence/CONFIRMATION_RELEASE_TEST_LOG_v02.txt')
    args = parser.parse_args()
    require(not (ROOT / args.receipt).exists() and not (ROOT / args.test_log).exists(),
            'Receipt or test log already exists; use a new explicit path')
    baseline = load(ROOT / "evidence/CONFIRMATION_HARDWARE_BASELINE_v02.json")
    for name, expected in baseline["sha256"].items():
        require(digest((ROOT / name).read_bytes()) == expected, "Prior frozen file changed: " + name)
    config = load(ROOT / "protocol/confirmation_execution_v02.json")
    for name, expected in config["frozen_files"].items():
        require(record(ROOT / name) == expected, "Frozen execution source changed: " + name)
    freeze = load(ROOT / "evidence/CONFIRMATION_DESIGN_FREEZE_v01.json")
    data = load(ROOT / "data/controlled/confirmation_policy_v01/manifest.json")
    require(datetime.fromisoformat(freeze["created_utc"]) < datetime.fromisoformat(data["created_utc"]),
            "Data predates the recorded design freeze")
    require(not freeze["new_dataset_exists_at_freeze"] and not freeze["new_model_predictions_exist"],
            "Freeze receipt includes previously generated validation data/results")
    require(data["new_worlds_generated"] == 8 and data["old_worlds_reused"] == 0
            and data["actual_optimizer_updates"] == 0 and not data["model_predictions_exist"],
            "Prepared-data status differs")
    manifest_path = ROOT / "dist/confirmation_policy_bundle_manifest_v02.json"
    release = load(manifest_path)
    deliveries = {"manifest": record(manifest_path)}
    for key, folder in [("bundle", "dist"), ("notebook", "notebooks"), ("instructions", "dist")]:
        expected = release[key]
        path = ROOT / folder / expected["file"]
        require(record(path) == {k: expected[k] for k in ("bytes", "sha256")}, "Delivery mismatch: " + key)
        deliveries[key] = record(path)
    require(not release["scientific_training_executed"] and not release["colab_executed"],
            "Package must not claim actual execution")
    notebook = load(ROOT / "notebooks" / release["notebook"]["file"])
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    require(len(code_cells) == 6, "Expected six unexecuted code cells")
    for cell in code_cells:
        require(cell["execution_count"] is None and cell["outputs"] == [], "Notebook already executed")
        ast.parse("".join(cell["source"]))
    with zipfile.ZipFile(ROOT / "dist" / release["bundle"]["file"]) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        require(len(names) == len(set(names)) and set(names) == set(release["zip_entries"]),
                "ZIP has duplicate, missing, or extra entries")
        prefixes = {PurePosixPath(name).parts[0] for name in names}
        require(len(prefixes) == 1, "ZIP root differs")
        prefix = next(iter(prefixes)) + "/"
        require(load_bytes := json.loads(archive.read(prefix + "SOURCE_CHECKSUMS.json")), "Empty source map")
        require(load_bytes == release["source_files"], "ZIP source checksum map differs")
        for info in infos:
            path = PurePosixPath(info.filename)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in info.filename,
                    "Unsafe ZIP path")
            require(stat.S_ISREG(info.external_attr >> 16), "Nonregular ZIP member")
            payload = archive.read(info)
            require({"bytes": len(payload), "sha256": digest(payload)} == release["zip_entries"][info.filename],
                    "ZIP payload mismatch: " + info.filename)
            relative = info.filename[len(prefix):]
            if relative != "SOURCE_CHECKSUMS.json":
                require(payload == (ROOT / relative).read_bytes(), "ZIP differs from current source: " + relative)
                require(not relative.endswith(".safetensors") and not relative.startswith("evidence/colab_"),
                        "Historical weights/results entered ZIP")
                require(not relative.startswith("data/controlled/")
                        or relative.startswith("data/controlled/confirmation_policy_v01/"),
                        "Historical scientific arrays entered ZIP")
        with tempfile.TemporaryDirectory(prefix="pea-07-release-") as temporary:
            directory = Path(temporary).resolve()
            archive.extractall(directory)
            project = directory / prefix.rstrip("/")
            tested = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "scripts",
                                     "-p", "test*confirmation*v02.py", "-v"], cwd=project,
                                    capture_output=True, text=True, timeout=180)
            output = tested.stdout + tested.stderr
            (ROOT / args.test_log).write_text(output)
            require(tested.returncode == 0, "Isolated release tests failed; see release test log")
            counts = [line for line in output.splitlines() if line.startswith("Ran ")]
            require(len(counts) == 1, "Missing unique suite result")
            suite_summary = counts[0]
            require(not (project / "evidence/controlled_scientific").exists(), "Tests left a scientific result directory")
    # Detect changes during test execution before declaring this delivery verified.
    for name, expected in release["source_files"].items():
        require(record(ROOT / name) == expected, "Release source changed during verification: " + name)
    report = dict(status="passed_exact_delivery_and_isolated_extraction", created_utc=datetime.now(timezone.utc).isoformat(),
                  old_frozen_files_unchanged=len(baseline["sha256"]), execution_pins_verified=len(config["frozen_files"]),
                  release_sources_verified=len(release["source_files"]), zip_entries_verified=len(names),
                  unexecuted_code_cells_parsed=len(code_cells), design_frozen_before_new_data=True,
                  new_worlds=8, planned_trained_arms=32, isolated_cpu_test_suite=suite_summary,
                  test_log=args.test_log, delivery_records=deliveries,
                  scientific_training_executed=False, pretrained_model_inference_executed=False,
                  cuda_executed=False, scientific_effect_metrics_computed=False,
                  engineering_test_scope="Temporary CPU fixtures including a tiny random model; no scientific model execution")
    target = ROOT / args.receipt
    require(not target.exists(), "Release verification receipt already exists")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
