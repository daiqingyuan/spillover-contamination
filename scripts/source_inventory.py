"""Snapshot public source metadata; never download checkpoint weights."""
from __future__ import annotations

import hashlib
import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "sources"
REPOS = [
    ("dataset", "autogluon/chronos_datasets"),
    ("model", "autogluon/chronos-2"),
    ("model", "autogluon/chronos-2-synth"),
]


def save(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Explicitly replace source pins with current remote revisions")
    args = parser.parse_args()
    manifest_path = ROOT / "evidence" / "SOURCE_MANIFEST.json"
    if manifest_path.exists() and not args.refresh:
        existing = json.loads(manifest_path.read_text())
        for repository in existing["repositories"]:
            for item in repository["files"]:
                path = ROOT / item["path"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                    raise RuntimeError(f"Source snapshot checksum mismatch: {path}")
        print("Existing source pins and snapshot checksums verified; no remote revisions changed.")
        return
    session = requests.Session()
    session.headers["User-Agent"] = "PretrainingExposureAudit/0.1 (public research source inventory; Python requests)"
    inventory = {"audit_date_local": "2026-11-04", "retrieved_utc": datetime.now(timezone.utc).isoformat(), "repositories": []}
    for kind, repo in REPOS:
        api = f"https://huggingface.co/api/{kind}s/{repo}"
        response = session.get(api, timeout=40)
        response.raise_for_status()
        info = response.json()
        revision = info["sha"]
        directory = OUT / repo.replace("/", "__") / revision
        files = []
        metadata_path = directory / "api_metadata.json"
        files.append({"path": str(metadata_path.relative_to(ROOT)), "sha256": save(metadata_path, response.content), "url": api})
        for name in ["README.md"] + (["config.json"] if kind == "model" else []):
            prefix = "datasets/" if kind == "dataset" else ""
            url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{name}"
            content = session.get(url, timeout=40)
            content.raise_for_status()
            path = directory / name
            files.append({"path": str(path.relative_to(ROOT)), "sha256": save(path, content.content), "url": url})
        entry = {"kind": kind, "repo": repo, "revision": revision, "files": files}
        if kind == "dataset":
            entry["wiki_parquet_files"] = [x["rfilename"] for x in info["siblings"] if x["rfilename"].startswith("wiki_daily_100k/") and x["rfilename"].endswith(".parquet")]
        inventory["repositories"].append(entry)
        print(json.dumps({"repo": repo, "revision": revision, "snapshots": len(files)}, ensure_ascii=False), flush=True)
    path = ROOT / "evidence" / "SOURCE_MANIFEST.json"
    save(path, (json.dumps(inventory, indent=2) + "\n").encode())
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(), "free_disk_bytes": shutil.disk_usage(ROOT).free, "model_weights_downloaded": False}
    if sys.platform == "darwin":
        environment["memory_bytes"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        environment["hardware_model"] = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    save(ROOT / "evidence" / "ENVIRONMENT.json", (json.dumps(environment, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
