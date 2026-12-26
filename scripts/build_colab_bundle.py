"""Package only the reviewed synthetic smoke source and its run instructions."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "scripts/smoke_inference.py",
    "protocol/COMPUTE_PLAN.md",
    "pyproject.toml",
    "uv.lock",
]


def main():
    directory = ROOT / "dist"
    directory.mkdir(exist_ok=True)
    destination = directory / "pretraining_exposure_colab_smoke.zip"
    entries = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}
    instructions = """# Colab synthetic smoke source

Open notebooks/01_colab_smoke.ipynb from the project in Google Colab,
select a GPU runtime, and run its cells in order. At the upload cell,
upload this ZIP. The notebook installs its pinned packages while keeping
Colab's CUDA PyTorch and records any dependency mismatch.

This package tests two pinned models on a synthetic sequence only.
It contains no research page data, environments, tokens, or model weights.
Each checkpoint is loaded in turn. Model downloads happen when the
notebook's model execution cell is run. Colab has not been executed locally.

Successful device smoke is not a scientific pretraining-exposure result.
The scientific trial remains subject to the project's data/identity checks.
"""
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, "Pretraining_Exposure_Audit/" + name)
        archive.writestr("Pretraining_Exposure_Audit/README_COLAB.md", instructions)
        archive.writestr("Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json", json.dumps(entries, indent=2) + "\n")
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    (directory / "colab_bundle_manifest.json").write_text(json.dumps({"file": destination.name, "sha256": checksum, "bytes": destination.stat().st_size, "source_files": entries}, indent=2) + "\n")
    print(json.dumps({"file": str(destination), "bytes": destination.stat().st_size, "sha256": checksum}))


if __name__ == "__main__":
    main()
