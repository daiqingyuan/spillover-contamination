"""Download of the MGSM files of the calculation without training of the language-model variants study (E9), after the
freeze. Draft; frozen with the design (protocol/llm_variants_precheck_design_v01.json).

The English and the German test file of the repository and revision of the design are downloaded once into
data/llm_variants_v01/mgsm/ under their paths in the repository (huggingface_hub.hf_hub_download, repository type dataset,
no token). A file must have the number of bytes and the SHA-256 that the design holds (taken from the file listing of the
repository before the freeze); otherwise nothing is written. The record (acquisition_record_v01.json: file, bytes,
SHA-256, time) is written once. Nothing else is requested.
Usage: HF_HOME=... python3 scripts/acquire_llm_variants_mgsm_v01.py
"""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import hashlib, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_llm_variants_worlds_v01 as B

ROOT = B.ROOT
FREEZE_RECORD = ROOT / 'protocol/llm_variants_precheck_freeze_record_v01.json'
RECORD = 'acquisition_record_v01.json'
require = B.require


def acquire(folder, spec, download):
    """Write the files of `spec` into `folder`; `download(repo, revision, name)` returns the bytes of a file."""
    folder = Path(folder)
    require(spec['files'] == B.MGSM_FILES, 'The MGSM files of the builder differ from the design')
    require(not folder.exists() or not any(folder.rglob('*')), 'The MGSM folder is not empty: ' + str(folder))
    blobs, files = {}, {}
    for lang, name in spec['files'].items():
        data = download(spec['repo'], spec['revision'], name)
        digest = hashlib.sha256(data).hexdigest()
        require(len(data) == spec['bytes'][lang] and digest == spec['sha256'][lang], f'{name} differs from the design (bytes {len(data)}, SHA-256 {digest}); nothing was written')
        blobs[name], files[lang] = data, dict(path=name, bytes=len(data), sha256=digest)
    for name, data in blobs.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        with open(folder / name, 'xb') as f:
            f.write(data)
    return files


def hub_download(repo, revision, name):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, name, repo_type='dataset', revision=revision, token=False)).read_bytes()


def main():
    d = B.design()                                          # refuses a design that is not the frozen one
    require(FREEZE_RECORD.is_file() and json.loads(FREEZE_RECORD.read_text())['design']['sha256'] == B.DESIGN_SHA, 'The freeze record is missing or names another design')
    spec = d['materials']['mgsm']
    files = acquire(B.MGSM, spec, hub_download)
    record = dict(record_id='llm_variants_mgsm_acquisition_v01', created_utc=datetime.now(timezone.utc).isoformat(), repo=spec['repo'], revision=spec['revision'],
                  license=spec['license'], files=files, design_sha256=B.DESIGN_SHA, script_sha256=B.file_sha(__file__),
                  packages={'huggingface-hub': version('huggingface-hub')}, note='downloaded after the freeze; equal to the pins of the design')
    with open(B.MGSM / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
