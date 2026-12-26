"""Download of GSM-Symbolic for the descriptive repeat of the confirmatory experiment of the language-model variants study
(E9). Draft; frozen with the design of the confirmatory experiment.

The main set (main/test.jsonl: 100 templates made from GSM8K test problems, 50 instances each; Mirzadeh et al. 2024), the
licence file and the README of the dataset repository are downloaded once at the revision below into
data/llm_variants_v01/gsm_symbolic/ under their paths in the repository (huggingface_hub.hf_hub_download, repository type
dataset, no token). A file must have the number of bytes of the file listing of the repository read on 2026-11-28;
otherwise nothing is written. The record (acquisition_record_v01.json: file, bytes, SHA-256, time) is written once; the
design of the confirmatory experiment holds these SHA-256 values. Nothing else is requested.

The data are under CC BY-NC-ND 4.0. They are used unchanged to build worlds for this study and are not distributed with the
code or the data archives of the study.
Usage: HF_HOME=... python3 scripts/acquire_llm_variants_gsm_symbolic_v01.py
"""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/llm_variants_v01/gsm_symbolic'
REPO, REVISION, LICENSE = 'apple/GSM-Symbolic', '93b5b3758d9d9841ffe81d6cd2ae2b030685b078', 'cc-by-nc-nd-4.0'
FILES = {'main/test.jsonl': 6233677, 'LICENSE-CC-BY-NC-ND-4.0.md': 18831, 'README.md': 4906}
RECORD = 'acquisition_record_v01.json'


def main():
    if (OUT / RECORD).exists():
        raise SystemExit('The record exists: ' + str(OUT / RECORD))
    from huggingface_hub import hf_hub_download
    data = {name: Path(hf_hub_download(REPO, name, repo_type='dataset', revision=REVISION, token=False)).read_bytes() for name in FILES}
    wrong = {name: len(blob) for name, blob in data.items() if len(blob) != FILES[name]}
    if wrong:
        raise SystemExit('A file does not have the listed number of bytes: ' + json.dumps(wrong))
    files = {}
    for name, blob in data.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'xb') as f:
            f.write(blob)
        files[name] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    record = dict(record_id='llm_variants_gsm_symbolic_acquisition_v01', created_utc=datetime.now(timezone.utc).isoformat(), repo=REPO, revision=REVISION,
                  license=LICENSE, use='used unchanged to build worlds; not distributed with the code or the data archives of the study', files=files,
                  huggingface_hub=version('huggingface_hub'), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with open(OUT / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
