# Public copy (2026-12-23); the original, SHA-256 2020f97304d9d43d509c4dea7733eedb8ed829f30c2a4eabcd3b424f8ff7c989, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Retrieval of the four fev-bench result files pinned in section 8 of the frozen rules of the prevalence study
(protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md), after the registration of the rules.

Checks the registration record of the rules (record_prevalence_rules_registration_v01.verify_registered()); reads the paths,
sizes and git blob SHA of the result files from the table of section 8; retrieves each file at the pinned commit from
raw.githubusercontent.com; keeps a file only when its size and git blob SHA equal the table,
writing it once under data/prevalence_v01/raw/github/autogluon__fev/<commit>/<path>; logs every request in
evidence/prevalence_v01/REQUESTS.jsonl; writes the record evidence/prevalence_v01/FEV_RESULTS_RETRIEVAL_v01.json (created
exclusively) with, per file, the URL, the UTC time, the HTTP status, the size, the SHA-256 and the git blob SHA. The data
manifest data/prevalence_v01/MANIFEST.jsonl, a fixed input of the rules, is not changed.
Usage (project root): python3 scripts/retrieve_prevalence_fev_results_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

REPO = 'autogluon/fev'
COMMIT = '844509e5211292620fbd9d5f24695f1d27da767a'
RECORD = 'evidence/prevalence_v01/FEV_RESULTS_RETRIEVAL_v01.json'
REQUESTS = 'evidence/prevalence_v01/REQUESTS.jsonl'
ROW = re.compile(r'^\| `(benchmarks/fev_bench/results/[^`]+\.csv)` \| (\d+) \| `([0-9a-f]{40})` \|$')
require = FZ.require


def pinned(text):
    """{path: (size, git blob SHA)} of the result files in section 8 of the frozen Chinese text."""
    return {m.group(1): (int(m.group(2)), m.group(3)) for m in map(ROW.match, text.splitlines()) if m}


def blob_sha(content):
    return hashlib.sha1(b'blob %d\0' % len(content) + content).hexdigest()


def retrieve(root=ROOT, get=None, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), RECORD + ' exists; the files are retrieved once')
    reg = REG.verify_registered(root)
    files = pinned((root / FZ.TEXT).read_text(encoding='utf-8'))
    require(len(files) == 4, f'Section 8 pins {len(files)} result files, not 4')
    get = get or (lambda url: requests.get(url, timeout=120, headers={'User-Agent': 'prevalence-v01-fev-results'}))
    out = []
    for path, (size, blob) in files.items():
        target = root / FZ.FEV / path
        require(not target.exists(), f'{target} exists')
        url = f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}'
        t = now or datetime.now(timezone.utc)
        r = get(url)
        content = r.content
        entry = dict(utc=t.isoformat(), url=url, http_status=r.status_code, bytes=len(content),
                     sha256=hashlib.sha256(content).hexdigest(), git_blob_sha=blob_sha(content), attempt=1,
                     purpose='fev-bench result file pinned in section 8 of the frozen prevalence rules')
        with open(root / REQUESTS, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        require(r.status_code == 200, f'{url}: HTTP {r.status_code}')
        require(len(content) == size and entry['git_blob_sha'] == blob,
                f'{path}: {len(content)} bytes and git blob {entry["git_blob_sha"]}, section 8 pins {size} and {blob}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'xb') as f:
            f.write(content)
        out.append(dict(entry, path=str(Path(FZ.FEV) / path), size_pinned=size, git_blob_sha_pinned=blob))
    rec = dict(record_id='prevalence_fev_results_retrieval_v01', created_utc=(now or datetime.now(timezone.utc)).isoformat(),
               repository=REPO, commit=COMMIT, registration=reg, files=out,
               note=('Retrieved after the registration of the rules; every file has the size and the git blob SHA that '
                     'section 8 pins. The data manifest, a fixed input of the rules, is unchanged.'))
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


if __name__ == '__main__':
    rec = retrieve()
    print(json.dumps([dict(path=f['path'], bytes=f['bytes'], git_blob_sha=f['git_blob_sha'], sha256=f['sha256'])
                      for f in rec['files']], indent=1))
