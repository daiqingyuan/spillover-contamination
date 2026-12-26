#!/usr/bin/env python3
"""Retrieval of the public Hubble evaluation table and the single run of the registered analysis.

Requires the registration record. Downloads plotting_data/testset.csv of allegro-lab/hubble at the pinned commit,
compares it with the pinned size and SHA-256, writes the retrieval record, runs the frozen analysis script once and
then the independent recomputation. Refuses to run when a result exists.

Standard library only.   python3 scripts/run_hubble_table_reanalysis_v01.py
"""
import hashlib, json, subprocess, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION, RECORD = 'protocol/hubble_table_reanalysis_registration_record_v01.json', 'protocol/hubble_table_reanalysis_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/hubble_table_reanalysis_v01'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    reg, rec = json.loads((ROOT / REGISTRATION).read_text()), json.loads((ROOT / RECORD).read_text())
    assert reg['design_sha256'] == rec['design_sha256'] == sha(ROOT / 'protocol/hubble_table_reanalysis_design_v01.json')
    assert all(sha(ROOT / rel) == h for rel, h in rec['files'].items()), 'a frozen file has changed'
    started = datetime.now(timezone.utc)
    assert started > datetime.fromisoformat(reg['registered_utc']) and all(reg['checks'].values())
    for name in ('RETRIEVAL.json', 'RESULT.json', 'RECOMPUTATION.json'):
        assert not (EVIDENCE / name).exists(), f'{name} exists'
    t = rec['table']
    rel = Path('data/hubble_table_reanalysis_v01/raw/github') / t['repository'].replace('/', '__') / t['commit'] / t['path']
    assert not (ROOT / rel).exists(), 'the table is already in the project'
    url = f"https://raw.githubusercontent.com/{t['repository']}/{t['commit']}/{t['path']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={'Accept': '*/*'}), timeout=120) as r:
        status, body = r.status, r.read()
    assert status == 200 and len(body) == t['bytes'] and hashlib.sha256(body).hexdigest() == t['sha256'], (status, len(body))
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / rel).write_bytes(body)
    (EVIDENCE / 'RETRIEVAL.json').write_text(json.dumps(dict(record_id='hubble_table_retrieval_v01', utc=datetime.now(timezone.utc).isoformat(), started_utc=started.isoformat(),
        url=url, http_status=status, bytes=len(body), sha256=t['sha256'], path=str(rel), registration=reg['registration_url'], registered_utc=reg['registered_utc'],
        note='Retrieved after the registration; size and SHA-256 are the pinned ones.'), indent=1) + '\n', encoding='utf-8')
    run = lambda args: subprocess.run([sys.executable, '-B'] + args, cwd=ROOT, capture_output=True, text=True)
    a = run(['scripts/hubble_table_reanalysis_v01.py', '--table', str(rel), '--sha256', t['sha256'], '--out', 'evidence/hubble_table_reanalysis_v01/RESULT.json'])
    print(a.stdout.strip(), a.stderr.strip()[-800:])
    assert a.returncode == 0
    b = run(['scripts/recompute_hubble_table_reanalysis_independent_v01.py', '--table', str(rel), '--result', 'evidence/hubble_table_reanalysis_v01/RESULT.json',
             '--out', 'evidence/hubble_table_reanalysis_v01/RECOMPUTATION.json'])
    print(b.stdout.strip(), b.stderr.strip()[-800:])
    assert b.returncode == 0


if __name__ == '__main__':
    main()
