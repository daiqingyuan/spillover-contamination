#!/usr/bin/env python3
"""Retrieval of the fev-bench result files for the leaderboard consequence check of the two wind-power tasks.

Downloads the files that protocol/fev_wind_tasks_check_rules_v01.json lists (the result files of the pinned commit of
autogluon/fev, the model metadata and the leaderboard code) and compares each with the size and the git blob SHA of the
rules. The four result files that the prevalence study holds are compared with those copies by SHA-256. Run after the
rules were written; the record is written once.

Standard library only.

    python3 scripts/fev_wind_tasks_retrieve_v01.py [--rules protocol/fev_wind_tasks_check_rules_v01.json]
"""
import argparse
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PREVALENCE = Path('data/prevalence_v01/raw/github/autogluon__fev')
PREVALENCE_FILES = ('chronos-2.csv', 'timesfm-2_5.csv', 'moirai-2_0.csv', 'tirex.csv')


def blob_sha(b):
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def fetch(url):
    last = None
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'fev-wind-tasks-check'}), timeout=60) as r:
                return r.status, r.read(), attempt
        except Exception as e:                                    # network errors are retried
            last = e
            time.sleep(2 * attempt)
    raise RuntimeError(f'{url}: {last}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rules', default='protocol/fev_wind_tasks_check_rules_v01.json')
    ap.add_argument('--record', default='evidence/fev_wind_tasks_check_v01/RETRIEVAL.json')
    a = ap.parse_args()
    record = Path(a.record)
    assert not record.exists(), f'{record} exists'
    rules_bytes = Path(a.rules).read_bytes()
    rules = json.loads(rules_bytes)
    commit, repo = rules['inputs']['commit'], rules['inputs']['repository']
    started = datetime.now(timezone.utc)
    assert started > datetime.fromisoformat(rules['created_utc']), 'the rules are not older than the retrieval'
    dest = Path('data/fev_wind_tasks_check_v01/raw/github') / repo.replace('/', '__') / commit
    wanted = [(f"{rules['inputs']['results_dir']}/{x['name']}", x['bytes'], x['git_blob_sha']) for x in rules['inputs']['result_files']]
    wanted += [(rel, v['bytes'], v['git_blob_sha']) for rel, v in rules['inputs']['code_and_metadata'].items()]
    files = []
    for rel, size, git in wanted:
        url = f'https://raw.githubusercontent.com/{repo}/{commit}/{rel}'
        status, body, attempt = fetch(url)
        assert status == 200 and len(body) == size and blob_sha(body) == git, (rel, status, len(body), blob_sha(body))
        path = dest / rel
        if path.exists():
            assert path.read_bytes() == body, f'{path} exists with other content'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        entry = dict(utc=datetime.now(timezone.utc).isoformat(), url=url, http_status=status, bytes=len(body), sha256=hashlib.sha256(body).hexdigest(),
                     git_blob_sha=git, attempt=attempt, path=str(path))
        if rel.startswith(rules['inputs']['results_dir']) and Path(rel).name in PREVALENCE_FILES:
            other = PREVALENCE / commit / rel
            entry['equal_to_prevalence_copy'] = hashlib.sha256(other.read_bytes()).hexdigest() == entry['sha256']
            assert entry['equal_to_prevalence_copy'], rel
        files.append(entry)
    out = dict(record_id='fev_wind_tasks_retrieval_v01', created_utc=datetime.now(timezone.utc).isoformat(), started_utc=started.isoformat(), repository=repo,
               commit=commit, rules=a.rules, rules_sha256=hashlib.sha256(rules_bytes).hexdigest(), rules_created_utc=rules['created_utc'],
               files=files, note='Retrieved after the rules were written; every file has the size and the git blob SHA that the rules list.')
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{len(files)} files retrieved into {dest}; record {record}')


if __name__ == '__main__':
    main()
