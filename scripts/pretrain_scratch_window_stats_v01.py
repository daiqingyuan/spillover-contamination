"""Counts the base windows with a constant context in the corpus of the from-scratch pretraining control (draft).

Exact counts per file of the corpus plan: windows of the usable series, windows whose context (first CONTEXT values) is constant,
and the expected share of draws that the plan draws again (a series is drawn uniformly within its kind, then a window uniformly
within the series). Finished files are kept so that an interrupted run continues. Nothing is trained.

Usage: python3 scripts/pretrain_scratch_window_stats_v01.py [seconds]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S

OUT = D.ROOT / 'evidence/pretrain_scratch_v01'
PARTS, RESULT = OUT / 'WINDOW_STATS_v01_files.jsonl', OUT / 'WINDOW_STATS_v01.json'


def file_counts(series):
    windows = constant = 0
    share = 0.0                                     # sum over series of the share of its windows with a constant context
    for s in series:
        runs = D.constant_runs(s, np.array([0, len(s)]))
        starts = len(s) - D.NEED + 1
        bad = int((runs[:starts] >= S.CONTEXT).sum())
        windows, constant, share = windows + starts, constant + bad, share + bad / starts
    return dict(usable=len(series), windows=int(windows), constant_context=int(constant), sum_of_series_shares=share)


def main(seconds):
    plan = json.loads(D.PLAN.read_text(encoding='utf-8'))
    done = {r['sha256']: r for r in map(json.loads, PARTS.read_text().splitlines())} if PARTS.exists() else {}
    deadline = time.monotonic() + seconds
    files = D.corpus_files(plan)
    for kind, config, column, f in sorted(files, key=lambda x: x[3]['bytes']):
        if f['sha256'] in done:
            continue
        if time.monotonic() >= deadline:
            print('stopped before', f['path'])
            return False
        row = dict(sha256=f['sha256'], path=f['path'], kind=kind, config=config, **file_counts(D.usable_series(D.RAW / f['path'], column)[0]))
        with open(PARTS, 'a') as out:
            out.write(json.dumps(row) + '\n')
        done[f['sha256']] = row
    by = {}
    for kind, config, column, f in files:
        r, c = done[f['sha256']], by.setdefault(config, dict(kind=kind, usable=0, windows=0, constant_context=0, sum_of_series_shares=0.0))
        for k in ('usable', 'windows', 'constant_context', 'sum_of_series_shares'):
            c[k] += r[k]
    total = lambda kind, key: sum(c[key] for c in by.values() if c['kind'] == kind)
    redraw = {kind: total(kind, 'sum_of_series_shares') / total(kind, 'usable') for kind in ('real', 'synthetic')}
    result = dict(plan_sha256=hashlib.sha256(D.PLAN.read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  context=S.CONTEXT, by_config=by, real=dict(usable=total('real', 'usable'), windows=total('real', 'windows'), constant_context=total('real', 'constant_context')),
                  synthetic=dict(usable=total('synthetic', 'usable'), windows=total('synthetic', 'windows'), constant_context=total('synthetic', 'constant_context')),
                  expected_share_of_draws_drawn_again=dict(redraw, all=plan['shares']['real'] * redraw['real'] + plan['shares']['synthetic'] * redraw['synthetic']))
    RESULT.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(real=result['real'], synthetic=result['synthetic'], redraw=result['expected_share_of_draws_drawn_again'])))
    return True


if __name__ == '__main__':
    sys.exit(0 if main(float(sys.argv[1]) if len(sys.argv) > 1 else 130.0) else 3)
