"""Counts the usable series of the base corpus of the from-scratch pretraining control (draft; design draft v04, section 2.3).

A series is usable when it has at least CONTEXT + HORIZON values and all its values are finite. The script reads the one value
column of every file of the corpus plan, counts per configuration, and trains nothing. Finished files are kept in a JSON-lines
file so that an interrupted run continues.

Usage: python3 scripts/pretrain_scratch_corpus_stats_v01.py [seconds]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'protocol/PRETRAIN_SCRATCH_CORPUS_PLAN_DRAFT_v01.json'
RAW = ROOT / 'data/pretrain_scratch_v01/raw'
OUT = ROOT / 'evidence/pretrain_scratch_v01'
PARTS, RESULT = OUT / 'CORPUS_STATS_v01_files.jsonl', OUT / 'CORPUS_STATS_v01.json'
NEED = 128 + 16


def series_stats(lengths, finite_counts):
    """Per-series flags from lengths and counts of finite values."""
    lengths, finite_counts = np.asarray(lengths, dtype=np.int64), np.asarray(finite_counts, dtype=np.int64)
    all_finite, long_enough = finite_counts == lengths, lengths >= NEED
    usable = all_finite & long_enough
    return dict(series=int(lengths.size), usable=int(usable.sum()), too_short=int((~long_enough).sum()),
                long_enough_not_finite=int((long_enough & ~all_finite).sum()), usable_windows=int((lengths[usable] - NEED + 1).sum()),
                usable_values=int(lengths[usable].sum()), median_length_usable=float(np.median(lengths[usable])) if usable.any() else None)


def file_stats(path, column):
    import pyarrow as pa
    import pyarrow.parquet as pq
    lengths, finite = [], []
    for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=512):
        col = batch.column(0)
        if pa.types.is_large_list(col.type) or pa.types.is_list(col.type):
            offsets = col.offsets.to_numpy()
            values = col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            ok = np.concatenate([[0], np.cumsum(np.isfinite(values), dtype=np.int64)])
            lengths.append(np.diff(offsets))
            finite.append(ok[offsets[1:] - col.values.offset] - ok[offsets[:-1] - col.values.offset])
            assert col.null_count == 0, 'A series is null'
        else:
            raise RuntimeError(f'Column {column} is not a list')
    return np.concatenate(lengths), np.concatenate(finite)


def main(seconds):
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['path']: json.loads(l) for l in PARTS.read_text().splitlines()} if PARTS.exists() else {}
    jobs = [(r['config'], r['columns'][0], f) for r in plan['real'] for f in r['files']]
    jobs += [(plan['synthetic']['config'], plan['synthetic']['columns'][0], f) for f in plan['synthetic']['files']]
    deadline = time.monotonic() + seconds
    for config, column, f in sorted(jobs, key=lambda j: j[2]['bytes']):
        if f['path'] in done:
            continue
        if time.monotonic() >= deadline:
            print('stopped before', f['path'])
            return False
        lengths, finite = file_stats(RAW / f['path'], column)
        row = dict(path=f['path'], config=config, column=column, sha256=f['sha256'], lengths=lengths.tolist(), finite=finite.tolist())
        with open(PARTS, 'a') as out:
            out.write(json.dumps(row) + '\n')
        done[f['path']] = row
        print('counted', f['path'], len(lengths))
    per = {}
    for config, column, f in jobs:
        d = done[f['path']]
        per.setdefault(config, dict(column=column, lengths=[], finite=[]))
        per[config]['lengths'] += d['lengths']
        per[config]['finite'] += d['finite']
    configs = {c: dict(column=v['column'], **series_stats(v['lengths'], v['finite'])) for c, v in per.items()}
    syn = plan['synthetic']['config']
    real = {c: v for c, v in configs.items() if c != syn}
    total = lambda group, key: sum(v[key] for v in group.values())
    result = dict(plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), need=NEED,
                  real=dict(configs=len(real), series=total(real, 'series'), usable=total(real, 'usable'), too_short=total(real, 'too_short'),
                            long_enough_not_finite=total(real, 'long_enough_not_finite'), usable_windows=total(real, 'usable_windows'),
                            configs_without_usable_series=sorted(c for c, v in real.items() if v['usable'] == 0)),
                  synthetic=configs[syn], by_config=configs)
    RESULT.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result['real'].items()}), '| synthetic usable', configs[syn]['usable'], 'of', configs[syn]['series'])
    return True


if __name__ == '__main__':
    sys.exit(0 if main(float(sys.argv[1]) if len(sys.argv) > 1 else 140.0) else 3)
