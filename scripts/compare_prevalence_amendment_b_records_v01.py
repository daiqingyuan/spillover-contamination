#!/usr/bin/env python3
"""Check of amendment B on the four sources computed again (amendment B, section 5): every record computed with amendment A
(run1/amendment_a_records/<source>.jsonl, kept) is compared with the record of the same key computed with amendment B
(run1/sources/<source>.jsonl), field by field. Only counts are written: records compared, equal, equal except the
similarity r within 1e-12 (the rounding of the second platform, see AMENDMENT_B_SWITCH_v01.json), different, and for the
different ones the fields that differ (names, not values).

Usage (project root): python3 scripts/compare_prevalence_amendment_b_records_v01.py RUNDIR OUT.json
OUT.json is created exclusively."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SOURCES = ('M4_COMP', 'BOM_WEATHER', 'CIF2016', 'M3_COMP')
ROUNDING = 1e-12


class CompareError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise CompareError(msg)


def where(a, b, pre=''):
    out = {}
    for f in sorted(set(a) | set(b)):
        x, y = a.get(f), b.get(f)
        if x == y:
            continue
        if isinstance(x, dict) and isinstance(y, dict):
            out.update(where(x, y, pre + f + '.'))
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
            out[pre + f] = abs(float(x) - float(y))
        else:
            out[pre + f] = None
    return out


def compare_source(old_path, new_path):
    old = {}
    with open(old_path, 'rb') as f:
        for line in f:
            require(line.endswith(b'\n'), f'{old_path}: incomplete line')
            r = json.loads(line)
            require(r['key'] not in old, f"{r['key']} twice in {old_path}")
            old[r['key']] = r
    counts = dict(amendment_a=len(old), amendment_b=0, compared=0, equal=0, equal_but_r_rounding=0, different=0)
    fields = {}
    with open(new_path, 'rb') as f:
        for line in f:
            require(line.endswith(b'\n'), f'{new_path}: incomplete line')
            r = json.loads(line)
            counts['amendment_b'] += 1
            a = old.pop(r['key'], None)
            if a is None:
                continue
            counts['compared'] += 1
            d = where(a, r)
            if not d:
                counts['equal'] += 1
            elif set(d) == {'similarity.r'} and d['similarity.r'] is not None and d['similarity.r'] <= ROUNDING:
                counts['equal_but_r_rounding'] += 1
            else:
                counts['different'] += 1
                for k in d:
                    fields[k] = fields.get(k, 0) + 1
    require(not old, f'{len(old)} records of amendment A without a record of amendment B in {new_path}')
    return dict(counts, fields_differing=dict(sorted(fields.items())))


def run(rundir, out):
    rundir = Path(rundir)
    require(not Path(out).exists(), f'{out} exists')
    res = {}
    for s in SOURCES:
        require((rundir / 'sources' / f'{s}.done').exists(), f'{s} is not finished')
        res[s] = compare_source(rundir / 'amendment_a_records' / f'{s}.jsonl', rundir / 'sources' / f'{s}.jsonl')
    rec = dict(record_id='prevalence_amendment_b_record_comparison_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               run=str(rundir), sources=res,
               note=('Counts only. Records of amendment A (first platform) against the records of the same key computed again '
                     'with amendment B (second platform).'))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 2:
        print(json.dumps(run(*a)['sources'], indent=1))
    else:
        print(__doc__)
