"""Cross-family comparison of the TPAMI main grid (Wikipedia), as the frozen plan prescribes (bootstrap.cross_family).

All families share the same bootstrap draw matrices, so paired cross-family differences of pooled quantities are
recomputed exactly from each family's RECORDS.csv with the frozen analysis script's own functions (group_arrays via
pooled_group, pooled_draws, bootstrap_index, summarize_draws); nothing here re-scores predictions. Before any comparison,
every pooled point recomputed from RECORDS.csv is checked against the family's RESULT.json. Descriptive only (no tests).
Families are compared on the quantities the plan names for cross-family comparison: lambda_sib, lambda_far, the near and
far time spillover ratios and the recovery fractions (tau itself is set by the learning-rate calibration and is not
compared). Output: one JSON file.
Usage: python3 cross_family_tpami_main_wiki_v01.py --families chronos2 timesfm25 moirai2 tirex --out OUT.json
"""
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import argparse, csv, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as A

SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT_ROOT = ROOT / 'evidence/tpami_main_wiki_v01'
COMPARED = ('lambda_sib', 'lambda_far', 'lambda_T_near', 'lambda_T_far', 'recovery_G', 'recovery_T_near', 'recovery_T_far',
            'recovery_Theta_near', 'recovery_Theta_far')
TEXT = {'family', 'world', 'batch', 'metric', 'policy', 'control', 'scope'}


def parse(row):
    out = {}
    for k, v in row.items():
        if k in TEXT:
            out[k] = v
        elif v == '':
            out[k] = None
        elif v in ('True', 'False'):
            out[k] = v == 'True'
        elif v.startswith('['):
            out[k] = json.loads(v)
        else:
            out[k] = float(v)
    return out


def family_rows(family):
    path = OUT_ROOT / family / 'RECORDS.csv'
    rows = [parse(r) for r in csv.DictReader(path.open())]
    A.require(all(r['family'] == family for r in rows), 'RECORDS.csv of another family: ' + family)
    return {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}, hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', nargs='+', required=True, choices=A.X.FAMILIES)
    ap.add_argument('--metrics', nargs='+', default=['scaled_mae'], choices=A.METRICS)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    index = A.bootstrap_index()
    pooled, draws, sources, checks = {}, {}, {}, {}
    for fam in a.families:
        rows, rows_sha = family_rows(fam)
        result_path = OUT_ROOT / fam / 'RESULT.json'
        result = json.loads(result_path.read_text())
        A.require(result['status'] == 'passed_tpami_main_wiki_descriptive_analysis' and result['family'] == fam, 'Result not usable: ' + fam)
        sources[fam] = dict(records_sha256=rows_sha, result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
                            analysis_script_sha256=result['analysis_script_sha256'], plan_sha256=result['plan_sha256'])
        A.require(result['analysis_script_sha256'] == hashlib.sha256((ROOT / 'scripts/analyze_tpami_main_wiki_v01.py').read_bytes()).hexdigest(),
                  'The analysis script changed since the family was analysed: ' + fam)
        pooled[fam], draws[fam], worst = {}, {}, 0.0
        for metric in a.metrics:
            pooled[fam][metric], draws[fam][metric] = {}, {}
            for g in A.GROUPS:
                out, _, dr = A.pooled_group(rows, g, 'overall', metric, index)
                pooled[fam][metric][g], draws[fam][metric][g] = out, dr
                for bs in A.BATCH_SETS:
                    mine, theirs = out[bs]['quantities'], result['pooled'][metric][g]['overall'][bs]['quantities']
                    for q, v in mine.items():
                        p, t = v['point'], theirs[q]['point']
                        A.require((p is None) == (t is None), f'Definedness differs: {fam} {metric} {g} {bs} {q}')
                        if p is not None:
                            worst = max(worst, abs(p - t) / max(1.0, abs(t)))
                        A.require(v['interval'] == theirs[q]['interval'], f'Interval differs: {fam} {metric} {g} {bs} {q}')
        A.require(worst <= 1e-12, f'Pooled points recomputed from RECORDS.csv differ from RESULT.json ({fam}: {worst})')
        checks[fam] = dict(max_relative_point_difference=worst, intervals_identical=True)
    diffs = {}
    for f1, f2 in combinations(a.families, 2):
        key = f'{f1}-{f2}'
        diffs[key] = {}
        for metric in a.metrics:
            diffs[key][metric] = {}
            for g in A.GROUPS:
                diffs[key][metric][g] = {}
                for bs in ('batch2', 'all16', 'block1'):
                    d = {}
                    for q in COMPARED:
                        q1, q2 = pooled[f1][metric][g][bs]['quantities'].get(q), pooled[f2][metric][g][bs]['quantities'].get(q)
                        if q1 is None or q2 is None:
                            continue
                        point = None if q1['point'] is None or q2['point'] is None else q1['point'] - q2['point']
                        d[q] = A.summarize_draws(point, draws[f1][metric][g][bs][q] - draws[f2][metric][g][bs][q])
                    diffs[key][metric][g][bs] = d
    summary = {fam: {metric: {g: {bs: {q: pooled[fam][metric][g][bs]['quantities'][q] for q in ('tau',) + COMPARED
                                       if q in pooled[fam][metric][g][bs]['quantities']}
                                  for bs in ('batch2', 'all16', 'block1')} for g in A.GROUPS} for metric in a.metrics} for fam in a.families}
    out = dict(analysis='TPAMI main grid, cross-family comparison (Wikipedia)', created_utc=datetime.now(timezone.utc).isoformat(),
               families=a.families, metrics=a.metrics, script_sha256=SCRIPT_SHA, sources=sources, consistency_with_family_results=checks,
               bootstrap=dict(seed_sequence=list(A.BOOT_KEY), draws=A.DRAWS, pairing='same draw matrices for every family (plan bootstrap.cross_family)'),
               confirmatory_batch_set='batch2 for sigma_sib, sigma_far and the saturation dependence (plan pooling.confirmatory_worlds); 16-world pools secondary',
               note='tau is set by the learning-rate calibration (RESULT.json interpretation) and is listed for reference only; differences are first family minus second',
               family_summary=summary, paired_differences=diffs)
    a.out.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(families=a.families, checks=checks, out=str(a.out))))


if __name__ == '__main__':
    main()
