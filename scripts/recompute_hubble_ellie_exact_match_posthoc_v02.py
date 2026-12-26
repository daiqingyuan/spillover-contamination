#!/usr/bin/env python3
"""Independent recomputation of evidence/hubble_ellie_exact_match_posthoc_v02/RESULT.json (not registered).

Written without the functions of the analysis scripts: the constants are stated again, the table is read into a plain
dictionary and every quantity is computed from the formulas of the design. Compared: the status of the row check;
every value and standard error of the gain, of the change of the never-inserted items, of the background term and of
the comparison; the flags; the ratios; the benchmark-wide change; the comparison inside the 1B/100B model. Not
compared: the intervals of the ratios (random draws).

Standard library only.   python3 scripts/recompute_hubble_ellie_exact_match_posthoc_v02.py
"""
import csv, hashlib, json, os
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = 'evidence/hubble_ellie_exact_match_posthoc_v02'
N = {0: 212, 1: 212, 16: 106, 256: 43}
PAIRS = dict(K1=('1b-500b_toks-perturbed', '1b-500b_toks-standard'), K2=('8b-100b_toks-perturbed', '8b-100b_toks-standard'), K3=('8b-500b_toks-perturbed', '8b-500b_toks-standard'))
ALONE = '1b-100b_toks-perturbed'
TOL = 1e-9


def main():
    os.chdir(ROOT)
    target = Path(OUT, 'RECOMPUTATION.json')
    assert not target.exists(), 'RECOMPUTATION.json exists'
    res = json.loads(Path(OUT, 'RESULT.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(Path(res['table']).read_bytes()).hexdigest() == res['table_sha256']
    met, delta = res['metric'], res['run_scale']['ellie']['delta_run']
    raw = [r for r in csv.DictReader(open(res['table'], newline='', encoding='utf-8')) if r['metric'] == met]
    f = 100.0 if max(float(r['mean']) for r in raw) <= 1.0 else 1.0
    V = {(r['model'].replace('allegrolab__hubble-', '')[:-3], int(r['duplicates'])): [f * float(r['mean']), f * float(r['sem'])] for r in raw if r['task'] == 'ellie'}
    models = sorted({k[0] for k in V})
    good, n_ok, inferred = 0, 0, {}
    for (m, d), (mean, sem) in V.items():
        p = mean / 100
        if 0.02 <= p <= 0.98 and sem > 0:
            n_ok += 1
            good += min(abs(sem / (100 * sqrt(p * (1 - p) / (N[d] - 1))) - 1), abs(sem / (100 * sqrt(p * (1 - p) / N[d])) - 1)) <= 0.02
            inferred.setdefault(d, []).append(1 + 1e4 * p * (1 - p) / sem ** 2)
    if n_ok == 0:
        status = 'no cell in the range of the check'
    elif good / n_ok >= 0.95:
        status = 'confirmed'
    elif all(d in inferred and (max(inferred[d]) - min(inferred[d])) / sorted(inferred[d])[len(inferred[d]) // 2] <= 0.05 for d in N):
        status = 'another number of items'
    else:
        status = 'not an item-level standard error'
    if status in ('no cell in the range of the check', 'not an item-level standard error'):
        for (m, d), c in V.items():
            c[1] = 100 * sqrt(max(c[0] / 100 * (1 - c[0] / 100), 0) / (N[d] - 1))

    def avg(m, levels):
        w = sum(N[d] for d in levels)
        return sum(N[d] * V[(m, d)][0] for d in levels) / w, sqrt(sum((N[d] * V[(m, d)][1]) ** 2 for d in levels)) / w

    sub = lambda x, y: (x[0] - y[0], sqrt(x[1] ** 2 + y[1] ** 2))
    over = lambda e: abs(e[0]) > 2 * sqrt(delta ** 2 + e[1] ** 2)
    sets = {'1': [1], '16': [16], '256': [256], 'all': [1, 16, 256], 'high': [256]}
    mine = {'row_checks/ellie/status': status, 'models_with_metric': models}
    if status != 'another number of items':
        for k, (exposed, control) in PAIRS.items():
            base = f'contrasts/{k}/tasks/ellie'
            p0, s0 = avg(exposed, [0]), avg(control, [0])
            far = sub(p0, s0)
            mine[f'{base}/s_far/value'], mine[f'{base}/s_far/se'], mine[f'{base}/s_far/exceeds_run_difference'] = far[0], far[1], over(far)
            mine[f'{base}/inflation'] = sum(N[d] * (V[(exposed, d)][0] - V[(control, d)][0]) for d in N) / sum(N.values())
            for label, lv in sets.items():
                b = f'{base}/levels/{label}'
                p, s = avg(exposed, lv), avg(control, lv)
                g = sub(p, s)
                reported = g[0] >= 2 and g[0] >= 2 * g[1]
                mine.update({f'{b}/P': p[0], f'{b}/S': s[0], f'{b}/g/value': g[0], f'{b}/g/se': g[1], f'{b}/g/exceeds_run_difference': over(g), f'{b}/b_far/value': s[0] - s0[0],
                             f'{b}/b_far/se': sqrt(s[1] ** 2 + s0[1] ** 2), f'{b}/G_far/value': p[0] - p0[0], f'{b}/G_far/se': sqrt(p[1] ** 2 + p0[1] ** 2),
                             f'{b}/ratios_reported': reported, f'{b}/ratios_imprecise': bool(reported and (g[0] < 4 * g[1] or not over(g)))})
                if reported:
                    mine[f'{b}/lambda_far/value'], mine[f'{b}/share_far/value'] = far[0] / g[0], (p[0] - p0[0]) / g[0]
        p0 = avg(ALONE, [0])
        mine['within_model_only/P0/value'] = p0[0]
        for label, lv in sets.items():
            p = avg(ALONE, lv)
            mine[f'within_model_only/levels/{label}/P'], mine[f'within_model_only/levels/{label}/G_far/value'] = p[0], p[0] - p0[0]
            mine[f'within_model_only/levels/{label}/G_far/se'] = sqrt(p[1] ** 2 + p0[1] ** 2)

    def get(obj, path):
        for part in path.split('/'):
            obj = obj[part]
        return obj

    worst, differ = 0.0, []
    for path, v in mine.items():
        theirs = get(res, path)
        if isinstance(v, float):
            d = abs(v - theirs)
            worst = max(worst, d)
            if d > TOL:
                differ.append(path)
        elif v != theirs:
            differ.append(path)
    n_ratio = sum(1 for c in res['contrasts'].values() for x in c['tasks']['ellie']['levels'].values() for q in ('lambda_far', 'share_far') if q in x)
    n_mine = sum(1 for p in mine if p.endswith(('lambda_far/value', 'share_far/value')))
    out = dict(record_id='hubble_ellie_exact_match_posthoc_independent_recomputation_v02', created_utc=datetime.now(timezone.utc).isoformat(), result=OUT + '/RESULT.json',
               result_sha256=hashlib.sha256(Path(OUT, 'RESULT.json').read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               values_compared=len(mine), tolerance=TOL, largest_difference=worst, different=differ[:50], ratios_in_result=n_ratio, ratios_recomputed=n_mine,
               not_compared='the intervals of the ratios (random draws)', agree=bool(not differ and n_ratio == n_mine))
    target.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('values_compared', 'largest_difference', 'ratios_in_result', 'ratios_recomputed', 'agree')}), differ[:5])


if __name__ == '__main__':
    main()
