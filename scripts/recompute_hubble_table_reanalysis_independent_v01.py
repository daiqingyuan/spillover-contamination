#!/usr/bin/env python3
"""Independent recomputation of the result of scripts/hubble_table_reanalysis_v01.py from the public table.

Written without the functions of that script: the design constants are stated again here, the table is read into a
plain array, and every quantity is computed from the formulas of the design. Compared with the result file: the status
of every row check; every value and standard error of g, s_far, s_pair, the background terms and the comparisons; the
ratios; the flags (ratio reported, imprecise, exceeds the difference between runs); the scale of the difference between
runs; the check X1; the benchmark-wide change; the other relatives. Not compared: the intervals of the ratios, which
come from random draws.

Standard library only.
    python3 scripts/recompute_hubble_table_reanalysis_independent_v01.py --table <testset.csv> --result <RESULT.json> --out <RECOMPUTATION.json>
"""
import argparse, csv, hashlib, json
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

N_BIG = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
N = dict(popqa=N_BIG, mmlu=N_BIG, hellaswag=N_BIG, piqa=N_BIG, winogrande_infill=N_BIG, winogrande_mcq=N_BIG, ellie={0: 212, 1: 212, 16: 106, 256: 43},
         munch={0: 269, 1: 269, 16: 135, 256: 54})
METRIC = dict(popqa='exact_match')
PAIR_ROWS = {'winogrande_infill': 'winogrande_infill_paired', 'winogrande_mcq': 'winogrande_mcq_paired'}
OTHER_FORMAT = {'winogrande_mcq_on_infill': 'winogrande_infill', 'winogrande_infill_on_mcq': 'winogrande_mcq'}
C1, C2 = '1b-100b_toks-interference_copyright', '1b-100b_toks-interference_privacy'
E1, E2 = '1b-100b_toks-perturbed', '1b-100b_toks-interference_testset'
K = dict(K1=('1b-500b_toks-perturbed', ['1b-500b_toks-standard']), K2=('8b-100b_toks-perturbed', ['8b-100b_toks-standard']), K3=('8b-500b_toks-perturbed', ['8b-500b_toks-standard']),
         K4=(E1, [C1, C2]), K5=(E2, [C1, C2]), K6=('1b-100b_toks-half_depth-perturbed', ['1b-100b_toks-half_depth-standard']),
         K7=('1b-100b_toks-double_depth-perturbed', ['1b-100b_toks-double_depth-standard']))
PARA = dict(K4='1b-100b_toks-paraphrased-perturbed', K2='8b-100b_toks-paraphrased-perturbed')
STD = ['1b-500b_toks-standard', '8b-100b_toks-standard', '8b-500b_toks-standard', '1b-100b_toks-half_depth-standard', '1b-100b_toks-double_depth-standard']
TOL = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert not Path(a.out).exists(), f'{a.out} exists'
    res = json.loads(Path(a.result).read_text(encoding='utf-8'))
    assert hashlib.sha256(Path(a.table).read_bytes()).hexdigest() == res['table_sha256']
    raw = list(csv.DictReader(open(a.table, newline='', encoding='utf-8')))
    biggest = {}
    for r in raw:
        biggest[r['metric']] = max(biggest.get(r['metric'], 0.0), float(r['mean']))
    V = {}
    for r in raw:
        f = 100.0 if biggest[r['metric']] <= 1.0 else 1.0
        V[(r['task'], r['model'].replace('allegrolab__hubble-', '')[:-3], int(r['duplicates']), r['metric'])] = [f * float(r['mean']), f * float(r['sem'])]
    models = sorted({k[1] for k in V})
    rows = {t: t for t in N}
    rows.update({p: t for t, p in PAIR_ROWS.items()})
    rows.update(OTHER_FORMAT)                                              # row -> the task whose numbers of items and metric it has

    # status of every row, and standard errors computed from the numbers of items where the design says so
    status = {}
    for row, task in rows.items():
        met, good, n_ok, inferred = METRIC.get(task, 'acc'), 0, 0, {}
        for m in models:
            for d, n in N[task].items():
                mean, sem = V[(row, m, d, met)]
                p = mean / 100
                if 0.02 <= p <= 0.98 and sem > 0:
                    n_ok += 1
                    e1, e2 = 100 * sqrt(p * (1 - p) / (n - 1)), 100 * sqrt(p * (1 - p) / n)
                    good += min(abs(sem / e1 - 1), abs(sem / e2 - 1)) <= 0.02
                    inferred.setdefault(d, []).append(1 + 1e4 * p * (1 - p) / sem ** 2)
        if n_ok == 0:
            status[row] = 'no cell in the range of the check'
        elif good / n_ok >= 0.95:
            status[row] = 'confirmed'
        elif all(d in inferred and (max(inferred[d]) - min(inferred[d])) / sorted(inferred[d])[len(inferred[d]) // 2] <= 0.05 for d in N[task]):
            status[row] = 'another number of items'
        else:
            status[row] = 'not an item-level standard error'
        if status[row] in ('no cell in the range of the check', 'not an item-level standard error'):
            for m in models:
                for d, n in N[task].items():
                    c = V[(row, m, d, met)]
                    c[1] = 100 * sqrt(max(c[0] / 100 * (1 - c[0] / 100), 0) / (n - 1))
    set_aside = sorted(t for t in N if 'another number of items' in (status[t], status.get(PAIR_ROWS.get(t, ''), '')))

    def avg(row, who, levels):
        """Mean and standard error over the items of the levels; `who` is one model or the list of the control models."""
        task = rows[row]
        met, w = METRIC.get(task, 'acc'), sum(N[task][d] for d in levels)
        per_model = []
        for m in ([who] if isinstance(who, str) else who):
            mean = sum(N[task][d] * V[(row, m, d, met)][0] for d in levels) / w
            se = sqrt(sum((N[task][d] * V[(row, m, d, met)][1]) ** 2 for d in levels)) / w
            per_model.append((mean, se))
        return sum(x[0] for x in per_model) / len(per_model), sum(x[1] for x in per_model) / len(per_model)

    sub = lambda x, y: (x[0] - y[0], sqrt(x[1] ** 2 + y[1] ** 2))
    scale = {}
    for row, task in rows.items():
        every = sorted(N[task])
        dc, de = sub(avg(row, C1, every), avg(row, C2, every))[0], sub(avg(row, E1, every), avg(row, E2, every))[0]
        scale[row] = sqrt((dc * dc + de * de) / 2)
    over = lambda e, row: abs(e[0]) > 2 * sqrt(scale[row] ** 2 + e[1] ** 2)

    mine = {}                                                              # path in the result -> value
    for row, s in status.items():
        mine[f'row_checks/{row}/status'] = s
    for row, v in scale.items():
        mine[f'run_scale/{row}/delta_run'] = v
    for k, (exposed, control) in K.items():
        for task in N:
            if task in set_aside:
                continue
            base = f'contrasts/{k}/tasks/{task}'
            ins = [d for d in sorted(N[task]) if d >= 1]
            sets = {str(d): [d] for d in ins}
            sets.update(all=ins, high=[d for d in ins if d >= 64])
            p0, s0 = avg(task, exposed, [0]), avg(task, control, [0])
            far = sub(p0, s0)
            mine[f'{base}/s_far/value'], mine[f'{base}/s_far/se'], mine[f'{base}/s_far/exceeds_run_difference'] = far[0], far[1], over(far, task)
            total = sum(N[task].values())
            mine[f'{base}/inflation'] = sum(N[task][d] * (avg(task, exposed, [d])[0] - avg(task, control, [d])[0]) for d in N[task]) / total
            pr = PAIR_ROWS.get(task)
            if pr:
                pp0, sp0 = avg(pr, exposed, [0]), avg(pr, control, [0])
                mine[f'{base}/s_pair0/value'] = pp0[0] - sp0[0]
            for label, lv in sets.items():
                b = f'{base}/levels/{label}'
                p, s = avg(task, exposed, lv), avg(task, control, lv)
                g = sub(p, s)
                reported = g[0] >= 2 and g[0] >= 2 * g[1]
                mine.update({f'{b}/g/value': g[0], f'{b}/g/se': g[1], f'{b}/g/exceeds_run_difference': over(g, task), f'{b}/b_far/value': s[0] - s0[0],
                             f'{b}/b_far/se': sqrt(s[1] ** 2 + s0[1] ** 2), f'{b}/G_far/value': p[0] - p0[0], f'{b}/ratios_reported': reported,
                             f'{b}/ratios_imprecise': bool(reported and (g[0] < 4 * g[1] or not over(g, task)))})
                if reported:
                    mine[f'{b}/lambda_far/value'], mine[f'{b}/share_far/value'] = far[0] / g[0], (p[0] - p0[0]) / g[0]
                if pr:
                    pp, sp = avg(pr, exposed, lv), avg(pr, control, lv)
                    pair = sub(pp, sp)
                    star = (p[0] - pp[0]) - (p0[0] - pp0[0])
                    mine.update({f'{b}/s_pair/value': pair[0], f'{b}/s_pair/se': pair[1], f'{b}/s_pair/exceeds_run_difference': over(pair, pr),
                                 f'{b}/b_pair/value': s[0] - sp[0], f'{b}/G_pair/value': p[0] - pp[0], f'{b}/G_star/value': star})
                    if reported:
                        mine.update({f'{b}/lambda_sib/value': pair[0] / g[0], f'{b}/share_pair/value': (p[0] - pp[0]) / g[0], f'{b}/share_star/value': star / g[0]})
                for xrow, irow in OTHER_FORMAT.items():
                    if irow == task and status[xrow] != 'another number of items':
                        e = sub(avg(xrow, exposed, lv), avg(xrow, control, lv))
                        mine[f'other_relatives/{k}/{xrow}/{label}/s_format/value'] = e[0]
                        mine[f'other_relatives/{k}/{xrow}/{label}/lambda_format'] = e[0] / g[0] if reported else None
                if task == 'mmlu' and k in PARA:
                    e = sub(avg('mmlu', PARA[k], lv), avg('mmlu', control, lv))
                    mine[f'other_relatives/{k}/mmlu_paraphrased/{label}/s_paraphrase/value'] = e[0]
                    mine[f'other_relatives/{k}/mmlu_paraphrased/{label}/lambda_paraphrase'] = e[0] / g[0] if reported else None
    z = []
    for m in STD:
        for task in N:
            if task not in set_aside:
                for d in N[task]:
                    if d >= 1:
                        e = sub(avg(task, m, [d]), avg(task, m, [0]))
                        if e[1] > 0:
                            z.append(abs(e[0] / e[1]) <= 2)
    mine['X1/cells'], mine['X1/within_two_se'] = len(z), sum(z)
    mine['excluded_tasks'] = set_aside

    def get(obj, path):
        for part in path.split('/'):
            obj = obj[part]
        return obj

    worst, differ = 0.0, []
    for path, v in mine.items():
        theirs = get(res, path)
        if isinstance(v, float) and theirs is not None:
            d = abs(v - theirs)
            worst = max(worst, d)
            if d > TOL:
                differ.append(path)
        elif v != theirs:
            differ.append(path)
    n_ratio = sum(1 for kk in res['contrasts'].values() for t in kk['tasks'].values() for x in t['levels'].values() for q in ('lambda_far', 'share_far', 'lambda_sib', 'share_pair', 'share_star') if q in x)
    n_mine = sum(1 for p in mine if p.endswith(('lambda_far/value', 'share_far/value', 'lambda_sib/value', 'share_pair/value', 'share_star/value')))
    out = dict(record_id='hubble_table_reanalysis_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(), result=a.result,
               result_sha256=hashlib.sha256(Path(a.result).read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               values_compared=len(mine), tolerance=TOL, largest_difference=worst, different=differ[:50], ratios_in_result=n_ratio, ratios_recomputed=n_mine,
               not_compared='the intervals of the ratios (random draws)', agree=bool(not differ and n_ratio == n_mine))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('values_compared', 'largest_difference', 'ratios_in_result', 'ratios_recomputed', 'agree')}), differ[:5])


if __name__ == '__main__':
    main()
