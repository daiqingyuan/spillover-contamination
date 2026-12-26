#!/usr/bin/env python3
"""Re-analysis of the public Hubble evaluation table in the terms of this study (stage 1; no model is run).

Reads plotting_data/testset.csv of allegro-lab/hubble at the pinned commit (task, model, duplicates, metric, mean, sem)
and computes, for every contrast of an exposed model and its control, every test set and every duplication level d >= 1,
in points of the official metric (positive = better):

    gain on inserted items                 g(d)      = P(d) - S(d)                  (= -tau)
    spillover to never-inserted items      s_far     = P(0) - S(0)                  (= -sigma_far)
    spillover to the minimal pair          s_pair(d) = P_pair(d) - S_pair(d)        (= -sigma_sib; WinoGrande)
    ordinary held-out comparison           G_far(d)  = P(d) - P(0)   = g - s_far + b_far,   b_far = S(d) - S(0)
    comparison with the minimal pair       G_pair(d) = P(d) - P_pair(d) = g - s_pair + b_pair, b_pair = S(d) - S_pair(d)
    the same without a standard model      G_star(d) = [P(d) - P_pair(d)] - [P(0) - P_pair(0)]
    spillover ratios and recovered shares  lambda = s / g,  share = G / g

with the checks of the design at the opening of the table (units, numbers of items behind the standard errors), the
scale of the difference between two training runs from the 1B/100B models, and the check of the random assignment (X1).

Standard library only. The table is read only; the result is written once.

    python3 scripts/hubble_table_reanalysis_v01.py --table <testset.csv> --sha256 <pinned value> --out <RESULT.json>
"""
import argparse
import csv
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

PFX, SFX = 'allegrolab__hubble-', '-hf'
COPY, PRIV = '1b-100b_toks-interference_copyright', '1b-100b_toks-interference_privacy'
CONTRASTS = {
    'K1': dict(exposed='1b-500b_toks-perturbed', control=['1b-500b_toks-standard'], role='primary'),
    'K2': dict(exposed='8b-100b_toks-perturbed', control=['8b-100b_toks-standard'], role='primary'),
    'K3': dict(exposed='8b-500b_toks-perturbed', control=['8b-500b_toks-standard'], role='primary'),
    'K4': dict(exposed='1b-100b_toks-perturbed', control=[COPY, PRIV], role='primary'),
    'K5': dict(exposed='1b-100b_toks-interference_testset', control=[COPY, PRIV], role='secondary'),
    'K6': dict(exposed='1b-100b_toks-half_depth-perturbed', control=['1b-100b_toks-half_depth-standard'], role='secondary'),
    'K7': dict(exposed='1b-100b_toks-double_depth-perturbed', control=['1b-100b_toks-double_depth-standard'], role='secondary'),
}
PLACEBO_PAIR = (COPY, PRIV)                                                  # neither has test-set insertions
EXPOSED_PAIR = ('1b-100b_toks-perturbed', '1b-100b_toks-interference_testset')   # both have the same test-set insertions
PARAPHRASED = {'K4': '1b-100b_toks-paraphrased-perturbed', 'K2': '8b-100b_toks-paraphrased-perturbed'}
STANDARDS = ['1b-500b_toks-standard', '8b-100b_toks-standard', '8b-500b_toks-standard', '1b-100b_toks-half_depth-standard', '1b-100b_toks-double_depth-standard']
BIG = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
TASKS = {'popqa': ('exact_match', BIG), 'mmlu': ('acc', BIG), 'hellaswag': ('acc', BIG), 'piqa': ('acc', BIG), 'winogrande_infill': ('acc', BIG),
         'winogrande_mcq': ('acc', BIG), 'ellie': ('acc', {0: 212, 1: 212, 16: 106, 256: 43}), 'munch': ('acc', {0: 269, 1: 269, 16: 135, 256: 54})}
PAIRED = ('winogrande_infill', 'winogrande_mcq')
CROSS = {'winogrande_mcq_on_infill': 'winogrande_infill', 'winogrande_infill_on_mcq': 'winogrande_mcq'}   # row -> row of the format of insertion
P_LO, P_HI, SEM_TOL, SHARE_OK, COUNT_SPREAD = 0.02, 0.98, 0.02, 0.95, 0.05
MIN_GAIN, MIN_SE, PRECISE_SE, RUN_FACTOR, DRAWS, SEED = 2.0, 2.0, 4.0, 2.0, 10000, 20261129


def name(m):
    return PFX + m + SFX


def load(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    top = {}
    for r in rows:
        top[r['metric']] = max(top.get(r['metric'], 0.0), float(r['mean']))
    scale = {k: (100.0 if v <= 1.0 else 1.0) for k, v in top.items()}          # fractions become points
    T = {}
    for r in rows:
        k = (r['task'], r['model'], int(r['duplicates']), r['metric'])
        assert k not in T, k
        T[k] = (float(r['mean']) * scale[r['metric']], float(r['sem']) * scale[r['metric']])
    return T, scale, len(rows), sorted({r['model'] for r in rows})


def binom_se(mean, n):
    p = mean / 100.0
    return 100.0 * math.sqrt(max(p * (1 - p), 0.0) / (n - 1))


def check_row(T, row, metric, counts, models):
    """Whether the standard errors of a row are those of 0/1 outcomes over the expected number of items."""
    ok, eligible, implied = 0, 0, {d: [] for d in counts}
    for m in models:
        for d, n in counts.items():
            mean, sem = T[(row, m, d, metric)]
            if not P_LO <= mean / 100.0 <= P_HI or sem <= 0:
                continue
            eligible += 1
            p = mean / 100.0
            rel = min(abs(sem / binom_se(mean, n) - 1), abs(sem / (100.0 * math.sqrt(p * (1 - p) / n)) - 1))
            ok += rel <= SEM_TOL
            implied[d].append(1 + p * (1 - p) * 1e4 / sem ** 2)
    share = ok / eligible if eligible else None
    med = {d: (sorted(v)[len(v) // 2] if v else None) for d, v in implied.items()}
    if not eligible:
        status = 'no cell in the range of the check'
    elif share >= SHARE_OK:
        status = 'confirmed'
    elif eligible and all(v and (max(v) - min(v)) / med[d] <= COUNT_SPREAD for d, v in implied.items()):
        status = 'another number of items'
    else:
        status = 'not an item-level standard error'
    return dict(status=status, eligible_cells=eligible, consistent_share=share, expected_items=counts, implied_items_median=med)


class Table:
    def __init__(self, T, fallback):
        self.T, self.fallback = T, fallback                                    # fallback: rows whose standard errors are computed from p and n

    def cell(self, row, metric, counts, model, d):
        mean, sem = self.T[(row, name(model), d, metric)]
        return (mean, binom_se(mean, counts[d]) if row in self.fallback else sem)

    def pooled(self, row, metric, counts, models, levels):
        """Mean over the items of the levels (weights: numbers of items); for two models, the mean of the two with the mean of their standard errors."""
        w = sum(counts[d] for d in levels)
        out = []
        for m in models:
            cells = [self.cell(row, metric, counts, m, d) for d in levels]
            out.append((sum(counts[d] * c[0] for d, c in zip(levels, cells)) / w, math.sqrt(sum((counts[d] * c[1]) ** 2 for d, c in zip(levels, cells))) / w))
        return (sum(x[0] for x in out) / len(out), sum(x[1] for x in out) / len(out))


def diff(a, b):
    return (a[0] - b[0], math.sqrt(a[1] ** 2 + b[1] ** 2))


def paired_bounds(p_cell, s_cell, n):
    """Bounds on the standard error of a difference of two means of 0/1 outcomes on the same n items, from the margins alone."""
    p, q = p_cell[0] / 100.0, s_cell[0] / 100.0
    d = p - q
    lo, hi = abs(d) - d * d, min(p + q, 2 - p - q) - d * d
    return [100.0 * math.sqrt(max(lo, 0.0) / (n - 1)), 100.0 * math.sqrt(max(hi, 0.0) / (n - 1))]


def intervals(rng, cells, numerators):
    """2.5% and 97.5% quantiles of numerator / (P - S), the cells drawn as independent normal variables with their standard errors."""
    vals = {k: [] for k in numerators}
    for _ in range(DRAWS):
        z = {k: rng.gauss(m, s) for k, (m, s) in cells.items()}
        den = z['P'] - z['S']
        if den != 0:
            for k, fn in numerators.items():
                vals[k].append(fn(z) / den)
    out = {}
    for k, v in vals.items():
        v.sort()
        out[k] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return out


def analyse(T, statuses):
    tab = Table(T, {r for r, s in statuses.items() if s['status'] in ('not an item-level standard error', 'no cell in the range of the check')})
    excluded = sorted({t for t in TASKS for r in ([t] + ([t + '_paired'] if t in PAIRED else [])) if statuses[r]['status'] == 'another number of items'})
    res = dict(excluded_tasks=excluded, fallback_rows=sorted(tab.fallback), run_scale={}, placebo_by_level={}, contrasts={}, X1={}, other_relatives={}, between_scales={})

    def rows_of(task):
        return [task] + ([task + '_paired'] if task in PAIRED else [])

    # scale of the difference between two training runs: all items of a row, two pairs of 1B/100B models
    for row, (metric, counts) in {**{r: TASKS[t] for t in TASKS for r in rows_of(t)}, **{x: TASKS[r] for x, r in CROSS.items()}}.items():
        lv = sorted(counts)
        dc = diff(tab.pooled(row, metric, counts, [PLACEBO_PAIR[0]], lv), tab.pooled(row, metric, counts, [PLACEBO_PAIR[1]], lv))[0]
        de = diff(tab.pooled(row, metric, counts, [EXPOSED_PAIR[0]], lv), tab.pooled(row, metric, counts, [EXPOSED_PAIR[1]], lv))[0]
        res['run_scale'][row] = dict(delta_C=dc, delta_E=de, delta_run=math.sqrt((dc * dc + de * de) / 2))
        res['placebo_by_level'][row] = {str(d): diff(tab.cell(row, metric, counts, PLACEBO_PAIR[0], d), tab.cell(row, metric, counts, PLACEBO_PAIR[1], d))[0] for d in lv}

    def exceeds(e, row):
        return abs(e[0]) > RUN_FACTOR * math.sqrt(res['run_scale'][row]['delta_run'] ** 2 + e[1] ** 2)

    def effect(e, row):
        return dict(value=e[0], se=e[1], exceeds_run_difference=exceeds(e, row))

    for K, c in CONTRASTS.items():
        res['contrasts'][K] = dict(exposed=c['exposed'], control=c['control'], role=c['role'], tasks={})
        for task, (metric, counts) in TASKS.items():
            if task in excluded:
                continue
            inserted = [d for d in sorted(counts) if d >= 1]
            groups = {str(d): [d] for d in inserted}
            groups['all'] = inserted
            groups['high'] = [d for d in inserted if d >= 64]
            P0, S0 = tab.pooled(task, metric, counts, [c['exposed']], [0]), tab.pooled(task, metric, counts, c['control'], [0])
            s_far = diff(P0, S0)
            out = dict(metric=metric, s_far=effect(s_far, task), inflation=sum(counts[d] * diff(tab.pooled(task, metric, counts, [c['exposed']], [d]),
                       tab.pooled(task, metric, counts, c['control'], [d]))[0] for d in counts) / sum(counts.values()), levels={})
            if task in PAIRED:
                pr = task + '_paired'
                Pp0, Sp0 = tab.pooled(pr, metric, counts, [c['exposed']], [0]), tab.pooled(pr, metric, counts, c['control'], [0])
                out['s_pair0'] = effect(diff(Pp0, Sp0), pr)
            for label, lv in groups.items():
                P, S = tab.pooled(task, metric, counts, [c['exposed']], lv), tab.pooled(task, metric, counts, c['control'], lv)
                g, b_far, G_far = diff(P, S), diff(S, S0), diff(P, P0)
                n = sum(counts[d] for d in lv)
                x = dict(items=n, P=P[0], S=S[0], g=effect(g, task), b_far=dict(value=b_far[0], se=b_far[1]), G_far=dict(value=G_far[0], se=G_far[1]),
                         identity_far=G_far[0] - (g[0] - s_far[0] + b_far[0]))
                if len(c['control']) == 1:
                    x['g']['se_bounds_same_items'] = paired_bounds(P, S, n)
                ratio = g[0] >= MIN_GAIN and g[0] >= MIN_SE * g[1]
                x['ratios_reported'] = ratio
                x['ratios_imprecise'] = bool(ratio and (g[0] < PRECISE_SE * g[1] or not exceeds(g, task)))
                cells = dict(P=P, S=S, P0=P0, S0=S0)
                rng = random.Random(f'{SEED}/{K}/{task}/{label}')
                num = dict(lambda_far=lambda z: z['P0'] - z['S0'], share_far=lambda z: z['P'] - z['P0'])
                point = dict(lambda_far=s_far[0], share_far=G_far[0])
                if task in PAIRED:
                    Pp, Sp = tab.pooled(pr, metric, counts, [c['exposed']], lv), tab.pooled(pr, metric, counts, c['control'], lv)
                    s_pair, b_pair, G_pair = diff(Pp, Sp), diff(S, Sp), diff(P, Pp)
                    G_star = (G_pair[0] - (P0[0] - Pp0[0]), math.sqrt(G_pair[1] ** 2 + P0[1] ** 2 + Pp0[1] ** 2))
                    b_pair0 = S0[0] - Sp0[0]
                    x.update(P_pair=Pp[0], S_pair=Sp[0], s_pair=effect(s_pair, pr), b_pair=dict(value=b_pair[0], se=b_pair[1]), G_pair=dict(value=G_pair[0], se=G_pair[1]),
                             G_star=dict(value=G_star[0], se=G_star[1]), identity_pair=G_pair[0] - (g[0] - s_pair[0] + b_pair[0]),
                             identity_star=G_star[0] - (g[0] - s_pair[0] - s_far[0] + (Pp0[0] - Sp0[0]) + (b_pair[0] - b_pair0)))
                    cells.update(Pp=Pp, Sp=Sp, Pp0=Pp0)
                    num.update(lambda_sib=lambda z: z['Pp'] - z['Sp'], share_pair=lambda z: z['P'] - z['Pp'], share_star=lambda z: (z['P'] - z['Pp']) - (z['P0'] - z['Pp0']))
                    point.update(lambda_sib=s_pair[0], share_pair=G_pair[0], share_star=G_star[0])
                if ratio:
                    iv = intervals(rng, cells, num)
                    for k in num:
                        x[k] = dict(value=point[k] / g[0], interval=iv[k])
                out['levels'][label] = x
            res['contrasts'][K]['tasks'][task] = out

    # other relatives: the same item in the other format; a paraphrase (MMLU in the models trained on paraphrases)
    for K, c in CONTRASTS.items():
        rel = {}
        for xrow, irow in CROSS.items():
            metric, counts = TASKS[irow]
            if irow in excluded or statuses[xrow]['status'] == 'another number of items':
                continue
            rel[xrow] = {}
            for label, x in res['contrasts'][K]['tasks'][irow]['levels'].items():
                lv = [d for d in sorted(counts) if d >= 1] if label == 'all' else [d for d in counts if d >= 64] if label == 'high' else [int(label)]
                s = diff(tab.pooled(xrow, metric, counts, [c['exposed']], sorted(lv)), tab.pooled(xrow, metric, counts, c['control'], sorted(lv)))
                rel[xrow][label] = dict(s_format=effect(s, xrow), lambda_format=(s[0] / x['g']['value'] if x['ratios_reported'] else None))
        if K in PARAPHRASED and 'mmlu' not in excluded:
            metric, counts = TASKS['mmlu']
            rel['mmlu_paraphrased'] = {}
            for label, x in res['contrasts'][K]['tasks']['mmlu']['levels'].items():
                lv = [d for d in sorted(counts) if d >= 1] if label == 'all' else [d for d in counts if d >= 64] if label == 'high' else [int(label)]
                s = diff(tab.pooled('mmlu', metric, counts, [PARAPHRASED[K]], sorted(lv)), tab.pooled('mmlu', metric, counts, c['control'], sorted(lv)))
                rel['mmlu_paraphrased'][label] = dict(s_paraphrase=effect(s, 'mmlu'), lambda_paraphrase=(s[0] / x['g']['value'] if x['ratios_reported'] else None))
        res['other_relatives'][K] = rel

    # X1: background terms of the standard models are compatible with zero under the random assignment
    zs = []
    for m in STANDARDS:
        for task, (metric, counts) in TASKS.items():
            if task in excluded:
                continue
            for d in counts:
                if d >= 1:
                    b = diff(tab.cell(task, metric, counts, m, d), tab.cell(task, metric, counts, m, 0))
                    if b[1] > 0:
                        zs.append(dict(model=m, task=task, level=d, b_far=b[0], se=b[1], z=b[0] / b[1]))
    res['X1'] = dict(cells=len(zs), within_two_se=sum(abs(x['z']) <= 2 for x in zs), share=(sum(abs(x['z']) <= 2 for x in zs) / len(zs) if zs else None),
                     holds=bool(zs and sum(abs(x['z']) <= 2 for x in zs) / len(zs) >= 0.90), items=zs)

    # differences between scales of the pooled readings (description only)
    for a, b, what in (('K2', 'K4', '8B minus 1B at 100B'), ('K3', 'K1', '8B minus 1B at 500B'), ('K1', 'K4', '500B minus 100B at 1B'), ('K3', 'K2', '500B minus 100B at 8B')):
        d = {}
        for task in TASKS:
            if task in excluded:
                continue
            xa, xb = res['contrasts'][a]['tasks'][task]['levels']['all'], res['contrasts'][b]['tasks'][task]['levels']['all']
            d[task] = {k: (xa[k]['value'] - xb[k]['value'] if k in xa and k in xb else None) for k in ('g', 'lambda_far', 'share_far', 'lambda_sib', 'share_pair')}
        res['between_scales'][what] = d
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    assert not out_path.exists(), f'{out_path} exists; the result is written once'
    digest = hashlib.sha256(Path(a.table).read_bytes()).hexdigest()
    assert digest == a.sha256, 'the table is not the pinned file'
    T, scale, n_rows, models = load(a.table)
    needed = sorted({name(m) for c in CONTRASTS.values() for m in [c['exposed']] + c['control']} | {name(m) for m in list(PARAPHRASED.values()) + STANDARDS + list(EXPOSED_PAIR)})
    assert all(m in models for m in needed), [m for m in needed if m not in models]
    statuses = {}
    for task, (metric, counts) in TASKS.items():
        for row in [task] + ([task + '_paired'] if task in PAIRED else []):
            statuses[row] = check_row(T, row, metric, counts, models)
    for xrow, irow in CROSS.items():
        statuses[xrow] = check_row(T, xrow, TASKS[irow][0], TASKS[irow][1], models)
    res = analyse(T, statuses)
    worst = max([abs(x[k]) for c in res['contrasts'].values() for t in c['tasks'].values() for x in t['levels'].values() for k in ('identity_far', 'identity_pair', 'identity_star') if k in x], default=0.0)
    out = dict(result_id='hubble_table_reanalysis_v01', created_utc=datetime.now(timezone.utc).isoformat(), table=a.table, table_sha256=digest, table_rows=n_rows,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), models_in_table=len(models), units={k: ('fraction, converted to points' if v == 100.0 else 'points') for k, v in scale.items()},
               rules=dict(ratio_min_gain_points=MIN_GAIN, ratio_min_gain_in_se=MIN_SE, precise_gain_in_se=PRECISE_SE, run_factor=RUN_FACTOR, sem_tolerance=SEM_TOL,
                          sem_p_range=[P_LO, P_HI], draws=DRAWS, seed=SEED), row_checks=statuses, largest_identity_residual=worst, **res)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"written {out_path}; rows {n_rows}; checks {dict((s, sum(v['status'] == s for v in statuses.values())) for s in sorted({v['status'] for v in statuses.values()}))}; "
          f"excluded {res['excluded_tasks']}; identity residual {worst:.2e}; X1 share {res['X1']['share']}")


if __name__ == '__main__':
    main()
