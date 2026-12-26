"""Independent recomputation of the training results of E4, the language-model module with ten times the learning rates, and of
its descriptive comparison with the formal run. Not frozen and not part of the registered analysis: it reads the unit losses of
the verified run copies of both runs and the masks of the pinned worlds and recomputes, with plain numpy and without the scorer,
the pooling functions or the comparison criteria of the analyses,
  - the three reading-rule quantities and the 12 cells of lambda_sib of E4 (primary loss), with their bootstrap intervals;
  - the error of the archived predictions against the recomputed cells (mean absolute error, rank correlation) and the errors of
    the three fixed references and of the stratum mean of the predictions;
  - for every quantity of the comparison with the formal run, the E4 value, the formal value and their difference, with intervals
    of the paired world bootstrap (the same worlds in both runs in every draw);
and compares them with the outputs of the frozen analyses.

Usage: python3 scripts/recompute_llm_strength_independent_v01.py   (writes evidence/llm_strength_v01/independent_recomputation_v01.json once)
"""
from pathlib import Path
import glob, hashlib, json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {'e4': ROOT / 'evidence/llm_strength_v01', 'formal': ROOT / 'evidence/llm_module_v01/formal'}
PREFIX = {'e4': 'llm_strength', 'formal': 'llm_formal'}
WORLDS = ROOT / 'data/llm_module_v01/formal/worlds'
OUT = RUNS['e4'] / 'independent_recomputation_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
POLICIES = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
HALF = ('Z', 'Z_complement', 'R')
STRATUM = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1
TOL = 1e-9


def unit_losses(run, family, world, model):
    """loss_target of the 64 units for one model of a world, from the run copy of the training session that holds the job."""
    job = f'f_eval_{family}_{world}' if model == 'F' else f'train_{family}_{world}_{model}'
    found = sorted(glob.glob(str(RUNS[run] / f'run_copies/{PREFIX[run]}_{family}_train_[ab]_v01_*/out/jobs/{job}/evaluation.npz')))
    assert len(found) == 1, (run, job, found)
    with np.load(found[0]) as z:
        return z['loss_target'].astype(np.float64)


def group(values, select, strata):
    """Mean within each stratum over the selected units, strata weighted equally; None when a stratum has no such unit."""
    parts = [values[(STRATUM == k) & select] for k in strata]
    return None if any(len(p) == 0 for p in parts) else float(np.mean([p.mean() for p in parts]))


def world_quantities(run, family, world):
    """tau, sigma_sib, sigma_far and Ghat of every policy: over the exposed strata of the policy and within each of them."""
    with np.load(WORLDS / world / 'arrays.npz') as z:
        masks = {p: z['mask_' + p].astype(bool) for p in POLICIES}
    F, C = unit_losses(run, family, world, 'F'), unit_losses(run, family, world, 'C')
    out = {}
    for p in POLICIES:
        Y, m = unit_losses(run, family, world, p), masks[p]
        sib, far = ~m & m[TWIN], ~m & ~m[TWIN]
        exposed = [k for k in range(4) if m[STRATUM == k].any()]
        for scope, strata in [('overall', exposed)] + [(k, [k]) for k in exposed]:
            out[(p, scope)] = dict(tau=group(Y - C, m, strata), sib=group(Y - C, sib, strata), far=group(Y - C, far, strata),
                                   G=group(Y - F, m, strata) - group(Y - F, ~m, strata))
    return out


def quantities(Q, worlds, index):
    """{name: (point, draws)} of one run: pooled means are sums over the records of the drawn worlds divided by their number;
    ratios are ratios of such sums."""
    def column(policies, scope, key):
        return np.array([sum(Q[w][(p, scope)][key] for p in policies if (p, scope) in Q[w]) for w in worlds])

    def count(policies, scope):
        return np.array([sum(1 for p in policies if (p, scope) in Q[w]) for w in worlds], dtype=np.float64)

    def ratio(num, den):
        return num.sum() / den.sum(), num[index].sum(axis=1) / den[index].sum(axis=1)

    tau_q, tau_h = column(('Q',), 'overall', 'tau'), column(HALF, 'overall', 'tau')
    sib_q, far_q = column(('Q',), 'overall', 'sib'), column(('Q',), 'overall', 'far')
    out = dict(tau_Q=ratio(tau_q, count(('Q',), 'overall')), tau_half_pooled=ratio(tau_h, count(HALF, 'overall')),
               lambda_sib_Q=ratio(sib_q, tau_q), lambda_far_Q=ratio(far_q, tau_q),
               R1_sib_minus_far_over_tau_Q=ratio(sib_q - far_q, tau_q),
               R2_recovery_G_half_pooled=ratio(column(HALF, 'overall', 'G'), tau_h))
    for k in range(4):
        out[f'lambda_sib_half_pooled_stratum_{k}'] = ratio(column(HALF, k, 'sib'), column(HALF, k, 'tau'))
    top, bottom = ratio(column(('Q',), 3, 'sib'), column(('Q',), 3, 'tau')), ratio(column(('Q',), 0, 'sib'), column(('Q',), 0, 'tau'))
    out['R3_lambda_sib_Q_stratum_3_minus_stratum_0'] = (top[0] - bottom[0], top[1] - bottom[1])
    return out


def summary(point, draws):
    return dict(point=float(point), interval=[float(x) for x in np.quantile(draws, [0.025, 0.975])])


def average_ranks(x):
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    return float(np.corrcoef(average_ranks(np.asarray(a)), average_ranks(np.asarray(b)))[0, 1])


def close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(b))


class Ledger:
    def __init__(self):
        self.worst, self.ok = 0.0, True

    def summary_pair(self, mine, theirs):
        diffs = [abs(mine['point'] - theirs['point'])] + [abs(x - y) for x, y in zip(mine['interval'], theirs['interval'])]
        ok = close(mine['point'], theirs['point']) and all(close(x, y) for x, y in zip(mine['interval'], theirs['interval']))
        self.worst, self.ok = max(self.worst, max(diffs)), self.ok and ok
        return dict(recomputed=mine, frozen_analysis=dict(point=theirs['point'], interval=theirs['interval']), agree=bool(ok))

    def number(self, mine, theirs):
        ok = close(mine, theirs)
        self.worst, self.ok = max(self.worst, abs(mine - theirs)), self.ok and ok
        return dict(recomputed=float(mine), frozen_analysis=float(theirs), agree=bool(ok))


def main():
    assert not OUT.exists(), 'output exists'
    comparison = json.loads((RUNS['e4'] / 'predictions/COMPARISON.json').read_text())
    references = json.loads((RUNS['e4'] / 'predictions/REFERENCES.json').read_text())
    with_formal = json.loads((RUNS['e4'] / 'analysis/COMPARISON_WITH_FORMAL.json').read_text())
    L = Ledger()
    out, measured, predicted, keys = {}, {}, {}, []
    for name in FAMILIES:
        res = {run: json.loads((RUNS[run] / f'analysis/train/{name}/RESULT.json').read_text()) for run in RUNS}
        assert res['e4']['bootstrap'] == res['formal']['bootstrap'] and res['e4']['worlds'] == res['formal']['worlds']
        seed, draws, worlds = res['e4']['bootstrap']['key'], res['e4']['bootstrap']['draws'], res['e4']['worlds']
        index = np.random.default_rng(np.random.SeedSequence(seed)).integers(0, len(worlds), size=(draws, len(worlds)))
        mine = {run: quantities({w: world_quantities(run, name, w) for w in worlds}, worlds, index) for run in RUNS}
        report = dict(rules={}, cells={}, with_formal={})
        for rule, q in (('R1', 'R1_sib_minus_far_over_tau_Q'), ('R2', 'R2_recovery_G_half_pooled'), ('R3', 'R3_lambda_sib_Q_stratum_3_minus_stratum_0')):
            report['rules'][rule] = L.summary_pair(summary(*mine['e4'][q]), res['e4']['reading_rules']['loss_target'][rule]['value'])
        for k in range(4):
            cell = next(c for c in comparison['cells'] if c['family'] == name and c['stratum'] == k)
            assert cell['predicted'] == cell['archived_prediction']
            point, d = mine['e4'][f'lambda_sib_half_pooled_stratum_{k}']
            report['cells'][k] = L.summary_pair(summary(point, d), dict(point=cell['measured'], interval=cell['interval']))
            measured[(name, k)], predicted[(name, k)] = float(point), cell['archived_prediction']
            keys.append((name, k))
        saved = with_formal['families'][name]['quantities']
        for q in saved:
            (pe, de), (pf, df) = mine['e4'][q], mine['formal'][q]
            report['with_formal'][q] = dict(e4=L.summary_pair(summary(pe, de), saved[q]['e4']),
                                            formal=L.summary_pair(summary(pf, df), saved[q]['formal']),
                                            difference=L.summary_pair(summary(pe - pf, de - df), saved[q]['difference']))
        report['tau_ratio_e4_over_formal'] = {q: float(mine['e4'][q][0] / mine['formal'][q][0]) for q in ('tau_Q', 'tau_half_pooled')}
        out[name] = report
    meas = np.array([measured[k] for k in keys])
    pred = np.array([predicted[k] for k in keys])
    strata = [k for _, k in keys]
    r4 = np.array([np.mean([predicted[(f, s)] for f in FAMILIES]) for s in strata])
    st = comparison['statement']
    errors = dict(emulation=L.number(float(np.abs(pred - meas).mean()), st['mean_absolute_error']),
                  rho=L.number(spearman(pred, meas), st['rho']))
    for ref in ('R1', 'R2', 'R3'):
        values = np.array([references[ref][f][s] for f, s in keys])
        errors[ref] = L.number(float(np.abs(values - meas).mean()), comparison['beyond_references']['differences'][ref]['mae_reference'])
    errors['R4_stratum_mean_of_predictions'] = L.number(float(np.abs(r4 - meas).mean()), comparison['beyond_references']['differences']['R4']['mae_reference'])
    diffs = [abs(out[f]['with_formal'][q]['difference']['recomputed']['point']) for f in FAMILIES
             for q in ('lambda_sib_Q', 'lambda_far_Q', 'R2_recovery_G_half_pooled')]
    rec = dict(result_id='llm_strength_independent_recomputation_v01',
               note='plain numpy from the unit losses of both runs and the masks; not part of the registered analysis',
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), tolerance=TOL,
               largest_absolute_difference=L.worst, all_agree=bool(L.ok), prediction_errors=errors,
               text_quantities=dict(tau_ratio_range=[min(min(out[f]['tau_ratio_e4_over_formal'].values()) for f in FAMILIES),
                                                     max(max(out[f]['tau_ratio_e4_over_formal'].values()) for f in FAMILIES)],
                                    largest_change_lambda_sib_far_Q_and_R2=max(diffs),
                                    R2_e4_range=[min(out[f]['with_formal']['R2_recovery_G_half_pooled']['e4']['recomputed']['point'] for f in FAMILIES),
                                                 max(out[f]['with_formal']['R2_recovery_G_half_pooled']['e4']['recomputed']['point'] for f in FAMILIES)]),
               families=out)
    OUT.write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k != 'families'}, indent=1))
    for f in FAMILIES:
        print(f, out[f]['tau_ratio_e4_over_formal'], {q: round(v['difference']['recomputed']['point'], 5) for q, v in out[f]['with_formal'].items()})


if __name__ == '__main__':
    main()
