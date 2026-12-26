"""Independent recomputation of the formal training results of the language-model module. Not frozen and not part of the
registered analysis: it reads the unit losses of the verified run copies and the masks of the pinned worlds and recomputes,
with plain numpy and without the scorer or the pooling functions of the analysis, the three reading-rule quantities
(primary loss) and the 12 cells of lambda_sib (half saturation, by similarity stratum), with their bootstrap intervals,
and compares them with the outputs of the frozen analysis.

Usage: python3 scripts/recompute_llm_module_formal_independent_v01.py   (writes evidence/llm_module_v01/formal/independent_recomputation_v01.json once)
"""
from pathlib import Path
import glob, hashlib, json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / 'evidence/llm_module_v01/formal'
WORLDS = ROOT / 'data/llm_module_v01/formal/worlds'
OUT = FORMAL / 'independent_recomputation_v01.json'
FAMILIES = ('qwen3_17b', 'eurollm_17b', 'granite4_1b')
POLICIES = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
HALF = ('Z', 'Z_complement', 'R')
STRATUM = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1
TOL = 1e-9


def unit_losses(family, world, model):
    """loss_target of the 64 units for one model of a world, from the run copy of the session that holds the world."""
    job = f'f_eval_{family}_{world}' if model == 'F' else f'train_{family}_{world}_{model}'
    found = [p for p in glob.glob(str(FORMAL / f'run_copies/llm_formal_{family}_train_[ab]_v01_*/out/jobs/{job}/evaluation.npz'))]
    assert len(found) == 1, (job, found)
    with np.load(found[0]) as z:
        return z['loss_target'].astype(np.float64)


def group(values, select, strata):
    """Mean within each stratum over the selected units, strata weighted equally; None when a stratum has no such unit."""
    parts = [values[(STRATUM == k) & select] for k in strata]
    return None if any(len(p) == 0 for p in parts) else float(np.mean([p.mean() for p in parts]))


def world_quantities(family, world):
    """tau, sigma_sib, sigma_far and Ghat of every policy: over all strata of the policy and within each stratum."""
    with np.load(WORLDS / world / 'arrays.npz') as z:
        masks = {p: z['mask_' + p].astype(bool) for p in POLICIES}
    F, C = unit_losses(family, world, 'F'), unit_losses(family, world, 'C')
    out = {}
    for p in POLICIES:
        Y, m = unit_losses(family, world, p), masks[p]
        sib, far = ~m & m[TWIN], ~m & ~m[TWIN]
        exposed_strata = [k for k in range(4) if m[STRATUM == k].any()]
        for scope, strata in [('overall', exposed_strata)] + [(k, [k]) for k in exposed_strata]:
            out[(p, scope)] = dict(tau=group(Y - C, m, strata), sib=group(Y - C, sib, strata), far=group(Y - C, far, strata),
                                   G=group(Y - F, m, strata) - group(Y - F, ~m, strata))
    return out


def family(name, worlds, index):
    Q = {w: world_quantities(name, w) for w in worlds}

    def column(policies, scope, key):
        """Per world the sum over the policies (a world without the scope contributes nothing)."""
        return np.array([sum(Q[w][(p, scope)][key] for p in policies if (p, scope) in Q[w]) for w in worlds])

    def ratio(numerator, denominator):
        point = numerator.sum() / denominator.sum()
        draws = numerator[index].sum(axis=1) / denominator[index].sum(axis=1)
        return point, draws

    def summary(point, draws):
        return dict(point=float(point), interval=[float(x) for x in np.quantile(draws, [0.025, 0.975])])

    r1 = ratio(column(('Q',), 'overall', 'sib') - column(('Q',), 'overall', 'far'), column(('Q',), 'overall', 'tau'))
    r2 = ratio(column(HALF, 'overall', 'G'), column(HALF, 'overall', 'tau'))
    hi, lo = ratio(column(('Q',), 3, 'sib'), column(('Q',), 3, 'tau')), ratio(column(('Q',), 0, 'sib'), column(('Q',), 0, 'tau'))
    cells = [summary(*ratio(column(HALF, k, 'sib'), column(HALF, k, 'tau'))) for k in range(4)]
    return dict(R1=summary(*r1), R2=summary(*r2), R3=summary(hi[0] - lo[0], hi[1] - lo[1]), cells=cells)


def close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(b))


def main():
    assert not OUT.exists(), 'output exists'
    comparison = json.loads((FORMAL / 'predictions/COMPARISON.json').read_text())
    out, worst = {}, 0.0
    for name in FAMILIES:
        result = json.loads((FORMAL / f'analysis/train/{name}/RESULT.json').read_text())
        seed, draws = result['bootstrap']['key'], result['bootstrap']['draws']
        worlds = result['worlds']
        index = np.random.default_rng(np.random.SeedSequence(seed)).integers(0, len(worlds), size=(draws, len(worlds)))
        mine = family(name, worlds, index)
        rows = {}
        for rule in ('R1', 'R2', 'R3'):
            theirs = result['reading_rules']['loss_target'][rule]['value']
            rows[rule] = (mine[rule], theirs)
        for k in range(4):
            cell = next(c for c in comparison['cells'] if c['family'] == name and c['stratum'] == k)
            rows[f'lambda_sib_half_pooled_stratum_{k}'] = (mine['cells'][k], dict(point=cell['measured'], interval=cell['interval']))
        report = {}
        for key, (a, b) in rows.items():
            diffs = [abs(a['point'] - b['point'])] + [abs(x - y) for x, y in zip(a['interval'], b['interval'])]
            ok = close(a['point'], b['point']) and all(close(x, y) for x, y in zip(a['interval'], b['interval']))
            worst = max(worst, max(diffs))
            report[key] = dict(recomputed=a, frozen_analysis=dict(point=b['point'], interval=b['interval']), agree=bool(ok))
        out[name] = report
    summary = dict(result_id='llm_module_formal_independent_recomputation_v01',
                   note='plain numpy from the unit losses and the masks; not part of the registered analysis',
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), tolerance=TOL, largest_absolute_difference=worst,
                   all_agree=all(v['agree'] for f in out.values() for v in f.values()), families=out)
    OUT.write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'families'}, indent=1))
    for name, rep in out.items():
        print(name, {k: (round(v['recomputed']['point'], 6), v['agree']) for k, v in rep.items()})


if __name__ == '__main__':
    main()
