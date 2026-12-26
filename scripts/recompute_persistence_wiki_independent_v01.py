"""Independent recomputation of the results of the persistence study, Wikipedia domain. Not frozen and not part of the
registered analysis. The pinned evaluation arrays and exposure masks of a world are read through the loader of the main
analysis; the arithmetic is done here with plain numpy, without the scorer, the pooling functions or the analysis script of
the study: unit losses (scaled MAE with the lag-7 scale, first period), tau, sigma_X and Ghat per world, policy and
checkpoint, pooling over Z and Z_complement, the world bootstrap, the comparisons with k000 and the two readings. The values
are compared with RESULT.json.

Usage: python3 scripts/recompute_persistence_wiki_independent_v01.py   (writes evidence/persistence_wiki_v01/independent_recomputation_v01.json once)
"""
from pathlib import Path
import glob, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as MA   # loader of the pinned arrays only

EVIDENCE = ROOT / 'evidence/persistence_wiki_v01'
OUT = EVIDENCE / 'independent_recomputation_v01.json'
FAMILIES = ('chronos2', 'timesfm25')
WORLDS = [f'world_{i:02d}' for i in range(1, 17)]
CHECKPOINTS = ('k000', 'k128', 'k256', 'k384')
POLICIES = ('Z', 'Z_complement')
STRATUM = np.repeat(np.arange(4), 16)
MARGIN = dict(lambda_X=0.10, recovery_G=0.15)
TOL = 1e-9


def median(family, job, checkpoint=None):
    tail = 'predictions.npz' if checkpoint is None else checkpoint + '/predictions.npz'
    found = glob.glob(str(EVIDENCE / f'run_copies/persistence_wiki_{family}_per_*/out/jobs/{job}/{tail}'))
    assert len(found) == 1, (job, checkpoint, found)
    with np.load(found[0]) as z:
        return z['median'].astype(np.float64)


def world_sums(family, world, inputs, strata):
    """Per checkpoint the sums over Z and Z_complement of tau, sigma_X and Ghat of one world."""
    target, scale = inputs['targets'][0].astype(np.float64), inputs['scale7'].astype(np.float64)
    loss = lambda job, k=None: np.abs(median(family, job, k)[0] - target).mean(axis=1) / scale
    mean = lambda v, sel: np.mean([v[(STRATUM == s) & sel].mean() for s in strata])
    F, out = loss(f'F_{family}_{world}'), {}
    for k in CHECKPOINTS:
        C, total = loss(f'train_{family}_{world}_C', k), np.zeros(3)
        for policy in POLICIES:
            Y, m = loss(f'train_{family}_{world}_{policy}', k), np.asarray(inputs['masks'][policy]) == 1
            total += (mean(Y - C, m), mean(Y - C, ~m), mean(Y - F, m) - mean(Y - F, ~m))
        out[k] = total
    return out


def summary(point, draws):
    return dict(point=float(point), interval=[float(x) for x in np.quantile(draws, [0.025, 0.975])])


def reading(quantity, diff, tau):
    lo, hi = diff['interval']
    if tau['interval'][0] <= 0 <= tau['interval'][1]:
        return 'not_read_no_detectable_exposure_effect'
    changed, stable = lo > 0 or hi < 0, -MARGIN[quantity] <= lo and hi <= MARGIN[quantity]
    return 'changed_within_stable_margin' if changed and stable else 'changed' if changed else 'stable' if stable else 'undetermined'


def family(name, inputs, index):
    S = {}
    for scope, strata in (('overall', (0, 1, 2, 3)), ('stratum_3', (3,))):
        rows = [world_sums(name, w, inputs[w], strata) for w in WORLDS]
        S[scope] = {k: np.array([r[k] for r in rows]) for k in CHECKPOINTS}
    out = {}
    for k in CHECKPOINTS:
        s = S['overall'][k]
        d = s[index].sum(axis=1)
        q = dict(tau=summary(s[:, 0].sum() / 32, d[:, 0] / 32), lambda_X=summary(s[:, 1].sum() / s[:, 0].sum(), d[:, 1] / d[:, 0]),
                 recovery_G=summary(s[:, 2].sum() / s[:, 0].sum(), d[:, 2] / d[:, 0]))
        s3 = S['stratum_3'][k]
        d3 = s3[index].sum(axis=1)
        q['lambda_X_stratum_3'] = summary(s3[:, 1].sum() / s3[:, 0].sum(), d3[:, 1] / d3[:, 0])
        if k != 'k000':
            b = S['overall']['k000']
            db = b[index].sum(axis=1)
            q['tau_ratio'] = summary(s[:, 0].sum() / b[:, 0].sum(), d[:, 0] / db[:, 0])
            for name_, col in (('lambda_X', 1), ('recovery_G', 2)):
                q['difference_' + name_] = summary(s[:, col].sum() / s[:, 0].sum() - b[:, col].sum() / b[:, 0].sum(), d[:, col] / d[:, 0] - db[:, col] / db[:, 0])
                q['reading_' + name_] = reading(name_, q['difference_' + name_], q['tau'])
        out[k] = q
    return out


def frozen_values(result, k):
    P, C = result['pooled']['scaled_mae'][k], result['comparisons_with_k000']['scaled_mae'].get(k)
    q = {name: P['overall']['quantities'][name] for name in ('tau', 'lambda_X', 'recovery_G')}
    q['lambda_X_stratum_3'] = P['stratum_3']['quantities']['lambda_X']
    if C:
        q['tau_ratio'] = C['overall']['tau_ratio']
        for name in MARGIN:
            q['difference_' + name] = C['overall']['differences'][name]
            q['reading_' + name] = result['readings'][k][name]['reading']
    return q


def main():
    assert not OUT.exists(), 'output exists'
    design = MA.M.design()
    inputs = {w: MA.world_inputs(w, design) for w in WORLDS}
    rng = np.random.default_rng(np.random.SeedSequence([2420474105, 40]))
    old = rng.integers(0, 8, size=(10000, 8))
    index = np.concatenate([old, rng.integers(0, 8, size=(10000, 8)) + 8], axis=1)
    families, worst, agree = {}, 0.0, True
    for name in FAMILIES:
        result = json.loads((EVIDENCE / f'analysis/{name}/RESULT.json').read_text())
        assert not result['nonfinite_jobs'] and not result['missing_checkpoints'], 'a checkpoint is undefined in a world'
        mine, report = family(name, inputs, index), {}
        for k, q in mine.items():
            theirs = frozen_values(result, k)
            assert set(q) == set(theirs), (k, set(q) ^ set(theirs))
            for key, v in q.items():
                if isinstance(v, str):
                    ok = v == theirs[key]
                else:
                    diffs = [abs(v['point'] - theirs[key]['point'])] + [abs(x - y) for x, y in zip(v['interval'], theirs[key]['interval'])]
                    worst, ok = max(worst, max(diffs)), max(diffs) <= TOL
                agree &= bool(ok)
                report[f'{k}.{key}'] = dict(recomputed=v, agree=bool(ok))
        families[name] = dict(result_sha256=hashlib.sha256((EVIDENCE / f'analysis/{name}/RESULT.json').read_bytes()).hexdigest(), values=report)
    out = dict(result_id='persistence_wiki_independent_recomputation_v01',
               note='plain numpy from the predictions, the pinned evaluation arrays and the masks; not part of the registered analysis',
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), tolerance=TOL, quantities=sum(len(f['values']) for f in families.values()),
               largest_absolute_difference=worst, all_agree=bool(agree), families=families)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'families'}, indent=1))
    for name, f in families.items():
        print(name, 'disagree:', [k for k, v in f['values'].items() if not v['agree']])
        print('  readings:', {k.split('.')[0] + ':' + k.split('reading_')[1]: v['recomputed'] for k, v in f['values'].items() if 'reading_' in k})


if __name__ == '__main__':
    main()
