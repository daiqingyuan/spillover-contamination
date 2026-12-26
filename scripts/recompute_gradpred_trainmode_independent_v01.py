"""Independent recomputation of the results of the training-mode emulation of Chronos-2 (diagnostic of E1). Not frozen and not
part of the registered analysis. The pinned evaluation arrays and exposure masks of a world are read through the loader of the
main analysis; the arithmetic is done here with plain numpy, without the scorer, the pooling functions or the analysis scripts of
the studies: unit losses (scaled MAE with the lag-7 scale, first period), tau and sigma_X per world and policy, pooling over Z and
Z_complement, the world bootstrap, r_tau, d_lambda, the ratio to evaluation mode and the reading of E1. Three sets of forecasts
enter: the models trained in the intensity study (measured), the emulation in training mode (exports of this study) and the
emulation in evaluation mode (exports of E1). The values are compared with RESULT.json and CELLS.csv.

Usage: python3 scripts/recompute_gradpred_trainmode_independent_v01.py   (writes evidence/gradpred_trainmode_v01/independent_recomputation_v01.json once)
"""
from pathlib import Path
import csv, glob, hashlib, io, json, sys, tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as MA   # loader of the pinned arrays only

EVIDENCE = ROOT / 'evidence/gradpred_trainmode_v01'
OUT = EVIDENCE / 'independent_recomputation_v01.json'
WORLDS = [f'world_{i:02d}' for i in range(1, 17)]
CONDITIONS = ('B', 'LM')
POLICIES = ('Z', 'Z_complement')
STRATUM = np.repeat(np.arange(4), 16)
MODES = dict(measured='meas', training_mode='train', evaluation_mode='eval')
TOL = 1e-9


def emulations(pattern, prefix):
    """{job: {F, C, Z, Z_complement}} of the emulation jobs in the exports matching pattern."""
    out = {}
    for path in sorted(glob.glob(str(ROOT / pattern))):
        with tarfile.open(path, 'r:xz') as tar:
            for m in tar.getmembers():
                if m.name.startswith('out/jobs/' + prefix) and m.name.endswith('/emulation.npz'):
                    with np.load(io.BytesIO(tar.extractfile(m).read())) as z:
                        out[m.name.split('/')[2]] = {k: z[k].astype(np.float64) for k in z.files}
    return out


def measured(job):
    found = glob.glob(str(ROOT / f'evidence/intensity_wiki_v01/run_copies/intensity_wiki_chronos2_int_*/out/jobs/{job}/predictions.npz'))
    assert len(found) == 1, (job, found)
    with np.load(found[0]) as z:
        return z['median'].astype(np.float64)


def world_sums(train, evalm, inputs):
    """{mode: {condition: (16, 2) sums over Z and Z_complement of tau and sigma_X per world}}."""
    S = {k: {c: np.zeros((16, 2)) for c in CONDITIONS} for k in MODES.values()}
    for i, w in enumerate(WORLDS):
        target, scale = inputs[w]['targets'][0].astype(np.float64), inputs[w]['scale7'].astype(np.float64)
        loss = lambda pred: np.abs(pred[0] - target).mean(axis=1) / scale
        mean = lambda v, sel: np.mean([v[(STRATUM == k) & sel].mean() for k in range(4)])
        for c in CONDITIONS:
            sets = dict(meas={'C': measured(f'train_chronos2_{w}_{c}_C'), **{p: measured(f'train_chronos2_{w}_{c}_{p}') for p in POLICIES}},
                        train=train[f'emutrain_chronos2_{w}_{c}'], eval=evalm[f'emu_chronos2_{w}_{c}'])
            for k, A in sets.items():
                C = loss(A['C'])
                for p in POLICIES:
                    exposed = np.asarray(inputs[w]['masks'][p]) == 1
                    d = loss(A[p]) - C
                    S[k][c][i] += (mean(d, exposed), mean(d, ~exposed))
    return S


def reading(r, d):
    if 0.8 <= r <= 1.25 and abs(d) <= 0.05:
        return 'accurate'
    return 'inaccurate' if (r < 0.67 or r > 1.5 or abs(d) > 0.10) else 'intermediate'


def recompute(S, index):
    q = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]
    cells = {}
    for c in CONDITIONS:
        P = {k: S[k][c].sum(axis=0) for k in S}
        D = {k: S[k][c][index].sum(axis=1) for k in S}
        tau, lam = {k: P[k][0] / 32 for k in S}, {k: P[k][1] / P[k][0] for k in S}
        r, r_eval = tau['train'] / tau['meas'], tau['eval'] / tau['meas']
        d, d_eval = lam['train'] - lam['meas'], lam['eval'] - lam['meas']
        cells[c] = dict(tau_measured=float(tau['meas']), tau_training_mode=float(tau['train']), tau_evaluation_mode=float(tau['eval']),
                        lambda_X_measured=float(lam['meas']), lambda_X_training_mode=float(lam['train']), lambda_X_evaluation_mode=float(lam['eval']),
                        r_tau=float(r), r_tau_interval=q(D['train'][:, 0] / D['meas'][:, 0]), d_lambda=float(d),
                        d_lambda_interval=q(D['train'][:, 1] / D['train'][:, 0] - D['meas'][:, 1] / D['meas'][:, 0]),
                        r_tau_eval=float(r_eval), d_lambda_eval=float(d_eval), reading=reading(r, d), reading_eval=reading(r_eval, d_eval),
                        log_ratio_to_eval=float(np.log(r / r_eval)), log_ratio_to_eval_interval=q(np.log(D['train'][:, 0] / D['eval'][:, 0])))
    ratio = {name: dict(point=float(S[k]['B'][:, 0].sum() / S[k]['LM'][:, 0].sum()),
                        interval=q(S[k]['B'][index].sum(axis=1)[:, 0] / S[k]['LM'][index].sum(axis=1)[:, 0])) for name, k in MODES.items()}
    return cells, ratio


def main():
    assert not OUT.exists(), 'output exists'
    design = MA.M.design()
    inputs = {w: MA.world_inputs(w, design) for w in WORLDS}
    train = emulations('evidence/gradpred_trainmode_v01/exports/chronos2_tm_*/*.part00', 'emutrain_')
    evalm = emulations('evidence/gradpred_intensity_v01/exports/chronos2_[ab]/*.part00', 'emu_')
    rng = np.random.default_rng(np.random.SeedSequence([2420474105, 40]))
    old = rng.integers(0, 8, size=(10000, 8))
    index = np.concatenate([old, rng.integers(0, 8, size=(10000, 8)) + 8], axis=1)
    cells, ratio = recompute(world_sums(train, evalm, inputs), index)
    result = json.loads((EVIDENCE / 'analysis/RESULT.json').read_text())
    rows = {r['condition']: r for r in csv.DictReader((EVIDENCE / 'analysis/CELLS.csv').open())}
    report, worst, agree = {}, 0.0, True

    def compare(name, mine, theirs):
        nonlocal worst, agree
        if isinstance(mine, str):
            ok = mine == theirs
        else:
            diff = float(np.abs(np.atleast_1d(mine).astype(float) - np.atleast_1d(theirs).astype(float)).max())
            worst, ok = max(worst, diff), diff <= TOL
        agree &= bool(ok)
        report[name] = dict(recomputed=mine, agree=bool(ok))
    for c in CONDITIONS:
        frozen = {x['condition']: x for x in result['cells']}[c]
        for k, v in cells[c].items():
            in_csv = rows[c][k] if isinstance(v, str) else json.loads(rows[c][k])
            compare(f'{c}.{k}', v, in_csv)
            if k in frozen:
                assert (frozen[k] == in_csv) if isinstance(v, str) else np.allclose(frozen[k], in_csv, rtol=0, atol=0), (c, k)
    for name in MODES:
        compare(f'tau_ratio_B_over_LM.{name}.point', ratio[name]['point'], result['tau_ratio_B_over_LM'][name]['point'])
        compare(f'tau_ratio_B_over_LM.{name}.interval', ratio[name]['interval'], result['tau_ratio_B_over_LM'][name]['interval'])
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out = dict(result_id='gradpred_trainmode_independent_recomputation_v01',
               note='plain numpy from the forecasts, the pinned evaluation arrays and the masks; not part of the registered analysis',
               script_sha256=sha(__file__), result_sha256=sha(EVIDENCE / 'analysis/RESULT.json'), cells_sha256=sha(EVIDENCE / 'analysis/CELLS.csv'),
               jobs=dict(training_mode=len(train), evaluation_mode_e1=len(evalm)), tolerance=TOL, quantities=len(report),
               largest_absolute_difference=worst, all_agree=bool(agree), values=report)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'values'}, indent=1))
    print('disagree:', [k for k, v in report.items() if not v['agree']])
    print('readings:', {c: (cells[c]['reading'], cells[c]['reading_eval']) for c in CONDITIONS})


if __name__ == '__main__':
    main()
