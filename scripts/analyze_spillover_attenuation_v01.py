"""Spillover attenuation analysis for the formal framework (paper/FORMAL_FRAMEWORK_v01.md).

Read-only re-analysis of the saved, already-verified 08 spillover-stress per-cell scores
(batch_result.json of both parts). No model execution, no new predictions, no frozen file edits.

For every base world x G x T x group x metric x policy it rebuilds, from saved cell losses of E, C, F:
  tau  = own_pre(E-C)            exposed-target effect (reference)
  sX   = cross_pre(E-C)          cross-series spillover
  sT   = own_post(E-C)           cross-time spillover
  sXT  = cross_post(E-C)         cross-series-cross-time spillover
  Ghat = [own_pre - cross_pre](E-F)            group contrast,    background bG
  That = [own_pre - own_post](E-F)             temporal contrast, background bT
  Theta= Ghat - [own_post - cross_post](E-F)   triple difference (project audit), background bTheta
and checks the exact identities  Ghat-tau = -sX+bG,  That-tau = -sT+bT,
Theta-tau = -sX-sT+sXT+bTheta, plus equality with the saved audit/theta_C/effects.
Outputs refuse to overwrite existing files.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, csv, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [ROOT / f'evidence/colab_spillover_part{p}_completed_v01/scientific/batch_result.json' for p in (1, 2)]
POLICIES = ['E_original', 'E_complement', 'E_random']
FIELDS = ['part', 'base', 'G', 'T', 'group', 'metric', 'policy', 'tau', 'sX', 'sT', 'sXT',
          'Ghat', 'bG', 'That', 'bT', 'Theta', 'bTheta', 'max_identity_residual']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def records():
    out = []
    for part, path in zip((1, 2), INPUTS):
        batch = json.loads(path.read_text())
        require(batch['status'] == 'passed' and len(batch['worlds']) == 8, 'Unexpected 08 batch status')
        for w in batch['worlds']:
            for T in ('low', 'high'):
                cs = w['condition_scores'][T]
                groups = {'overall': cs['overall']} | dict(cs['family_descriptive'])
                for grp, gv in groups.items():
                    for metric in ('scaled_mae', 'mae'):
                        for pol in POLICIES:
                            p = gv[metric]['policies'][pol]
                            cl = p['cell_losses']
                            E, C, F = cl[pol], cl['C'], cl['F']
                            d = lambda M, c: M[c] - F[c]
                            tau = E['own_pre'] - C['own_pre']
                            sX = E['cross_pre'] - C['cross_pre']
                            sT = E['own_post'] - C['own_post']
                            sXT = E['cross_post'] - C['cross_post']
                            Ghat = d(E, 'own_pre') - d(E, 'cross_pre'); bG = d(C, 'own_pre') - d(C, 'cross_pre')
                            That = d(E, 'own_pre') - d(E, 'own_post'); bT = d(C, 'own_pre') - d(C, 'own_post')
                            Theta = Ghat - (d(E, 'own_post') - d(E, 'cross_post'))
                            bTheta = bG - (d(C, 'own_post') - d(C, 'cross_post'))
                            res = [Ghat - tau - (-sX + bG), That - tau - (-sT + bT),
                                   Theta - tau - (-sX - sT + sXT + bTheta), Theta - p['audit'],
                                   bTheta - p['theta_C'], tau - p['own_pre_effect'], sX - p['cross_pre_effect'],
                                   sT - p['own_post_effect'], sXT - p['cross_post_effect']]
                            out.append(dict(part=part, base=w['base_world'], G=w['group_level'], T=T, group=grp,
                                            metric=metric, policy=pol, tau=tau, sX=sX, sT=sT, sXT=sXT, Ghat=Ghat,
                                            bG=bG, That=That, bT=bT, Theta=Theta, bTheta=bTheta,
                                            max_identity_residual=max(abs(x) for x in res)))
    return out


def q(values):
    v = np.asarray(values, dtype=np.float64)
    return dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def summarize(recs):
    key = lambda r: (r['part'], r['base'], r['G'], r['T'], r['group'], r['metric'])
    idx = {key(r) + (r['policy'],): r for r in recs}
    cells = {}
    for metric in ('scaled_mae', 'mae'):
        for grp in sorted({r['group'] for r in recs}):
            for G in (0, 1):
                for T in ('low', 'high'):
                    rs = [r for r in recs if r['metric'] == metric and r['group'] == grp and r['G'] == G and r['T'] == T]
                    a = lambda k: np.array([r[k] for r in rs])
                    tau = a('tau')
                    single = dict(
                        records=len(rs), tau=q(tau), sX=q(a('sX')), sT=q(a('sT')), sXT=q(a('sXT')),
                        bG=q(a('bG')), bT=q(a('bT')), bTheta=q(a('bTheta')),
                        lambda_ratio_of_means=dict(X=float(a('sX').mean() / tau.mean()), T=float(a('sT').mean() / tau.mean()),
                                                   XT=float(a('sXT').mean() / tau.mean())),
                        captured_share=dict(G=q(a('Ghat') / tau), T=q(a('That') / tau), Theta=q(a('Theta') / tau)),
                        sign_flips=dict(G=int(np.sum(np.sign(a('Ghat')) != np.sign(tau))),
                                        T=int(np.sum(np.sign(a('That')) != np.sign(tau))),
                                        Theta=int(np.sum(np.sign(a('Theta')) != np.sign(tau)))),
                        tau_negative=int(np.sum(tau < 0)))
                    pairs = {}
                    for second in ('E_complement', 'E_random'):
                        vals = {k: [] for k in ('tau', 'Ghat', 'That', 'Theta', 'bG', 'bT', 'bTheta')}
                        for r in rs:
                            if r['policy'] != 'E_original':
                                continue
                            s = idx[key(r) + (second,)]
                            for k in vals:
                                vals[k].append((r[k] + s[k]) / 2)
                        t = np.array(vals['tau'])
                        pairs[second] = dict(
                            worlds=len(t), tau=q(t),
                            captured_share={k: q(np.array(vals[v]) / t) for k, v in (('G', 'Ghat'), ('T', 'That'), ('Theta', 'Theta'))},
                            sign_flips={k: int(np.sum(np.sign(vals[v]) != np.sign(t))) for k, v in (('G', 'Ghat'), ('T', 'That'), ('Theta', 'Theta'))},
                            background_pair_mean={k: q(vals[k]) for k in ('bG', 'bT', 'bTheta')})
                    cells[f'{metric}/{grp}/G{G}_T{T}'] = dict(single_policy=single, pairs=pairs)
    canc = dict(bG=0.0, bTheta=0.0); bT_sum = []
    for r in recs:
        if r['policy'] != 'E_original':
            continue
        c = idx[key(r) + ('E_complement',)]
        canc['bG'] = max(canc['bG'], abs(r['bG'] + c['bG']))
        canc['bTheta'] = max(canc['bTheta'], abs(r['bTheta'] + c['bTheta']))
        bT_sum.append(r['bT'] + c['bT'])
    return cells, dict(max_abs_bG_sum=canc['bG'], max_abs_bTheta_sum=canc['bTheta'], bT_sum=q(bT_sum))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', type=Path, default=ROOT / 'evidence/SPILLOVER_ATTENUATION_v01.json')
    ap.add_argument('--csv', type=Path, default=ROOT / 'evidence/SPILLOVER_ATTENUATION_RECORDS_v01.csv')
    a = ap.parse_args()
    require(not a.json.exists() and not a.csv.exists(), 'Output already exists; refuse to overwrite')
    recs = records()
    require(len(recs) == 960, 'Expected 960 records')
    max_res = max(r['max_identity_residual'] for r in recs)
    require(max_res < 1e-12, 'Identity residual too large')
    cells, cancellation = summarize(recs)
    require(cancellation['max_abs_bG_sum'] < 1e-12 and cancellation['max_abs_bTheta_sum'] < 1e-12, 'Complement cancellation failed')
    result = dict(status='passed_spillover_attenuation_reanalysis', created_utc=datetime.now(timezone.utc).isoformat(),
                  inputs={str(p.relative_to(ROOT)): sha(p) for p in INPUTS}, source_sha256=sha(Path(__file__)),
                  records=len(recs), max_identity_residual=max_res, complement_background_cancellation=cancellation,
                  cells=cells, new_model_execution=False, base_worlds=8,
                  scope='Re-analysis of saved 08 per-cell scores; 8 independent base worlds; descriptive, no CI/p-values; '
                        'high G/T are deliberate near-duplicate stress conditions.')
    with a.json.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    with a.csv.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in FIELDS})
    print('records', len(recs), 'max identity residual', max_res, 'cancellation', json.dumps(cancellation))
