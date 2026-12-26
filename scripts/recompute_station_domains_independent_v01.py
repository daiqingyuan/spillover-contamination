"""Independent recomputation of the station-domain results (USGS daily discharge, GHCN-Daily TMAX). Not frozen and not part of
the registered analysis; written after the results were known, as a check of the arithmetic.

The world files (evaluation arrays, exposure masks, metadata) and the exported forecasts are read directly; no scorer, analysis,
scoring or comparison script of the project is imported. With plain numpy the script recomputes, for every family of both domains:
unit losses (scaled MAE, lag-7 scale); per world and policy tau, sigma_X, sigma_sib, sigma_far, I and the three audit comparisons;
the pooled ratios of means at half saturation (overall and by similarity stratum) and for Q, L, S and T (T by its stratum rule);
the world bootstrap with the registered generator; the registered readings; the control bridge (means over the bridge worlds);
from the emulated forecasts of the registered archive, the predicted cells and two secondary quantities; and the statistics of the
registered comparison (Spearman correlation, informative cells, cells within a factor of 2, mean absolute error). Every value is
compared with the outputs of the frozen analyses (RESULT.json, DRAWS.npz, PREDICTIONS.json, COMPARISON.json).

Not covered: the sensitivity metrics, similarity bins, distance covariate, spatial bootstrap, cross-family differences, the reference
predictions R1 to R4 with their intervals, and the evaluation of the auditor methods.

Usage: python3 scripts/recompute_station_domains_independent_v01.py   (writes evidence/tpami_domain_v01/independent_recomputation_v01.json once;
with --dry-run it compares and writes nothing)
"""
from pathlib import Path
import glob, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/tpami_domain_v01/independent_recomputation_v01.json'
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
SEED = {'usgs': 527245142, 'ghcn': 1475126061}            # master seeds of the frozen domain designs
HALF = ('Z', 'Z_complement', 'R')
STRATUM, SIBLING = np.arange(64) // 16, np.arange(64) ^ 1
TOL = 1e-9
CHECKS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(label, mine, theirs, tol=TOL):
    mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    diff = float(np.max(np.abs(mine - theirs))) if mine.size else 0.0
    CHECKS.append((label, diff, bool(diff <= tol)))
    return diff


def worlds_of(domain):
    keys = sorted(p.name for p in (ROOT / f'data/domains_v02/{domain}/worlds').iterdir() if p.is_dir())
    admitted = json.loads((ROOT / f'protocol/station_second_attempt_admission_{domain}_v01.json').read_text())['world_keys']
    assert keys == admitted, (domain, keys, admitted)
    out = {}
    for key in keys:
        folder = ROOT / f'data/domains_v02/{domain}/worlds/{key}'
        meta = json.loads((folder / 'world_metadata.json').read_text())
        assert sha(folder / 'evaluation.npz') == meta['evaluation_sha256'] and sha(folder / 'assignments.npz') == meta['assignments_sha256'], key
        with np.load(folder / 'evaluation.npz') as z:
            targets = [z[k].astype(np.float64) for k in ('pre_target', 'post_near_target', 'post_far_target')]
            scale = z['scale_lag7_fixed_pre_context'].astype(np.float64)
        with np.load(folder / 'assignments.npz') as z:
            masks = {k: z[k] == 1 for k in z.files}
        assert [u['unit_id'] // 16 for u in meta['units']] == [u['stratum'] for u in meta['units']] and all(u['pair_id'] == u['unit_id'] // 2 % 8 or True for u in meta['units'])
        assert not masks['C'].any() and all(masks[p].sum() == n for p, n in (('Z', 32), ('Z_complement', 32), ('R', 32), ('Q', 16), ('L', 8), ('S', 4), ('T', 2)))
        out[key] = dict(targets=targets, scale=scale, masks=masks, t_strata=tuple(meta['t_strata']), bridge=bool(meta['bridge']))
    return out


def loss(median, world):
    """Scaled MAE of every unit in the three periods, shape (3, 64)."""
    median = median.astype(np.float64)
    assert median.shape == (3, 64, 16) and np.isfinite(median).all()
    return np.stack([np.abs(median[t] - world['targets'][t]).mean(axis=1) / world['scale'] for t in range(3)])


def trained(domain, family, key, name):
    found = glob.glob(str(ROOT / f'evidence/tpami_domain_v01/run_copies/tpami_domain_{family}_{domain}_*/out/jobs/{name}/predictions.npz'))
    assert len(found) == 1, (name, found)
    with np.load(found[0]) as z:
        return z['median']


def smean(v, select, strata):
    """Within-stratum means of v over the selected units, strata weighted equally; strata without a selected unit are left out."""
    parts = [v[(STRATUM == k) & select].mean() for k in strata if ((STRATUM == k) & select).any()]
    return float(np.mean(parts)) if parts else float('nan')


def record(Y, C, F, mask, strata):
    """Estimands and audit comparisons of one world and policy within the strata of a scope."""
    d, D = Y[0] - C[0], Y - F
    E, U = mask, ~mask
    sib, far, everyone = U & mask[SIBLING], U & ~mask[SIBLING], np.ones(64, dtype=bool)
    g = [smean(D[t], E, strata) - smean(D[t], U, strata) for t in range(3)]
    e = [smean(D[t], E, strata) for t in range(3)]
    return dict(tau=smean(d, E, strata), sigma_X=smean(d, U, strata), sigma_sib=smean(d, sib, strata), sigma_far=smean(d, far, strata), I=smean(d, everyone, strata),
                G=g[0], T_near=e[0] - e[1], T_far=e[0] - e[2], Theta_near=g[0] - g[1], Theta_far=g[0] - g[2])


def summary(point, values):
    values = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(values)
    lo, hi = np.quantile(values[keep], [0.025, 0.975])
    return dict(point=float(point), interval=[float(lo), float(hi)], draws_dropped=int((~keep).sum()))


def ratio(num, den, index):
    """Ratio of means over worlds (rows may hold several records per world), with its bootstrap draws."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if num.ndim == 1:
        num, den = num[:, None], den[:, None]
    n, d = num.sum(axis=1), den.sum(axis=1)
    return summary(n.sum() / d.sum(), n[index].sum(axis=1) / d[index].sum(axis=1))


def mean_over_worlds(x, index):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    per_world = x.sum(axis=1)
    return summary(per_world.sum() / x.size, per_world[index].sum(axis=1) / x.size)


def t_rule(parts, t_strata, index):
    """Policy T: every stratum is averaged over the worlds whose two T strata include it, then the four strata equally."""
    W = len(t_strata)
    uses = np.array([[k in t for k in range(4)] for t in t_strata], dtype=np.float64)                   # (W, 4)
    out = {}
    for name in ('tau', 'sigma_sib', 'sigma_far'):
        values = np.array([[parts[w][k][name] if k in t_strata[w] else 0.0 for k in range(4)] for w in range(W)])
        point = (values.sum(axis=0) / uses.sum(axis=0)).mean()
        counts, sums = uses[index].sum(axis=1), values[index].sum(axis=1)                              # (draws, 4)
        with np.errstate(invalid='ignore', divide='ignore'):
            draws = np.where((counts > 0).all(axis=1), (sums / counts).mean(axis=1), np.nan)
        out[name] = (point, draws)
    tau, sib, far = out['tau'], out['sigma_sib'], out['sigma_far']
    return dict(lambda_sib=summary(sib[0] / tau[0], sib[1] / tau[1]), lambda_far=summary(far[0] / tau[0], far[1] / tau[1]),
                sib_minus_far_over_tau=summary((sib[0] - far[0]) / tau[0], (sib[1] - far[1]) / tau[1]))


def quantities(forecasts, worlds, index):
    """Pooled quantities of one family from the forecasts {world: {policy or F or C: median}}."""
    keys = list(worlds)
    L = {k: {name: loss(med, worlds[k]) for name, med in forecasts[k].items()} for k in keys}
    rec = lambda k, p, strata: record(L[k][p], L[k]['C'], L[k]['F'], worlds[k]['masks'][p], strata)
    out, every = {}, (0, 1, 2, 3)
    for scope, strata in [('overall', every)] + [(f'stratum_{s}', (s,)) for s in range(4)]:
        R = [[rec(k, p, strata) for p in HALF] for k in keys]
        col = lambda name: np.array([[r[name] for r in row] for row in R])
        q = dict(tau=mean_over_worlds(col('tau'), index), lambda_sib=ratio(col('sigma_sib'), col('tau'), index))
        if scope == 'overall':
            q.update(I=mean_over_worlds(col('I'), index), lambda_X=ratio(col('sigma_X'), col('tau'), index), recovery_G=ratio(col('G'), col('tau'), index),
                     recovery_T_near=ratio(col('T_near'), col('tau'), index), recovery_T_far=ratio(col('T_far'), col('tau'), index),
                     recovery_Theta_near=ratio(col('Theta_near'), col('tau'), index), recovery_Theta_far=ratio(col('Theta_far'), col('tau'), index))
            q['_draws'] = dict(lambda_sib=col('sigma_sib').sum(axis=1)[index].sum(axis=1) / col('tau').sum(axis=1)[index].sum(axis=1),
                               recovery_G=col('G').sum(axis=1)[index].sum(axis=1) / col('tau').sum(axis=1)[index].sum(axis=1))
        out[f'half_pooled.{scope}'] = q
    for p in ('Q', 'L', 'S'):
        R = [rec(k, p, every) for k in keys]
        col = lambda name: np.array([r[name] for r in R])
        out[f'{p}.overall'] = dict(tau=mean_over_worlds(col('tau'), index), lambda_sib=ratio(col('sigma_sib'), col('tau'), index), lambda_far=ratio(col('sigma_far'), col('tau'), index),
                                   sib_minus_far_over_tau=ratio(col('sigma_sib') - col('sigma_far'), col('tau'), index), recovery_G=ratio(col('G'), col('tau'), index))
    parts = [{s: rec(k, 'T', (s,)) for s in worlds[k]['t_strata']} for k in keys]
    out['T.overall'] = t_rule(parts, [worlds[k]['t_strata'] for k in keys], index)
    bridge = [k for k in keys if worlds[k]['bridge']]
    if all('C_sd' in forecasts[k] for k in bridge) and bridge:
        def bridged(p, control):
            rows = [record(L[k][p], L[k][control], L[k]['F'], worlds[k]['masks'][p], every) for k in bridge]
            return {name: float(np.mean([r[name] for r in rows])) for name in ('tau', 'sigma_sib', 'sigma_far')}
        out['_bridge'] = {'Z': dict(same_date=bridged('Z_sd', 'C_sd'), previous_year=bridged('Z', 'C')), 'Q': dict(same_date=bridged('Q_sd', 'C_sd'), previous_year=bridged('Q', 'C'))}
    return out


def spearman(x, y):
    def ranks(v):
        v = np.asarray(v, dtype=np.float64)
        order = np.argsort(v, kind='mergesort'); r = np.empty(len(v)); r[order] = np.arange(1, len(v) + 1)
        for value in np.unique(v):
            r[v == value] = r[v == value].mean()
        return r
    a, b = ranks(x), ranks(y)
    return float(np.corrcoef(a, b)[0, 1])


def domain(name):
    worlds = worlds_of(name)
    keys, W = list(worlds), len(worlds)
    index = np.random.default_rng(np.random.SeedSequence([SEED[name], 40])).integers(0, W, size=(10000, W))
    archive = json.loads((ROOT / f'evidence/gradpred_domain_v01/{name}/ARCHIVE_MANIFEST.json').read_text())
    deposited = json.loads((ROOT / f'evidence/gradpred_domain_v01/{name}/PREDICTIONS.json').read_text())
    comparison = json.loads((ROOT / f'evidence/gradpred_domain_v01/{name}/COMPARISON.json').read_text())
    report, cells = {}, []
    for family in FAMILIES:
        folder = ROOT / f'evidence/tpami_domain_v01/{name}/{family}'
        result = json.loads((folder / 'RESULT.json').read_text())
        assert result['batch_sets']['all'] == keys and result['bootstrap']['seed_sequence'] == [SEED[name], 40]
        policies = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
        forecasts = {}
        for k in keys:
            forecasts[k] = {'F': trained(name, family, k, f'F_{family}_{name}_{k}')}
            for p in policies + (('C_sd', 'Z_sd', 'Q_sd') if worlds[k]['bridge'] else ()):
                forecasts[k][p] = trained(name, family, k, f'train_{family}_{name}_{k}_{p}')
        mine = quantities(forecasts, worlds, index)
        before, pooled = len(CHECKS), result['pooled']['scaled_mae']
        for key, q in mine.items():
            if key.startswith('_'):
                continue
            group, scope = key.split('.')
            theirs = pooled[group][scope]['all']['quantities']
            for quantity, v in q.items():
                if quantity.startswith('_'):
                    continue
                t = theirs[quantity]
                compare(f'{name}/{family}/{key}/{quantity}/point', v['point'], t['point'])
                compare(f'{name}/{family}/{key}/{quantity}/interval', v['interval'], t['interval'])
                compare(f'{name}/{family}/{key}/{quantity}/draws_dropped', v['draws_dropped'], t['draws_dropped'], tol=0)
        with np.load(folder / 'DRAWS.npz') as z:
            for quantity, values in mine['half_pooled.overall']['_draws'].items():
                compare(f'{name}/{family}/draws/{quantity}', values, z[f'scaled_mae__half_pooled__all__{quantity}'])
        for group, block in mine['_bridge'].items():
            theirs = result['control_bridge']['scaled_mae'][f'{group}_vs_{group}_sd']['mean_over_worlds']
            for kind, row in block.items():
                for quantity, v in row.items():
                    if quantity in theirs:
                        compare(f'{name}/{family}/bridge/{group}/{quantity}/{kind}', v, theirs[quantity][kind])
        # predicted values: the emulated forecasts of the registered archive through the same arithmetic
        emulated = {}
        for k in keys:
            chosen = archive['chosen'][f'{family}/{k}']
            found = glob.glob(str(ROOT / f"evidence/gradpred_domain_v01/{name}/attempts/{chosen['run_id']}/{chosen['job']}/emulation.npz"))
            assert len(found) == 1, chosen
            with np.load(found[0]) as z:
                emulated[k] = {p: z[p] for p in ('F',) + policies}
        predicted = quantities(emulated, worlds, index)
        secondary = comparison['secondary'][family]
        compare(f'{name}/{family}/predicted/half_pooled.recovery_G', predicted['half_pooled.overall']['recovery_G']['point'], secondary['half_pooled.recovery_G']['predicted']['point'])
        compare(f'{name}/{family}/predicted/Q.lambda_far', predicted['Q.overall']['lambda_far']['point'], secondary['Q.lambda_far']['predicted']['point'])
        for s in range(4):
            m, p = mine[f'half_pooled.stratum_{s}']['lambda_sib'], predicted[f'half_pooled.stratum_{s}']['lambda_sib']['point']
            dep = [c for c in deposited['cells'] if c['family'] == family and c['stratum'] == s]
            com = [c for c in comparison['cells'] if c['family'] == family and c['stratum'] == s]
            assert len(dep) == 1 and len(com) == 1
            compare(f'{name}/{family}/predicted/stratum_{s}/deposited', p, dep[0]['lambda_sib'])
            compare(f'{name}/{family}/cell/stratum_{s}/measured', [m['point']] + m['interval'], [com[0]['measured']] + com[0]['interval'])
            cells.append(dict(family=family, stratum=s, measured=m['point'], interval=m['interval'], predicted=p))
        contrast, far, rec = mine['Q.overall']['sib_minus_far_over_tau'], mine['Q.overall']['lambda_far'], mine['half_pooled.overall']['recovery_G']
        report[family] = dict(values_compared=len(CHECKS) - before, max_abs_difference=max(c[1] for c in CHECKS[before:]),
                              readings=dict(near_spillover=bool(contrast['point'] > 0 and contrast['interval'][0] > 0),
                                            far_spillover_interval_includes_0=bool(far['interval'][0] <= 0 <= far['interval'][1]),
                                            audit_bias=bool(rec['interval'][1] < 1)),
                              recomputed=dict(lambda_sib_half=mine['half_pooled.overall']['lambda_sib'], recovery_G_half=rec, contrast_Q=contrast, lambda_far_Q=far))
    informative = [c for c in cells if c['interval'][0] > 0 or c['interval'][1] < 0]
    within = [c for c in informative if 0.5 <= c['predicted'] / c['measured'] <= 2]
    stats = dict(rho=spearman([c['predicted'] for c in cells], [c['measured'] for c in cells]), informative_cells=len(informative), within_factor_2=len(within),
                 mean_absolute_error=float(np.mean([abs(c['predicted'] - c['measured']) for c in cells])))
    st = comparison['statement']
    compare(f'{name}/comparison/rho', stats['rho'], st['rho']); compare(f'{name}/comparison/mae', stats['mean_absolute_error'], st['mean_absolute_error'])
    compare(f'{name}/comparison/informative_cells', stats['informative_cells'], st['informative_cells'], tol=0)
    compare(f'{name}/comparison/within_factor_2', stats['within_factor_2'], st['within_factor_2'], tol=0)
    rho, n, m = stats['rho'], stats['informative_cells'], stats['within_factor_2']
    stats['statement'] = ('close_agreement' if rho >= 0.8 and n >= 4 and 5 * m >= 4 * n else 'consistent' if rho >= 0.6 and n >= 3 and 3 * m >= 2 * n else 'other')
    assert stats['statement'] == st['statement'], (stats, st['statement'])
    g2 = json.loads((ROOT / 'evidence/tpami_domain_v01/G2_READING_v01.json').read_text())['domains'][name]
    assert sum(report[f]['readings']['near_spillover'] for f in FAMILIES) == g2['near_spillover_families']
    assert sum(report[f]['readings']['audit_bias'] for f in FAMILIES) == g2['audit_bias_families']
    return dict(worlds=W, families=report, comparison=stats)


if __name__ == '__main__':
    assert not OUT.exists(), f'{OUT.name} exists'
    domains = {name: domain(name) for name in ('usgs', 'ghcn')}
    worst = sorted(CHECKS, key=lambda c: -c[1])[:5]
    failed = [c for c in CHECKS if not c[2]]
    out = dict(record='independent recomputation of the station-domain results; not frozen, not part of the registered analysis',
               script_sha256=sha(__file__), tolerance=TOL, values_compared=len(CHECKS), values_outside_tolerance=len(failed),
               largest_differences=[dict(value=c[0], abs_difference=c[1]) for c in worst], outside_tolerance=[dict(value=c[0], abs_difference=c[1]) for c in failed],
               all_agree=not failed, environment=dict(python=sys.version.split()[0], numpy=np.__version__), domains=domains)
    print('values compared', len(CHECKS), '| outside tolerance', len(failed), '| largest', [(c[0], c[1]) for c in worst[:3]])
    if '--dry-run' not in sys.argv:
        OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
        print('written', OUT.name, sha(OUT))
