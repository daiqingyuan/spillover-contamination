# Public copy (2026-12-23); the original, SHA-256 27b33ff59de97dec9fbb1b2b3107b037b4f7bdb15e8a26520997ca325a7898c0, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Independent recomputation of the wind analysis by plain loops and numpy (no function of the analysis scripts is used).

Written for the independent check of scripts/analyze_tpami_wind_v01.py (protocol/TPAMI_WIND_ANALYSIS_REVIEW_v01.md) from the
text of protocol/wind_analysis_plan_v01.json; taken over unchanged below this note. Used by
scripts/test_analyze_tpami_wind_review_v01.py only.
"""
"""Brute-force recomputation, independent of analyze_tpami_wind_v01 / analyze_tpami_domain_v01 / the scorer.
Only numpy and the frozen policy helper t_strata (inlined below) are used."""
import numpy as np

LAYOUT = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1
HALF = ('Z', 'Z_complement', 'R')
TREATED = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
GROUPS = TREATED + ('half_pooled',)
MEANS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'I', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near',
         'sigma_XT_far', 'Ghat', 'That_near', 'That_far', 'Theta_near', 'Theta_far')
RATIOS = dict(lambda_X=('sigma_X', 'tau'), lambda_sib=('sigma_sib', 'tau'), lambda_far=('sigma_far', 'tau'),
              sib_minus_far_over_tau=('sib_minus_far', 'tau'), lambda_T_near=('sigma_T_near', 'tau'), lambda_T_far=('sigma_T_far', 'tau'),
              lambda_XT_near=('sigma_XT_near', 'tau'), lambda_XT_far=('sigma_XT_far', 'tau'), recovery_G=('Ghat', 'tau'),
              recovery_T_near=('That_near', 'tau'), recovery_T_far=('That_far', 'tau'), recovery_Theta_near=('Theta_near', 'tau'),
              recovery_Theta_far=('Theta_far', 'tau'))


def t_strata(w):
    return tuple(sorted((w % 4, (w + 1 + (w // 4) % 2) % 4)))


def scaled_mae(median, targets, scale, flags=None):
    err = np.abs(median.astype(np.float64) - targets.astype(np.float64))
    if flags is None:
        mae = err.mean(axis=2)
    else:
        mae = np.full(err.shape[:2], np.nan)
        for t in range(err.shape[0]):
            for u in range(err.shape[1]):
                k = ~flags[t, u]
                if k.any():
                    mae[t, u] = err[t, u][k].mean()
    return mae / scale.astype(np.float64)[None, :]


def gmean(x, sel, keep, scope, structural=False):
    """Mean over the strata of the scope (those with a kept selected unit) of the within-stratum mean; None when none."""
    if structural and any(not (sel & (LAYOUT == k)).any() for k in scope):
        return None
    parts = []
    for k in scope:
        m = sel & keep & (LAYOUT == k)
        if m.any():
            parts.append(float(x[m].mean()))
    return float(np.mean(parts)) if parts else None


def sub(a, b):
    return None if a is None or b is None else a - b


def record(Lp, Lc, Lf, mask, scope, keep):
    """Lp, Lc, Lf: (3, 64) losses of the policy, the control and F (NaN allowed where keep is False)."""
    delta, Dd = Lp - Lc, Lp - Lf
    e, u = mask == 1, mask == 0
    sib, far = u & (mask[TWIN] == 1), u & (mask[TWIN] == 0)
    out = dict(tau=gmean(delta[0], e, keep[0], scope), sigma_X=gmean(delta[0], u, keep[0], scope),
               sigma_sib=gmean(delta[0], sib, keep[0], scope, True), sigma_far=gmean(delta[0], far, keep[0], scope, True),
               I=gmean(delta[0], np.ones(64, bool), keep[0], scope))
    out['sib_minus_far'] = sub(out['sigma_sib'], out['sigma_far'])
    out['DE'] = sub(out['tau'], out['sigma_X'])
    De, Du = gmean(Dd[0], e, keep[0], scope), gmean(Dd[0], u, keep[0], scope)
    out['Ghat'] = sub(De, Du)
    for name, t in (('near', 1), ('far', 2)):
        out['sigma_T_' + name] = gmean(delta[t], e, keep[t], scope)
        out['sigma_XT_' + name] = gmean(delta[t], u, keep[t], scope)
        Dte, Dtu = gmean(Dd[t], e, keep[t], scope), gmean(Dd[t], u, keep[t], scope)
        out['That_' + name] = sub(De, Dte)
        out['Theta_' + name] = sub(sub(De, Du), sub(Dte, Dtu))
    out['n_exposed'] = int((e & keep[0] & np.isin(LAYOUT, scope)).sum())
    out['n_sib'] = int((sib & keep[0] & np.isin(LAYOUT, scope)).sum())
    out['n_far'] = int((far & keep[0] & np.isin(LAYOUT, scope)).sum())
    return out


def scope_of(pol, w, scope):
    base = t_strata(w) if pol == 'T' else (0, 1, 2, 3)
    if scope == 'overall':
        return base
    k = int(scope.split('_')[1])
    return (k,) if k in base else None


def world_table(L, worlds, wloc, masks, keep_of, metric_key):
    """recs[(world, pol, scope)] = record or None (undefined: a model missing). keep_of(world) -> (3, 64) bool."""
    recs = {}
    for w in worlds:
        for pol in TREATED:
            for scope in ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3'):
                sc = scope_of(pol, wloc[w], scope)
                if sc is None:
                    continue
                if not all(m in L[w] for m in ('F', 'C', pol)):
                    recs[(w, pol, scope)] = None
                    continue
                recs[(w, pol, scope)] = record(L[w][pol][metric_key], L[w]['C'][metric_key], L[w]['F'][metric_key], masks[w][pol], sc, keep_of(w))
    return recs


def columns(recs, worlds, wloc, group, scope, q):
    """Per world and column the list of defined record values (column: T overall -> stratum; else one column)."""
    pols = HALF if group == 'half_pooled' else (group,)
    K = 4 if (group == 'T' and scope == 'overall') else 1
    vals = [[[] for _ in range(K)] for _ in worlds]
    for i, w in enumerate(worlds):
        for pol in pols:
            if group == 'T' and scope == 'overall':
                keys = [((w, pol, f'stratum_{k}'), k) for k in t_strata(wloc[w])]
            else:
                keys = [((w, pol, scope), 0)]
            for key, col in keys:
                r = recs.get(key)
                if r is None or r.get(q) is None:
                    continue
                vals[i][col].append(r[q])
    return vals


def pool(vals, positions):
    """positions: world positions with multiplicity. Column mean over the defined values; mean of the columns; NaN if a column is empty."""
    K = len(vals[0])
    cols = []
    for k in range(K):
        s, c = 0.0, 0
        for i in positions:
            s += sum(vals[i][k]); c += len(vals[i][k])
        if c == 0:
            return np.nan
        cols.append(s / c)
    return float(np.mean(cols))


def pool_draws(vals, idx):
    """Vectorized over draws but with explicit per-world sums (independent of the frozen pooled_draws)."""
    W, K = len(vals), len(vals[0])
    s = np.array([[sum(vals[i][k]) for k in range(K)] for i in range(W)], dtype=np.float64)
    c = np.array([[len(vals[i][k]) for k in range(K)] for i in range(W)], dtype=np.float64)
    mult = np.stack([(idx == i).sum(axis=1) for i in range(W)], axis=1).astype(np.float64)   # (B, W)
    ss, cc = mult @ s, mult @ c
    with np.errstate(invalid='ignore', divide='ignore'):
        m = ss / cc
    m[cc == 0] = np.nan
    return m.mean(axis=1)


def ratio(a, b):
    with np.errstate(invalid='ignore', divide='ignore'):
        out = a / b
    out = np.where(np.isfinite(a) & np.isfinite(b) & (b != 0), out, np.nan)
    return out


def interval(v):
    ok = np.isfinite(v)
    return ([float(x) for x in np.quantile(v[ok], [0.025, 0.975])] if ok.any() else None), int((~ok).sum())


def main_index(master, n=8):
    return np.random.default_rng(np.random.SeedSequence([master, 40])).integers(0, n, size=(10000, n))


def pair_draws(master, sizes, n_draws=10000):
    """Plan pair_cluster_bootstrap.generator, literally. Returns the list of drawn pair ranks per draw (global rank)."""
    rng = np.random.default_rng(np.random.SeedSequence([master, 42]))
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = []
    for b in range(n_draws):
        drawn = []
        for s in range(4):
            j = rng.integers(0, sizes[s], size=sizes[s])
            drawn.extend(int(offs[s]) + int(x) for x in j)
        out.append(drawn)
    return out
