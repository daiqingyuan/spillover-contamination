"""Per-world scoring of the TPAMI main grid, Wikipedia domain (protocol/tpami_analysis_plan_v01.json).

Pure functions over verified native prediction arrays. Losses come from the Block-1 scorer
(scripts/real_exposure_scoring_v01.native_losses, float64 arithmetic on the native float32 arrays). Every Block-1
quantity is computed with the Block-1 formulas over a policy's scope (all four strata; for T its two exposed strata,
pi = 1/16 within the scope), and the TPAMI additions are sigma_sib, sigma_far (within-stratum means, strata weighted
equally), the per-stratum composition identity and unit counts. A regression test requires identical Block-1 records
on the Block-1 worlds. No file is read here; the analysis script loads and verifies the inputs.
"""
import math

import numpy as np

import real_exposure_scoring_v01 as B1S
import tpami_policies_v01 as P

UNITS, STRATA = 64, 4
STRATA_LAYOUT = np.repeat(np.arange(STRATA), UNITS // STRATA)
TWIN = np.arange(UNITS) ^ 1
POSTS = {'near': 1, 'far': 2}
TREATED = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
BRIDGE = {'C_py': 'C', 'Z_py': 'Z', 'Q_py': 'Q'}
PER_STRATUM = dict(C=0, Z=8, Z_complement=8, R=8, Q=4, L=2, S=1)
RELATIVE_TOLERANCE = 1e-12


class ScoringError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ScoringError(message)


def scope_strata(policy, w, scope='overall'):
    """Strata of a record: 'overall' is all strata (T: its two exposed strata); 'stratum_k' one stratum (T: only k in scope)."""
    base = tuple(sorted(P.t_strata(w))) if policy in ('T',) else tuple(range(STRATA))
    if scope == 'overall':
        return base
    k = int(scope.split('_')[1])
    require(k in base, f'Stratum {k} is outside the scope of {policy}')
    return (k,)


def validate_masks(masks, w):
    """Exposure counts per stratum, one member per pair, complement rule, T strata, bridge masks equal to their main masks."""
    out = {}
    for name, m in masks.items():
        m = np.asarray(m)
        require(m.shape == (UNITS,) and np.isin(m, [0, 1]).all(), 'Binary length-64 mask required: ' + name)
        m = m.astype(np.int8)
        require(all(m[2 * p] + m[2 * p + 1] <= 1 for p in range(32)), 'At most one exposed member per pair: ' + name)
        per = [int(m[16 * k:16 * k + 16].sum()) for k in range(STRATA)]
        main = BRIDGE.get(name, name)
        if main == 'T':
            require(per == [1 if k in P.t_strata(w) else 0 for k in range(STRATA)], 'T must expose one unit in each of its two strata')
        else:
            require(main in PER_STRATUM and per == [PER_STRATUM[main]] * STRATA, 'Unexpected per-stratum exposure: ' + name)
        out[name] = m
    if 'Z' in out and 'Z_complement' in out:
        require(np.array_equal(out['Z_complement'], 1 - out['Z']), 'Z_complement must equal 1 - Z')
    for bridge, main in BRIDGE.items():
        if bridge in out and main in out:
            require(np.array_equal(out[bridge], out[main]), f'{bridge} must use the mask of {main}')
    return out


def _mean(values):
    values = [float(x) for x in values]
    require(len(values) > 0, 'Empty group in a stratum; the estimand is undefined')
    out = math.fsum(values) / len(values)
    require(math.isfinite(out), 'Non-finite group mean')
    return out


def group_mean(vector, select, strata):
    """Within-stratum plain mean of the selected units, strata weighted equally (Block-1 group_mean)."""
    return math.fsum(_mean(vector[(STRATA_LAYOUT == k) & select]) for k in strata) / len(strata)


def optional_mean(vector, select, strata):
    if any(not ((STRATA_LAYOUT == k) & select).any() for k in strata):
        return None
    return group_mean(vector, select, strata)


def _check(residuals, left, right, magnitude):
    relative = abs(left - right) / max(1.0, magnitude)
    require(math.isfinite(relative) and relative <= RELATIVE_TOLERANCE, 'Framework identity failed')
    residuals.append(relative)


def record(losses, policy, control, mask, w, scope='overall'):
    """Block-1 quantities plus sigma_sib/sigma_far for one policy against its control (C, or C_py for the bridge)."""
    strata = scope_strata(BRIDGE.get(policy, policy), w, scope)
    selected = np.isin(STRATA_LAYOUT, strata)
    Y, Y0, F = losses[policy], losses[control], losses['F']
    delta, D, Phi = Y - Y0, Y - F, Y0 - F
    magnitude = max(float(np.max(np.abs(np.stack([Y, Y0, F])[:, :, selected]))), 1.0)
    exposed, unexposed = mask == 1, mask == 0
    sib, far = unexposed & (mask[TWIN] == 1), unexposed & (mask[TWIN] == 0)
    g = lambda array, t, sel: group_mean(array[t], sel, strata)
    pi = float(mask[selected].mean())
    tau, sX = g(delta, 0, exposed), g(delta, 0, unexposed)
    G_obs, bG = g(D, 0, exposed) - g(D, 0, unexposed), g(Phi, 0, exposed) - g(Phi, 0, unexposed)
    I = math.fsum(_mean(delta[0][STRATA_LAYOUT == k]) for k in strata) / len(strata)
    out = dict(policy=policy, control=control, scope=scope, scope_strata=list(strata), saturation_in_scope=pi,
               tau=tau, sigma_X=sX, DE=tau - sX, I=I, Ghat=G_obs, bG=bG,
               sigma_sib=optional_mean(delta[0], sib, strata), sigma_far=optional_mean(delta[0], far, strata),
               n_exposed=int((exposed & selected).sum()), n_sib=int((sib & selected).sum()), n_far=int((far & selected).sum()))
    res = []
    _check(res, G_obs - tau, -sX + bG, magnitude)
    _check(res, G_obs, out['DE'] + bG, magnitude)
    _check(res, I, pi * tau + (1 - pi) * sX, magnitude)
    for name, t in POSTS.items():
        sT, sXT = g(delta, t, exposed), g(delta, t, unexposed)
        T_obs, bT = g(D, 0, exposed) - g(D, t, exposed), g(Phi, 0, exposed) - g(Phi, t, exposed)
        Theta = (g(D, 0, exposed) - g(D, 0, unexposed)) - (g(D, t, exposed) - g(D, t, unexposed))
        bTheta = (g(Phi, 0, exposed) - g(Phi, 0, unexposed)) - (g(Phi, t, exposed) - g(Phi, t, unexposed))
        out.update({'sigma_T_' + name: sT, 'sigma_XT_' + name: sXT, 'That_' + name: T_obs, 'bT_' + name: bT,
                    'Theta_' + name: Theta, 'bTheta_' + name: bTheta})
        _check(res, T_obs - tau, -sT + bT, magnitude)
        _check(res, Theta - tau, -sX - sT + sXT + bTheta, magnitude)
    for name, key in B1S.LAMBDAS.items():
        out['lambda_' + name] = B1S._ratio(out[key], tau)
    for key in ('sigma_sib', 'sigma_far'):
        out['lambda_' + key.split('_')[1]] = None if out[key] is None else B1S._ratio(out[key], tau)
    for name, key in B1S.CAPTURED.items():
        out['captured_' + name] = B1S._ratio(out[key], tau)
    comp = []
    if out['sigma_sib'] is not None and out['sigma_far'] is not None:   # per-stratum composition identity
        for k in strata:
            in_k = STRATA_LAYOUT == k
            n_s, n_f = int((sib & in_k).sum()), int((far & in_k).sum())
            wk = n_s / (n_s + n_f)
            _check(comp, _mean(delta[0][unexposed & in_k]), wk * _mean(delta[0][sib & in_k]) + (1 - wk) * _mean(delta[0][far & in_k]), magnitude)
    elif out['sigma_sib'] is not None:
        _check(comp, out['sigma_sib'], sX, magnitude)   # every unexposed unit has an exposed sibling
    out['composition_identity_residual'] = max(comp) if comp else None   # reported separately (plan: composition_identity)
    out['max_identity_residual'] = max(res + comp)
    return out


def world_records(losses_by_metric, masks, w, policies, scopes=('overall',)):
    """Records for every policy (bridge policies against C_py) and metric of one world."""
    masks = validate_masks(masks, w)
    rows = []
    for metric, losses in losses_by_metric.items():
        for policy in policies:
            control = 'C_py' if policy in ('Z_py', 'Q_py') else 'C'
            for scope in scopes:
                main = BRIDGE.get(policy, policy)
                if main == 'T' and scope != 'overall' and int(scope.split('_')[1]) not in P.t_strata(w):
                    continue
                rows.append(dict(metric=metric, **record(losses, policy, control, masks[policy], w, scope)))
    return rows
