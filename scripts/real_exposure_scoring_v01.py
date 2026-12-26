"""Block-1 estimands and audit comparisons (paper/FORMAL_FRAMEWORK_v01.md, sections 2-6).

Pure NumPy/fsum arithmetic on native saved float32 predictions; no file, model or network I/O.
Per-unit loss: MAE over the 16-step horizon (raw, secondary) and the same divided by the frozen
per-unit lag-7 pre-context scale (scaled, primary). m_g^t: within each similarity stratum the
plain mean over units with z_i = g, then equal stratum weights (overall) or a single stratum.
Y(z) = policy model, Y(0) = C (no evaluation pre target in training), Y^F = frozen base F.
Negative values mean lower loss. Worlds are the independent units; descriptive only.
"""
import math

import numpy as np

POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
TREATED = ('Z', 'Z_complement', 'R', 'L')
HALF = ('Z', 'Z_complement', 'R')
MODELS = ('F',) + POLICIES
PERIODS = ('pre', 'post_near', 'post_far')
POSTS = {'near': 1, 'far': 2}
METRICS = ('scaled_mae', 'mae')
PRIMARY_METRIC = 'scaled_mae'
SCOPES = ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
SATURATION = {'Z': 0.5, 'Z_complement': 0.5, 'R': 0.5, 'L': 0.125}
PAIRS = {'complement': ('Z', 'Z_complement'), 'random': ('Z', 'R')}
UNITS, STRATA, HORIZON = 64, 4, 16
RELATIVE_TOLERANCE = 1e-12
LAMBDAS = {'X': 'sigma_X', 'T_near': 'sigma_T_near', 'T_far': 'sigma_T_far', 'XT_near': 'sigma_XT_near', 'XT_far': 'sigma_XT_far'}
CAPTURED = {'G': 'Ghat', 'T_near': 'That_near', 'T_far': 'That_far', 'Theta_near': 'Theta_near', 'Theta_far': 'Theta_far'}
ESTIMANDS = ('tau', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far', 'DE', 'I',
             'Ghat', 'bG', 'That_near', 'bT_near', 'That_far', 'bT_far', 'Theta_near', 'bTheta_near', 'Theta_far', 'bTheta_far')
PAIR_QUANTITIES = ('tau', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far', 'Ghat', 'bG',
                   'That_near', 'bT_near', 'That_far', 'bT_far', 'Theta_near', 'bTheta_near', 'Theta_far', 'bTheta_far')
RECORD_FIELDS = (('world', 'policy', 'metric', 'scope', 'saturation') + ESTIMANDS[:8] + tuple('lambda_'+k for k in LAMBDAS)
                 + ESTIMANDS[8:] + tuple('captured_'+k for k in CAPTURED) + ('max_identity_residual',))
PAIR_FIELDS = (('world', 'pair', 'first', 'second', 'metric', 'scope') + tuple(q+'_pair' for q in PAIR_QUANTITIES)
               + tuple('captured_'+k for k in CAPTURED)
               + ('bG_sum', 'bT_sum_near', 'bT_sum_far', 'bTheta_sum_near', 'bTheta_sum_far', 'delta_trend_near',
                  'delta_trend_far', 'max_identity_residual'))


class ScoringError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ScoringError(message)


def native_losses(predictions, targets, scale):
    """Cast native float32 arrays to float64 before any arithmetic; no scale re-estimation."""
    p, t, s = np.asarray(predictions), np.asarray(targets), np.asarray(scale)
    for name, a in (('predictions', p), ('targets', t)):
        require(a.dtype == np.float32 and a.shape == (len(PERIODS), UNITS, HORIZON) and np.isfinite(a).all(),
                f'Native {name} must be finite float32 with shape (3, 64, 16)')
    require(s.dtype == np.float32 and s.shape == (UNITS,) and np.isfinite(s).all() and (s > 0).all(),
            'Frozen scale must be finite, strictly positive float32 with shape (64,)')
    mae = np.mean(np.abs(p.astype(np.float64)-t.astype(np.float64)), axis=2)
    scaled = mae/s.astype(np.float64)[None, :]
    require(np.isfinite(mae).all() and np.isfinite(scaled).all(), 'Non-finite loss arithmetic')
    return {'scaled_mae': scaled, 'mae': mae}


def validate_strata(strata):
    s = np.asarray(strata)
    require(s.shape == (UNITS,) and s.dtype.kind in 'iu'
            and np.array_equal(s, np.repeat(np.arange(STRATA), UNITS//STRATA)), 'Similarity strata must be the frozen 4 x 16 block layout')
    return s


def validate_masks(masks):
    require(isinstance(masks, dict) and set(masks) >= set(POLICIES), 'All five policy masks are required')
    out = {}
    for policy in POLICIES:
        m = np.asarray(masks[policy])
        require(m.shape == (UNITS,) and m.dtype.kind in 'biu' and np.isin(m, [0, 1]).all(), 'Binary length-64 mask required: '+policy)
        m = m.astype(np.int8)
        per = [int(m[16*k:16*k+16].sum()) for k in range(STRATA)]
        if policy == 'C':
            require(not m.any(), 'C must expose no unit')
        else:
            require(len(set(per)) == 1 and per[0] == SATURATION[policy]*16, 'Equal frozen per-stratum saturation required: '+policy)
        out[policy] = m
    require(np.array_equal(out['Z_complement'], 1-out['Z']), 'Z_complement must equal 1 - Z')
    return out


def validate_losses(losses):
    require(isinstance(losses, dict) and set(losses) == set(MODELS), 'Losses for F and all five policies are required')
    for model, value in losses.items():
        a = np.asarray(value)
        require(a.dtype == np.float64 and a.shape == (len(PERIODS), UNITS) and np.isfinite(a).all() and (a >= 0).all(),
                'Loss array must be finite nonnegative float64 (3, 64): '+model)
    return {m: np.asarray(v) for m, v in losses.items()}


def scope_strata(scope):
    require(scope in SCOPES, 'Unknown scope '+str(scope))
    return tuple(range(STRATA)) if scope == 'overall' else (int(scope.split('_')[1]),)


def _mean(values):
    values = [float(x) for x in values]
    require(len(values) > 0, 'Empty group in a stratum; the estimand is undefined')
    out = math.fsum(values)/len(values)
    require(math.isfinite(out), 'Non-finite group mean')
    return out


def group_mean(vector, mask, strata, scope, group):
    """m_group over the scope: plain within-stratum mean of units with z_i == group, equal stratum weights."""
    parts = [_mean(vector[(strata == k) & (mask == group)]) for k in scope_strata(scope)]
    return math.fsum(parts)/len(parts)


def scope_mean(vector, strata, scope):
    parts = [_mean(vector[strata == k]) for k in scope_strata(scope)]
    return math.fsum(parts)/len(parts)


def _ratio(numerator, denominator):
    if denominator == 0:
        return None
    out = numerator/denominator
    require(math.isfinite(out), 'Non-finite ratio')
    return out


def _check(residuals, left, right, magnitude):
    """Exact framework identity up to float64 rounding, relative to the largest loss/ratio involved."""
    relative = abs(left-right)/max(1.0, magnitude)
    require(math.isfinite(relative) and relative <= RELATIVE_TOLERANCE, 'Framework identity failed')
    residuals.append(relative)


def policy_record(losses, policy, masks, strata, scope):
    """Section 2-4 quantities for one treated policy against C (Y(0)) and F (Y^F)."""
    require(policy in TREATED, 'Treated policy required')
    mask = masks[policy]
    Y, Y0, F = losses[policy], losses['C'], losses['F']
    delta, D, Phi = Y-Y0, Y-F, Y0-F
    selected = np.isin(strata, scope_strata(scope))
    magnitude = max(float(np.max(np.abs(np.stack([Y, Y0, F])[:, :, selected]))), 1.0)
    m = lambda array, t, g: group_mean(array[t], mask, strata, scope, g)
    pi = SATURATION[policy]
    tau, sX = m(delta, 0, 1), m(delta, 0, 0)
    G_obs = m(D, 0, 1)-m(D, 0, 0)
    bG = m(Phi, 0, 1)-m(Phi, 0, 0)
    out = dict(policy=policy, scope=scope, saturation=pi, tau=tau, sigma_X=sX, DE=tau-sX, I=scope_mean(delta[0], strata, scope),
               Ghat=G_obs, bG=bG)
    res = []
    _check(res, G_obs-tau, -sX+bG, magnitude)
    _check(res, G_obs, out['DE']+bG, magnitude)
    _check(res, out['I'], pi*tau+(1-pi)*sX, magnitude)
    for name, t in POSTS.items():
        sT, sXT = m(delta, t, 1), m(delta, t, 0)
        T_obs = m(D, 0, 1)-m(D, t, 1)
        bT = m(Phi, 0, 1)-m(Phi, t, 1)
        Theta = (m(D, 0, 1)-m(D, 0, 0))-(m(D, t, 1)-m(D, t, 0))
        bTheta = (m(Phi, 0, 1)-m(Phi, 0, 0))-(m(Phi, t, 1)-m(Phi, t, 0))
        out.update({'sigma_T_'+name: sT, 'sigma_XT_'+name: sXT, 'That_'+name: T_obs, 'bT_'+name: bT,
                    'Theta_'+name: Theta, 'bTheta_'+name: bTheta})
        _check(res, T_obs-tau, -sT+bT, magnitude)
        _check(res, Theta-tau, -sX-sT+sXT+bTheta, magnitude)
    for name, key in LAMBDAS.items():
        out['lambda_'+name] = _ratio(out[key], tau)
    for name, key in CAPTURED.items():
        out['captured_'+name] = _ratio(out[key], tau)
    if tau != 0:
        lX = out['lambda_X']
        _check(res, G_obs-bG, (1-lX)*tau, magnitude)
        for name in POSTS:
            lT, lXT = out['lambda_T_'+name], out['lambda_XT_'+name]
            a_theta = 1-lX-lT+lXT
            _check(res, out['That_'+name]-out['bT_'+name], (1-lT)*tau, magnitude)
            _check(res, out['Theta_'+name]-out['bTheta_'+name], a_theta*tau, magnitude)
            _check(res, a_theta, (1-lX)*(1-lT)+(lXT-lX*lT), max(abs(lX), abs(lT), abs(lXT), abs(lX*lT)))
    out['max_identity_residual'] = max(res)
    return out


def pair_record(losses, kind, masks, strata, scope, singles):
    """Section 6: complement pair (Z, 1-Z) and random second assignment (Z, R)."""
    first, second = PAIRS[kind]
    a, b = singles[first], singles[second]
    out = dict(pair=kind, first=first, second=second, scope=scope)
    for q in PAIR_QUANTITIES:
        out[q+'_pair'] = (a[q]+b[q])/2
    for name, key in CAPTURED.items():
        out['captured_'+name] = _ratio(out[key+'_pair'], out['tau_pair'])
    out['bG_sum'] = a['bG']+b['bG']
    Phi = losses['C']-losses['F']
    selected = np.isin(strata, scope_strata(scope))
    magnitude = max(float(np.max(np.abs(np.stack([losses[first], losses[second], losses['C'], losses['F']])[:, :, selected]))), 1.0)
    res = []
    for name, t in POSTS.items():
        out['bT_sum_'+name] = a['bT_'+name]+b['bT_'+name]
        out['bTheta_sum_'+name] = a['bTheta_'+name]+b['bTheta_'+name]
        out['delta_trend_'+name] = scope_mean(Phi[0], strata, scope)-scope_mean(Phi[t], strata, scope)
    if kind == 'complement':
        z = masks[first]
        require(np.array_equal(masks[second], 1-z), 'Complement pair requires z and 1 - z')
        require(out['bG_sum'] == 0.0 and all(out['bTheta_sum_'+n] == 0.0 for n in POSTS),
                'Complement background cancellation must be exact')
        diff = losses[first]-losses[second]
        g = lambda t: group_mean(diff[t], z, strata, scope, 1)-group_mean(diff[t], z, strata, scope, 0)
        _check(res, out['Ghat_pair'], g(0)/2, magnitude)
        _check(res, out['Ghat_pair']-out['tau_pair'], -out['sigma_X_pair'], magnitude)
        for name, t in POSTS.items():
            _check(res, out['Theta_'+name+'_pair'], (g(0)-g(t))/2, magnitude)
            _check(res, out['bT_sum_'+name], 2*out['delta_trend_'+name], magnitude)
            _check(res, out['That_'+name+'_pair']-out['tau_pair'], -out['sigma_T_'+name+'_pair']+out['delta_trend_'+name], magnitude)
            _check(res, out['Theta_'+name+'_pair']-out['tau_pair'],
                   -out['sigma_X_pair']-out['sigma_T_'+name+'_pair']+out['sigma_XT_'+name+'_pair'], magnitude)
    out['max_identity_residual'] = max(res) if res else 0.0
    return out


def world_records(world, losses_by_metric, masks, strata):
    strata = validate_strata(strata)
    masks = validate_masks(masks)
    require(set(losses_by_metric) == set(METRICS), 'Both scaled and raw MAE losses are required')
    records, pairs = [], []
    for metric in METRICS:
        losses = validate_losses(losses_by_metric[metric])
        for scope in SCOPES:
            singles = {p: policy_record(losses, p, masks, strata, scope) for p in TREATED}
            records += [dict(world=world, metric=metric, **singles[p]) for p in TREATED]
            pairs += [dict(world=world, metric=metric, **pair_record(losses, kind, masks, strata, scope, singles)) for kind in PAIRS]
    return records, pairs


def describe(values):
    defined = [float(v) for v in values if v is not None]
    out = dict(n=len(values), n_defined=len(defined))
    if defined:
        out.update(mean=math.fsum(defined)/len(defined), median=float(np.median(defined)), min=min(defined), max=max(defined))
    else:
        out.update(mean=None, median=None, min=None, max=None)
    return out


def _mean_of(rows, key):
    return math.fsum(r[key] for r in rows)/len(rows)


def lambda_summary(rows):
    tau = _mean_of(rows, 'tau')
    return {name: dict(ratio_of_means=_ratio(_mean_of(rows, key), tau), per_record=describe([r['lambda_'+name] for r in rows]))
            for name, key in LAMBDAS.items()}


def _sign(value):
    return (value > 0)-(value < 0)


def captured_summary(rows, tau_key):
    out = {}
    for name, key in CAPTURED.items():
        estimate = key if tau_key == 'tau' else key+'_pair'
        out[name] = dict(share=describe([r['captured_'+name] for r in rows]),
                         sign_flips=sum(_sign(r[estimate]) != _sign(r[tau_key]) for r in rows))
    return out


def summarize(records, pairs):
    worlds = sorted({r['world'] for r in records})
    require(worlds and sorted({p['world'] for p in pairs}) == worlds, 'Records and pairs must cover the same worlds')
    pick = lambda metric, scope, policy: [r for r in records if r['metric'] == metric and r['scope'] == scope and r['policy'] == policy]
    pick_pair = lambda metric, scope, kind: [p for p in pairs if p['metric'] == metric and p['scope'] == scope and p['pair'] == kind]
    estimands, lambdas, saturation, captured = {}, {}, {}, {}
    for metric in METRICS:
        estimands[metric], lambdas[metric], saturation[metric], captured[metric] = {}, {}, {}, {}
        for scope in SCOPES:
            by = {p: pick(metric, scope, p) for p in TREATED}
            require(all(sorted(r['world'] for r in rows) == worlds for rows in by.values()), 'Every world needs every policy record once')
            estimands[metric][scope] = {p: {q: describe([r[q] for r in rows]) for q in ESTIMANDS} for p, rows in by.items()}
            half = [r for p in HALF for r in by[p]]
            groups = dict(by, saturation_half_pooled=half)
            by_group = {g: lambda_summary(rows) for g, rows in groups.items()}
            near_far = {kind: {g: describe([None if r['lambda_'+kind+'_near'] is None else r['lambda_'+kind+'_near']-r['lambda_'+kind+'_far']
                                            for r in rows]) for g, rows in groups.items()} for kind in ('T', 'XT')}
            lambdas[metric][scope] = dict(by_group=by_group, T_near_minus_far_per_record=near_far['T'],
                                          XT_near_minus_far_per_record=near_far['XT'])
            per_world_half = {w: [r for r in half if r['world'] == w] for w in worlds}
            sat = {}
            for name, key in LAMBDAS.items():
                differences = []
                for row in by['L']:
                    h = per_world_half[row['world']]
                    half_lambda = _ratio(_mean_of(h, key), _mean_of(h, 'tau'))
                    differences.append(None if row['lambda_'+name] is None or half_lambda is None else row['lambda_'+name]-half_lambda)
                sat[name] = dict(L_ratio_of_means=by_group['L'][name]['ratio_of_means'],
                                 half_ratio_of_means=by_group['saturation_half_pooled'][name]['ratio_of_means'],
                                 L_minus_half_per_world=describe(differences))
            saturation[metric][scope] = sat
            captured[metric][scope] = dict(single={p: captured_summary(rows, 'tau') for p, rows in by.items()},
                                           pairs={k: captured_summary(pick_pair(metric, scope, k), 'tau_pair') for k in PAIRS})
    complement = [p for p in pairs if p['pair'] == 'complement']
    checks = dict(max_identity_residual=max([r['max_identity_residual'] for r in records]+[p['max_identity_residual'] for p in pairs]),
                  complement_max_abs_bG_sum=max(abs(p['bG_sum']) for p in complement),
                  complement_max_abs_bTheta_sum=max(abs(p['bTheta_sum_'+n]) for p in complement for n in POSTS),
                  complement_bT_sum_minus_2trend_max_abs=max(abs(p['bT_sum_'+n]-2*p['delta_trend_'+n]) for p in complement for n in POSTS),
                  random_pair_bG_sum=describe([p['bG_sum'] for p in pairs if p['pair'] == 'random']),
                  complement_bT_sum=describe([p['bT_sum_'+n] for p in complement for n in POSTS]))
    return dict(worlds=worlds, independent_units=len(worlds), estimands=estimands, lambdas=lambdas, saturation=saturation,
                captured_shares=captured, identity_checks=checks, primary_metric=PRIMARY_METRIC,
                p_values=None, confidence_intervals=None, descriptive_only=True)
