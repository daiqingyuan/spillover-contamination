"""Independent block-1 arithmetic audit: rebuild every record, pair record and the summary from native bytes.

Separate arithmetic audit of the frozen block-1 descriptive analysis (scripts/analyze_real_exposure_v01.py, outputs
in evidence/real_exposure_v01_scores). It runs only after both independent worker integrity audits passed and only
on analyzed run-id-named copies that are byte-identical to the audited deliveries. Each prediction payload is read
once; its bytes and SHA-256 must equal the world completion prediction_provenance, the backup manifest and the
evaluation result artifact record before the same in-memory bytes are decoded (the analyzer's own input records are
compared afterwards and any difference is reported as a mismatch). Frozen evaluation arrays, assignments and world
metadata must equal the worker configuration frozen_files, the data manifest and the release manifest. NumPy only
decodes verified .npz archives (np.load, tolist, tobytes); every reduction is scalar Python float arithmetic with
math.fsum. The production scorer, analyzer, runner and aggregator are fingerprinted as bytes and never imported. One
new evidence JSON is created exclusively; existing files are never touched.
Run from the project root:  python3 -B scripts/audit_real_exposure_result_v01.py [--check-only]
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = 'real_exposure_v01'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
TREATED = POLICIES[1:]
HALF = ('Z', 'Z_complement', 'R')
MODELS = ('F',)+POLICIES
PERIODS = ('pre', 'post_near', 'post_far')
POSTS = (('near', 1), ('far', 2))
METRICS = ('scaled_mae', 'mae')
PRIMARY_METRIC = 'scaled_mae'
STRATA = 4
SCOPES = ('overall',)+tuple(f'stratum_{k}' for k in range(STRATA))
PAIRS = (('complement', 'Z', 'Z_complement'), ('random', 'Z', 'R'))
UNITS, HORIZON, CONTEXT, LAG = 64, 16, 128, 7
WORKERS = (1, 2)
WORLD_COUNT = 8
TOLERANCE = dict(relative=1e-12, absolute=1e-12)
IDENTITY_TOLERANCE = 1e-12
SCALE_RELATIVE_TOLERANCE = 1e-6
AUDIT_SCHEMA = 'real_exposure_worker_independent_integrity_v01'
TRUE_FIELDS = ('audit_passed', 'completed_worker', 'all_actual_input_batches_verified', 'all_serialization_reload_chains_verified',
               'remote_weight_current_inventory_verified')
DESIGN = 'protocol/real_exposure_design_v01.json'
AMENDMENT = 'protocol/real_exposure_design_v01_amendment_a.json'
CONFIGS = {w: f'protocol/real_exposure_execution_v01_worker{w}.json' for w in WORKERS}
WORKER_AUDITS = {w: f'evidence/REAL_EXPOSURE_WORKER{w}_INDEPENDENT_AUDIT_v01.json' for w in WORKERS}
RUN_COPIES = 'evidence/real_exposure_v01_run_copies'
SCORES = 'evidence/real_exposure_v01_scores'
SCORE_FILES = dict(json='REAL_EXPOSURE_SCORES_v01.json', records='REAL_EXPOSURE_RECORDS_v01.csv', pairs='REAL_EXPOSURE_PAIRS_v01.csv')
RELEASE_MANIFEST = 'dist/real_exposure_bundle_manifest_v01.json'
PRODUCTION = dict(scorer='scripts/real_exposure_scoring_v01.py', analyzer='scripts/analyze_real_exposure_v01.py',
                  aggregator='scripts/aggregate_real_exposure_worker_v01.py', runner='scripts/run_real_exposure_v01.py')
PRODUCTION_MODULES = ('real_exposure_scoring_v01', 'analyze_real_exposure_v01', 'run_real_exposure_v01',
                      'aggregate_real_exposure_worker_v01', 'audit_real_exposure_worker_v01', 'run_controlled_replication_world_v01')
OUTPUT = 'evidence/REAL_EXPOSURE_ARITHMETIC_AUDIT_v01.json'
ANALYZER_STATUS = 'passed_block1_descriptive_scoring'
EVALUATION_FIELDS = ('pre_context', 'pre_target', 'post_near_context', 'post_near_target', 'post_far_context',
                     'post_far_target', 'scale_lag7_fixed_pre_context')
FIXED_SCALE = 'scale_lag7_fixed_pre_context'
FRESH_SOURCE = dict(F='fresh_frozen_base_evaluation', policy='fresh_audited_policy_training_and_evaluation')
ESTIMANDS = ('tau', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far', 'DE', 'I', 'Ghat', 'bG',
             'That_near', 'bT_near', 'That_far', 'bT_far', 'Theta_near', 'bTheta_near', 'Theta_far', 'bTheta_far')
LAMBDAS = (('X', 'sigma_X'), ('T_near', 'sigma_T_near'), ('T_far', 'sigma_T_far'), ('XT_near', 'sigma_XT_near'),
           ('XT_far', 'sigma_XT_far'))
CAPTURED = (('G', 'Ghat'), ('T_near', 'That_near'), ('T_far', 'That_far'), ('Theta_near', 'Theta_near'), ('Theta_far', 'Theta_far'))
PAIR_QUANTITIES = tuple(q for q in ESTIMANDS if q not in ('DE', 'I'))
RESIDUAL = 'max_identity_residual'
RECORD_COLUMNS = dict(world='int', policy='str', metric='str', scope='str', saturation='float',
                      **{q: 'float' for q in ESTIMANDS[:8]}, **{'lambda_'+n: 'float?' for n, _ in LAMBDAS},
                      **{q: 'float' for q in ESTIMANDS[8:]}, **{'captured_'+n: 'float?' for n, _ in CAPTURED},
                      max_identity_residual='float')
PAIR_COLUMNS = dict(world='int', pair='str', first='str', second='str', metric='str', scope='str',
                    **{q+'_pair': 'float' for q in PAIR_QUANTITIES}, **{'captured_'+n: 'float?' for n, _ in CAPTURED},
                    bG_sum='float', bT_sum_near='float', bT_sum_far='float', bTheta_sum_near='float', bTheta_sum_far='float',
                    delta_trend_near='float', delta_trend_far='float', max_identity_residual='float')
TABLES = dict(records=dict(columns=RECORD_COLUMNS, keys=('world', 'policy', 'metric', 'scope')),
              pairs=dict(columns=PAIR_COLUMNS, keys=('world', 'pair', 'metric', 'scope')))
DEFINITIONS = dict(
    unit_loss='Per model, period and unit: arithmetic mean (fsum/16) over the 16 horizon steps of |saved float32 native median - float32 target|, both promoted exactly to Python float; prediction axis 0 follows the frozen period order pre, post_near, post_far',
    metrics='scaled_mae divides each unit-level MAE by that unit stored float32 scale_lag7_fixed_pre_context before any averaging; mae is the raw unit MAE',
    contrasts='Formed per unit and period before any mean: delta = Y(z) - Y(0) with Y(0) = C; D = Y(z) - Y^F with Y^F = F; Phi = Y(0) - Y^F',
    group_mean='m_g^t over a scope: within each similarity stratum the plain mean (fsum/n) over the units with z_i = g, then fixed equal stratum weights (1/4 overall, 1 for stratum_k); strata from world_metadata.json units[].stratum',
    estimands='tau = m_1^pre[delta]; sigma_X = m_0^pre[delta]; sigma_T_t = m_1^t[delta]; sigma_XT_t = m_0^t[delta] (t = post_near, post_far); DE = tau - sigma_X; I = stratum-weighted mean of delta^pre over all units of the scope',
    comparisons='Ghat = m_1^pre[D] - m_0^pre[D]; bG = the same for Phi; That_t = m_1^pre[D] - m_1^t[D]; bT_t = the same for Phi; Theta_t = (m_1^pre[D] - m_0^pre[D]) - (m_1^t[D] - m_0^t[D]); bTheta_t = the same for Phi',
    ratios='lambda_X, lambda_T_t, lambda_XT_t = sigma_X, sigma_T_t, sigma_XT_t divided by tau; captured_G, captured_T_t, captured_Theta_t = Ghat, That_t, Theta_t divided by tau; null when tau is exactly 0; saturation = the design saturation of the policy',
    pairs='complement (Z, Z_complement) and random (Z, R): q_pair = (q_first + q_second)/2 for the 16 estimands other than DE and I; captured_* = estimate_pair / tau_pair; bG_sum, bT_sum_t, bTheta_sum_t = sums of the two single-policy background terms; delta_trend_t = sum_k w_k (mean_k Phi^pre - mean_k Phi^t)',
    summary='Per metric and scope over the 8 world records: describe() of every estimand per policy; lambdas per group (each treated policy and the 24-record pooled 1/2-saturation group Z, Z_complement, R): ratio_of_means = mean(sigma)/mean(tau) and describe() of the per-record ratios, plus describe() of per-record near-minus-far differences for T and XT; saturation: L and pooled ratios of means and describe() of per-world L ratio minus the ratio of means of that world three 1/2-saturation records; captured shares (describe) and sign flips for single policies and both pairs; identity checks pooled over both metrics and all scopes',
    describe='n = all values (nulls included); n_defined = non-null values; mean = fsum/n_defined; median = middle order statistic or the mean of the two middle ones; min and max exact; all null when nothing is defined',
    identities='Prop. 1 (Ghat - tau = -sigma_X + bG; That - tau = -sigma_T + bT; Theta - tau = -sigma_X - sigma_T + sigma_XT + bTheta; Ghat = DE + bG), E6 (I = pi tau + (1 - pi) sigma_X), the attenuation forms when tau != 0, and Prop. 3 on complement pairs (exact bG and bTheta cancellation, bT_sum = 2 delta_trend, F-free Ghat_pair and Theta_pair, pair forms); residual = |left - right| / max(1, largest loss or ratio involved)')
RESOLVED_AMBIGUITIES = [
    'I (benchmark-wide inflation): FORMAL_FRAMEWORK E6 writes I = pi tau + (1 - pi) sigma_X with the note that it holds when pi is equal across strata, so I was defined as the stratum-weighted mean of Y(z) - Y(0) over all units of the scope at pre and the pi-form is checked as an identity (all strata have equal saturation by design and by the verified assignments).',
    'Group means: within each similarity stratum the plain mean over units with z_i = g, then fixed equal stratum weights (framework section 1: four strata, equal weights); the stratum_k scopes use that single stratum. Strata were taken from world_metadata.json units[].stratum (verified: 4 contiguous 16-unit blocks of whole en/de pairs), not from index arithmetic.',
    'All contrasts (Y(z) - Y(0), Y(z) - F, Y(0) - F) are formed per unit and period before the group means, as written in the framework (m_g[Y(z) - Y(0)]), not as differences of group means of losses; the two are algebraically equal.',
    'scaled_mae divides each unit 16-step MAE by that unit stored float32 fixed lag-7 scale before averaging (mean of per-unit ratios, never a ratio of means); the stored scale is cross-checked against the lag-7 MAE of the stored pre_context.',
    'Pair quantities are plain averages of the two single-policy records (also Ghat_pair and Theta_pair); the F-free forms of Prop. 3 (1/2 (m_1 - m_0)[Y(z) - Y(1 - z)]) are checked as identities on complement pairs only. Random pairs have no pair-specific identity (residual 0.0); their single-policy identities are checked in the policy records.',
    'delta_trend follows the framework Prop. 2 form sum_k w_k (mean_k Phi^pre - mean_k Phi^post) (per-stratum differences, then the fixed weights). The analyzer subtracts two stratum-weighted scope means; this is algebraically identical, so any last-bit difference in the overall scope is float noise and is reported separately.',
    'Lambda summaries: ratio_of_means = (mean over the group records of sigma) / (mean of tau), null if the mean tau is 0; the pooled 1/2-saturation group is the 24 records of Z, Z_complement and R; the per-world saturation contrast uses within each world the ratio of means over its three 1/2-saturation records.',
    'Captured shares are estimate / tau (single) or estimate_pair / tau_pair (pairs), null when the denominator is exactly 0; sign_flips counts records whose estimate sign (-1, 0, +1) differs from the sign of its tau (tau_pair).',
    'identity_checks.random_pair_bG_sum (80 values) and complement_bT_sum (160 values) pool both metrics and all five scopes exactly as the analyzer summary lists them; they are bookkeeping checks that mix scaled and raw units, not estimands.',
    'max_identity_residual is a rounding-noise diagnostic whose exact value depends on evaluation order. The rebuild evaluates the framework identities itself, normalised by max(1, largest absolute loss of the models involved over the scope units and all periods, or largest ratio for the a_Theta identity), and requires its own residuals <= 1e-12; the analyzer residuals are compared under the absolute tolerance only and their bit-identity is reported separately.',
    'CSV column names and order and the summary key structure were read from the frozen scorer source (not imported) and are compared exactly; the scores JSON stores no per-record rows (only record_count and pair_record_count), so the per-record comparison is against the two CSV files.']


class AuditError(AssertionError):
    """A failed prerequisite or malformed frozen input; arithmetic disagreements are collected as mismatches."""


class _Missing:
    def __repr__(self):
        return 'MISSING'


MISSING = _Missing()


def require(ok, message):
    if not ok:
        raise AuditError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def record_bytes(payload):
    return dict(bytes=len(payload), sha256=sha(payload))


def record(path):
    return record_bytes(Path(path).read_bytes())


def matches(observed, expected):
    """Every fingerprint stated by a provenance record equals the observed bytes (a bare string is a SHA-256)."""
    if isinstance(expected, str):
        return expected == observed['sha256']
    return (isinstance(expected, dict) and isinstance(expected.get('sha256'), str) and expected['sha256'] == observed['sha256']
            and expected.get('bytes', observed['bytes']) == observed['bytes'])


def safe(root, name):
    require(isinstance(name, str) and bool(name) and not Path(name).is_absolute() and '..' not in Path(name).parts,
            'Absolute/untyped path '+repr(name))
    path = Path(root)/name
    require(path.resolve() == path and path.is_relative_to(root), 'Redirected/escaped path '+name)
    return path


def read_once(path, expected):
    """Read a payload once; every provenance record must describe exactly these bytes before anything decodes them."""
    payload = Path(path).read_bytes()
    observed = record_bytes(payload)
    require(len(expected) > 0 and all(matches(observed, item) for item in expected), 'Payload differs from provenance '+str(path))
    return payload, observed


def load_json(path):
    payload = Path(path).read_bytes()
    return json.loads(payload), record_bytes(payload)


def npz(payload, fields):
    """Decode a verified in-memory .npz payload (no pickle) into copies of its arrays."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(fields), 'Unexpected archive fields '+repr(archive.files))
        return {k: archive[k].copy() for k in archive.files}


def exact_floats(array, shape):
    """Exact stored float32 values as nested Python floats; NumPy performs no arithmetic."""
    require(isinstance(array, np.ndarray) and array.shape == tuple(shape) and array.dtype.str == '<f4', 'Invalid float32 array')
    values = array.tolist()
    flat = values
    for _ in range(len(shape)-1):
        flat = [x for row in flat for x in row]
    require(all(isinstance(x, float) and math.isfinite(x) for x in flat), 'Nonfinite stored value')
    return values


def native(array):
    """A saved native median: exact float32 values as Python floats plus its C-order float32 bytes."""
    return dict(values=exact_floats(array, (len(PERIODS), UNITS, HORIZON)), bits=array.tobytes(order='C'))


def float32(x):
    """Nearest float32 of a Python float (struct packing, no NumPy arithmetic)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bits(x):
    return struct.pack('<d', x)


def close(x, v):
    return math.isclose(x, v, rel_tol=TOLERANCE['relative'], abs_tol=TOLERANCE['absolute'])


# ---------------------------------------------------------------- independent scalar arithmetic
def mean(values):
    values = [float(x) for x in values]
    require(len(values) > 0 and all(math.isfinite(x) for x in values), 'Empty/nonfinite reduction')
    out = math.fsum(values)/len(values)
    require(math.isfinite(out), 'Nonfinite mean')
    return out


def unit_mae(forecast, target):
    require(len(forecast) == len(target) == HORIZON, 'Horizon length differs')
    return mean(abs(f-y) for f, y in zip(forecast, target))


def unit_losses(median, targets, scale):
    """Per period and unit: raw MAE over the 16 horizon steps; scaled = that unit MAE / that unit stored scale."""
    raw = [[unit_mae(median[t][u], targets[t][u]) for u in range(UNITS)] for t in range(len(PERIODS))]
    return dict(scaled_mae=[[raw[t][u]/scale[u] for u in range(UNITS)] for t in range(len(PERIODS))], mae=raw)


def scope_strata(scope):
    require(scope in SCOPES, 'Unknown scope '+repr(scope))
    return tuple(range(STRATA)) if scope == 'overall' else (int(scope.rsplit('_', 1)[1]),)


def weighted(parts):
    """Fixed equal stratum weights over the strata of a scope (1/4 overall, 1 for a single stratum)."""
    return math.fsum(parts)/len(parts)


def group_mean(values, mask, members, scope, group):
    """m_g: plain mean over the units of each stratum with z_i == g, then the fixed stratum weights."""
    return weighted([mean(values[i] for i in members[k] if mask[i] == group) for k in scope_strata(scope)])


def scope_mean(values, members, scope):
    return weighted([mean(values[i] for i in members[k]) for k in scope_strata(scope)])


def trend(phi, members, scope, period):
    """Framework Prop. 2: Delta_trend = sum_k w_k (mean_k Phi^pre - mean_k Phi^post)."""
    return weighted([mean(phi[0][i] for i in members[k])-mean(phi[period][i] for i in members[k]) for k in scope_strata(scope)])


def ratio(numerator, denominator):
    if denominator == 0:
        return None
    out = numerator/denominator
    require(math.isfinite(out), 'Nonfinite ratio')
    return out


def residual(left, right, magnitude):
    """An exact framework identity up to float64 rounding, relative to the largest loss or ratio involved (at least 1)."""
    return abs(left-right)/max(1.0, magnitude)


def magnitude(losses, models, members, scope):
    return max(abs(losses[m][t][i]) for m in models for t in range(len(PERIODS)) for k in scope_strata(scope) for i in members[k])


def contrasts(losses, policy):
    """Per period and unit: delta = Y(z) - Y(0), D = Y(z) - Y^F, Phi = Y(0) - Y^F (formed per unit before any mean)."""
    Y, Y0, F = losses[policy], losses['C'], losses['F']
    J = range(len(PERIODS))
    return ([[Y[t][i]-Y0[t][i] for i in range(UNITS)] for t in J], [[Y[t][i]-F[t][i] for i in range(UNITS)] for t in J],
            [[Y0[t][i]-F[t][i] for i in range(UNITS)] for t in J])


def policy_record(world, metric, losses, policy, masks, members, saturation, scope):
    """Framework sections 2-4 for one treated policy against C (Y(0)) and F (Y^F) in one scope."""
    z = masks[policy]
    delta, D, phi = contrasts(losses, policy)

    def m(array, period, group):
        return group_mean(array[period], z, members, scope, group)
    pi = saturation[policy]
    tau, sX = m(delta, 0, 1), m(delta, 0, 0)
    r = dict(world=world, policy=policy, metric=metric, scope=scope, saturation=pi, tau=tau, sigma_X=sX)
    for name, t in POSTS:
        r['sigma_T_'+name] = m(delta, t, 1)
    for name, t in POSTS:
        r['sigma_XT_'+name] = m(delta, t, 0)
    r['DE'] = tau-sX
    r['I'] = scope_mean(delta[0], members, scope)
    d1, d0, p1, p0 = m(D, 0, 1), m(D, 0, 0), m(phi, 0, 1), m(phi, 0, 0)
    r['Ghat'], r['bG'] = d1-d0, p1-p0
    for name, t in POSTS:
        r['That_'+name] = d1-m(D, t, 1)
        r['bT_'+name] = p1-m(phi, t, 1)
        r['Theta_'+name] = (d1-d0)-(m(D, t, 1)-m(D, t, 0))
        r['bTheta_'+name] = (p1-p0)-(m(phi, t, 1)-m(phi, t, 0))
    for name, key in LAMBDAS:
        r['lambda_'+name] = ratio(r[key], tau)
    for name, key in CAPTURED:
        r['captured_'+name] = ratio(r[key], tau)
    big = magnitude(losses, (policy, 'C', 'F'), members, scope)
    res = [residual(r['Ghat']-tau, -sX+r['bG'], big), residual(r['Ghat'], r['DE']+r['bG'], big),
           residual(r['I'], pi*tau+(1-pi)*sX, big)]
    for name, _ in POSTS:
        sT, sXT = r['sigma_T_'+name], r['sigma_XT_'+name]
        res.append(residual(r['That_'+name]-tau, -sT+r['bT_'+name], big))
        res.append(residual(r['Theta_'+name]-tau, -sX-sT+sXT+r['bTheta_'+name], big))
    if tau != 0:
        lX = r['lambda_X']
        res.append(residual(r['Ghat']-r['bG'], (1-lX)*tau, big))
        for name, _ in POSTS:
            lT, lXT = r['lambda_T_'+name], r['lambda_XT_'+name]
            a = 1-lX-lT+lXT
            res.append(residual(r['That_'+name]-r['bT_'+name], (1-lT)*tau, big))
            res.append(residual(r['Theta_'+name]-r['bTheta_'+name], a*tau, big))
            res.append(residual(a, (1-lX)*(1-lT)+(lXT-lX*lT), max(abs(lX), abs(lT), abs(lXT), abs(lX*lT))))
    r[RESIDUAL] = max(res)
    return r


def pair_record(world, metric, losses, kind, first, second, masks, members, scope, singles):
    """Framework section 6: complement pair (Z, 1 - Z) or random second assignment (Z, R) in one scope."""
    a, b = singles[first], singles[second]
    r = dict(world=world, pair=kind, first=first, second=second, metric=metric, scope=scope)
    for q in PAIR_QUANTITIES:
        r[q+'_pair'] = (a[q]+b[q])/2
    for name, key in CAPTURED:
        r['captured_'+name] = ratio(r[key+'_pair'], r['tau_pair'])
    r['bG_sum'] = a['bG']+b['bG']
    for name, _ in POSTS:
        r['bT_sum_'+name] = a['bT_'+name]+b['bT_'+name]
    for name, _ in POSTS:
        r['bTheta_sum_'+name] = a['bTheta_'+name]+b['bTheta_'+name]
    phi = [[losses['C'][t][i]-losses['F'][t][i] for i in range(UNITS)] for t in range(len(PERIODS))]
    for name, t in POSTS:
        r['delta_trend_'+name] = trend(phi, members, scope, t)
    res = []
    if kind == 'complement':
        z = masks[first]
        require(masks[second] == [1-x for x in z], 'Complement pair requires z and 1 - z')
        big = magnitude(losses, (first, second, 'C', 'F'), members, scope)
        diff = [[losses[first][t][i]-losses[second][t][i] for i in range(UNITS)] for t in range(len(PERIODS))]
        g = [group_mean(diff[t], z, members, scope, 1)-group_mean(diff[t], z, members, scope, 0) for t in range(len(PERIODS))]
        res += [residual(r['Ghat_pair'], g[0]/2, big), residual(r['Ghat_pair']-r['tau_pair'], -r['sigma_X_pair'], big)]
        for name, t in POSTS:
            res += [residual(r['Theta_'+name+'_pair'], (g[0]-g[t])/2, big),
                    residual(r['bT_sum_'+name], 2*r['delta_trend_'+name], big),
                    residual(r['That_'+name+'_pair']-r['tau_pair'], -r['sigma_T_'+name+'_pair']+r['delta_trend_'+name], big),
                    residual(r['Theta_'+name+'_pair']-r['tau_pair'],
                             -r['sigma_X_pair']-r['sigma_T_'+name+'_pair']+r['sigma_XT_'+name+'_pair'], big)]
    r[RESIDUAL] = max(res) if res else 0.0
    return r


def rebuild_world(world, losses_by_metric, masks, members, saturation):
    """All 40 policy records and 20 pair records of one world (2 metrics x 5 scopes)."""
    records, pairs = [], []
    for metric in METRICS:
        losses = losses_by_metric[metric]
        require(set(losses) == set(MODELS), 'Losses for F and all five policies are required')
        for scope in SCOPES:
            singles = {p: policy_record(world, metric, losses, p, masks, members, saturation, scope) for p in TREATED}
            records += [singles[p] for p in TREATED]
            pairs += [pair_record(world, metric, losses, kind, first, second, masks, members, scope, singles)
                      for kind, first, second in PAIRS]
    return records, pairs


# ---------------------------------------------------------------- summary (describe, lambdas, saturation, captured, identities)
def describe(values):
    values = list(values)
    defined = sorted(float(v) for v in values if v is not None)
    out = dict(n=len(values), n_defined=len(defined))
    if not defined:
        out.update(mean=None, median=None, min=None, max=None)
        return out
    n, mid = len(defined), len(defined)//2
    median = defined[mid] if n % 2 else (defined[mid-1]+defined[mid])/2
    out.update(mean=math.fsum(defined)/n, median=median, min=defined[0], max=defined[-1])
    return out


def sign(value):
    return (value > 0)-(value < 0)


def lambda_summary(rows):
    tau = mean(r['tau'] for r in rows)
    return {name: dict(ratio_of_means=ratio(mean(r[key] for r in rows), tau), per_record=describe(r['lambda_'+name] for r in rows))
            for name, key in LAMBDAS}


def near_minus_far(row, kind):
    near, far = row['lambda_'+kind+'_near'], row['lambda_'+kind+'_far']
    return None if near is None or far is None else near-far


def captured_summary(rows, suffix, tau_key):
    return {name: dict(share=describe(r['captured_'+name] for r in rows),
                       sign_flips=sum(sign(r[key+suffix]) != sign(r[tau_key]) for r in rows)) for name, key in CAPTURED}


def summarize(records, pairs):
    """Rebuild REAL_EXPOSURE_SCORES_v01.json['summary'] from the rebuilt records and pair records."""
    worlds = sorted({r['world'] for r in records})
    require(worlds and worlds == sorted({p['world'] for p in pairs}), 'Records and pairs must cover the same worlds')
    estimands, lambdas, saturation, captured = {}, {}, {}, {}
    for metric in METRICS:
        estimands[metric], lambdas[metric], saturation[metric], captured[metric] = {}, {}, {}, {}
        for scope in SCOPES:
            by = {p: sorted((r for r in records if (r['metric'], r['scope'], r['policy']) == (metric, scope, p)), key=lambda r: r['world'])
                  for p in TREATED}
            require(all([r['world'] for r in rows] == worlds for rows in by.values()), 'Every world needs every policy record once')
            estimands[metric][scope] = {p: {q: describe(r[q] for r in rows) for q in ESTIMANDS} for p, rows in by.items()}
            groups = dict(by, saturation_half_pooled=[r for p in HALF for r in by[p]])
            by_group = {g: lambda_summary(rows) for g, rows in groups.items()}
            lambdas[metric][scope] = dict(by_group=by_group,
                T_near_minus_far_per_record={g: describe(near_minus_far(r, 'T') for r in rows) for g, rows in groups.items()},
                XT_near_minus_far_per_record={g: describe(near_minus_far(r, 'XT') for r in rows) for g, rows in groups.items()})
            sat = {}
            for name, key in LAMBDAS:
                differences = []
                for row in by['L']:
                    half = [r for r in groups['saturation_half_pooled'] if r['world'] == row['world']]
                    require(len(half) == len(HALF), 'One record per 1/2-saturation policy and world required')
                    h = ratio(mean(r[key] for r in half), mean(r['tau'] for r in half))
                    differences.append(None if row['lambda_'+name] is None or h is None else row['lambda_'+name]-h)
                sat[name] = dict(L_ratio_of_means=by_group['L'][name]['ratio_of_means'],
                                 half_ratio_of_means=by_group['saturation_half_pooled'][name]['ratio_of_means'],
                                 L_minus_half_per_world=describe(differences))
            saturation[metric][scope] = sat
            pair_rows = {kind: sorted((p for p in pairs if (p['metric'], p['scope'], p['pair']) == (metric, scope, kind)), key=lambda p: p['world'])
                         for kind, _, _ in PAIRS}
            require(all([p['world'] for p in rows] == worlds for rows in pair_rows.values()), 'Every world needs every pair record once')
            captured[metric][scope] = dict(single={p: captured_summary(rows, '', 'tau') for p, rows in by.items()},
                                           pairs={k: captured_summary(rows, '_pair', 'tau_pair') for k, rows in pair_rows.items()})
    complement = [p for p in pairs if p['pair'] == 'complement']
    checks = dict(max_identity_residual=max([r[RESIDUAL] for r in records]+[p[RESIDUAL] for p in pairs]),
                  complement_max_abs_bG_sum=max(abs(p['bG_sum']) for p in complement),
                  complement_max_abs_bTheta_sum=max(abs(p['bTheta_sum_'+n]) for p in complement for n, _ in POSTS),
                  complement_bT_sum_minus_2trend_max_abs=max(abs(p['bT_sum_'+n]-2*p['delta_trend_'+n]) for p in complement for n, _ in POSTS),
                  random_pair_bG_sum=describe(p['bG_sum'] for p in pairs if p['pair'] == 'random'),
                  complement_bT_sum=describe(p['bT_sum_'+n] for p in complement for n, _ in POSTS))
    return dict(worlds=worlds, independent_units=len(worlds), estimands=estimands, lambdas=lambdas, saturation=saturation,
                captured_shares=captured, identity_checks=checks, primary_metric=PRIMARY_METRIC, p_values=None,
                confidence_intervals=None, descriptive_only=True)


# ---------------------------------------------------------------- comparison with the analyzer outputs
class Mismatches:
    """Every disagreement with the analyzer output is counted; the first ones are kept verbatim."""
    def __init__(self, limit=200):
        self.count, self.items, self.limit = 0, [], limit

    def add(self, where, kind, row=None, field=None, found=MISSING, expected=MISSING):
        self.count += 1
        if len(self.items) < self.limit:
            self.items.append(dict(where=where, kind=kind, row=None if row is None else list(row), field=field,
                                   found=repr(found)[:240], expected=repr(expected)[:240]))


class FloatStats:
    """Float comparisons under the tolerance: bit-identical, last-bit noise within tolerance, outside tolerance."""
    def __init__(self):
        self.checked = self.identical = self.noise = self.outside = 0
        self.max_abs = self.max_rel = 0.0

    def add(self, x, v):
        self.checked += 1
        d = abs(x-v)
        self.max_abs = max(self.max_abs, d)
        top = max(abs(x), abs(v))
        if top > 0:
            self.max_rel = max(self.max_rel, d/top)
        if bits(x) == bits(v):
            self.identical += 1
            return True
        if close(x, v):
            self.noise += 1
            return True
        self.outside += 1
        return False

    def merge(self, other):
        self.checked += other.checked
        self.identical += other.identical
        self.noise += other.noise
        self.outside += other.outside
        self.max_abs, self.max_rel = max(self.max_abs, other.max_abs), max(self.max_rel, other.max_rel)
        return self

    def report(self):
        return dict(checked=self.checked, bit_identical=self.identical, nonidentical_within_tolerance=self.noise,
                    outside_tolerance=self.outside, maximum_absolute_difference=self.max_abs, maximum_relative_difference=self.max_rel)


def parse_cell(text, kind):
    if kind == 'str':
        return text
    if kind == 'int':
        require(text.isdigit() or (text[:1] == '-' and text[1:].isdigit()), 'Noninteger cell '+repr(text))
        return int(text)
    if kind in ('float', 'float?'):
        if kind == 'float?' and text == '':
            return None
        try:
            value = float(text)
        except ValueError:
            raise AuditError('Nonnumeric cell '+repr(text)) from None
        require(math.isfinite(value), 'Nonfinite cell '+repr(text))
        return value
    raise AuditError('Unknown column kind '+kind)


def read_csv_rows(payload, columns, mismatches, where):
    """Typed CSV rows from verified bytes; a malformed cell is recorded as a mismatch and left as text, never coerced."""
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8'), newline=''))
    header, raw, rows = list(reader.fieldnames or []), list(reader), []
    for number, item in enumerate(raw, start=2):
        typed = {}
        for field, text in item.items():
            kind = columns.get(field) if isinstance(field, str) else None
            if kind is None or not isinstance(text, str):
                typed[field] = text
                continue
            try:
                typed[field] = parse_cell(text, kind)
            except AuditError as error:
                mismatches.add(where, 'malformed_cell', [number], field, text, str(error))
                typed[field] = text
        rows.append(typed)
    return header, rows


def compare_rows(where, actual, expected, columns, keys, mismatches):
    """Key-matched comparison: floats under the tolerance (differences tracked per field), nulls and all others typed-exact."""
    stats = {f: FloatStats() for f, kind in columns.items() if kind.startswith('float')}
    exact = nulls = 0
    index, order = {}, []
    expected_keys = [tuple(r[k] for k in keys) for r in expected]
    wanted = set(expected_keys)
    for row in actual:
        try:
            k = tuple(row[c] for c in keys)
            hash(k)
        except (KeyError, TypeError):
            mismatches.add(where, 'row_without_identity')
            continue
        order.append(k)
        if k in index:
            mismatches.add(where, 'duplicate_row', k)
        elif k not in wanted:
            mismatches.add(where, 'unknown_row', k)
        else:
            index[k] = row
    for row, k in zip(expected, expected_keys):
        got = index.get(k)
        if got is None:
            mismatches.add(where, 'missing_row', k)
            continue
        if set(got) != set(columns):
            mismatches.add(where, 'field_population', k, None, sorted(map(str, got)), list(columns))
        for field, kind in columns.items():
            v, x = row[field], got.get(field, MISSING)
            if kind.startswith('float') and v is not None:
                ok = type(x) is float and math.isfinite(x) and stats[field].add(x, v)
            elif kind == 'float?':
                nulls += 1
                ok = x is None
            else:
                exact += 1
                ok = type(x) is type(v) and x == v
            if not ok:
                mismatches.add(where, 'value', k, field, x, v)
    total = FloatStats()
    for s in stats.values():
        total.merge(s)
    values = FloatStats()
    for f, s in stats.items():
        if f != RESIDUAL:
            values.merge(s)
    return dict(rows_expected=len(expected), rows_found=len(actual), rows_matched=len(index), row_order_identical=order == expected_keys,
                float_values_checked=total.checked, float_values_bit_identical=total.identical,
                float_values_nonidentical_within_tolerance=total.noise, float_values_outside_tolerance=total.outside,
                null_values_checked=nulls, exact_values_checked=exact,
                maximum_absolute_difference_per_field={f: s.max_abs for f, s in stats.items()},
                maximum_relative_difference_per_field={f: s.max_rel for f, s in stats.items()},
                nonidentical_within_tolerance_per_field={f: s.noise for f, s in stats.items() if s.noise},
                maximum_absolute_difference=total.max_abs, maximum_relative_difference=total.max_rel,
                value_fields_excluding_residual=values.report(), residual_field=stats[RESIDUAL].report())


class TreeStats:
    """Numeric bookkeeping of a recursive comparison: per (section, statistic) pattern and the largest differences."""
    def __init__(self):
        self.floats, self.exact, self.patterns, self.largest = FloatStats(), 0, {}, []

    def add_float(self, path, x, v):
        names = [str(p) for p in path]
        pattern = names[0]+('.'+names[1] if names[0] == 'identity_checks' and len(names) > 1 else '')+':'+names[-1] if names else '<root>'
        self.patterns.setdefault(pattern, FloatStats()).add(x, v)
        ok = self.floats.add(x, v)
        if x != v or bits(x) != bits(v):
            self.largest = sorted(self.largest+[(abs(x-v), '.'.join(names))], key=lambda t: -t[0])[:10]
        return ok

    def report(self):
        return dict(float_values=self.floats.report(), exact_values_checked=self.exact,
                    per_pattern={k: s.report() for k, s in sorted(self.patterns.items())},
                    largest_differences=[dict(path=p, absolute_difference=d) for d, p in self.largest])


def compare_tree(where, actual, expected, mismatches, stats, path=()):
    """Typed recursive comparison: identical dict keys and list lengths, exact non-floats, floats under the tolerance."""
    name = '.'.join(map(str, path)) or '<root>'
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            mismatches.add(where, 'type', None, name, type(actual).__name__, 'dict')
            return
        if set(actual) != set(expected):
            mismatches.add(where, 'keys', None, name, sorted(map(str, set(actual)-set(expected))), sorted(map(str, set(expected)-set(actual))))
        for key, value in expected.items():
            if key in actual:
                compare_tree(where, actual[key], value, mismatches, stats, path+(key,))
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            mismatches.add(where, 'list', None, name, actual, expected)
            return
        for i, (x, v) in enumerate(zip(actual, expected)):
            compare_tree(where, x, v, mismatches, stats, path+(i,))
        return
    if type(expected) is float:
        ok = type(actual) is float and math.isfinite(actual) and stats.add_float(path, actual, expected)
    else:
        stats.exact += 1
        ok = (actual is None and expected is None) or (type(actual) is type(expected) and actual == expected)
    if not ok:
        mismatches.add(where, 'value', None, name, actual, expected)


def csv_bytes(rows, columns):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: '' if row[k] is None else row[k] for k in columns})
    return buffer.getvalue().encode('utf-8')


# ---------------------------------------------------------------- ARTIFICIAL self-tests (never evidence)
def artificial_layout():
    """ARTIFICIAL 64-unit world: 4 contiguous strata of 8 en/de pairs; Z and R expose one member per pair (different
    patterns), Z_complement = 1 - Z, L exposes 2 units of distinct pairs per stratum, C nothing."""
    members = {k: list(range(16*k, 16*k+16)) for k in range(STRATA)}
    z = [1 if u % 2 == (u//2) % 2 else 0 for u in range(UNITS)]
    masks = dict(C=[0]*UNITS, Z=z, Z_complement=[1-x for x in z], R=[1 if u % 2 == (u//4) % 2 else 0 for u in range(UNITS)],
                 L=[1 if u % 16 in (0, 5) else 0 for u in range(UNITS)])
    return members, masks, dict(C=0.0, Z=0.5, Z_complement=0.5, R=0.5, L=0.125)


def effect_losses(masks, effects, base=1.0, overrides=None):
    """Y(0) = Y^F = base; every treated policy adds effects[period][z_i] to each unit (exact binary fractions)."""
    losses = {m: [[base]*UNITS for _ in PERIODS] for m in MODELS}
    for p in TREATED:
        e = (overrides or {}).get(p, effects)
        losses[p] = [[base+e[t][masks[p][i]] for i in range(UNITS)] for t in range(len(PERIODS))]
    return losses


def wavy_losses():
    """Deterministic irregular positive losses with a nonzero background Y(0) - Y^F (self-tests only)."""
    return {m: [[1.0+0.25*math.sin(1.7*i+2.3*t+0.9*n)+0.125*math.cos(0.31*i*t+n) for i in range(UNITS)] for t in range(len(PERIODS))]
            for n, m in enumerate(MODELS)}


KNOWN_EFFECTS = [{1: -0.25, 0: -0.0625}, {1: -0.125, 0: -0.03125}, {1: 0.0, 0: 0.0}]


def artificial_population(masks, members, saturation):
    """Eight ARTIFICIAL worlds: world 8 has tau = 0 for every policy; L has a weaker cross-unit spillover."""
    records, pairs = [], []
    for w in range(1, WORLD_COUNT+1):
        pre = {1: -0.25 if w < WORLD_COUNT else 0.0, 0: -0.0625}
        effects = [pre]+KNOWN_EFFECTS[1:]
        losses = effect_losses(masks, effects, overrides={'L': [{1: pre[1], 0: -0.03125}]+KNOWN_EFFECTS[1:]})
        r, p = rebuild_world(w, {metric: losses for metric in METRICS}, masks, members, saturation)
        records += r
        pairs += p
    return records, pairs


def fixtures():
    """Self-tests of the independent arithmetic and comparison on ARTIFICIAL data; returns named booleans or raises."""
    members, masks, saturation = artificial_layout()
    records, pairs = rebuild_world(1, {metric: effect_losses(masks, KNOWN_EFFECTS) for metric in METRICS}, masks, members, saturation)
    z = next(r for r in records if (r['policy'], r['metric'], r['scope']) == ('Z', 'scaled_mae', 'overall'))
    want = dict(tau=-0.25, sigma_X=-0.0625, sigma_T_near=-0.125, sigma_XT_near=-0.03125, sigma_T_far=0.0, sigma_XT_far=0.0, DE=-0.1875,
                I=-0.15625, Ghat=-0.1875, bG=0.0, That_near=-0.125, bT_near=0.0, Theta_near=-0.09375, bTheta_near=0.0, That_far=-0.25,
                Theta_far=-0.1875, lambda_X=0.25, lambda_T_near=0.5, lambda_XT_near=0.125, lambda_T_far=0.0, captured_G=0.75,
                captured_T_near=0.5, captured_Theta_near=0.375, captured_T_far=1.0, captured_Theta_far=0.75, max_identity_residual=0.0)
    require(all(z[k] == v for k, v in want.items()), 'Known-effect fixture failed')
    low = next(r for r in records if (r['policy'], r['metric'], r['scope']) == ('L', 'mae', 'stratum_2'))
    require((low['tau'], low['sigma_X'], low['I'], low['saturation']) == (-0.25, -0.0625, -0.0859375, 0.125), 'Saturation 1/8 fixture failed')
    mask = [0]*UNITS
    for i in (0, 16, 17, 18, 32, 33, 48, 49):
        mask[i] = 1
    values = [0.0]*UNITS
    values[0] = 1.0
    require(group_mean(values, mask, members, 'overall', 1) == 0.25 and group_mean(values, mask, members, 'stratum_0', 1) == 1.0
            and mean(values[i] for i in range(UNITS) if mask[i]) == 0.125, 'Fixed stratum weight fixture failed')
    median = [[[3.0]*HORIZON for _ in range(UNITS)] for _ in PERIODS]
    target = [[[1.0]*8+[5.0]*8 for _ in range(UNITS)] for _ in PERIODS]
    losses = unit_losses(median, target, [4.0 if u % 2 == 0 else 1.0 for u in range(UNITS)])
    require(all(x == 2.0 for row in losses['mae'] for x in row) and losses['scaled_mae'][0][:2] == [0.5, 2.0]
            and scope_mean(losses['scaled_mae'][0], members, 'overall') == 1.25, 'Unit MAE / per-unit scale fixture failed')
    records, pairs = rebuild_world(2, {metric: wavy_losses() for metric in METRICS}, masks, members, saturation)
    complement = [p for p in pairs if p['pair'] == 'complement']
    require(all(p['bG_sum'] == 0.0 and all(p['bTheta_sum_'+n] == 0.0 for n, _ in POSTS) for p in complement)
            and any(p['bG_sum'] != 0.0 for p in pairs if p['pair'] == 'random') and any(r['bG'] != 0.0 for r in records),
            'Complement background cancellation fixture failed')
    require(max(r[RESIDUAL] for r in records+pairs) <= IDENTITY_TOLERANCE
            and all(abs(p['bT_sum_'+n]-2*p['delta_trend_'+n]) <= 1e-14 for p in complement for n, _ in POSTS)
            and all(p[RESIDUAL] == 0.0 for p in pairs if p['pair'] == 'random'), 'Framework identity fixture failed')
    zero, _ = rebuild_world(3, {metric: effect_losses(masks, [{1: 0.0, 0: -0.0625}]+KNOWN_EFFECTS[1:]) for metric in METRICS},
                            masks, members, saturation)
    require(all(r['lambda_'+n] is None for r in zero for n, _ in LAMBDAS) and all(r['captured_'+n] is None for r in zero for n, _ in CAPTURED),
            'Null ratio fixture failed')
    d = describe([1e16, 1.0, -1e16, None])
    require(d == dict(n=4, n_defined=3, mean=1/3, median=1.0, min=-1e16, max=1e16) and describe([4.0, 1.0, 3.0, 2.0])['median'] == 2.5
            and describe([None])['mean'] is None, 'describe() fixture failed')
    records, pairs = artificial_population(masks, members, saturation)
    s = summarize(records, pairs)
    lam = s['lambdas']['scaled_mae']['overall']['by_group']
    sat = s['saturation']['mae']['stratum_1']['X']
    cap = s['captured_shares']['scaled_mae']['overall']
    require(lam['Z']['X']['ratio_of_means'] == -0.0625/(-1.75/8) and lam['Z']['X']['per_record']['n'] == 8
            and lam['Z']['X']['per_record']['n_defined'] == 7 and lam['saturation_half_pooled']['X']['per_record']['n'] == 24,
            'Ratio-of-means fixture failed')
    require(sat['L_minus_half_per_world']['n_defined'] == 7 and sat['L_minus_half_per_world']['mean'] == -0.125
            and sat['L_ratio_of_means'] == -0.03125/(-1.75/8), 'Saturation comparison fixture failed')
    require(cap['single']['Z']['G']['sign_flips'] == 1 and cap['single']['Z']['G']['share']['n_defined'] == 7
            and cap['pairs']['complement']['G']['sign_flips'] == 1, 'Sign-flip fixture failed')
    require(s['identity_checks']['random_pair_bG_sum']['n'] == 80 and s['identity_checks']['complement_bT_sum']['n'] == 160
            and s['identity_checks']['complement_max_abs_bG_sum'] == 0.0, 'Pooled identity-check population fixture failed')
    context = [[float(t) for t in range(CONTEXT)]]
    require(float32(mean(abs(context[0][t]-context[0][t-LAG]) for t in range(LAG, CONTEXT))) == 7.0 and float32(0.1) != 0.1
            and float32(0.5) == 0.5, 'Lag-7 scale / float32 rounding fixture failed')
    spec = TABLES['pairs']
    mismatches = Mismatches()
    noisy = [dict(p, delta_trend_near=math.nextafter(p['delta_trend_near'], math.inf)) for p in pairs]
    report = compare_rows('fixture', noisy, pairs, spec['columns'], spec['keys'], mismatches)
    require(mismatches.count == 0 and report['float_values_nonidentical_within_tolerance'] == len(pairs)
            and report['maximum_absolute_difference_per_field']['delta_trend_near'] > 0, 'Last-bit noise fixture failed')
    noisy[3] = dict(noisy[3], Ghat_pair=noisy[3]['Ghat_pair']+1e-9)
    compare_rows('fixture', noisy, pairs, spec['columns'], spec['keys'], mismatches)
    require(mismatches.count == 1 and mismatches.items[0]['field'] == 'Ghat_pair', 'Perturbation fixture failed')
    return dict(known_effects_exact=True, saturation_one_eighth_inflation=True, fixed_equal_stratum_weights=True,
                per_unit_scale_before_averaging=True, complement_background_cancels_exactly=True, framework_identities_hold=True,
                null_ratios_when_tau_zero=True, describe_statistics=True, ratio_of_means_and_pooled_half_group=True,
                saturation_per_world_contrast=True, sign_flips_counted=True, pooled_identity_check_population=True,
                lag7_scale_and_float32_rounding=True, last_bit_noise_measured_not_failed=True, perturbation_detected=True)


# ---------------------------------------------------------------- provenance and frozen inputs
class Frozen:
    """Frozen inputs read once and verified against every available provenance record before use."""
    def __init__(self, root):
        self.root, self.records = root, {}

    def payload(self, name, expected):
        payload, observed = read_once(safe(self.root, name), expected)
        self.records[name] = dict(observed, provenance_records_matched=len(expected))
        return payload

    def check(self, name, expected):
        self.payload(name, expected)


def tree_files(directory):
    out = {}
    for path in sorted(Path(directory).rglob('*')):
        require(not path.is_symlink(), 'Symbolic link in a delivery: '+str(path))
        if path.is_file():
            out[path.relative_to(directory).as_posix()] = path
    return out


def compare_copy(delivered, copy, files):
    """The analyzed run-id-named copy is byte-identical to the audited delivery and complete against its backup manifest."""
    a, b = tree_files(delivered), tree_files(copy)
    require(set(a) == set(b), 'Analyzed copy and audited delivery list different files')
    total = 0
    for name in sorted(b):
        observed = record(b[name])
        require(observed == record(a[name]), 'Analyzed copy differs from the audited delivery: '+name)
        if name != 'backup_manifest.json':
            require(name in files and matches(observed, files[name]), 'File not described by the backup manifest: '+name)
        total += observed['bytes']
    listed = {name for name in files if not name.endswith('.safetensors')}
    require(listed == set(b)-{'backup_manifest.json'}, 'Backup manifest non-weight inventory differs from the copy')
    return dict(files=len(b), bytes=total, byte_identical_to_audited_delivery=True, non_weight_backup_entries_verified=len(listed))


def load_worker(root, w):
    """Passed integrity audit, its frozen config, the analyzed copy (identical to the audited delivery) and the unscored batch."""
    audit, audit_record = load_json(safe(root, WORKER_AUDITS[w]))
    require(audit.get('schema') == AUDIT_SCHEMA and audit.get('worker_id') == w, f'Wrong worker {w} integrity audit')
    contract = audit.get('field_contract') or {}
    require(set(TRUE_FIELDS) <= set(contract.get('required_true_fields', ())), f'Worker {w} audit field contract is weaker than expected')
    for field in contract['required_true_fields']:
        require(audit.get(field) is True, f'Worker {w} integrity prerequisite not true: {field}')
    for field in contract.get('required_identity_fields', ()):
        require(field in audit, f'Worker {w} audit identity field missing: {field}')
    for field in contract.get('required_payload_records', ()):
        require(isinstance(audit.get(field), dict) and {'bytes', 'sha256'} <= set(audit[field]), f'Worker {w} audit payload record missing: {field}')
    for field, value in (contract.get('required_per_worker_counts') or {}).items():
        require(audit.get(field) == value, f'Worker {w} audit count differs: {field}')
    require(str(audit.get('status', '')).startswith('passed') and audit.get('failure_count') == 0 and audit.get('failures') == [],
            f'Worker {w} integrity audit not passed')
    config, config_record = load_json(safe(root, CONFIGS[w]))
    require(audit['execution_config_sha256'] == config_record['sha256'], f'Worker {w} audited config differs')
    require(config['worker_id'] == w and config['experiment_id'] == EXPERIMENT, f'Worker {w} config identity differs')
    run_id = audit['run_id']
    require(isinstance(run_id, str) and run_id.startswith(config['run_prefix']) and len(run_id) > len(config['run_prefix']),
            f'Worker {w} run identity differs')
    delivered, copy = safe(root, audit['inputs']['results']), safe(root, RUN_COPIES+'/'+run_id)
    require(delivered.is_dir() and copy.is_dir() and delivered != copy, f'Worker {w} audited delivery or analyzed copy missing')
    payload, backup_record = read_once(safe(copy, 'backup_manifest.json'), [audit['backup_manifest']])
    backup = json.loads(payload)
    files = backup['files']
    copy_check = compare_copy(delivered, copy, files)
    payload, batch_record = read_once(safe(copy, 'scientific/batch_result.json'),
                                      [audit['scientific_batch_result'], files['scientific/batch_result.json']])
    batch = json.loads(payload)
    require(backup['run_id'] == batch['batch_run_id'] == run_id == copy.name and backup['worker_id'] == w, f'Worker {w} run binding differs')
    require(backup.get('execution_complete') is True and backup.get('final_full_readback_passed') is True
            and backup.get('effect_metrics_computed') is False, f'Worker {w} backup not complete/unscored')
    require(batch['status'] == 'passed' and batch['worker_id'] == w and batch['effect_metrics_computed'] is False
            and batch['comparison_metrics_computed'] is False and batch['execution_config_sha256'] == config_record['sha256']
            and batch['runner_sha256'] == audit['runner_sha256'] and batch['aggregator_sha256'] == audit['worker_aggregator_sha256']
            and batch['batch_gpu_name'] == audit['bound_gpu_name'], f'Worker {w} batch not passed/unscored or bound differently')
    require([r['world_key'] for r in batch['worlds']] == list(config['world_order']) == [c['world_key'] for c in config['worlds']],
            f'Worker {w} world order differs')
    weights = {name: item for name, item in files.items() if name.endswith('.safetensors')}
    require(len(weights) == audit['remote_weight_files'] and sum(item['bytes'] for item in weights.values()) == audit['remote_weight_bytes'],
            f'Worker {w} weight inventory differs from its integrity audit')
    return dict(worker=w, audit=audit, audit_record=audit_record, config=config, config_record=config_record, run_id=run_id,
                delivered=delivered, copy=copy, copy_check=copy_check, backup=backup, backup_record=backup_record, batch=batch,
                batch_record=batch_record, gpu=batch['batch_gpu_name'], weights=len(weights),
                local_weights=sorted(name for name in weights if (copy/name).exists()))


def bind_design(design, configs):
    """The constants of this audit must be the frozen design and both frozen analysis/evaluation contracts."""
    e = design['evaluation']
    require(tuple(e['models']) == MODELS and tuple(e['periods']) == PERIODS and (e['units'], e['horizon'], e['context']) == (UNITS, HORIZON, CONTEXT),
            'Design evaluation axes differ')
    require(tuple(design['policies']) == POLICIES, 'Design policy roster differs')
    saturation = {p: design['policies'][p]['saturation'] for p in POLICIES}
    require(saturation['C'] == 0.0 and {p for p in TREATED if saturation[p] == 0.5} == set(HALF) and 0 < saturation['L'] < 0.5,
            'Design saturations differ from the audited grouping')
    w = design['worlds']
    require(w['count'] == WORLD_COUNT and 2*w['pairs_per_world'] == UNITS and 2*STRATA*w['pairs_per_stratum_per_world'] == UNITS,
            'Design world layout differs')
    for c in configs.values():
        a, ev = c['analysis'], c['evaluation']
        require(tuple(a['scopes']) == SCOPES and a['primary_metric'] == PRIMARY_METRIC and a['secondary_metric'] == METRICS[1]
                and a['independent_unit'] == 'world' and a['worlds'] == WORLD_COUNT and a['p_values'] is False
                and a['confidence_intervals'] is False and a['preregistered'] == design['analysis_preregistered'], 'Analysis contract differs')
        require({k: tuple(v) for k, v in a['pairs'].items()} == {k: (f, s) for k, f, s in PAIRS}, 'Pair definitions differ')
        require(tuple(ev['period_order']) == PERIODS and tuple(ev['models']) == MODELS
                and ev['expected_prediction_shape'] == [len(PERIODS), UNITS, HORIZON] and ev['native_dtype'] == 'float32'
                and ev['fixed_scale'] == FIXED_SCALE and tuple(ev['metrics']) == METRICS and ev['primary_metric'] == PRIMARY_METRIC
                and ev['saved_prediction_fields'] == ['median'] and ev['strata'] == list(range(STRATA)) and ev['quantile'] == 0.5
                and ev['prediction_length'] == HORIZON and ev['context_length'] == CONTEXT, 'Evaluation contract differs')
        require(c['saturation'] == saturation and tuple(c['policies']) == POLICIES and tuple(c['models']) == MODELS,
                'Config policy roster or saturation differs')
    require(configs[1]['analysis'] == configs[2]['analysis'] and configs[1]['evaluation'] == configs[2]['evaluation'],
            'Workers carry different analysis/evaluation contracts')
    return saturation


def load_world_inputs(config, cell, manifest, data_dir, release, frozen, saturation, design):
    """Targets, fixed scale, assignments and strata of one world from frozen bytes, with every available cross-check."""
    key, directory = cell['world_key'], cell['dataset_dir']
    require(directory == data_dir+'/'+key and key == f"world_{cell['world']:02d}", 'World dataset directory differs '+key)
    entries = [x for x in manifest['worlds'] if x['world'] == cell['world']]
    require(len(entries) == 1, 'World absent from the data manifest '+key)
    entry = entries[0]

    def payload(name):
        relative = directory+'/'+name
        return frozen.payload(relative, [config['frozen_files'][relative], manifest['files'][key+'/'+name], release['source_files'][relative]])
    arrays = npz(payload('evaluation.npz'), EVALUATION_FIELDS)
    assignment = npz(payload('assignments.npz'), POLICIES)
    meta = json.loads(payload('world_metadata.json'))
    evaluation_sha, assignments_sha = (frozen.records[directory+'/'+n]['sha256'] for n in ('evaluation.npz', 'assignments.npz'))
    require(meta['evaluation_sha256'] == entry['evaluation_sha256'] == evaluation_sha
            and meta['assignments_sha256'] == entry['assignments_sha256'] == assignments_sha, 'World file binding differs '+key)
    require(meta['world'] == cell['world'] and meta['world_key'] == key and meta['training_seed'] == cell['training_seed'] == entry['training_seed']
            and meta['periods'] == list(PERIODS) and meta['windows'] == design['windows'], 'World metadata identity differs '+key)
    targets = [exact_floats(arrays[p+'_target'], (UNITS, HORIZON)) for p in PERIODS]
    scale = exact_floats(arrays[FIXED_SCALE], (UNITS,))
    require(all(s > 0 for s in scale), 'Nonpositive fixed scale '+key)
    context = exact_floats(arrays['pre_context'], (UNITS, CONTEXT))
    lagged = [mean(abs(row[t]-row[t-LAG]) for t in range(LAG, CONTEXT)) for row in context]
    scale_error = max(abs(a-b)/b for a, b in zip(lagged, scale))
    require(scale_error <= SCALE_RELATIVE_TOLERANCE, 'Stored scale is not the lag-7 MAE of the pre context '+key)
    masks = {}
    for p in POLICIES:
        m = assignment[p]
        require(isinstance(m, np.ndarray) and m.shape == (UNITS,) and m.dtype.str == '|i1', 'Invalid assignment array '+key+'/'+p)
        masks[p] = m.tolist()
        require(all(x in (0, 1) for x in masks[p]), 'Nonbinary assignment '+key+'/'+p)
    units = meta['units']
    require(len(units) == UNITS and [u['unit_id'] for u in units] == list(range(UNITS)), 'Unit roster differs '+key)
    members = {k: [i for i, u in enumerate(units) if u['stratum'] == k] for k in range(STRATA)}
    require(sorted(i for k in members for i in members[k]) == list(range(UNITS)) and all(len(v) == UNITS//STRATA for v in members.values()),
            'Similarity strata are not 4 x 16 units '+key)
    pairs = {}
    for i, u in enumerate(units):
        pairs.setdefault(u['pair_id'], []).append(i)
    require(len(pairs) == UNITS//2 and all(len(v) == 2 and units[v[0]]['stratum'] == units[v[1]]['stratum'] for v in pairs.values()),
            'En/de pair layout differs '+key)
    require(not any(masks['C']) and masks['Z_complement'] == [1-x for x in masks['Z']], 'C or complement assignment differs '+key)
    sizes = {}
    for p in POLICIES:
        per = [sum(masks[p][i] for i in members[k]) for k in range(STRATA)]
        require(all(n == saturation[p]*len(members[k]) for k, n in enumerate(per)), 'Per-stratum saturation differs '+key+'/'+p)
        require(meta['policies'][p]['exposed_units'] == [i for i in range(UNITS) if masks[p][i]] and meta['policies'][p]['saturation'] == saturation[p],
                'Metadata exposure differs '+key+'/'+p)
        per_pair = [sum(masks[p][i] for i in v) for v in pairs.values()]
        require(all(n == 1 for n in per_pair) if p in HALF else all(n <= 1 for n in per_pair), 'Pair exposure differs '+key+'/'+p)
        sizes[p] = dict(exposed=per, unexposed=[len(members[k])-n for k, n in enumerate(per)])
    evidence = dict(dataset_dir=directory, target_float32_sha256=sha(b''.join(arrays[p+'_target'].tobytes() for p in PERIODS)),
                    scale_float32_sha256=sha(arrays[FIXED_SCALE].tobytes()), scale_lag7_fsum_max_relative_difference=scale_error,
                    scale_units_equal_to_float32_rounded_lag7_fsum=sum(float32(a) == b for a, b in zip(lagged, scale)),
                    strata_source='world_metadata.json units[].stratum',
                    strata_are_contiguous_16_unit_blocks=all(members[k] == list(range(16*k, 16*k+16)) for k in range(STRATA)),
                    group_sizes_per_stratum=sizes)
    return dict(world=cell['world'], world_key=key, targets=targets, scale=scale, masks=masks, members=members, evidence=evidence)


def load_world_predictions(x, row, cell):
    """One world: completion bound to the batch, then a provenance-checked single read of each of its six predictions."""
    w, files, key = x['worker'], x['backup']['files'], row['world_key']
    for field in ('world_key', 'world', 'world_id', 'worker_id', 'training_seed', 'arm_order'):
        require(row[field] == cell[field], f'Worker world identity differs: {key}/{field}')
    require(row['status'] == 'passed' and row['effect_metrics_computed'] is False and row['batch_run_id'] == x['run_id']
            and row['batch_gpu_name'] == x['gpu'], 'World not passed/unscored or bound to another run '+key)
    require(set(row['prediction_provenance']) == set(row['evaluation_result_files']) == set(MODELS), 'Incomplete fresh model population '+key)
    world = safe(x['copy'], 'scientific/'+key)
    payload, completion_record = read_once(safe(world, 'completion.json'), [files[f'scientific/{key}/completion.json']])
    require(json.loads(payload) == row, 'World completion differs from the worker batch '+key)
    predictions, records, inventory = {}, {}, []
    for m in MODELS:
        item, relative = row['prediction_provenance'][m], f'evaluation/{m}/predictions.npz'
        require(item['path'] == relative and item['source'] == FRESH_SOURCE['F' if m == 'F' else 'policy'], f'Not a fresh block-1 prediction {key}/{m}')
        payload, _ = read_once(safe(world, f'evaluation/{m}/result.json'),
                               [row['evaluation_result_files'][m], files[f'scientific/{key}/evaluation/{m}/result.json']])
        evaluation = json.loads(payload)
        require(evaluation['status'] == 'passed' and evaluation['policy_id'] == m and evaluation['world_key'] == key
                and evaluation['worker_id'] == w and evaluation['effect_metrics_computed'] is False
                and evaluation['model_origin'] == ('frozen_base' if m == 'F' else 'fresh_trained_policy')
                and evaluation['prediction_shape'] == [len(PERIODS), UNITS, HORIZON] and evaluation['native_prediction_dtype'] == 'float32',
                f'Evaluation record differs {key}/{m}')
        payload, observed = read_once(safe(world, relative), [item, files[f'scientific/{key}/{relative}'], evaluation['artifacts']['predictions.npz']])
        predictions[m] = native(npz(payload, ('median',))['median'])
        records[m] = observed
        inventory.append(dict(worker_id=w, world_key=key, model=m, file=observed, native_float32_c_order_sha256=sha(predictions[m]['bits'])))
    return dict(worker=w, world=row['world'], world_key=key, predictions=predictions, records=records, completion=completion_record,
                inventory=inventory)


def analysis_map_ok(analysis_map, summary):
    """Every summary section named by the analyzer analysis_map exists in its summary."""
    if not isinstance(analysis_map, dict) or not isinstance(summary, dict):
        return False
    tokens = [t for v in analysis_map.values() for t in str(v).replace('/', ' ').split() if t.startswith('summary.')]
    return bool(tokens) and all(t.split('.', 1)[1] in summary for t in tokens)


def command_line():
    return 'python3'+(' -B' if sys.flags.dont_write_bytecode else '')+' '+' '.join(sys.argv)


def write_report(result, path):
    """Serialize first (no NaN), then create the file exclusively; an existing file is never replaced."""
    path = Path(path)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    require(not path.exists(), 'Refuse to overwrite existing evidence '+str(path))
    with path.open('x', encoding='utf-8') as handle:
        handle.write(text)
    return record(path)


# ---------------------------------------------------------------- audit
def audit(root=ROOT, write=True, output=None):
    started = now()
    root = Path(root).resolve()
    require('torch' not in sys.modules, 'Model runtime unexpectedly imported')
    output = safe(root, OUTPUT) if output is None else Path(output).resolve()
    if write:
        require(not output.exists(), 'Refuse to overwrite existing evidence '+str(output))
    fixture_report = fixtures()

    workers = {w: load_worker(root, w) for w in WORKERS}
    configs = {w: x['config'] for w, x in workers.items()}
    require(workers[1]['run_id'] != workers[2]['run_id'] and workers[1]['copy'] != workers[2]['copy']
            and all(workers[w]['audit']['peer_run_id'] == workers[3-w]['run_id'] for w in WORKERS), 'Workers are not two distinct cross-checked runs')

    frozen = Frozen(root)
    release, release_record = load_json(safe(root, RELEASE_MANIFEST))
    sources = release['source_files']

    def pinned(name):
        return [c['frozen_files'][name] for c in configs.values()]+[sources[name]]
    require(all(c['design']['path'] == DESIGN and c['amendment']['path'] == AMENDMENT for c in configs.values()), 'Design paths differ')
    design = json.loads(frozen.payload(DESIGN, [c['design'] for c in configs.values()]+pinned(DESIGN)))
    amendment = json.loads(frozen.payload(AMENDMENT, [c['amendment'] for c in configs.values()]+pinned(AMENDMENT)))
    manifest_path = configs[1]['data_manifest']['path']
    require(configs[2]['data_manifest']['path'] == manifest_path, 'Workers use different data manifests')
    manifest = json.loads(frozen.payload(manifest_path, [c['data_manifest'] for c in configs.values()]+pinned(manifest_path)))
    require(amendment['amends_sha256'] == manifest['design_sha256'] == frozen.records[DESIGN]['sha256']
            and manifest['amendment_sha256'] == frozen.records[AMENDMENT]['sha256'], 'Design/amendment/data manifest chain differs')
    for role in ('scorer', 'analyzer'):
        frozen.check(PRODUCTION[role], pinned(PRODUCTION[role]))
    frozen.check(PRODUCTION['aggregator'], pinned(PRODUCTION['aggregator'])+[x['batch']['aggregator_sha256'] for x in workers.values()])
    frozen.check(PRODUCTION['runner'], [sources[PRODUCTION['runner']]]+[x['batch']['runner_sha256'] for x in workers.values()]
                 +[x['audit']['runner_sha256'] for x in workers.values()])
    for w, x in workers.items():
        frozen.check(CONFIGS[w], [sources[CONFIGS[w]], x['config_record'], x['audit']['execution_config_sha256'], x['batch']['execution_config_sha256']])
    bundle = release['bundle']
    frozen.check('dist/'+bundle['file'], [bundle]+[x['audit']['bundle_sha256'] for x in workers.values()])
    saturation = bind_design(design, configs)

    data_dir = Path(manifest_path).parent.as_posix()
    worlds = {}
    for w, x in workers.items():
        for cell in x['config']['worlds']:
            require(cell['world'] not in worlds, 'Duplicate world')
            worlds[cell['world']] = load_world_inputs(x['config'], cell, manifest, data_dir, release, frozen, saturation, design)
    require(sorted(worlds) == list(range(1, WORLD_COUNT+1)), 'All eight worlds are required')
    manifest_cross_checked = sum(1 for name in frozen.records if name.startswith(data_dir+'/') and name[len(data_dir)+1:] in manifest['files'])

    snapshot_started = now()
    blocks, inventory = {}, []
    for w, x in workers.items():
        for row, cell in zip(x['batch']['worlds'], x['config']['worlds']):
            block = load_world_predictions(x, row, cell)
            blocks[block['world']] = block
            inventory += block['inventory']
    require(sorted(blocks) == sorted(worlds) and len(inventory) == WORLD_COUNT*len(MODELS), 'Prediction population differs')

    records, pairs = [], []
    for world in sorted(worlds):
        inputs, block = worlds[world], blocks[world]
        losses = {metric: {} for metric in METRICS}
        for m in MODELS:
            values = unit_losses(block['predictions'][m]['values'], inputs['targets'], inputs['scale'])
            for metric in METRICS:
                losses[metric][m] = values[metric]
        r, p = rebuild_world(world, losses, inputs['masks'], inputs['members'], saturation)
        records += r
        pairs += p
    expected_counts = (WORLD_COUNT*len(TREATED)*len(METRICS)*len(SCOPES), WORLD_COUNT*len(PAIRS)*len(METRICS)*len(SCOPES))
    require((len(records), len(pairs)) == expected_counts, 'Rebuilt population differs')
    summary = summarize(records, pairs)
    complement = [p for p in pairs if p['pair'] == 'complement']
    rebuilt_identities = dict(
        maximum_rebuilt_identity_residual=summary['identity_checks']['max_identity_residual'], tolerance=IDENTITY_TOLERANCE,
        rebuilt_identities_within_tolerance=summary['identity_checks']['max_identity_residual'] <= IDENTITY_TOLERANCE,
        complement_bG_sum_exact_zero=sum(p['bG_sum'] == 0.0 for p in complement),
        complement_bTheta_sum_exact_zero=sum(p['bTheta_sum_'+n] == 0.0 for p in complement for n, _ in POSTS),
        complement_pairs=len(complement), complement_bTheta_sums=len(complement)*len(POSTS),
        records_with_zero_tau=sum(r['tau'] == 0 for r in records), pairs_with_zero_tau_pair=sum(p['tau_pair'] == 0 for p in pairs))
    identities_ok = (rebuilt_identities['rebuilt_identities_within_tolerance']
                     and rebuilt_identities['complement_bG_sum_exact_zero'] == len(complement)
                     and rebuilt_identities['complement_bTheta_sum_exact_zero'] == len(complement)*len(POSTS))

    mismatches = Mismatches()
    scores_dir = safe(root, SCORES)
    payloads = {k: safe(scores_dir, name).read_bytes() for k, name in SCORE_FILES.items()}
    score_records = {k: dict(path=f'{SCORES}/{name}', **record_bytes(payloads[k])) for k, name in SCORE_FILES.items()}
    scores = json.loads(payloads['json'])
    require(isinstance(scores, dict) and scores.get('experiment_id') == EXPERIMENT, 'Analyzer output missing or foreign')
    table_checks = {}
    rebuilt = dict(records=records, pairs=pairs)
    for table, spec in TABLES.items():
        where = SCORE_FILES[table]
        header, rows = read_csv_rows(payloads[table], spec['columns'], mismatches, where)
        if header != list(spec['columns']):
            mismatches.add(where, 'header', None, None, header, list(spec['columns']))
        check = compare_rows(where, rows, rebuilt[table], spec['columns'], spec['keys'], mismatches)
        rebuilt_payload = csv_bytes(rebuilt[table], spec['columns'])
        table_checks[table] = dict(file=score_records[table], header_matches_documented_columns=header == list(spec['columns']),
                                   comparison=check, rebuilt_csv=record_bytes(rebuilt_payload),
                                   rebuilt_csv_byte_identical_to_analyzer_csv=rebuilt_payload == payloads[table])
    summary_stats = TreeStats()
    compare_tree('scores_json:summary', scores.get('summary', MISSING), summary, mismatches, summary_stats)

    deliveries = {str(w): dict(run_id=x['run_id'], batch_gpu_name=x['gpu'], backup_manifest=x['backup_record'],
                               local_weights_verified=len(x['local_weights']), weights_inventoried=x['weights'], deep_reverified=False)
                  for w, x in workers.items()}
    inputs_expected = {blocks[k]['world_key']: dict(worker=blocks[k]['worker'], run_id=workers[blocks[k]['worker']]['run_id'],
                                                    batch_gpu_name=workers[blocks[k]['worker']]['gpu'], completion=blocks[k]['completion'],
                                                    predictions=blocks[k]['records']) for k in sorted(blocks)}
    provenance_expected = dict(
        status=ANALYZER_STATUS, experiment_id=EXPERIMENT, design_sha256=frozen.records[DESIGN]['sha256'],
        amendment_sha256=frozen.records[AMENDMENT]['sha256'], data_manifest_sha256=frozen.records[manifest_path]['sha256'],
        release_bundle=dict(file=bundle['file'], bytes=frozen.records['dist/'+bundle['file']]['bytes'],
                            sha256=frozen.records['dist/'+bundle['file']]['sha256']),
        scorer_sha256=frozen.records[PRODUCTION['scorer']]['sha256'], analyzer_sha256=frozen.records[PRODUCTION['analyzer']]['sha256'],
        deliveries=deliveries, inputs=inputs_expected, record_count=len(records), pair_record_count=len(pairs),
        preregistered_analysis=design['analysis_preregistered'],
        strata=dict(definition=design['similarity']['definition'], upper_bounds=manifest['similarity_stratum_upper_bounds']),
        metrics=dict(primary=PRIMARY_METRIC, secondary=METRICS[1], scale=FIXED_SCALE),
        new_model_execution=False, p_values=None, confidence_intervals=None)
    provenance_stats = TreeStats()
    compare_tree('scores_json', {k: scores.get(k, MISSING) for k in provenance_expected}, provenance_expected, mismatches, provenance_stats)
    if not analysis_map_ok(scores.get('analysis_map'), scores.get('summary')):
        mismatches.add('scores_json', 'analysis_map', None, 'analysis_map', scores.get('analysis_map'), 'existing summary sections')
    stored_rows = sorted(k for k in scores if k in ('records', 'pairs', 'pair_records', 'rows'))
    try:
        audits_done = max(datetime.fromisoformat(x['audit']['created_utc']) for x in workers.values())
        ordered = audits_done < datetime.fromisoformat(scores['created_utc'])
    except (KeyError, TypeError, ValueError):
        ordered = False
    if not ordered:
        mismatches.add('scores_json', 'prerequisite_order', None, 'created_utc', scores.get('created_utc'), 'after both worker integrity audits')
    compared_top = sorted(provenance_expected)+['summary', 'analysis_map', 'created_utc']
    not_compared = sorted(set(scores)-set(compared_top))

    imported = sorted(m for m in PRODUCTION_MODULES if m in sys.modules)
    require(not imported, 'Production module imported: '+', '.join(imported))
    require('torch' not in sys.modules, 'Model runtime unexpectedly imported')
    passed = mismatches.count == 0 and identities_ok and all(v is True for v in fixture_report.values())
    per_field = {t: c['comparison']['maximum_absolute_difference_per_field'] for t, c in table_checks.items()}
    overall = max([c['comparison']['maximum_absolute_difference'] for c in table_checks.values()]
                  + [summary_stats.floats.max_abs, provenance_stats.floats.max_abs])
    script = Path(__file__).resolve()
    result = dict(
        status='passed_independent_block1_arithmetic_rebuild' if passed else 'failed_independent_block1_arithmetic_rebuild',
        audit_passed=passed, created_utc=now(), audit_started_utc=started, prediction_snapshot_started_utc=snapshot_started,
        experiment_id=EXPERIMENT,
        audit_role='Separate arithmetic audit of the frozen block-1 descriptive analysis: independent scalar rebuild of all records, pair records, the summary and the identity checks from native prediction bytes',
        audit_script=dict(path=script.relative_to(root).as_posix() if script.is_relative_to(root) else str(script), **record(script)),
        command=command_line(), working_directory_is_project_root=Path.cwd().resolve() == root,
        runtime=dict(python=platform.python_version(), numpy=np.__version__),
        implementation='Independent scalar Python float arithmetic (math.fsum means, exact abs/min/max, sorted-order medians); NumPy only decodes verified in-memory .npz bytes (np.load, tolist, tobytes); production scorer, analyzer, runner and aggregator never imported',
        production_modules_imported=imported, numerical_validation_tolerance=TOLERANCE,
        prerequisites=dict(
            worker_integrity_audits={str(w): dict(path=WORKER_AUDITS[w], **x['audit_record'], status=x['audit']['status'], run_id=x['run_id'],
                                                  created_utc=x['audit']['created_utc'], failure_count=x['audit']['failure_count'])
                                     for w, x in workers.items()},
            analyzed_copies={str(w): dict(directory=x['copy'].relative_to(root).as_posix(), audited_delivery=x['delivered'].relative_to(root).as_posix(),
                                          **x['copy_check'], backup_manifest=x['backup_record'], scientific_batch_result=x['batch_record'],
                                          execution_config=dict(path=CONFIGS[w], **x['config_record']),
                                          remote_weight_files=x['weights'], local_weight_files_present=len(x['local_weights']))
                             for w, x in workers.items()},
            analyzer_outputs=dict(score_records, created_utc=scores.get('created_utc'), worker_audits_precede_analysis=ordered,
                                  note='The analyzer outputs are not fingerprinted by any other project file; their bytes and SHA-256 are pinned here')),
        frozen_inputs=dict(records=frozen.records, release_manifest=dict(path=RELEASE_MANIFEST, **release_record),
                           verified_against='worker execution config frozen_files and design/amendment/data_manifest records, the data manifest files table, the release manifest source_files and bundle, batch/audit runner, aggregator, config and bundle fingerprints',
                           data_manifest_records_cross_checked=manifest_cross_checked),
        definitions=DEFINITIONS, resolved_ambiguities=RESOLVED_AMBIGUITIES,
        inputs={worlds[k]['world_key']: worlds[k]['evidence'] for k in sorted(worlds)},
        prediction_snapshot=dict(rule='Each payload read once; bytes and SHA-256 equal to the completion prediction_provenance, the backup manifest and the evaluation result artifact record before decoding the same in-memory bytes; the analyzer input records are compared in provenance_checks',
                                 native_arrays=len(inventory), native_scalars=len(inventory)*len(PERIODS)*UNITS*HORIZON, inventory=inventory),
        rebuilt_population=dict(records=len(records), pair_records=len(pairs), worlds=sorted(worlds), metrics=list(METRICS), scopes=list(SCOPES),
                                policies=list(TREATED), pairs={k: [f, s] for k, f, s in PAIRS}),
        rebuilt_identity_checks=rebuilt_identities,
        table_checks=table_checks,
        summary_checks=summary_stats.report(),
        provenance_checks=dict(fields_compared=sorted(provenance_expected), **provenance_stats.report(),
                               analysis_map_sections_exist=analysis_map_ok(scores.get('analysis_map'), scores.get('summary')),
                               top_level_fields_not_compared=not_compared,
                               per_record_rows_stored_in_json=stored_rows,
                               note='created_utc is checked only for order after both worker integrity audits; deep_reverified is expected false because no weight file is present locally'),
        maximum_absolute_difference_per_field=per_field,
        maximum_absolute_difference_summary=summary_stats.floats.max_abs, maximum_absolute_float_difference=overall,
        rebuilt_summary_identity_checks=summary['identity_checks'],
        mismatch_count=mismatches.count, mismatches=mismatches.items, fixture_results=fixture_report,
        models_loaded=False, inference_executed=False, weight_tensors_read=0, new_experiment_prepared_or_started=False,
        scientific_scope='Arithmetic reproduction only: no new inference, statistics, threshold or design change',
        output_path=output.relative_to(root).as_posix() if output.is_relative_to(root) else str(output), written=False)
    if write:
        result['written'] = True
        result['output_record'] = write_report(result, output)
    return result


def brief(result):
    t = result['table_checks']
    return dict(status=result['status'], audit_passed=result['audit_passed'], mismatch_count=result['mismatch_count'],
                tables={n: dict(rows_matched=c['comparison']['rows_matched'], floats=c['comparison']['float_values_checked'],
                                bit_identical=c['comparison']['float_values_bit_identical'],
                                noise_within_tolerance=c['comparison']['float_values_nonidentical_within_tolerance'],
                                nulls=c['comparison']['null_values_checked'], exact=c['comparison']['exact_values_checked'],
                                max_abs_value_fields=c['comparison']['value_fields_excluding_residual']['maximum_absolute_difference'],
                                max_abs_residual_field=c['comparison']['residual_field']['maximum_absolute_difference'],
                                noise_fields=c['comparison']['nonidentical_within_tolerance_per_field'],
                                rebuilt_csv_byte_identical=c['rebuilt_csv_byte_identical_to_analyzer_csv']) for n, c in t.items()},
                summary=dict(result['summary_checks']['float_values'], exact_values=result['summary_checks']['exact_values_checked'],
                             largest=result['summary_checks']['largest_differences'][:5]),
                provenance=dict(fields=len(result['provenance_checks']['fields_compared']),
                                exact_values=result['provenance_checks']['exact_values_checked'],
                                floats=result['provenance_checks']['float_values']['checked']),
                rebuilt_identity_checks=result['rebuilt_identity_checks'],
                maximum_absolute_float_difference=result['maximum_absolute_float_difference'],
                output_path=result['output_path'], written=result['written'], output_record=result.get('output_record'),
                first_mismatches=result['mismatches'][:5])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Independent arithmetic audit of the frozen block-1 descriptive analysis')
    parser.add_argument('--check-only', action='store_true', help='Run the complete audit and print the summary without writing evidence')
    parser.add_argument('--fixtures-only', action='store_true', help='Run only the artificial self-tests')
    parser.add_argument('--root', type=Path, default=ROOT, help='Project root (default: parent of scripts/)')
    parser.add_argument('--output', type=Path, default=None, help='Output JSON (default: '+OUTPUT+' under the root)')
    args = parser.parse_args(argv)
    if args.fixtures_only:
        print(json.dumps(fixtures(), indent=2))
        return 0
    result = audit(args.root, write=not args.check_only, output=args.output)
    print(json.dumps(brief(result), indent=2))
    return 0 if result['audit_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
