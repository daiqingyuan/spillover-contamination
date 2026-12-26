"""Independent, E/F-only reconstruction of post hoc observable diagnostics.

No project analysis imports, C-valued diagnostic inputs, model execution,
research allocation resampling, confidence intervals, or hypothesis tests.
LOO uses a closed form rather than the primary implementation's deletion loop.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA = '2b017199f7ad75b9806f779197e01268a7a4a48437c596731fc6628dad33e4f2'
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_hashes(entries):
    for relative, expected in entries.items():
        require(digest(ROOT / relative) == expected, 'Changed pinned file: ' + relative)
    return len(entries)


def mean(values):
    return math.fsum(float(value) for value in values) / len(values)


def sample_variance(values):
    center = mean(values)
    return math.fsum((float(value) - center) ** 2 for value in values) / (len(values) - 1)


class Comparisons:
    def __init__(self):
        self.numeric = 0
        self.exact = 0
        self.maximum = 0.0
        self.maximum_path = None

    def scalar(self, actual, expected, path):
        require(math.isfinite(float(actual)) and math.isfinite(float(expected)), 'Nonfinite: ' + path)
        difference = abs(float(actual) - float(expected))
        require(difference <= TOLERANCE, f'Mismatch {path}: {actual} versus {expected}')
        self.numeric += 1
        if difference > self.maximum:
            self.maximum = difference
            self.maximum_path = path

    def tree(self, actual, expected, path=''):
        if isinstance(actual, dict):
            require(isinstance(expected, dict), 'Expected dict: ' + path)
            for key, value in actual.items():
                require(key in expected, 'Missing primary field: ' + path + '/' + key)
                self.tree(value, expected[key], path + '/' + key)
        elif isinstance(actual, list):
            require(isinstance(expected, list) and len(actual) == len(expected), 'List size: ' + path)
            for index, (left, right) in enumerate(zip(actual, expected)):
                self.tree(left, right, path + '/' + str(index))
        elif isinstance(actual, bool) or actual is None or isinstance(actual, str):
            require(actual == expected and type(actual) is type(expected), 'Exact mismatch: ' + path)
            self.exact += 1
        else:
            self.scalar(actual, expected, path)

    def result(self):
        return {
            'numeric_values_checked': self.numeric,
            'exact_values_checked': self.exact,
            'maximum_absolute_difference': self.maximum,
            'maximum_difference_path': self.maximum_path,
            'absolute_tolerance': TOLERANCE,
        }


def diagnose(g_pre, g_post, assignment, family, family_order, checks):
    pre = np.asarray(g_pre, dtype=np.float64)
    post = np.asarray(g_post, dtype=np.float64)
    z = np.asarray(assignment)
    families = np.asarray(family)
    require(pre.shape == post.shape == z.shape == families.shape == (64,), 'Expected 64 units')
    require(np.isfinite(pre).all() and np.isfinite(post).all(), 'Nonfinite gap')
    require(np.isin(z, [0, 1]).all(), 'Nonbinary assignment')
    require(len(family_order) == 4 and set(families) == set(family_order), 'Four families required')
    x = pre - post
    contrasts = {}
    group_means = {}
    pooled_terms = []
    within_terms = []
    between_terms = []
    for name in family_order:
        in_family = families == name
        require(np.count_nonzero(in_family) == 16, 'Family size changed')
        left = x[in_family & (z == 1)]
        right = x[in_family & (z == 0)]
        require(len(left) == len(right) == 8, 'Group balance changed')
        mt, ms = mean(left), mean(right)
        group_means[name] = (mt, ms)
        d = mt - ms
        contrasts[name] = d
        pooled = sample_variance(x[in_family]) / 64.0
        within = (math.fsum((float(v) - mt) ** 2 for v in left)
                  + math.fsum((float(v) - ms) ** 2 for v in right)) / 960.0
        between = d * d / 240.0
        checks.scalar(pooled, within + between, name + '/pool_decomposition')
        pooled_terms.append(pooled)
        within_terms.append(within)
        between_terms.append(between)
    theta = math.fsum(contrasts.values()) / 4.0
    checks.scalar(theta, mean(x[z == 1]) - mean(x[z == 0]), 'theta_global_balance')
    pooled = math.fsum(pooled_terms)
    within = math.fsum(within_terms)
    between = math.fsum(between_terms)
    checks.scalar(pooled, within + between, 'total_pool_decomposition')
    loo = []
    for value, group, name in zip(x, z, families):
        mt, ms = group_means[str(name)]
        change = ((mt - float(value)) if group == 1 else (float(value) - ms)) / 28.0
        loo.append(theta + change)
    return {
        'theta_E': theta,
        'dispersion_squared': pooled,
        'dispersion_score': math.sqrt(pooled),
        'within_group_component': within,
        'between_group_component': between,
        'between_group_share': between / pooled if pooled > 0 else None,
        'family_contrasts': contrasts,
        'unit_x': x.tolist(),
        'g_pre': pre.tolist(),
        'g_post': post.tolist(),
        'assignment': z.tolist(),
        'family': families.tolist(),
        'loo': {
            'values': loo,
            'minimum': min(loo),
            'maximum': max(loo),
            'max_absolute_change': max(abs(value - theta) for value in loo),
            'strict_sign_flip_count': sum((theta < 0 and value > 0) or (theta > 0 and value < 0)
                                          for value in loo),
            'exact_zero_count': sum(value == 0 for value in loo),
            'full_theta_is_zero': theta == 0,
        },
        'zero_crossing_budget': abs(theta),
    }


def artificial_fixture_checks():
    checks = Comparisons()
    family_order = ['a', 'b', 'c', 'd']
    family = np.repeat(family_order, 16)
    z = np.tile([1] * 8 + [0] * 8, 4)
    # A stable mean difference has no LOO influence but nonzero pooled spread.
    stable = diagnose(3.0 * z, np.zeros(64), z, family, family_order, checks)
    checks.scalar(stable['theta_E'], 3.0, 'constant_groups_theta')
    checks.scalar(stable['dispersion_squared'], 9.0 / 60.0, 'constant_groups_dispersion')
    checks.scalar(stable['within_group_component'], 0.0, 'constant_groups_within')
    checks.scalar(stable['loo']['max_absolute_change'], 0.0, 'constant_groups_loo')
    # Deliberately uneven values test every closed-form deletion against direct
    # deletion on this artificial vector only; no research labels are changed.
    x = np.asarray([(index % 11) ** 2 - index / 9 for index in range(64)], dtype=np.float64)
    out = diagnose(x, np.zeros(64), z, family, family_order, checks)
    for drop in range(64):
        keep = np.arange(64) != drop
        contrasts = []
        for name in family_order:
            left = [x[k] for k in range(64) if keep[k] and family[k] == name and z[k] == 1]
            right = [x[k] for k in range(64) if keep[k] and family[k] == name and z[k] == 0]
            contrasts.append(mean(left) - mean(right))
        checks.scalar(out['loo']['values'][drop], mean(contrasts), 'fixture_deletion/' + str(drop))
    shifted = diagnose(x + 100, np.zeros(64), z, family, family_order, checks)
    checks.scalar(shifted['theta_E'], out['theta_E'], 'translation_theta')
    checks.scalar(shifted['dispersion_squared'], out['dispersion_squared'], 'translation_dispersion')
    scaled = diagnose(-2 * x, np.zeros(64), z, family, family_order, checks)
    checks.scalar(scaled['theta_E'], -2 * out['theta_E'], 'scaling_theta')
    checks.scalar(scaled['dispersion_squared'], 4 * out['dispersion_squared'], 'scaling_dispersion')
    zero = diagnose(np.ones(64), np.ones(64), z, family, family_order, checks)
    require(zero['between_group_share'] is None and zero['loo']['full_theta_is_zero'], 'Zero case')
    require(zero['loo']['exact_zero_count'] == 64 and zero['loo']['strict_sign_flip_count'] == 0,
            'Zero classification')
    invalid = x.copy()
    invalid[0] = math.nan
    try:
        diagnose(invalid, np.zeros(64), z, family, family_order, checks)
    except RuntimeError:
        pass
    else:
        raise RuntimeError('Nonfinite input accepted')
    return {'fixtures': ['constant_group_signal', '64_artificial_closed_form_deletions',
                         'translation', 'negative_scaling', 'zero_case', 'nonfinite_rejection'],
            **checks.result()}


def rebuild_world(plan, row, backup, checks):
    key = row['world_key']
    directory = ROOT / row['dataset_dir']
    schedule = read(directory / 'schedule.json')
    manifest = read(directory / 'manifest.json')
    require(manifest['config']['scenario'] == 'balanced_drift', 'Frozen scenario changed')
    with np.load(directory / 'evaluation.npz', allow_pickle=False) as file:
        evaluation = {name: file[name].copy() for name in file.files}
    z = evaluation['assigned_target']
    units = schedule['units']
    require([unit['unit_id'] for unit in units] == list(range(64)), 'Unit order changed')
    require(np.array_equal(z, [unit['assigned_target'] for unit in units]), 'Assignment order changed')
    family = np.asarray([unit['family'] for unit in units])
    scale = evaluation['scale_lag7_fixed_pre_context']
    require(scale.shape == (64,) and scale.dtype == np.float32
            and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid frozen scale')
    require(np.array_equal(scale, np.mean(np.abs(evaluation['pre_context'][:, 7:]
                                                - evaluation['pre_context'][:, :-7]), axis=1).astype(np.float32)),
            'Frozen scale reconstruction mismatch')
    target = np.stack([evaluation['pre_target'], evaluation['post_target']])
    require(target.shape == (2, 64, 16) and target.dtype == np.float32
            and np.isfinite(target).all(), 'Invalid target tensor')
    losses = {}
    for arm in ['E', 'F']:
        relative = 'scientific/' + key + '/evaluation/' + arm + '_predictions.npz'
        path = ROOT / 'evidence/colab_replication_completed_v01' / relative
        require(digest(path) == backup['files'][relative]['sha256'], 'Backup prediction differs')
        with np.load(path, allow_pickle=False) as file:
            require(file.files == ['median'], 'Unexpected prediction fields')
            prediction = file['median'].copy()
        require(prediction.shape == target.shape and prediction.dtype == np.float32
                and np.isfinite(prediction).all(), 'Invalid native prediction tensor')
        # Scalar conversion promotes before subtraction. fsum avoids sharing
        # the primary implementation's vectorized reduction path.
        losses[arm] = np.asarray([
            [math.fsum(abs(float(prediction[t, unit, h]) - float(target[t, unit, h]))
                       for h in range(16)) / 16.0 for unit in range(64)]
            for t in range(2)
        ], dtype=np.float64)
    metrics = {}
    for metric in plan['metrics']:
        divisor = scale.astype(np.float64) if metric == 'scaled_mae' else np.ones(64)
        gap = losses['E'] / divisor[None, :] - losses['F'] / divisor[None, :]
        metrics[metric] = diagnose(gap[0], gap[1], z, family, plan['families'], checks)
    return {'world_key': key, 'metrics': metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'evidence/NO_C_FEASIBILITY_INDEPENDENT_v01.json')
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite independent result')
    plan_path = ROOT / 'protocol/no_c_feasibility_v01.json'
    require(digest(plan_path) == PLAN_SHA, 'Unexpected final diagnostic plan')
    plan = read(plan_path)
    baseline_path = ROOT / 'evidence/NO_C_FEASIBILITY_BASELINE_v01.json'
    baseline = read(baseline_path)
    baseline_count = check_hashes(baseline['sha256'])
    input_count = check_hashes(plan['input_sha256'])
    require((baseline_count, input_count) == (421, 50), 'Pinned input count changed')
    require(plan['diagnostic_prediction_inputs'] == ['E', 'F']
            and plan['C_available_to_diagnostic_function'] is False, 'Diagnostic input scope changed')
    fixtures = artificial_fixture_checks()
    batch = read(ROOT / 'protocol/controlled_replication_v01.json')
    rows = {row['world_key']: row for row in batch['worlds']}
    require(set(rows) == set(plan['world_keys']) and len(rows) == 8, 'Eight worlds required')
    backup = read(ROOT / 'evidence/colab_replication_completed_v01/backup_manifest.json')
    require(backup['run_id'] == plan['source_run_id'] and backup['final_full_readback_passed'],
            'Source run identity/readback changed')
    internal = Comparisons()
    worlds = [rebuild_world(plan, rows[key], backup, internal) for key in plan['world_keys']]
    # Primary diagnostic is opened only after independent reconstruction.
    primary = read(args.primary)
    observed = {world['world_key']: world for world in primary['worlds']}
    require(set(observed) == set(rows), 'Primary world set differs')
    comparison = Comparisons()
    for world in worlds:
        comparison.tree(world, observed[world['world_key']], world['world_key'])
    check_hashes(baseline['sha256'])
    result = {
        'status': 'PASS',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'diagnostic_type': plan['analysis_type'],
        'source_run_id': plan['source_run_id'],
        'posthoc': True,
        'independent_scientific_confirmation': False,
        'config_sha256': PLAN_SHA,
        'input_hashes_verified': input_count,
        'old_baseline_files_verified': baseline_count,
        'baseline_sha256': digest(baseline_path),
        'verifier_sha256': digest(__file__),
        'method': 'Scalar fsum losses and means; pooled central squares; closed-form stratified LOO',
        'fixture_checks': fixtures,
        'internal_checks': internal.result(),
        'primary_comparison': {'path': str(args.primary.resolve()), 'sha256': digest(args.primary),
                               **comparison.result()},
        'execution': {
            'project_analysis_imports': [], 'prediction_arms_loaded': ['E', 'F'],
            'C_prediction_values_loaded': False,
            'prior_result_values_loaded_for_diagnostics': False,
            'baseline_integrity_hashing_may_include_C_files': True,
            'new_models_loaded': False, 'training': False, 'inference': False,
            'new_data_generated': False, 'research_assignments_resampled': False,
            'E_counterfactual_relabeling': False, 'p_values': False, 'confidence_intervals': False,
        },
        'worlds': worlds,
        'interpretation': 'Numerical verification of observed-data diagnostics only. D_E is fixed-output '
            'heterogeneity, not E randomization uncertainty; LOO is evaluation influence, not unlearning. '
            'Zero-crossing budget is an assumption threshold, not an estimated valid error bound.',
    }
    with args.output.open('x') as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ['status', 'input_hashes_verified',
                     'old_baseline_files_verified', 'fixture_checks', 'internal_checks',
                     'primary_comparison']}, indent=2))


if __name__ == '__main__':
    main()
