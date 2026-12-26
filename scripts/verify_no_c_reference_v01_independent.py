"""Second-stage independent reference comparison after E/F-only verification.

Reads the frozen old C-derived reference only in this comparison stage. Does
not change the observable diagnostics, fit a budget, or select an estimator.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA = '2b017199f7ad75b9806f779197e01268a7a4a48437c596731fc6628dad33e4f2'
OUTPUT = ROOT / 'evidence/NO_C_REFERENCE_INDEPENDENT_v01.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_text())


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def sign(value):
    return 1 if value > 0 else (-1 if value < 0 else 0)


class Comparison:
    def __init__(self):
        self.n = 0
        self.exact = 0
        self.differences = []

    def tree(self, independent, primary, path=''):
        if isinstance(independent, dict):
            for key, value in independent.items():
                assert key in primary, path + '/' + key
                self.tree(value, primary[key], path + '/' + key)
        elif isinstance(independent, list):
            assert len(independent) == len(primary), path
            for index, (left, right) in enumerate(zip(independent, primary)):
                self.tree(left, right, path + '/' + str(index))
        elif isinstance(independent, bool) or independent is None or isinstance(independent, str):
            assert type(independent) is type(primary) and independent == primary, path
            self.exact += 1
        else:
            assert math.isfinite(float(independent)) and math.isfinite(float(primary)), path
            difference = abs(float(independent) - float(primary))
            assert difference <= 1e-12, (path, independent, primary)
            self.n += 1
            if difference != 0:
                self.differences.append({'path': path, 'independent': independent,
                                        'primary': primary, 'absolute_difference': difference})

    def result(self):
        return {'numeric_values_checked': self.n, 'exact_values_checked': self.exact,
                'nonzero_float_difference_count': len(self.differences),
                'maximum_absolute_difference': max((d['absolute_difference'] for d in self.differences), default=0),
                'absolute_tolerance': 1e-12, 'all_nonzero_float_differences': self.differences}


def main():
    assert not OUTPUT.exists(), 'Refusing to overwrite second-stage verification'
    assert digest(ROOT / 'protocol/no_c_feasibility_v01.json') == PLAN_SHA
    plan = read('protocol/no_c_feasibility_v01.json')
    independent = read('evidence/NO_C_FEASIBILITY_INDEPENDENT_v01.json')
    assert independent['status'] == 'PASS' and independent['config_sha256'] == PLAN_SHA
    assert digest(ROOT / 'scripts/verify_no_c_feasibility_v01_independent.py') == independent['verifier_sha256']
    observable_path = ROOT / 'evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json'
    assert digest(observable_path) == independent['primary_comparison']['sha256']
    observable = read('evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json')
    obs = {world['world_key']: world for world in independent['worlds']}
    primary_obs = {world['world_key']: world for world in observable['worlds']}
    all_differences = Comparison()
    sign_checks = 0
    sign_extrema = {}
    for key in plan['world_keys']:
        all_differences.tree(obs[key], primary_obs[key], key)
        for metric in plan['metrics']:
            left = obs[key]['metrics'][metric]
            right = primary_obs[key]['metrics'][metric]
            assert sign(left['theta_E']) == sign(right['theta_E'])
            sign_checks += 1
            for a, b in zip(left['loo']['values'], right['loo']['values']):
                assert sign(a) == sign(b), (key, metric, a, b)
                sign_checks += 1
            sign_extrema[key + '/' + metric] = {
                'theta_E': left['theta_E'],
                'minimum_absolute_LOO_value': min(abs(v) for v in left['loo']['values']),
                'strict_LOO_sign_flips': left['loo']['strict_sign_flip_count'],
                'exact_LOO_zeros': left['loo']['exact_zero_count'],
            }
    # The C-derived data are opened only after the independent observable
    # result and its primary byte binding have been checked.
    for name, expected in plan['comparison_stage']['reference_files'].items():
        assert digest(ROOT / name) == expected, name
    refs = {w['world_key']: w for w in read('evidence/REPLICATION_EFFECT_RECOMPUTATION_v01.json')['worlds']}
    controls = {w['world_key']: w for w in read('evidence/ASSIGNMENT_NOISE_DIAGNOSTIC_v01.json')['worlds']}
    internal = Comparison()
    worlds = []
    for key in plan['world_keys']:
        metrics = {}
        for metric in plan['metrics']:
            x = obs[key]['metrics'][metric]
            ref = refs[key]['overall'][metric]
            # Recover the reference from saved cell means instead of copying
            # the primary comparison's target-pre decomposition scalar.
            delta = ref['cell_losses']['E']['target_pre'] - ref['cell_losses']['C']['target_pre']
            internal.tree(delta, ref['decomposition']['paired_training_policy_effects']['target_pre'], key + '/' + metric + '/delta')
            theta = x['theta_E']
            internal.tree(theta, ref['decomposition']['theta_E'], key + '/' + metric + '/theta')
            bias = theta - delta
            internal.tree(bias, ref['decomposition']['audit_minus_target_pre_effect'], key + '/' + metric + '/bias')
            variance_c = controls[key]['metrics'][metric]['conditional_variance']
            scale_c = math.sqrt(variance_c)
            internal.tree(scale_c, controls[key]['metrics'][metric]['conditional_sd'], key + '/' + metric + '/control_scale')
            opposite = sign(theta) * sign(delta) == -1
            metrics[metric] = {
                'theta_E': theta, 'paired_reference_delta': delta, 'audit_deviation_b': bias,
                'dispersion_E': x['dispersion_score'], 'analytic_control_scale_C': scale_c,
                'E_dispersion_squared_over_C_conditional_variance': x['dispersion_squared'] / variance_c if variance_c > 0 else None,
                'absolute_observed_bias_over_E_dispersion': abs(bias) / x['dispersion_score'] if x['dispersion_score'] > 0 else None,
                'E_dispersion_within_component': x['within_group_component'],
                'E_dispersion_between_component': x['between_group_component'],
                'E_dispersion_between_share': x['between_group_share'],
                'loo_minimum': x['loo']['minimum'], 'loo_maximum': x['loo']['maximum'],
                'loo_max_absolute_change': x['loo']['max_absolute_change'],
                'loo_strict_sign_flip_count': x['loo']['strict_sign_flip_count'],
                'loo_exact_zero_count': x['loo']['exact_zero_count'],
                'full_theta_is_zero': x['loo']['full_theta_is_zero'],
                'audit_reference_strict_sign_mismatch': opposite,
                'sign_mismatch_without_LOO_sign_flip': opposite and x['loo']['strict_sign_flip_count'] == 0,
                'assumed_bias_budget_for_zero_crossing': abs(theta),
                'realized_absolute_bias_for_reference_only': abs(bias),
            }
        worlds.append({'world_key': key, 'metrics': metrics})
    aggregate = {}
    for metric in plan['metrics']:
        rows = [w['metrics'][metric] for w in worlds]
        de2 = [obs[w['world_key']]['metrics'][metric]['dispersion_squared'] for w in worlds]
        dc2 = [controls[w['world_key']]['metrics'][metric]['conditional_variance'] for w in worlds]
        ratios = [row['E_dispersion_squared_over_C_conditional_variance'] for row in rows]
        bias_ratios = [row['absolute_observed_bias_over_E_dispersion'] for row in rows]
        assert all(value is not None for value in ratios + bias_ratios)
        aggregate[metric] = {
            'world_count': 8, 'rms_E_dispersion': math.sqrt(mean(de2)),
            'rms_C_conditional_scale': math.sqrt(mean(dc2)),
            'ratio_summed_E_dispersion_squared_to_C_conditional_variance': math.fsum(de2) / math.fsum(dc2),
            'E_over_C_square_ratio_minimum': min(ratios), 'E_over_C_square_ratio_maximum': max(ratios),
            'absolute_observed_bias_over_E_dispersion_minimum': min(bias_ratios),
            'absolute_observed_bias_over_E_dispersion_maximum': max(bias_ratios),
            'total_between_component_share': math.fsum(r['E_dispersion_between_component'] for r in rows) / math.fsum(de2),
            'worlds_with_any_LOO_sign_flip': [w['world_key'] for w in worlds if w['metrics'][metric]['loo_strict_sign_flip_count']],
            'worlds_with_exact_LOO_zero': [w['world_key'] for w in worlds if w['metrics'][metric]['loo_exact_zero_count']],
            'worlds_with_full_theta_zero': [w['world_key'] for w in worlds if w['metrics'][metric]['full_theta_is_zero']],
            'worlds_with_reference_sign_mismatch': [w['world_key'] for w in worlds if w['metrics'][metric]['audit_reference_strict_sign_mismatch']],
            'worlds_with_reference_sign_mismatch_but_no_LOO_flip': [w['world_key'] for w in worlds if w['metrics'][metric]['sign_mismatch_without_LOO_sign_flip']],
            'total_strict_LOO_sign_flips': sum(r['loo_strict_sign_flip_count'] for r in rows),
            'mean_theta_E': mean(r['theta_E'] for r in rows),
            'mean_paired_reference_delta': mean(r['paired_reference_delta'] for r in rows),
            'unchanged_audit_bias_rms': math.sqrt(mean(r['audit_deviation_b'] ** 2 for r in rows)),
        }
    primary_comparison = read('evidence/NO_C_REFERENCE_COMPARISON_v01.json')
    assert primary_comparison['observable_result_sha256'] == digest(observable_path)
    assert primary_comparison['plan_sha256'] == PLAN_SHA
    compare = Comparison()
    compare.tree(worlds, primary_comparison['worlds'], 'worlds')
    compare.tree(aggregate, primary_comparison['aggregate'], 'aggregate')
    baseline = read('evidence/NO_C_FEASIBILITY_BASELINE_v01.json')
    for name, expected in baseline['sha256'].items():
        assert digest(ROOT / name) == expected, name
    record = {
        'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'config_sha256': PLAN_SHA, 'verifier_sha256': digest(__file__),
        'independent_observable_result_sha256': digest(ROOT / 'evidence/NO_C_FEASIBILITY_INDEPENDENT_v01.json'),
        'primary_reference_comparison_sha256': digest(ROOT / 'evidence/NO_C_REFERENCE_COMPARISON_v01.json'),
        'reference_input_sha256': plan['comparison_stage']['reference_files'],
        'prior_baseline_files_verified': len(baseline['sha256']),
        'observable_float_difference_audit': all_differences.result(),
        'strict_sign_checks': {'count': sign_checks, 'all_identical': True,
                               'zero_threshold': 'exact zero only; no epsilon', 'per_world_metric': sign_extrema},
        'internal_reference_checks': internal.result(),
        'reference_comparison_checks': compare.result(),
        'worlds': worlds, 'aggregate': aggregate,
        'interpretation': 'C-derived references used only after E/F diagnostics were fixed and independently rebuilt. '
            'No budget fitting, method selection, inferential guarantee, or correction. LOO stability need not imply reference-sign correctness.',
    }
    with OUTPUT.open('x') as file:
        file.write(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': record['status'], 'reference_numeric_values_checked': compare.n,
                     'reference_exact_values_checked': compare.exact,
                     'reference_maximum_difference': compare.result()['maximum_absolute_difference'],
                     'observable_nonzero_float_differences': len(all_differences.differences),
                     'strict_sign_checks': sign_checks, 'aggregate': aggregate}, indent=2))


if __name__ == '__main__':
    main()
