"""Separate posthoc reference comparison; never fits or changes E/F diagnostics."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN_SHA = '2b017199f7ad75b9806f779197e01268a7a4a48437c596731fc6628dad33e4f2'
OBSERVED_SHA = '8a166608c57377b92410be1064ad6533e664931b78485de9b254692c1be032dd'
OUTPUT = ROOT/'evidence/NO_C_REFERENCE_COMPARISON_v01.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text())


def checked(a, b):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 1e-12:
        raise ValueError('Prior reference value differs')


def calculate():
    assert sha(ROOT/'protocol/no_c_feasibility_v01.json') == PLAN_SHA
    assert sha(ROOT/'evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json') == OBSERVED_SHA
    plan = read('protocol/no_c_feasibility_v01.json')
    observable = read('evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json')
    assert observable['plan_sha256'] == PLAN_SHA and observable['prediction_arms_read'] == ['E', 'F']
    assert not observable['C_predictions_read'] and not observable['oracle_effect_file_read']
    for path, fingerprint in plan['comparison_stage']['reference_files'].items():
        assert sha(ROOT/path) == fingerprint
    # Reference data are opened only after checking the saved observable artifact.
    control = {row['world_key']: row for row in read('evidence/ASSIGNMENT_NOISE_DIAGNOSTIC_v01.json')['worlds']}
    previous = {row['world_key']: row for row in read('evidence/REPLICATION_EFFECT_RECOMPUTATION_v01.json')['worlds']}
    worlds = []
    for world in observable['worlds']:
        key = world['world_key']
        metrics = {}
        for metric, obs in world['metrics'].items():
            ref = previous[key]['overall'][metric]['decomposition']
            theta = obs['theta_E']
            checked(theta, ref['theta_E'])
            delta = ref['paired_training_policy_effects']['target_pre']
            bias = theta-delta
            checked(bias, ref['audit_minus_target_pre_effect'])
            dc = control[key]['metrics'][metric]['conditional_sd']
            de = obs['dispersion_score']
            mismatch = theta*delta < 0
            metrics[metric] = dict(theta_E=theta, paired_reference_delta=delta, audit_deviation_b=bias,
                dispersion_E=de, analytic_control_scale_C=dc,
                E_dispersion_squared_over_C_conditional_variance=(de/dc)**2 if dc > 0 else None,
                absolute_observed_bias_over_E_dispersion=abs(bias)/de if de > 0 else None,
                E_dispersion_within_component=obs['within_group_component'],
                E_dispersion_between_component=obs['between_group_component'],
                E_dispersion_between_share=obs['between_group_share'],
                loo_minimum=obs['loo']['minimum'], loo_maximum=obs['loo']['maximum'],
                loo_max_absolute_change=obs['loo']['max_absolute_change'],
                loo_strict_sign_flip_count=obs['loo']['strict_sign_flip_count'],
                loo_exact_zero_count=obs['loo']['exact_zero_count'],
                full_theta_is_zero=obs['loo']['full_theta_is_zero'],
                audit_reference_strict_sign_mismatch=mismatch,
                sign_mismatch_without_LOO_sign_flip=mismatch and obs['loo']['strict_sign_flip_count'] == 0,
                assumed_bias_budget_for_zero_crossing=obs['zero_crossing_budget'],
                realized_absolute_bias_for_reference_only=abs(bias))
        worlds.append(dict(world_key=key, metrics=metrics))
    assert len(worlds) == 8
    aggregate = {}
    for metric in plan['metrics']:
        rows = [world['metrics'][metric] for world in worlds]
        de2 = [row['dispersion_E']**2 for row in rows]
        dc2 = [row['analytic_control_scale_C']**2 for row in rows]
        ratio = [row['E_dispersion_squared_over_C_conditional_variance'] for row in rows]
        bias_ratio = [row['absolute_observed_bias_over_E_dispersion'] for row in rows]
        assert all(value is not None for value in ratio+bias_ratio)
        aggregate[metric] = dict(world_count=8,
            rms_E_dispersion=math.sqrt(math.fsum(de2)/8),
            rms_C_conditional_scale=math.sqrt(math.fsum(dc2)/8),
            ratio_summed_E_dispersion_squared_to_C_conditional_variance=math.fsum(de2)/math.fsum(dc2),
            E_over_C_square_ratio_minimum=min(ratio), E_over_C_square_ratio_maximum=max(ratio),
            absolute_observed_bias_over_E_dispersion_minimum=min(bias_ratio),
            absolute_observed_bias_over_E_dispersion_maximum=max(bias_ratio),
            total_between_component_share=math.fsum(row['E_dispersion_between_component'] for row in rows)/math.fsum(de2),
            worlds_with_any_LOO_sign_flip=[w['world_key'] for w in worlds if w['metrics'][metric]['loo_strict_sign_flip_count'] > 0],
            worlds_with_exact_LOO_zero=[w['world_key'] for w in worlds if w['metrics'][metric]['loo_exact_zero_count'] > 0],
            worlds_with_full_theta_zero=[w['world_key'] for w in worlds if w['metrics'][metric]['full_theta_is_zero']],
            worlds_with_reference_sign_mismatch=[w['world_key'] for w in worlds if w['metrics'][metric]['audit_reference_strict_sign_mismatch']],
            worlds_with_reference_sign_mismatch_but_no_LOO_flip=[w['world_key'] for w in worlds if w['metrics'][metric]['sign_mismatch_without_LOO_sign_flip']],
            total_strict_LOO_sign_flips=sum(row['loo_strict_sign_flip_count'] for row in rows),
            mean_theta_E=math.fsum(row['theta_E'] for row in rows)/8,
            mean_paired_reference_delta=math.fsum(row['paired_reference_delta'] for row in rows)/8,
            unchanged_audit_bias_rms=math.sqrt(math.fsum(row['audit_deviation_b']**2 for row in rows)/8))
    return dict(status='completed_posthoc_comparison_no_estimator_selected',
        created_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=PLAN_SHA,
        observable_result_sha256=OBSERVED_SHA, script_sha256=sha(__file__),
        reference_input_sha256=plan['comparison_stage']['reference_files'],
        posthoc=True, independent_confirmation=False, learned_parameters=None,
        fitted_bias_budget=None, new_model_execution=False, confidence_intervals=None, p_values=None,
        worlds=worlds, aggregate=aggregate,
        interpretation='All eight worlds compared descriptively after E/F diagnostic output was saved. Earlier results were already known: this is not blinding or held-out validation. No ratio calibrates a standard error, error bound, or correction.')


if __name__ == '__main__':
    if OUTPUT.exists():
        raise RuntimeError('Refusing to overwrite reference comparison')
    result = calculate()
    with OUTPUT.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': result['status'], 'aggregate': result['aggregate']}, indent=2))
