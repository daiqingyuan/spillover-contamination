"""Independently reconstruct the complete fresh v02 confirmation batch.

Only standard-library modules and NumPy are imported. No released scorer,
aggregator, runner, model, inference, fitting, resampling, or old prediction
is used. Arithmetic is expressed through unit-level contrast weights rather
than the released scorer's four-cell contrast implementation.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'evidence/colab_confirmation_completed_v02'
RUN_ID = 'confirmation_policy_v02_20261105T025506_399061Z'
DESIGN_SHA = '09489f06a17ac213629cd5f822d531554c7b627bc55a8896280faf69ad670e9d'
EXECUTION_SHA = '0a571eb42c71fe9ca0e40bf01602e6d268a978cd084b1951f5069f819ff79fb3'
DATA_SHA = '60256a321bd757872d29eab002af3b7e4bc70ffe29ed3f21ce216da1bd37d082'
POLICIES = ('E_original', 'E_complement', 'E_random')
MODELS = ('F', 'C') + POLICIES
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
METRICS = ('scaled_mae', 'mae')
CELLS = ('own_pre', 'cross_pre', 'own_post', 'cross_post')
EXPECTED_KEYS = {f'world_{i:02d}' for i in range(1, 9)}
OUTPUT = ROOT / 'evidence/CONFIRMATION_EFFECT_AUDIT_v02.json'
CHECKS = dict(numeric_values=0, boolean_or_identity_values=0,
              maximum_absolute_difference=0.0, maximum_difference_location=None)
INPUTS = {}
SUMMARY_SCOPE = ('Eight prospectively fixed fresh worlds; descriptive finite-policy-reference risks, '
                 'no significance or power claim. Families share trained worlds.')
REFERENCE_SCOPE = ('Each pair has its own finite own-exposed policy-average reference, '
                   'not a shared fixed scalar or isolated direct effect')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(path):
    path = Path(path).absolute()
    require(path.is_file() and path.resolve() == path, 'Missing or redirected input: ' + str(path))
    INPUTS[str(path.relative_to(ROOT))] = digest(path)
    return path


def load(path):
    return json.loads(register(path).read_text())


def npz(path):
    with np.load(register(path), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def verify_record(path, record):
    path = Path(path)
    require(path.stat().st_size == record['bytes'] and digest(path) == record['sha256'],
            'Input bytes differ: ' + str(path))


def near(left, right, location):
    require(not isinstance(right, bool) and isinstance(right, (int, float)), 'Nonnumeric score: ' + location)
    a, b = float(left), float(right)
    require(math.isfinite(a) and math.isfinite(b), 'Nonfinite score: ' + location)
    difference = abs(a-b)
    require(difference <= 2e-12*max(1., abs(a), abs(b)), 'Reconstruction mismatch: ' + location)
    CHECKS['numeric_values'] += 1
    if difference > CHECKS['maximum_absolute_difference']:
        CHECKS['maximum_absolute_difference'] = difference
        CHECKS['maximum_difference_location'] = location


def compare(computed, saved, location):
    if isinstance(computed, dict):
        require(isinstance(saved, dict), 'Expected score object: ' + location)
        for key, value in computed.items():
            require(key in saved, 'Missing score: ' + location + '/' + key)
            compare(value, saved[key], location + '/' + key)
    elif isinstance(computed, list):
        require(isinstance(saved, list) and len(computed) == len(saved), 'Score shape differs: ' + location)
        for i, value in enumerate(computed):
            compare(value, saved[i], location + '/' + str(i))
    elif isinstance(computed, (bool, str)) or computed is None:
        require(type(computed) is type(saved) and computed == saved, 'Identity differs: ' + location)
        CHECKS['boolean_or_identity_values'] += 1
    elif isinstance(computed, (int, float, np.integer, np.floating)):
        near(computed, saved, location)
    else:
        raise TypeError(type(computed))


def cells(array, mask, ids):
    # Equal 16-unit families with 8/8 exposure imply equal-family aggregation
    # is identical to direct 32/32 unit means in the full 64-unit cohort.
    own = ids[mask[ids] == 1]
    cross = ids[mask[ids] == 0]
    require(len(own) == len(cross) == len(ids)//2, 'Unbalanced analysis subset')
    return {f'{label}_{period}': float(array[t, group].mean(dtype=np.float64))
            for t, period in enumerate(('pre', 'post'))
            for label, group in (('own', own), ('cross', cross))}


def weights(mask, ids):
    result = np.zeros((2, 64), dtype=np.float64)
    result[0, ids] = (2*mask[ids].astype(np.float64)-1)/(len(ids)/2)
    result[1, :] = -result[0, :]
    return result


def score(losses, masks, ids):
    ids = np.asarray(ids, dtype=np.int64)
    require(len(ids) in (16, 64), 'Incomplete analysis subset')
    singles = {}
    for policy in POLICIES:
        mask = masks[policy]
        w = weights(mask, ids)
        effect = cells(losses[policy]-losses['C'], mask, ids)
        estimate = float(np.sum(w*(losses[policy]-losses['F']), dtype=np.float64))
        background = float(np.sum(w*(losses['C']-losses['F']), dtype=np.float64))
        remainder = -effect['cross_pre']-effect['own_post']+effect['cross_post']
        bias = estimate-effect['own_pre']
        require(abs(bias-background-remainder) <= 2e-12, 'Single-policy decomposition failed')
        singles[policy] = dict(
            cell_losses={model: cells(losses[model], mask, ids) for model in (policy, 'C', 'F')},
            policy_effect_cells=effect, audit=estimate, own_pre_effect=effect['own_pre'],
            cross_pre_effect=effect['cross_pre'], own_post_effect=effect['own_post'],
            cross_post_effect=effect['cross_post'], theta_C=background, r=remainder,
            audit_minus_own_pre_effect=bias, decomposition_identity_residual=bias-background-remainder)
    pairs = {}
    for method, second in (('complement', 'E_complement'), ('random', 'E_random')):
        first, last = singles['E_original'], singles[second]
        estimate = float(np.mean([first['audit'], last['audit']], dtype=np.float64))
        target = float(np.mean([first['own_pre_effect'], last['own_pre_effect']], dtype=np.float64))
        bias = estimate-target
        background = (first['theta_C']+last['theta_C'])/2
        remainder = (first['r']+last['r'])/2
        cross = (first['cross_pre_effect']+last['cross_pre_effect'])/2
        post = (first['own_post_effect']+last['own_post_effect']-first['cross_post_effect']-last['cross_post_effect'])/2
        require(abs(bias-background-remainder) <= 2e-12 and abs(remainder+cross+post) <= 2e-12,
                'Paired decomposition failed')
        if method == 'complement':
            free = float(np.sum(weights(masks['E_original'], ids)*(losses['E_original']-losses[second]), dtype=np.float64)/2)
            require(abs(background) <= 2e-12 and abs(estimate-free) <= 2e-12, 'Complement cancellation failed')
        mean_square = (first['audit_minus_own_pre_effect']**2+last['audit_minus_own_pre_effect']**2)/2
        jensen = (first['audit_minus_own_pre_effect']-last['audit_minus_own_pre_effect'])**2/4
        require(abs(mean_square-bias**2-jensen) <= 2e-12, 'Averaging identity failed')
        pairs[method] = dict(
            second_policy=second, audit_estimate=estimate, own_exposed_policy_average_effect=target,
            audit_bias=bias, absolute_error=abs(bias), squared_error=bias**2, common_C_component=background,
            mean_r=remainder, cross_pre_policy_average_effect=cross, directed_post_effect=post,
            strict_opposite_point_sign=bool((estimate < 0 < target) or (target < 0 < estimate)),
            either_audit_or_reference_exact_zero=bool(estimate == 0 or target == 0),
            bias_decomposition_identity_residual=bias-background-remainder,
            averaging_identity_not_performance_evidence=dict(
                mean_squared_single_policy_bias=mean_square, squared_pair_bias=bias**2,
                jensen_gap=mean_square-bias**2, quarter_squared_bias_difference=jensen))
    return dict(
        unit_count=len(ids), family_count=len(ids)//16, independent_training_replicates_inferred_from_units=False,
        policies=singles, pairs=pairs, reference_scope=REFERENCE_SCOPE,
        comparison=dict(
            squared_error_difference_complement_minus_random=pairs['complement']['squared_error']-pairs['random']['squared_error'],
            absolute_error_difference_complement_minus_random=pairs['complement']['absolute_error']-pairs['random']['absolute_error'],
            finite_reference_difference_complement_minus_random=pairs['complement']['own_exposed_policy_average_effect']-pairs['random']['own_exposed_policy_average_effect']))


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    require(x.shape == (8,) and np.isfinite(x).all(), 'Exactly eight finite world observations required')
    return dict(n_worlds=8, mean=float(x.mean()), sample_standard_deviation=float(x.std(ddof=1)),
                minimum=float(x.min()), maximum=float(x.max()))


def summarize(records):
    singles = {}
    for policy in POLICIES:
        singles[policy] = {key: describe([r['policies'][policy][key] for r in records]) for key in
            ('audit', 'own_pre_effect', 'cross_pre_effect', 'own_post_effect', 'cross_post_effect',
             'theta_C', 'r', 'audit_minus_own_pre_effect')}
        singles[policy]['cell_losses'] = {model: {cell: describe([r['policies'][policy]['cell_losses'][model][cell] for r in records])
                                               for cell in CELLS} for model in (policy, 'C', 'F')}
        errors = np.array([r['policies'][policy]['audit_minus_own_pre_effect'] for r in records], dtype=np.float64)
        singles[policy].update(mean_absolute_error=float(np.abs(errors).mean()),
                               root_mean_squared_error=float(np.sqrt(np.square(errors).mean())))
    pairs = {}
    for method in ('complement', 'random'):
        parts = [r['pairs'][method] for r in records]
        pairs[method] = {key: describe([p[key] for p in parts]) for key in
            ('audit_estimate', 'own_exposed_policy_average_effect', 'audit_bias', 'common_C_component',
             'mean_r', 'cross_pre_policy_average_effect', 'directed_post_effect')}
        errors = np.array([p['audit_bias'] for p in parts], dtype=np.float64)
        pairs[method].update(mean_absolute_error=float(np.abs(errors).mean()),
                            root_mean_squared_error=float(np.sqrt(np.square(errors).mean())),
                            strict_opposite_point_sign_worlds=sum(p['strict_opposite_point_sign'] for p in parts),
                            either_audit_or_reference_exact_zero_worlds=sum(p['either_audit_or_reference_exact_zero'] for p in parts))
    return dict(policies=singles, pairs=pairs,
                comparison={key: describe([r['comparison'][key] for r in records]) for key in records[0]['comparison']},
                equal_world_weight=True, inference_scope=SUMMARY_SCOPE)


def direction(value):
    require(math.isfinite(value), 'Nonfinite primary statistic')
    if value < 0:
        return 'direction_reproduced_in_frozen_batch'
    if value > 0:
        return 'direction_not_reproduced_in_frozen_batch'
    return 'no_direction_in_frozen_batch'


def self_tests():
    z = np.tile(np.r_[np.zeros(8, dtype=np.int64), np.ones(8, dtype=np.int64)], 4)
    masks = {'E_original': z, 'E_complement': 1-z, 'E_random': np.roll(z, 3)}
    losses = {m: np.ones((2, 64), dtype=np.float64) for m in MODELS}
    null = score(losses, masks, np.arange(64))
    require(all(p['audit_bias'] == 0 and p['either_audit_or_reference_exact_zero']
                and not p['strict_opposite_point_sign'] for p in null['pairs'].values()), 'Null fixture failed')
    for policy in POLICIES:
        losses[policy][0, masks[policy] == 1] -= .125
    direct = score(losses, masks, np.arange(64))
    require(all(p['audit'] == -.125 and p['own_pre_effect'] == -.125 for p in direct['policies'].values()),
            'Direct-only fixture failed')
    for policy in POLICIES:
        losses[policy][1, masks[policy] == 1] -= .125
    persistent = score(losses, masks, np.arange(64))
    require(all(p['audit'] == 0 and p['audit_minus_own_pre_effect'] == .125 for p in persistent['policies'].values()),
            'Persistent-effect fixture failed')
    require(all(p['either_audit_or_reference_exact_zero'] and not p['strict_opposite_point_sign']
                for p in persistent['pairs'].values()), 'Zero sign fixture failed')
    tiny = np.nextafter(np.float64(0), np.float64(1)).item()
    require(direction(-tiny) == 'direction_reproduced_in_frozen_batch' and direction(tiny) == 'direction_not_reproduced_in_frozen_batch'
            and direction(0.) == direction(-0.) == 'no_direction_in_frozen_batch', 'Strict direction fixture failed')
    return ['null', 'direct_only', 'persistent_effect', 'exact_zero_not_opposite', 'strict_float64_direction']


def reconstruct_world(world, run, backup):
    key = world['world_key']
    data = ROOT / world['dataset_dir']
    folder = run / 'scientific' / key
    saved = load(folder / 'result.json')
    completion = load(folder / 'completion.json')
    require(saved['status'] == completion['status'] == 'passed' and saved['batch_run_id'] == completion['batch_run_id'] == RUN_ID,
            'World completion/run identity differs')
    require(saved['world_id'] == completion['world_id'] == world['world_id'] and saved['new_generated_world'] is True
            and saved['old_development_worlds_included'] == 0 and saved['evaluation_model_count'] == 5,
            'World is not the fresh five-model cohort')
    require(saved['batch_gpu_name'] == completion['batch_gpu_name'] == 'NVIDIA A100-SXM4-80GB', 'Actual GPU changed')
    evaluation = npz(data / 'evaluation.npz')
    schedule = load(data / 'C/schedule.json')
    require([u['unit_id'] for u in schedule['units']] == list(range(64)), 'Unit identity/order differs')
    families = np.array([u['family'] for u in schedule['units']])
    require(families.shape == (64,) and all(np.count_nonzero(families == f) == 16 for f in FAMILIES), 'Family balance differs')
    assignment = npz(data / 'assignments.npz')
    require(set(assignment) == {'original_Z', 'E_complement', 'E_random'}, 'Unexpected assignment fields')
    masks = {'E_original': assignment['original_Z'], 'E_complement': assignment['E_complement'], 'E_random': assignment['E_random']}
    require(np.array_equal(masks['E_original'], evaluation['assigned_target'])
            and np.array_equal(masks['E_original'], [u['original_Z'] for u in schedule['units']])
            and np.array_equal(masks['E_complement'], 1-masks['E_original']), 'Exposure identity differs')
    for policy, mask in masks.items():
        require(mask.shape == (64,) and mask.dtype.kind in 'biu' and np.isin(mask, [0, 1]).all()
                and all(mask[families == f].sum() == 8 for f in FAMILIES), 'Invalid balanced mask: ' + policy)
    target = np.stack([evaluation['pre_target'], evaluation['post_target']])
    scale = evaluation['scale_lag7_fixed_pre_context']
    require(target.dtype == np.float32 and target.shape == (2, 64, 16) and np.isfinite(target).all(), 'Invalid native target')
    require(scale.dtype == np.float32 and scale.shape == (64,) and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid native scale')
    # This only verifies frozen construction; scoring still uses the stored scale.
    pre = evaluation['pre_context']
    require(pre.dtype == np.float32 and pre.shape == (64, 128) and np.isfinite(pre).all(), 'Invalid native pre-context')
    require(np.array_equal(np.mean(np.abs(pre[:, 7:]-pre[:, :-7]), axis=1).astype(np.float32), scale), 'Lag-7 scale construction differs')
    losses = {}
    for model in MODELS:
        path = folder / 'evaluation' / model / 'predictions.npz'
        expected_rel = str(path.relative_to(folder))
        provenance = completion['prediction_provenance'][model]
        require(provenance['path'] == expected_rel and provenance['source'] ==
                ('fresh_frozen_base_evaluation' if model == 'F' else 'fresh_audited_policy_training_and_evaluation'),
                'Historical or wrong-model prediction source')
        verify_record(path, provenance)
        verify_record(path, backup['files'][str(path.relative_to(run))])
        archive = npz(path)
        require(set(archive) == {'median'}, 'Unexpected prediction archive fields')
        prediction = archive['median']
        require(prediction.dtype == np.float32 and prediction.shape == (2, 64, 16) and np.isfinite(prediction).all(),
                'Invalid native prediction: ' + key + '/' + model)
        absolute = np.abs(prediction.astype(np.float64)-target.astype(np.float64))
        raw = np.mean(absolute, axis=2, dtype=np.float64)
        losses[model] = {'mae': raw, 'scaled_mae': raw/scale.astype(np.float64)[None, :]}
    computed = dict(world_key=key, overall={}, family_descriptive={f: {} for f in FAMILIES})
    for metric in METRICS:
        current = {model: losses[model][metric] for model in MODELS}
        full = score(current, masks, np.arange(64))
        full['per_unit_losses'] = {model: current[model].tolist() for model in MODELS}
        computed['overall'][metric] = full
        for family in FAMILIES:
            computed['family_descriptive'][family][metric] = score(current, masks, np.flatnonzero(families == family))
    compare(computed, saved, key)
    return computed, saved


def findings(records, summary):
    comp, rand = summary['pairs']['complement'], summary['pairs']['random']
    rms = lambda xs: float(np.sqrt(np.mean(np.square(np.asarray(xs, dtype=np.float64)))))
    selected = lambda predicate: [key for key, r in records if predicate(r)]
    result = dict(
        D=summary['comparison']['squared_error_difference_complement_minus_random']['mean'],
        direction=direction(summary['comparison']['squared_error_difference_complement_minus_random']['mean']),
        complement_rmse=comp['root_mean_squared_error'], random_rmse=rand['root_mean_squared_error'],
        complement_mae=comp['mean_absolute_error'], random_mae=rand['mean_absolute_error'],
        rmse_reduction_fraction_vs_random=(1-comp['root_mean_squared_error']/rand['root_mean_squared_error']
                                           if rand['root_mean_squared_error'] != 0 else None),
        smaller_absolute_error_worlds=selected(lambda r: r['pairs']['complement']['absolute_error'] < r['pairs']['random']['absolute_error']),
        equal_absolute_error_worlds=selected(lambda r: r['pairs']['complement']['absolute_error'] == r['pairs']['random']['absolute_error']),
        larger_absolute_error_worlds=selected(lambda r: r['pairs']['complement']['absolute_error'] > r['pairs']['random']['absolute_error']),
        finite_reference_difference_rms=rms([r['comparison']['finite_reference_difference_complement_minus_random'] for _, r in records]),
        methods={})
    for method in ('complement', 'random'):
        parts = [r['pairs'][method] for _, r in records]
        result['methods'][method] = dict(
            background_rms=rms([p['common_C_component'] for p in parts]),
            remainder_rms=rms([p['mean_r'] for p in parts]),
            cross_pre_rms=rms([p['cross_pre_policy_average_effect'] for p in parts]),
            directed_post_rms=rms([p['directed_post_effect'] for p in parts]),
            strict_opposite_point_sign_worlds=selected(lambda r: r['pairs'][method]['strict_opposite_point_sign']),
            either_audit_or_reference_exact_zero_worlds=selected(lambda r: r['pairs'][method]['either_audit_or_reference_exact_zero']))
    return result


def write_csv(path, rows):
    require(rows, 'No CSV rows')
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(path=str(path.relative_to(ROOT)), rows=len(rows), bytes=path.stat().st_size, sha256=digest(path))


def write_tables(worlds, summaries):
    pair_rows, policy_rows, summary_rows = [], [], []
    for world in worlds:
        for group in ('overall',) + FAMILIES:
            for metric in METRICS:
                r = world['overall'][metric] if group == 'overall' else world['family_descriptive'][group][metric]
                common = dict(world=world['world_key'], group=group, metric=metric)
                for method, pair in r['pairs'].items():
                    pair_rows.append(dict(**common, method=method, **{k: v for k, v in pair.items()
                                          if k != 'averaging_identity_not_performance_evidence'}, **r['comparison']))
                for policy, single in r['policies'].items():
                    flat = {key: value for key, value in single.items() if key not in ('cell_losses', 'policy_effect_cells')}
                    flat.update({f'{model}_{cell}_loss': single['cell_losses'][model][cell]
                                 for model in (policy, 'C', 'F') for cell in CELLS})
                    # Stable column names allow policies to occupy one common table.
                    flat = {key.replace(policy + '_', 'policy_', 1) if key.startswith(policy + '_') else key: value
                            for key, value in flat.items()}
                    policy_rows.append(dict(**common, policy=policy, **flat))
    for group, values in summaries.items():
        for metric, summary in values.items():
            summary_rows.append(dict(group=group, metric=metric,
                D=summary['comparison']['squared_error_difference_complement_minus_random']['mean'],
                direction=direction(summary['comparison']['squared_error_difference_complement_minus_random']['mean']),
                **{method+'_'+key: summary['pairs'][method][key] for method in ('complement', 'random')
                   for key in ('mean_absolute_error', 'root_mean_squared_error', 'strict_opposite_point_sign_worlds', 'either_audit_or_reference_exact_zero_worlds')}))
    return [write_csv(ROOT / 'evidence/CONFIRMATION_EFFECT_PAIRS_v02.csv', pair_rows),
            write_csv(ROOT / 'evidence/CONFIRMATION_EFFECT_POLICIES_v02.csv', policy_rows),
            write_csv(ROOT / 'evidence/CONFIRMATION_EFFECT_SUMMARIES_v02.csv', summary_rows)]


def audit(run):
    tested = self_tests()
    design = load(ROOT / 'protocol/confirmation_design_v01.json')
    execution = load(ROOT / 'protocol/confirmation_execution_v02.json')
    require(digest(ROOT / 'protocol/confirmation_design_v01.json') == DESIGN_SHA
            and digest(ROOT / 'protocol/confirmation_execution_v02.json') == EXECUTION_SHA, 'Frozen protocol changed')
    require(design['world_order'] == execution['world_order'] and set(execution['world_order']) == EXPECTED_KEYS,
            'Frozen world membership/order differs')
    require(execution['analysis']['direction_rule_exact_float64_comparison'] is True
            and execution['analysis']['combine_with_old_development_worlds'] is False, 'Analysis contract differs')
    manifest = load(ROOT / execution['root_data']['path'])
    require(digest(ROOT / execution['root_data']['path']) == DATA_SHA, 'Frozen data manifest changed')
    for relative, record in manifest['files'].items():
        verify_record(ROOT / 'data/controlled/confirmation_policy_v01' / relative, record)
    for relative, record in execution['frozen_files'].items():
        verify_record(ROOT / relative, record)
    backup = load(run / 'backup_manifest.json')
    require(backup['run_id'] == RUN_ID and backup['final_full_readback_passed'] is True, 'Final successful readback absent')
    batch = load(run / 'scientific/batch_result.json')
    require(batch['batch_run_id'] == RUN_ID and batch['status'] == 'passed' and batch['completed_worlds'] == 8
            and batch['new_independent_worlds'] == 8 and batch['old_development_worlds_included'] == 0,
            'Not the completed fresh cohort')
    require(batch['batch_gpu_name'] == 'NVIDIA A100-SXM4-80GB' and batch['world_order'] == execution['world_order'],
            'New hardware or frozen order differs')
    require({p.name for p in (run / 'scientific').iterdir() if p.is_dir()} == EXPECTED_KEYS, 'Extra/missing world')
    definition = {w['world_key']: w for w in design['worlds']}
    require(len(batch['worlds']) == 8 and {w['world_key'] for w in batch['worlds']} == EXPECTED_KEYS, 'Embedded cohort differs')
    worlds = []
    for key in execution['world_order']:
        calculated, saved = reconstruct_world(definition[key], run, backup)
        require(next(w for w in batch['worlds'] if w['world_key'] == key) == saved, 'Embedded world differs: ' + key)
        worlds.append(calculated)
    world_checks = dict(CHECKS)
    overall = {metric: summarize([w['overall'][metric] for w in worlds]) for metric in METRICS}
    family = {f: {metric: summarize([w['family_descriptive'][f][metric] for w in worlds]) for metric in METRICS} for f in FAMILIES}
    compare(overall, batch['overall'], 'batch/overall')
    compare(family, batch['family_descriptive'], 'batch/family_descriptive')
    primary = overall['scaled_mae']['comparison']['squared_error_difference_complement_minus_random']['mean']
    primary_record = dict(metric='scaled_mae', statistic='mean(b_complement^2-b_random^2)', value=primary,
        direction=direction(primary), finite_reference_scope='Each paired method tracks its own realized finite policy-average effect; not MSE for one common marginal target',
        statistical_significance_claimed=False, zero_tolerance=0.0)
    compare(primary_record, batch['primary_comparison'], 'batch/primary_comparison')
    for key in ('confidence_intervals', 'p_values', 'power'):
        require(batch[key] is None and all(w[key] is None for w in batch['worlds']), 'Unplanned inference detected')
    summaries = {'overall': overall, **family}
    detailed_findings = {}
    for group, metrics in summaries.items():
        detailed_findings[group] = {}
        for metric, summary in metrics.items():
            records = [(w['world_key'], w['overall'][metric] if group == 'overall' else w['family_descriptive'][group][metric]) for w in worlds]
            detailed_findings[group][metric] = findings(records, summary)
    tables = write_tables(worlds, summaries)
    return dict(status='passed', created_utc=datetime.now(timezone.utc).isoformat(), run_id=RUN_ID,
        audit_script_sha256=digest(__file__), python=sys.version, numpy_version=np.__version__,
        independent_reimplementation=True, released_scorer_or_aggregator_imported=False,
        new_model_execution=False, all_predictions_from_fresh_same_batch=True,
        worlds=worlds, overall=overall, family_descriptive=family, primary_comparison=primary_record,
        findings=detailed_findings, self_tests_passed=tested, world_value_comparisons=world_checks,
        all_value_comparisons=dict(CHECKS), input_sha256=INPUTS, exact_csv_tables=tables,
        cohort=dict(new_worlds=8, old_worlds_pooled=0, units_per_world=64, fresh_evaluations=40,
                    new_gpu='NVIDIA A100-SXM4-80GB', previous_development_gpu='NVIDIA A100-SXM4-40GB',
                    bitwise_cross_capacity_equivalence_claimed=False),
        scope=dict(equal_world_weight=True, confidence_intervals=None, p_values=None, power=None,
                   population_superiority_claimed=False, original_pretraining_contamination_claimed=False,
                   journal_tier_success_claimed=False, inference_scope=SUMMARY_SCOPE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args()
    if args.self_test_only:
        print(json.dumps({'independent_math_cases_passed': self_tests()}))
        return
    try:
        result = audit(args.run_dir.absolute())
    except Exception as error:
        OUTPUT.write_text(json.dumps(dict(status='failed', created_utc=datetime.now(timezone.utc).isoformat(),
            run_id=RUN_ID, error_type=type(error).__name__, error=str(error), checks=dict(CHECKS),
            input_sha256=INPUTS), indent=2, allow_nan=False) + '\n')
        raise
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], primary=result['primary_comparison'],
                         comparisons=result['all_value_comparisons'], findings=result['findings']['overall']), indent=2))


if __name__ == '__main__':
    main()
