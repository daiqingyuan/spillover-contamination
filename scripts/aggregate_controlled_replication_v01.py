"""Verify all eight fixed worlds and independently recompute saved predictions.

CPU/NumPy only: no model loading, inference, training, resampling or new data.
Incomplete batches fail without publishing a complete-batch estimate.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import math
import numpy as np

import analyze_controlled_pilot_result_v01 as independent
import run_controlled_replication_world_v01 as runtime

ROOT = Path(__file__).resolve().parents[1]
CELLS = independent.CELLS
MODELS = independent.MODELS
METRICS = ('scaled_mae', 'mae')
require = runtime.require


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 1 and len(values) == 8 and np.isfinite(values).all(),
            'World summaries require exactly eight finite values')
    sd = float(np.std(values, ddof=1))
    return dict(n_worlds=8, mean=float(np.mean(values)), sample_standard_deviation=sd,
                minimum=float(np.min(values)), maximum=float(np.max(values)),
                descriptive_mcse=sd / math.sqrt(8))


def summarize_metrics(world_metrics):
    """All weights are per-world, including the descriptive family summaries."""
    require(len(world_metrics) == 8, 'Do not summarize a partial world batch')
    cells = {model: {cell: describe([w['cell_losses'][model][cell] for w in world_metrics])
                     for cell in CELLS} for model in MODELS}
    decompositions = [w['decomposition'] for w in world_metrics]
    names = ('theta_C', 'theta_E', 'target_pre_policy_effect', 'audit_minus_target_pre_effect')
    contrast = {name: describe([w[name] for w in decompositions]) for name in names}
    delta = {cell: describe([w['paired_training_policy_effects'][cell] for w in decompositions])
             for cell in CELLS}
    components = {key: describe([w['deviation_components'][key] for w in decompositions])
                  for key in decompositions[0]['deviation_components']}
    bias = np.array([w['audit_minus_target_pre_effect'] for w in decompositions])
    ref = np.array([w['target_pre_policy_effect'] for w in decompositions])
    audit = np.array([w['theta_E'] for w in decompositions])
    cmean = cells['C']['target_pre']['mean']
    require(cmean > 0, 'Relative improvement denominator is not positive')
    return dict(cell_losses=cells, contrasts=contrast, paired_training_policy_effects=delta,
                deviation_components=components,
                mean_absolute_audit_deviation=float(np.mean(np.abs(bias))),
                root_mean_squared_audit_deviation=float(np.sqrt(np.mean(bias ** 2))),
                target_pre_world_relative_improvement_percent=describe([
                    w['target_pre_relative_improvement_percent'] for w in world_metrics]),
                target_pre_pooled_cell_relative_improvement_percent=
                    100 * (cmean - cells['E']['target_pre']['mean']) / cmean,
                reference_negative_worlds=int(np.count_nonzero(ref < 0)),
                reference_positive_worlds=int(np.count_nonzero(ref > 0)),
                reference_exact_zero_worlds=int(np.count_nonzero(ref == 0)),
                strict_opposite_point_sign_worlds=int(np.count_nonzero(
                    ((ref < 0) & (audit > 0)) | ((ref > 0) & (audit < 0)))),
                either_reference_or_audit_exact_zero_worlds=int(np.count_nonzero((ref == 0) | (audit == 0))))


def recompute_saved_predictions(directory, data_directory):
    """Independent float64 arithmetic, reusing only the earlier independent checker."""
    saved = runtime.read_json(directory / 'evaluation/scores.json')
    require(saved['scoring_dtype'] == 'float64' and saved['confidence_intervals'] is None
            and saved['p_values'] is None, 'Scoring/inference policy changed')
    with np.load(directory / 'evaluation/predictions.npz', allow_pickle=False) as archive:
        require(set(archive.files) == set(MODELS), 'Missing or extra prediction models')
        native = {model: archive[model].copy() for model in MODELS}
    with np.load(data_directory / 'evaluation.npz', allow_pickle=False) as archive:
        ev = {key: archive[key].copy() for key in archive.files}
    schedule = runtime.read_json(data_directory / 'schedule.json')
    assignment = ev['assigned_target']
    families = np.array([unit['family'] for unit in schedule['units']])
    require(np.array_equal(assignment, [u['assigned_target'] for u in schedule['units']])
            and np.array_equal([u['unit_id'] for u in schedule['units']], np.arange(64))
            and len(assignment) == 64 and int(assignment.sum()) == 32,
            'Evaluation assignment or unit identity changed')
    scale = ev['scale_lag7_fixed_pre_context']
    scale_check = np.mean(np.abs(ev['pre_context'][:, 7:] - ev['pre_context'][:, :-7]), axis=1).astype(np.float32)
    require(np.array_equal(scale, scale_check) and np.isfinite(scale).all() and (scale > 0).all(),
            'Fixed pre-context scale changed')
    targets = np.stack([ev['pre_target'], ev['post_target']]).astype(np.float64)
    require(np.isfinite(targets).all(), 'Nonfinite evaluation target')
    losses = {}
    for model in MODELS:
        values = native[model]
        require(values.dtype == np.float32 and values.shape == (2, 64, 16) and np.isfinite(values).all(),
                'Saved native prediction shape/dtype/finiteness changed')
        with np.load(directory / 'evaluation' / (model + '_predictions.npz'), allow_pickle=False) as archive:
            require(set(archive.files) == {'median'} and np.array_equal(archive['median'], values),
                    'Merged and individual predictions differ')
        losses[model] = np.sum(np.abs(values.astype(np.float64) - targets), axis=2, dtype=np.float64) / 16
    by_metric = {'mae': losses, 'scaled_mae': {m: losses[m] / scale.astype(np.float64)[None, :] for m in MODELS}}
    differences = []; overall = {}; stratified = {}
    all_units = np.ones(64, dtype=bool)
    for metric, value in by_metric.items():
        cells = independent.cells_from_losses(value, assignment, all_units)
        derived = independent.derive(cells)
        independent.compare(cells, saved['overall'][metric]['cell_losses'], metric + '/cells', differences)
        independent.compare(derived, saved['overall'][metric]['decomposition'], metric + '/decomp', differences)
        independent.compare({m: value[m].tolist() for m in MODELS},
                            saved['overall'][metric]['per_unit_losses'], metric + '/units', differences)
        require(cells['C']['target_pre'] > 0, 'World relative improvement denominator is not positive')
        overall[metric] = dict(cell_losses=cells, decomposition=derived,
            target_pre_relative_improvement_percent=100*(cells['C']['target_pre']-cells['E']['target_pre'])/cells['C']['target_pre'],
            unit_heterogeneity=independent.summarize_effect_units(value, assignment, families, all_units))
        for family in sorted(set(families)):
            subset = families == family
            fc = independent.cells_from_losses(value, assignment, subset); fd = independent.derive(fc)
            independent.compare(fc, saved['family_descriptive'][family][metric]['cell_losses'], family+'/cells', differences)
            independent.compare(fd, saved['family_descriptive'][family][metric]['decomposition'], family+'/decomp', differences)
            require(fc['C']['target_pre'] > 0, 'Family relative improvement denominator is not positive')
            stratified.setdefault(str(family), {})[metric] = dict(cell_losses=fc, decomposition=fd,
                target_pre_relative_improvement_percent=100*(fc['C']['target_pre']-fc['E']['target_pre'])/fc['C']['target_pre'],
                unit_heterogeneity=independent.summarize_effect_units(value, assignment, families, subset))
    return dict(overall=overall, family_descriptive=stratified, numeric_values_checked=len(differences),
                maximum_absolute_recomputation_difference=max(differences))


def verify_world(results_dir, row):
    directory = results_dir / row['world_key']
    require(directory.is_dir() and directory.resolve() == directory.absolute(), 'Missing/redirected world output')
    config_path = ROOT / row['configuration']; config = runtime.read_json(config_path)
    runtime.validate_config(config); runtime.verify_frozen(config)
    identity = runtime.stage_identity(config_path, config)
    preflight = runtime.verify_preflight(directory, identity)
    result = runtime.read_json(directory / 'result.json')
    require(result['status'] == 'passed' and all(result.get(k) == v for k, v in identity.items()),
            'World result identity/status mismatch')
    require(result['development_only'] and result['independent_worlds'] == 1
            and result['actual_optimizer_updates_per_arm'] == {'C': 96, 'E': 96}
            and result['final_model_weights_saved'] and result['model_predictions_saved']
            and result['effect_metrics_computed'], 'World not fully completed')
    arms = {}
    for arm in ('C', 'E'):
        runtime.verify_record(directory / 'arms' / arm / 'result.json', result['arm_result_files'][arm])
        # Rechecks all payload hashes, complete update chain and actual exposure.
        # This function is NumPy/JSON/hash only, not a model reload.
        arms[arm] = runtime.verify_arm(directory, arm, config, identity)
    first, second = row['arm_order']
    require(datetime.fromisoformat(preflight['created_utc']) <= datetime.fromisoformat(arms[first]['created_utc']),
            'Training preceded verified world preflight')
    require(datetime.fromisoformat(arms[first]['finished_utc']) <= datetime.fromisoformat(arms[second]['created_utc']),
            'Frozen arm execution order differs')
    eval_path = directory / 'evaluation/result.json'
    runtime.verify_record(eval_path, result['evaluation_result'])
    evaluation = runtime.read_json(eval_path)
    require(evaluation['status'] == 'passed' and all(evaluation.get(k) == v for k, v in identity.items()),
            'Evaluation identity/status changed')
    require(datetime.fromisoformat(arms[second]['finished_utc']) <= datetime.fromisoformat(evaluation['created_utc']),
            'Evaluation preceded complete pair')
    require(datetime.fromisoformat(evaluation['finished_utc']) <= datetime.fromisoformat(result['finished_utc']),
            'Whole-world success preceded finished evaluation')
    for name, expected in evaluation['artifacts'].items():
        path = directory / 'evaluation' / name
        require(path.resolve().is_relative_to((directory / 'evaluation').resolve()), 'Evaluation artifact escaped')
        runtime.verify_record(path, expected)
    needed = {'predictions.npz','scores.json','prediction_audit.json'} | {
        model + suffix for model in MODELS for suffix in ('_predictions.npz', '_evaluation_state.json')}
    require(needed <= set(evaluation['artifacts']), 'Evaluation artifact set incomplete')
    audit = runtime.read_json(directory / 'evaluation/prediction_audit.json')
    require(audit['status'] == 'passed' and audit['forward_calls'] == 48 and len(audit['events']) == 48
            and audit['cross_learning'] is False, 'Incomplete/unisolated evaluation forwards')
    with np.load(ROOT / row['dataset_dir'] / 'evaluation.npz', allow_pickle=False) as archive:
        contexts = np.concatenate([archive['pre_context'], archive['post_context']])
    for model_index, model in enumerate(MODELS):
        state = runtime.read_json(directory / 'evaluation' / (model + '_evaluation_state.json'))
        expected_state = runtime.BASE_SHA if model == 'F' else arms[model]['clone_final_state_sha256']
        require(state['state_unchanged'] and state['sha256'] == expected_state
                and state['forward_calls'] == 16 and state['native_quantiles'].count(.5) == 1,
                'Evaluation model state or native median differs')
        for index in range(16):
            event = audit['events'][model_index * 16 + index]; start = 8 * index
            require(event['arm'] == model and event['world_id'] == row['world_id']
                    and event['input_start'] == start and event['input_end_exclusive'] == start+8
                    and event['device'] == 'cuda', 'Prediction event identity/order changed')
            # Record keys are produced by the original forward validator.
            expected = runtime.validate_prediction_batch(dict(context=contexts[start:start+8],
                future_covariates=np.full((8,16), np.nan, dtype=np.float32),
                group_ids=np.arange(8,dtype=np.int64), num_output_patches=1), contexts[start:start+8])
            require(all(event.get(k) == v for k, v in expected.items()), 'Actual evaluation inputs differ')
    computed = recompute_saved_predictions(directory, ROOT / row['dataset_dir'])
    return dict(world_key=row['world_key'], world_id=row['world_id'], data_seed=row['data_seed'],
        training_seed=row['training_seed'], arm_order=row['arm_order'], **computed,
        started_utc=preflight['created_utc'], finished_utc=result['finished_utc'],
        config_sha256=runtime.file_hash(config_path), result_sha256=runtime.file_hash(directory/'result.json'),
        actual_optimizer_updates_per_arm={'C':96,'E':96},
        actual_canonical_windows={a:arms[a]['actual_dose']['canonical_target_pre_window_presentations'] for a in arms})


def verify_world_sequence(worlds, order):
    require([world['world_key'] for world in worlds] == order, 'World result order differs')
    for previous, current in zip(worlds, worlds[1:]):
        require(datetime.fromisoformat(previous['finished_utc']) <= datetime.fromisoformat(current['started_utc']),
                'Actual world timestamps differ from frozen sequential order')


def aggregate(results_dir, batch):
    runtime.validate_batch_config(batch)
    require(results_dir.is_dir(), 'Batch result directory missing')
    rows = {w['world_key']: w for w in batch['worlds']}
    found = {p.name for p in results_dir.iterdir() if p.is_dir()}
    require(found == set(rows), 'All eight exact world directories required; extra/development world forbidden')
    require(all((results_dir / key / 'result.json').is_file() for key in rows), 'Incomplete batch: no aggregate')
    worlds = [verify_world(results_dir, rows[key]) for key in batch['world_order']]
    verify_world_sequence(worlds, batch['world_order'])
    overall = {metric: summarize_metrics([w['overall'][metric] for w in worlds]) for metric in METRICS}
    families = {family: {metric: summarize_metrics([w['family_descriptive'][family][metric] for w in worlds])
                         for metric in METRICS} for family in batch['world_template']['families']}
    result = dict(status='passed', batch_id=batch['batch_id'], world_count=8, completed_worlds=8,
        development_only=True, independent_confirmation=False, created_utc=datetime.now(timezone.utc).isoformat(),
        original_development_world_included=False, equal_world_weight=True,
        batch_config_sha256=runtime.file_hash(ROOT/runtime.BATCH_CONFIG),
        aggregator_sha256=runtime.file_hash(__file__), world_order=batch['world_order'],
        worlds=worlds, overall=overall, family_descriptive=families,
        saved_numeric_values_checked=sum(w['numeric_values_checked'] for w in worlds),
        maximum_absolute_recomputation_difference=max(w['maximum_absolute_recomputation_difference'] for w in worlds),
        confidence_intervals=None, p_values=None, new_model_execution=False,
        uncertainty_scope='Descriptive world SD and SD/sqrt(8), conditional on fixed base/DGP; data and training variability combined; balanced arm order; no CI or power claim.',
        interpretation='Finite exploratory paired label-replacement replication. No original-pretraining contamination, null-error-rate, or confirmatory generalization claim.')
    require(independent.finite_tree(result), 'Nonfinite batch summary')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); batch = runtime.validate_batch_config(args.config)
    result_dir = args.results_dir.absolute(); output = args.output.absolute()
    require(result_dir.resolve() == result_dir and output == result_dir/'batch_result.json',
            'Batch output must be the literal result directory child batch_result.json')
    require(not output.exists(), 'Refusing to overwrite an aggregate')
    result = aggregate(result_dir, batch)
    runtime.write_json(output, result)
    print('{"status":"passed","world_count":8,"completed_worlds":8,"development_only":true}', flush=True)


if __name__ == '__main__':
    main()
