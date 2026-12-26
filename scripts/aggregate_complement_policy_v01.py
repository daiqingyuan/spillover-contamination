"""Audit actual complementary-policy evidence and score complete worlds/batches.

Pure NumPy/JSON/hash scoring. No inference, training, resampling or replacement
of a missing policy. Two paired methods have their own finite policy targets.
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path

import numpy as np

import complement_policy_scoring_v01 as frozen_score

ROOT = Path(__file__).resolve().parents[1]
DESIGN_PATH = 'protocol/complement_policy_design_v01.json'
DESIGN_SHA = '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
POLICIES = ('E_original', 'E_complement', 'E_random')
NEW_POLICIES = ('E_complement', 'E_random')
MODELS = ('C', 'F') + POLICIES
FAMILIES = tuple(frozen_score.FAMILIES)
METRICS = ('scaled_mae', 'mae')
CELLS = ('own_pre', 'cross_pre', 'own_post', 'cross_post')
EXPECTED_WORLD_KEYS = ['world_' + str(i).zfill(2) for i in range(1, 9)]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def runtime():
    # Importing the runner is CPU-only; lazy loading keeps pure tests independent.
    return importlib.import_module('run_complement_policy_v01')


def now():
    return datetime.now(timezone.utc).isoformat()


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, (float, np.floating)):
        return math.isfinite(float(value))
    return True


def close(left, right, label):
    require(math.isfinite(float(left)) and math.isfinite(float(right)) and
            abs(float(left)-float(right)) <= 1e-12 * max(1., abs(float(left)), abs(float(right))),
            'Score identity differs: '+label)


def mean(values):
    require(len(values) > 0, 'Empty score cell')
    return math.fsum(float(v) for v in values)/len(values)


def cells(values, mask, families, subset):
    """Equal family means, for all four families or one specified family."""
    included = [f for f in FAMILIES if np.any(subset & (families == f))]
    require(len(included) in (1, 4), 'Only the full cohort or one complete family is scored')
    result = {}
    for t, period in enumerate(('pre', 'post')):
        for label, group in [('own', mask == 1), ('cross', mask == 0)]:
            parts = []
            for family in included:
                ids = subset & (families == family) & group
                require(np.count_nonzero(ids) == 8, 'Each score cell requires all eight family/group units')
                parts.append(mean(values[t, ids]))
            result[label+'_'+period] = mean(parts)
    return result


def contrast(value):
    return math.fsum([value['own_pre'], -value['cross_pre'], -value['own_post'], value['cross_post']])


def validate_arrays(losses, assignments, families):
    require(set(losses) == set(MODELS), 'All five actual model loss arrays required')
    require(set(assignments) == set(POLICIES), 'Exactly three actual policy masks required')
    families = np.asarray(families)
    require(families.shape == (64,) and set(families.tolist()) == set(FAMILIES), 'Family identity changed')
    for model, array in losses.items():
        require(isinstance(array, np.ndarray) and array.dtype == np.float64 and array.shape == (2, 64)
                and np.isfinite(array).all() and (array >= 0).all(), 'Invalid loss array: '+model)
    for name, mask in assignments.items():
        require(isinstance(mask, np.ndarray) and mask.shape == (64,) and mask.dtype.kind in 'biu'
                and np.isin(mask, [0, 1]).all(), 'Invalid policy identity: '+name)
        for family in FAMILIES:
            ids = families == family
            require(np.count_nonzero(ids) == 16 and int(mask[ids].sum()) == 8, 'Frozen 8/16 policy balance differs')
    require(np.array_equal(assignments['E_complement'], 1-assignments['E_original']), 'Complement mask is not 1-Z')


def metric_record(losses, assignments, families, subset=None):
    validate_arrays(losses, assignments, families)
    families = np.asarray(families)
    if subset is None:
        subset = np.ones(64, dtype=bool)
    subset = np.asarray(subset)
    require(subset.shape == (64,) and subset.dtype == bool and np.count_nonzero(subset) in (16, 64), 'Invalid descriptive subset')
    single = {}
    for policy in POLICIES:
        mask = assignments[policy]
        model_cells = {model: cells(losses[model], mask, families, subset) for model in (policy, 'C', 'F')}
        gaps = cells(losses[policy]-losses['F'], mask, families, subset)
        effects = cells(losses[policy]-losses['C'], mask, families, subset)
        control = cells(losses['C']-losses['F'], mask, families, subset)
        audit = contrast(gaps)
        theta_C = contrast(control)
        remainder = math.fsum([-effects['cross_pre'], -effects['own_post'], effects['cross_post']])
        bias = audit-effects['own_pre']
        close(bias, theta_C+remainder, policy+' decomposition')
        single[policy] = dict(cell_losses=model_cells, policy_effect_cells=effects, audit=audit,
            own_pre_effect=effects['own_pre'], cross_pre_effect=effects['cross_pre'],
            own_post_effect=effects['own_post'], cross_post_effect=effects['cross_post'],
            theta_C=theta_C, r=remainder, audit_minus_own_pre_effect=bias,
            decomposition_identity_residual=bias-theta_C-remainder)
    paired = {}
    for method, second in [('complement', 'E_complement'), ('random', 'E_random')]:
        a, b = single['E_original'], single[second]
        estimate = (a['audit']+b['audit'])/2
        target = (a['own_pre_effect']+b['own_pre_effect'])/2
        common = (a['theta_C']+b['theta_C'])/2
        remainder = (a['r']+b['r'])/2
        cross = (a['cross_pre_effect']+b['cross_pre_effect'])/2
        post = math.fsum([a['own_post_effect'], -a['cross_post_effect'], b['own_post_effect'], -b['cross_post_effect']])/2
        error = estimate-target
        close(error, common+remainder, method+' paired bias')
        close(remainder, -cross-post, method+' remaining policy effects')
        if method == 'complement':
            close(common, 0., 'complement common-C cancellation')
            original_mask = assignments['E_original']
            difference = cells(losses['E_original']-losses[second], original_mask, families, subset)
            close(estimate, contrast(difference)/2, 'complement F-free form')
        mean_single_square = (a['audit_minus_own_pre_effect']**2+b['audit_minus_own_pre_effect']**2)/2
        jensen = (a['audit_minus_own_pre_effect']-b['audit_minus_own_pre_effect'])**2/4
        close(mean_single_square-error**2, jensen, method+' Jensen identity')
        paired[method] = dict(second_policy=second, audit_estimate=estimate,
            own_exposed_policy_average_effect=target, audit_bias=error,
            absolute_error=abs(error), squared_error=error**2, common_C_component=common,
            mean_r=remainder, cross_pre_policy_average_effect=cross, directed_post_effect=post,
            strict_opposite_point_sign=bool((estimate < 0 < target) or (target < 0 < estimate)),
            either_audit_or_reference_exact_zero=bool(estimate == 0 or target == 0),
            bias_decomposition_identity_residual=error-common-remainder,
            averaging_identity_not_performance_evidence=dict(mean_squared_single_policy_bias=mean_single_square,
                squared_pair_bias=error**2, jensen_gap=mean_single_square-error**2,
                quarter_squared_bias_difference=jensen))
    result = dict(unit_count=int(np.count_nonzero(subset)), family_count=len(set(families[subset])),
        independent_training_replicates_inferred_from_units=False, policies=single, pairs=paired,
        comparison=dict(squared_error_difference_complement_minus_random=paired['complement']['squared_error']-paired['random']['squared_error'],
            absolute_error_difference_complement_minus_random=paired['complement']['absolute_error']-paired['random']['absolute_error'],
            finite_reference_difference_complement_minus_random=paired['complement']['own_exposed_policy_average_effect']-paired['random']['own_exposed_policy_average_effect']),
        reference_scope='Each pair has its own finite own-exposed policy-average reference, not a shared fixed scalar or isolated direct effect')
    require(finite_tree(result), 'Nonfinite score')
    return result


def score_predictions(predictions, evaluation, assignments, families):
    require(set(predictions) == set(MODELS), 'All five actual prediction arrays required; no fallback')
    require(set(assignments) == set(POLICIES), 'Missing policy mask')
    targets = np.stack([evaluation['pre_target'], evaluation['post_target']])
    scale = evaluation['scale_lag7_fixed_pre_context']
    losses = {model: frozen_score.native_loss_metrics(predictions[model], targets, scale) for model in MODELS}
    families = np.asarray(families)
    overall = {}; family_results = {family: {} for family in FAMILIES}
    for metric in METRICS:
        current = {model: losses[model][metric] for model in MODELS}
        overall[metric] = metric_record(current, assignments, families)
        # Independently expressed cell-based computation must match the frozen pair module.
        for method, policy in [('complement', 'E_complement'), ('random', 'E_random')]:
            frozen = frozen_score.reference_pair(current['E_original'], current[policy], current['F'], current['C'],
                assignments['E_original'], assignments[policy], families)
            for key in ['audit_estimate', 'own_exposed_policy_average_effect', 'audit_bias', 'common_C_component',
                        'mean_r', 'cross_pre_policy_average_effect', 'directed_post_effect']:
                close(overall[metric]['pairs'][method][key], frozen['pair'][key], method+'/'+metric+'/'+key)
        for family in FAMILIES:
            family_results[family][metric] = metric_record(current, assignments, families, families == family)
        overall[metric]['per_unit_losses'] = {model: current[model].tolist() for model in MODELS}
        for policy in POLICIES:
            for key in ['audit', 'own_pre_effect', 'cross_pre_effect', 'own_post_effect', 'cross_post_effect', 'theta_C', 'r']:
                close(overall[metric]['policies'][policy][key], mean([family_results[f][metric]['policies'][policy][key] for f in FAMILIES]),
                      metric+'/'+policy+'/'+key+' family balance')
    return dict(overall=overall, family_descriptive=family_results)


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (8,) and np.isfinite(values).all(), 'Exactly eight finite world values required')
    return dict(n_worlds=8, mean=float(np.mean(values)), sample_standard_deviation=float(np.std(values, ddof=1)),
                minimum=float(np.min(values)), maximum=float(np.max(values)))


def summarize_metrics(records):
    require(len(records) == 8, 'Complete eight-world summaries only')
    policies = {policy: {key: describe([r['policies'][policy][key] for r in records])
        for key in ['audit', 'own_pre_effect', 'cross_pre_effect', 'own_post_effect', 'cross_post_effect',
                    'theta_C', 'r', 'audit_minus_own_pre_effect']} for policy in POLICIES}
    for policy in POLICIES:
        policies[policy]['cell_losses'] = {model: {cell: describe([
            r['policies'][policy]['cell_losses'][model][cell] for r in records]) for cell in CELLS}
            for model in (policy, 'C', 'F')}
        errors = [r['policies'][policy]['audit_minus_own_pre_effect'] for r in records]
        policies[policy]['mean_absolute_error'] = mean([abs(value) for value in errors])
        policies[policy]['root_mean_squared_error'] = math.sqrt(mean([value**2 for value in errors]))
    pairs = {}
    for method in ['complement', 'random']:
        parts = [r['pairs'][method] for r in records]
        pairs[method] = {key: describe([p[key] for p in parts]) for key in [
            'audit_estimate', 'own_exposed_policy_average_effect', 'audit_bias', 'common_C_component',
            'mean_r', 'cross_pre_policy_average_effect', 'directed_post_effect']}
        pairs[method].update(mean_absolute_error=mean([p['absolute_error'] for p in parts]),
            root_mean_squared_error=math.sqrt(mean([p['squared_error'] for p in parts])),
            strict_opposite_point_sign_worlds=sum(p['strict_opposite_point_sign'] for p in parts),
            either_audit_or_reference_exact_zero_worlds=sum(p['either_audit_or_reference_exact_zero'] for p in parts))
    comparison = {key: describe([r['comparison'][key] for r in records]) for key in records[0]['comparison']}
    return dict(policies=policies, pairs=pairs, comparison=comparison, equal_world_weight=True,
        inference_scope='Descriptive eight-world development comparison; family subsets are measurements within the same trained worlds')


def load_predictions_for_world(world_dir, c, completed, root=ROOT):
    rt = runtime()
    design_file = root/DESIGN_PATH
    require(rt.file_hash(design_file) == DESIGN_SHA, 'Frozen policy design changed')
    design = rt.read_json(design_file)
    data_dir = root/c['source_dataset_dir']
    eval_path = data_dir/'evaluation.npz'
    source_schedule = data_dir/'schedule.json'
    for path in [eval_path, source_schedule]:
        relative = str(path.relative_to(root))
        require(rt.file_hash(path) == design['data_input_sha256'][relative], 'Source evaluation metadata changed')
    with np.load(eval_path, allow_pickle=False) as archive:
        ev = {key: archive[key].copy() for key in archive.files}
    schedule = rt.read_json(source_schedule)
    families = np.asarray([unit['family'] for unit in schedule['units']])
    require([unit['unit_id'] for unit in schedule['units']] == list(range(64)), 'Source unit order changed')
    assignments_path = root/c['dataset_dir']/'assignments.npz'
    with np.load(assignments_path, allow_pickle=False) as archive:
        require(set(archive.files) == {'original_Z', *NEW_POLICIES}, 'Assignment archive changed')
        assignments = {'E_original': archive['original_Z'].copy(), **{name: archive[name].copy() for name in NEW_POLICIES}}
    require(np.array_equal(ev['assigned_target'], assignments['E_original']) and
            np.array_equal(ev['assigned_target'], [unit['assigned_target'] for unit in schedule['units']]), 'Original analysis identities changed')
    scale_check = np.mean(np.abs(ev['pre_context'][:, 7:]-ev['pre_context'][:, :-7]), axis=1).astype(np.float32)
    require(np.array_equal(scale_check, ev['scale_lag7_fixed_pre_context']), 'Frozen scale construction differs')
    predictions = {}; provenance = {}
    for model, source_name in [('C', 'C'), ('F', 'F'), ('E_original', 'E')]:
        relative = 'evidence/colab_replication_completed_v01/scientific/'+c['world_key']+'/evaluation/'+source_name+'_predictions.npz'
        path = root/relative
        require(rt.file_hash(path) == design['existing_prediction_sha256_for_future_reference'][relative], 'Old reference prediction changed')
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == {'median'}, 'Reference prediction fields differ')
            predictions[model] = archive['median'].copy()
        provenance[model] = dict(source='frozen_prior_completed_run', path=relative, **rt.record(path))
    for policy in NEW_POLICIES:
        path = Path(completed[policy]['prediction_file'])
        require(path.absolute() == world_dir/'evaluation'/policy/'predictions.npz' and path.resolve() == path.absolute(), 'New prediction path changed')
        rt.verify_record(path, completed[policy]['prediction_record'])
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == {'median'}, 'New prediction fields differ')
            predictions[policy] = archive['median'].copy()
        provenance[policy] = dict(source='new_audited_training_and_evaluation', path=str(path.relative_to(world_dir)), **rt.record(path))
    return predictions, ev, assignments, families, provenance


def verify_world(results_dir, config_path, key, require_saved=False):
    rt = runtime()
    c = rt.load_world_config(config_path, key)
    directory = Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve() == directory.absolute(), 'Missing or redirected world directory')
    for stage in ('arms', 'evaluation'):
        require((directory/stage).is_dir() and
                {p.name for p in (directory/stage).iterdir() if p.is_dir()} == set(NEW_POLICIES),
                'Exactly the two new policy evidence directories required: '+stage)
    identity = rt.stage_identity(config_path, c)
    require(identity['world_key'] == key and identity['world_id'] == 'complement_policy_v01_'+key
            and identity['source_world_id'] == 'replication_v01_'+key, 'World experiment identity changed')
    preflight = rt.verify_preflight(directory, identity)
    completed = {policy: rt.validate_completed_policy(directory, policy, c, identity) for policy in NEW_POLICIES}
    for policy, evidence in completed.items():
        stages = [datetime.fromisoformat(evidence[stage][field]) for stage, field in
                  [('training', 'created_utc'), ('training', 'finished_utc'),
                   ('evaluation', 'created_utc'), ('evaluation', 'finished_utc')]]
        require(all(t.tzinfo is not None for t in stages) and stages == sorted(stages),
                'Policy training/evaluation chronology differs: '+policy)
    first, second = c['arm_order']
    require(datetime.fromisoformat(preflight['created_utc']) <= datetime.fromisoformat(completed[first]['training']['created_utc']), 'Training preceded preflight')
    require(datetime.fromisoformat(completed[first]['evaluation']['finished_utc']) <= datetime.fromisoformat(completed[second]['training']['created_utc']), 'New policies did not execute sequentially in frozen order')
    predictions, ev, assignments, families, provenance = load_predictions_for_world(directory, c, completed)
    computed = score_predictions(predictions, ev, assignments, families)
    finished = completed[second]['evaluation']['finished_utc']
    result = dict(identity)
    result.update(status='passed', world_key=key, new_policy_count=2,
        batch_run_id=preflight['batch_run_id'],
        source_world_id=c['source_world_id'], development_only=True, independent_confirmation=False,
        known_original_world_results_before_design=True, new_independent_worlds=0,
        new_arm_order=c['arm_order'], training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'], finished_utc=finished,
        actual_optimizer_updates_per_policy={policy: 96 for policy in NEW_POLICIES},
        actual_evaluation_forwards_per_policy={policy: 16 for policy in NEW_POLICIES},
        actual_canonical_windows_per_policy={policy: 128 for policy in NEW_POLICIES},
        actual_canonical_labels_per_policy={policy: 2048 for policy in NEW_POLICIES},
        final_model_weights_saved=True, model_predictions_saved=True, effect_metrics_computed=True,
        aggregator_sha256=rt.file_hash(__file__), pair_scoring_sha256=rt.file_hash(ROOT/'scripts/complement_policy_scoring_v01.py'),
        prediction_provenance=provenance,
        arm_result_files={policy: rt.record(directory/'arms'/policy/'result.json') for policy in NEW_POLICIES},
        evaluation_result_files={policy: rt.record(directory/'evaluation'/policy/'result.json') for policy in NEW_POLICIES},
        **computed, confidence_intervals=None, p_values=None, power=None,
        interpretation='Finite paired-policy targets differ between methods. Shared old E is not an extra independent replicate. No original-pretraining or confirmatory claim.')
    # Avoid duplicating identity fields in dict construction while retaining all identity values.
    require(finite_tree(result), 'Nonfinite world result')
    if require_saved:
        saved = rt.read_json(directory/'result.json')
        require(saved == result, 'Saved completed world score/evidence differs from independent revalidation')
    return result


def verify_world_sequence(worlds, order):
    require([world['world_key'] for world in worlds] == order, 'World result order differs')
    for previous, current in zip(worlds, worlds[1:]):
        require(datetime.fromisoformat(previous['finished_utc']) <= datetime.fromisoformat(current['started_utc']), 'Frozen sequential world execution differs')


def aggregate(results_dir, config_path):
    rt = runtime()
    # Loading every fixed world also validates the execution config and frozen bytes.
    configs = {key: rt.load_world_config(config_path, key) for key in EXPECTED_WORLD_KEYS}
    result_dir = Path(results_dir).absolute()
    require(result_dir.is_dir() and result_dir.resolve() == result_dir, 'Literal completed result directory required')
    found = {path.name for path in result_dir.iterdir() if path.is_dir()}
    require(found == set(EXPECTED_WORLD_KEYS), 'All eight exact worlds required; partial/extra worlds forbidden')
    require(all((result_dir/key/'result.json').is_file() for key in EXPECTED_WORLD_KEYS), 'No batch aggregate before all world results exist')
    manifest = rt.read_json(ROOT/'data/controlled/complement_policy_v01/manifest.json')
    order = manifest['world_order']
    require(sorted(order) == EXPECTED_WORLD_KEYS and len(order) == 8, 'Frozen world order invalid')
    worlds = [verify_world(result_dir, config_path, key, require_saved=True) for key in order]
    require(len({world['batch_run_id'] for world in worlds}) == 1, 'Worlds from different policy runs cannot be pooled')
    verify_world_sequence(worlds, order)
    overall = {metric: summarize_metrics([world['overall'][metric] for world in worlds]) for metric in METRICS}
    family = {f: {metric: summarize_metrics([world['family_descriptive'][f][metric] for world in worlds]) for metric in METRICS} for f in FAMILIES}
    result = dict(status='passed', execution_id='complement_policy_execution_v01', batch_run_id=worlds[0]['batch_run_id'],
        world_count=8, completed_worlds=8, new_policy_count=16, development_only=True, independent_confirmation=False,
        created_utc=now(), known_original_world_results_before_design=True, new_independent_worlds=0,
        equal_world_weight=True, world_order=order, worlds=worlds, overall=overall, family_descriptive=family,
        actual_total_optimizer_updates=1536, actual_total_evaluation_forwards=256,
        actual_total_canonical_windows=2048, actual_total_canonical_labels=32768,
        execution_config_sha256=rt.file_hash(config_path), aggregator_sha256=rt.file_hash(__file__),
        runner_sha256=rt.file_hash(ROOT/'scripts/run_complement_policy_v01.py'),
        confidence_intervals=None, p_values=None, power=None, new_model_execution_by_aggregator=False,
        interpretation='Eight old development worlds with genuinely trained new policies. Complement and random pairs use different finite references; squared-error differences are descriptive, not confirmation or Jensen-based proof.')
    require(finite_tree(result), 'Nonfinite batch summary')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--world', choices=EXPECTED_WORLD_KEYS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result_dir = args.results_dir.absolute()
    expected = result_dir/args.world/'result.json' if args.world else result_dir/'batch_result.json'
    require(args.output.absolute() == expected and expected.resolve() == expected, 'Output must be exact completed world or batch result child')
    require(not expected.exists(), 'Refusing to overwrite completed scientific summary')
    result = verify_world(result_dir, args.config, args.world) if args.world else aggregate(result_dir, args.config)
    runtime().write_json(expected, result)
    print(json.dumps({'status': result['status'], 'world_key': args.world, 'completed_worlds': result.get('completed_worlds', 1)}), flush=True)


if __name__ == '__main__':
    main()
