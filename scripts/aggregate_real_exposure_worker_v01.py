"""Deep-check one block-1 worker's worlds without computing any effect, contrast or score.

Per world (--world): re-verify preflight, the fresh F evaluation and every trained/evaluated
policy through the frozen runner validators, bind one GPU model and the stage chronology, and
write an unscored completion record. Whole worker (no --world): require exactly this worker's
four completed worlds and write the unscored batch summary. Scoring happens only locally, after
both workers are delivered and verified (scripts/analyze_real_exposure_v01.py).
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
MODELS = ('F',) + POLICIES
RUNNER = 'scripts/run_real_exposure_v01.py'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def runtime():
    return importlib.import_module('run_real_exposure_v01')


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def stamp(value):
    t = datetime.fromisoformat(value)
    require(t.tzinfo is not None, 'Stage timestamp needs a timezone')
    return t


def environment(result):
    return {k: result[k] for k in ('versions', 'platform', 'precision', 'cuda_device_probe', 'historical_environment_contract')}


def verify_world(results_dir, config_path, key, require_saved=False):
    rt = runtime()
    c = rt.load_world_config(config_path, key)
    directory = Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve() == directory, 'Block-1 world absent or redirected')
    for stage, expected in (('arms', POLICIES), ('evaluation', MODELS)):
        require((directory/stage).is_dir() and {p.name for p in (directory/stage).iterdir() if p.is_dir()} == set(expected),
                'Missing/extra block-1 models: '+stage)
    require(not any(directory.glob('failure_*.json')), 'A failed stage exists in this world')
    identity = rt.stage_identity(config_path, c)
    require(identity['world_key'] == key and identity['world_id'] == 'real_exposure_v01_'+key
            and identity['experiment_id'] == 'real_exposure_v01' and identity['base_initial_state_sha256'] == rt.BASE_SHA,
            'Block-1 world/base identity differs')
    preflight = rt.verify_preflight(directory, identity)
    require(preflight['arm_order'] == c['arm_order'] == rt.policy_order(c['world']), 'Preflight policy order differs')
    completed = {model: rt.validate_completed_policy(directory, model, c, identity) for model in MODELS}
    require(completed['F']['training'] is None and completed['F']['evaluation']['model_origin'] == 'frozen_base',
            'F must be a fresh evaluation of the frozen base')
    gpu = preflight['batch_gpu_name']
    require(gpu in rt.ALLOWED_GPUS, 'Unreviewed GPU')
    for model, value in completed.items():
        for stage in ('training', 'evaluation'):
            if value[stage] is not None:
                h = value[stage]['historical_environment_contract']
                require(h['cuda_device_name'] == h['batch_gpu_name'] == gpu, 'World stages used different GPU models')
    previous = stamp(preflight['created_utc'])
    f = completed['F']['evaluation']
    require(previous <= stamp(f['created_utc']) <= stamp(f['finished_utc']), 'F chronology differs')
    previous = stamp(f['finished_utc'])
    for arm in c['arm_order']:
        value = completed[arm]
        require(value['training'] is not None and value['evaluation']['model_origin'] == 'fresh_trained_policy',
                'Old prediction substituted for a new block-1 policy')
        times = [stamp(value[s][k]) for s, k in (('training', 'created_utc'), ('training', 'finished_utc'),
                                                  ('evaluation', 'created_utc'), ('evaluation', 'finished_utc'))]
        require(previous <= times[0] and times == sorted(times), 'Block-1 train/evaluate chronology differs')
        previous = times[-1]
    canonical = {}
    weights = {}
    for policy in POLICIES:
        dose = completed[policy]['training']['actual_dose']
        require(dose['canonical_target_pre_window_presentations'] == rt.CANONICAL_DOSE[policy]
                and dose['fragment_presentations'] == rt.STEPS*rt.BATCH, 'Completed canonical dose differs: '+policy)
        canonical[policy] = dose['canonical_target_pre_window_presentations']
        weights[policy] = completed[policy]['training']['artifacts']['final_model/model.safetensors']
    provenance = {}
    for model, value in completed.items():
        path = Path(value['prediction_file']).absolute()
        require(path == directory/'evaluation'/model/'predictions.npz' and path.resolve() == path, 'Prediction escaped its world')
        rt.verify_record(path, value['prediction_record'])
        provenance[model] = dict(path=str(path.relative_to(directory)),
            source='fresh_frozen_base_evaluation' if model == 'F' else 'fresh_audited_policy_training_and_evaluation', **rt.record(path))
    result = dict(identity)
    result.update(status='passed', batch_run_id=preflight['batch_run_id'], batch_gpu_name=gpu,
        independent_unit='world', new_policy_count=len(POLICIES), evaluation_model_count=len(MODELS),
        arm_order=c['arm_order'], policy_order_rule=rt.POLICY_ORDER_RULE, training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'], finished_utc=completed[c['arm_order'][-1]]['evaluation']['finished_utc'],
        actual_optimizer_updates_per_policy={p: rt.STEPS for p in POLICIES},
        actual_evaluation_forwards_per_model={m: 24 for m in MODELS},
        actual_canonical_windows_per_policy=canonical,
        actual_canonical_labels_per_policy={p: n*rt.HORIZON for p, n in canonical.items()},
        final_weight_files=weights, final_model_weights_saved=True, model_predictions_saved=True,
        effect_metrics_computed=False, comparison_metrics_computed=False,
        scoring_deferred_until_both_workers_locally_validated=True, awaiting_peer_and_local_audit=True,
        preflight_file=rt.record(directory/'preflight.json'), aggregator_sha256=rt.file_hash(__file__),
        prediction_provenance=provenance,
        evaluation_model_state_sha256_per_model={m: completed[m]['evaluation']['evaluation_model_state_sha256'] for m in MODELS},
        runtime_environment_per_model={m: environment(completed[m]['evaluation']) for m in MODELS},
        arm_result_files={m: rt.record(directory/'arms'/m/'result.json') for m in POLICIES},
        evaluation_result_files={m: rt.record(directory/'evaluation'/m/'result.json') for m in MODELS})
    require(finite_tree(result), 'Nonfinite block-1 completion')
    if require_saved:
        require(rt.read_json(directory/'completion.json') == result, 'Saved block-1 completion differs from actual evidence')
    return result


def aggregate(results_dir, config_path):
    rt = runtime()
    config = rt.validate_execution_config(config_path)
    order = config['world_order']
    folder = Path(results_dir).absolute()
    require(folder.is_dir() and folder.resolve() == folder, 'Worker results directory absent or redirected')
    require(folder.name.startswith(config['run_prefix']) and len(folder.name) > len(config['run_prefix']), 'Wrong block-1 worker run')
    require(len(order) == 4 and len(set(order)) == 4 and {p.name for p in folder.iterdir() if p.is_dir()} == set(order),
            'Exact complete four-world worker cohort required')
    require(not (folder/'batch_result.json').exists() and not any((folder/k/'result.json').exists() for k in order),
            'No block-1 worker completion replay')
    complete = [verify_world(folder, config_path, k, require_saved=True) for k in order]
    require(len({c['batch_run_id'] for c in complete}) == len({c['batch_gpu_name'] for c in complete}) == 1
            and complete[0]['batch_run_id'] == folder.name, 'Mixed worker run or GPU model')
    for left, right in zip(complete, complete[1:]):
        require(stamp(left['finished_utc']) <= stamp(right['started_utc']), 'Block-1 worker world execution order differs')
    canonical = sum(sum(c['actual_canonical_windows_per_policy'].values()) for c in complete)
    weights = [c['final_weight_files'][p] for c in complete for p in POLICIES]
    result = dict(status='passed', execution_id=config['execution_id'], experiment_id='real_exposure_v01',
        worker_id=config['worker_id'], batch_run_id=folder.name, batch_gpu_name=complete[0]['batch_gpu_name'],
        created_utc=datetime.now(timezone.utc).isoformat(), world_count=4, completed_worlds=4, world_order=order,
        new_policy_count=20, evaluation_model_count=24, actual_total_optimizer_updates=1920,
        actual_total_evaluation_forwards=576, actual_total_canonical_windows=canonical,
        actual_total_canonical_labels=canonical*rt.HORIZON, actual_total_fragment_presentations=20*rt.STEPS*rt.BATCH,
        final_weight_files=len(weights), weight_bytes=sum(w['bytes'] for w in weights), worlds=complete,
        independent_unit='world', prospective_frozen_design=True, statistical_confirmation_claimed=False,
        effect_metrics_computed=False, comparison_metrics_computed=False, all_worker_worlds_validated_unscored=True,
        scoring_deferred_until_both_workers_locally_validated=True, awaiting_peer_and_local_audit=True,
        automatic_next_experiment=False, execution_config_sha256=rt.file_hash(config_path),
        runner_sha256=rt.file_hash(ROOT/RUNNER), aggregator_sha256=rt.file_hash(__file__),
        new_model_execution_by_aggregator=False)
    require(canonical == 4*sum(rt.CANONICAL_DOSE.values()), 'Worker canonical dose total differs')
    require(finite_tree(result), 'Nonfinite block-1 worker completion')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--world')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.results_dir.absolute()
    target = folder/args.world/'completion.json' if args.world else folder/'batch_result.json'
    require(args.output.absolute() == target and target.resolve() == target and not target.exists(), 'Invalid/replayed block-1 output')
    result = verify_world(folder, args.config, args.world) if args.world else aggregate(folder, args.config)
    if not args.world:
        for row in result['worlds']:
            runtime().write_json(folder/row['world_key']/'result.json', row)
    runtime().write_json(target, result)
    print(json.dumps(dict(status='passed', effect_metrics_computed=False, awaiting_peer_and_local_audit=True,
                          worker_id=result['worker_id'], automatic_next_experiment=False)))


if __name__ == '__main__':
    main()
