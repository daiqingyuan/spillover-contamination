"""Local post-run scorer for block 1: the preregistered descriptive analysis (no model execution).

Run only after both workers' Drive run folders (runs/real_exposure_v01_worker{1,2}_<UTC>) are copied
locally. Every non-weight file listed in each final backup manifest is re-hashed; weights must be
inventoried (and are re-hashed when present locally); both runs must come from the released ZIP;
worker batch and world completion records must be unscored, complete and bound to the frozen
configuration, runner and aggregator. Only then are the saved native medians and the frozen
evaluation arrays decoded. Scaled MAE (fixed lag-7 pre-context scale) is primary, raw MAE secondary,
overall and per similarity stratum; worlds are the units (n = 8); no p-values or intervals.
--deep-reverify additionally re-runs the frozen aggregator checks locally (needs downloaded weights
and the safetensors package).
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np
import run_real_exposure_v01 as rt
import real_exposure_scoring_v01 as scoring

ROOT = rt.ROOT
MANIFEST = 'dist/real_exposure_bundle_manifest_v01.json'
RUNNER = 'scripts/run_real_exposure_v01.py'
AGGREGATOR = 'scripts/aggregate_real_exposure_worker_v01.py'
SCORER = 'scripts/real_exposure_scoring_v01.py'
ANALYZER = 'scripts/analyze_real_exposure_v01.py'
GATE = 'scripts/smoke_real_exposure_cuda_v01.py'
KEY_SOURCES = rt.CONFIGS+(RUNNER, AGGREGATOR, SCORER, ANALYZER, GATE, 'scripts/controlled_training_cuda_runtime.py')
WORKERS = (1, 2)
SOURCE_LABEL = {'F': 'fresh_frozen_base_evaluation'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def record(path):
    payload = Path(path).read_bytes()
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def read(path):
    return json.loads(Path(path).read_text())


def verify(path, expected):
    require(Path(path).is_file() and record(path) == {k: expected[k] for k in ('bytes', 'sha256')}, 'Changed or missing payload '+str(path))


def safe(root, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute() and '..' not in Path(relative).parts,
            'Invalid relative payload path')
    path = root/relative
    require(path.absolute() == path.resolve() and path.is_relative_to(root), 'Redirected or escaped payload')
    return path


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def release_manifest():
    """The local released package; both deliveries must have run exactly this ZIP."""
    manifest = read(ROOT/MANIFEST)
    item = manifest['bundle']
    verify(ROOT/'dist'/item['file'], item)
    for relative in KEY_SOURCES:
        verify(ROOT/relative, manifest['source_files'][relative])
    return manifest


def load_delivery(directory, worker, release):
    """Byte-level and identity checks of one delivered worker run; no saved arrays are decoded here."""
    directory = Path(directory).resolve()
    require(directory.is_dir(), 'Worker delivery missing')
    config_path = ROOT/rt.CONFIGS[worker-1]
    config = rt.validate_execution_config(config_path)
    backup = read(directory/'backup_manifest.json')
    run_id, prefix = backup.get('run_id'), config['run_prefix']
    require(isinstance(run_id, str) and run_id == directory.name and run_id.startswith(prefix) and len(run_id) > len(prefix),
            'Worker run identity differs')
    require(all(backup.get(k) is True for k in ('execution_complete', 'scientific_result_passed', 'copy_readback_passed',
            'final_full_readback_passed', 'scientific_stage_attempted', 'scientific_training_started'))
            and backup.get('worker_id') == worker and backup.get('effect_metrics_computed') is False
            and backup.get('awaiting_peer_and_local_audit') is True and backup.get('resume_supported') is False,
            'Final complete unscored readback missing')
    require(sorted(backup['completed_worlds']) == sorted(backup['world_full_readback_passed']) == sorted(config['world_order']),
            'Missing or extra completed worlds')
    files = backup['files']
    expected_weights = {f'scientific/{k}/arms/{p}/final_model/model.safetensors' for k in config['world_order'] for p in rt.POLICIES}
    weights = {p for p in files if p.endswith('.safetensors')}
    require(weights == expected_weights, 'Delivered weight inventory differs')
    local_weights = 0
    for relative, item in files.items():
        require(isinstance(item, dict) and item.get('source_stable_during_copy') is True and type(item.get('bytes')) is int,
                'Unstable or malformed Drive snapshot entry: '+relative)
        target = safe(directory, relative)
        if relative in weights:
            if target.exists():
                verify(target, item)
                local_weights += 1
        else:
            verify(target, item)
    for name in ('package_receipt.json', 'engineering_gate_summary.json', 'scientific/batch_result.json'):
        require(name in files, 'Delivery omits '+name)
    receipt = read(directory/'package_receipt.json')
    require(receipt.get('run_id') == run_id and receipt.get('zip') == release['bundle']
            and receipt.get('source_files') == release['source_files'], 'Delivery ran a different source package')
    gate = read(directory/'engineering_gate_summary.json')
    require(gate.get('status') == 'passed' and gate.get('model') == rt.MODEL['id'] and gate.get('revision') == rt.MODEL['revision']
            and gate.get('base_initial_state_sha256') == gate.get('base_final_state_sha256') == rt.BASE_SHA
            and gate.get('scientific_C_E_experiment') is False, 'Engineering gate of this delivery differs')
    batch = read(directory/'scientific/batch_result.json')
    require(batch.get('status') == 'passed' and batch.get('worker_id') == worker and batch.get('batch_run_id') == run_id
            and batch.get('world_count') == batch.get('completed_worlds') == 4 and batch.get('world_order') == config['world_order']
            and batch.get('new_policy_count') == 20 and batch.get('evaluation_model_count') == 24
            and batch.get('actual_total_optimizer_updates') == 1920 and batch.get('actual_total_evaluation_forwards') == 576
            and batch.get('actual_total_canonical_windows') == 4*sum(rt.CANONICAL_DOSE.values()) and batch.get('final_weight_files') == 20
            and batch.get('effect_metrics_computed') is False and batch.get('comparison_metrics_computed') is False
            and batch.get('awaiting_peer_and_local_audit') is True
            and batch.get('scoring_deferred_until_both_workers_locally_validated') is True, 'Unscored worker batch incomplete or scored prematurely')
    require(batch['execution_config_sha256'] == record(config_path)['sha256'] and batch['runner_sha256'] == record(ROOT/RUNNER)['sha256']
            and batch['aggregator_sha256'] == record(ROOT/AGGREGATOR)['sha256'], 'Worker execution sources differ from the local frozen release')
    gpu = batch['batch_gpu_name']
    require(gpu in rt.ALLOWED_GPUS, 'Unreviewed GPU in delivery')
    rows = batch['worlds']
    require(isinstance(rows, list) and [r.get('world_key') for r in rows] == config['world_order'], 'Worker world order differs')
    for row, w in zip(rows, config['worlds']):
        key = w['world_key']
        require(read(directory/f'scientific/{key}/completion.json') == row and read(directory/f'scientific/{key}/result.json') == row,
                'World completion differs from the worker batch: '+key)
        require(row['status'] == 'passed' and row['world_key'] == key and row['world_id'] == w['world_id'] and row['world'] == w['world']
                and row['worker_id'] == worker and row['training_seed'] == w['training_seed'] and row['arm_order'] == w['arm_order']
                and row['batch_run_id'] == run_id and row['batch_gpu_name'] == gpu
                and row['execution_config_sha256'] == batch['execution_config_sha256'] and row['runner_sha256'] == batch['runner_sha256']
                and row['aggregator_sha256'] == batch['aggregator_sha256'] and row['base_initial_state_sha256'] == rt.BASE_SHA
                and row['base_model_id'] == rt.MODEL['id'] and row['base_revision'] == rt.MODEL['revision']
                and row['effect_metrics_computed'] is False and row['scoring_deferred_until_both_workers_locally_validated'] is True
                and row['actual_canonical_windows_per_policy'] == rt.CANONICAL_DOSE
                and row['actual_optimizer_updates_per_policy'] == {p: rt.STEPS for p in rt.POLICIES}
                and row['actual_evaluation_forwards_per_model'] == {m: 24 for m in rt.MODELS}, 'World completion identity/counters differ: '+key)
        require(set(row['prediction_provenance']) == set(rt.MODELS), 'Missing fresh model prediction: '+key)
        for model, item in row['prediction_provenance'].items():
            require(item['path'] == f'evaluation/{model}/predictions.npz'
                    and item['source'] == SOURCE_LABEL.get(model, 'fresh_audited_policy_training_and_evaluation'),
                    'Historical or relabeled prediction cannot enter block 1')
            relative = f'scientific/{key}/{item["path"]}'
            require(relative in files and {k: files[relative][k] for k in ('bytes', 'sha256')} == {k: item[k] for k in ('bytes', 'sha256')},
                    'Prediction backup differs from the completion record')
        for policy in rt.POLICIES:
            relative = f'scientific/{key}/arms/{policy}/final_model/model.safetensors'
            require({k: files[relative][k] for k in ('bytes', 'sha256')} == row['final_weight_files'][policy],
                    'Weight backup differs from the training record')
    return dict(worker=worker, root=directory, run_id=run_id, config=config, config_path=config_path, backup=backup, batch=batch,
                rows=rows, gpu=gpu, local_weights_verified=local_weights, backup_manifest=record(directory/'backup_manifest.json'))


def world_inputs(delivery, row):
    """Decode one world's six native median arrays and the frozen evaluation arrays into per-unit losses."""
    key = row['world_key']
    c = rt.load_world_config(delivery['config_path'], key)
    directory = ROOT/c['dataset_dir']
    with np.load(directory/'evaluation.npz', allow_pickle=False) as archive:
        ev = {name: archive[name].copy() for name in archive.files}
    masks = rt.validate_evaluation_arrays(ev, c)
    meta = rt.validate_world_metadata(c, masks)
    strata = np.array([u['stratum'] for u in meta['units']], dtype=np.int64)
    targets = rt.evaluation_targets(ev)
    losses = {metric: {} for metric in scoring.METRICS}
    records = {}
    for model in rt.MODELS:
        item = row['prediction_provenance'][model]
        path = delivery['root']/'scientific'/key/item['path']
        verify(path, item)
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == {'median'}, 'Unexpected saved prediction fields')
            median = archive['median'].copy()
        require(median.dtype == np.float32 and median.shape == (3, 64, 16) and np.isfinite(median).all(), 'Saved native predictions malformed')
        values = scoring.native_losses(median, targets, ev['scale_lag7_fixed_pre_context'])
        for metric in scoring.METRICS:
            losses[metric][model] = values[metric]
        records[model] = record(path)
    return losses, masks, strata, records


def analyze(worker_dirs, deep_reverify=False):
    release = release_manifest()
    require(set(worker_dirs) == set(WORKERS), 'Exactly both worker deliveries are required')
    deliveries = {w: load_delivery(worker_dirs[w], w, release) for w in WORKERS}
    require(deliveries[1]['root'] != deliveries[2]['root'] and deliveries[1]['run_id'] != deliveries[2]['run_id'],
            'Distinct worker deliveries required')
    require(sorted(row['world'] for d in deliveries.values() for row in d['rows']) == list(range(1, 9)), 'All eight worlds required')
    if deep_reverify:
        import aggregate_real_exposure_worker_v01 as aggregator
        for d in deliveries.values():
            for row in d['rows']:
                require(aggregator.verify_world(d['root']/'scientific', d['config_path'], row['world_key'], require_saved=True) == row,
                        'Deep local re-verification differs from the delivered completion')
    records, pairs, inputs = [], [], {}
    for w in WORKERS:
        d = deliveries[w]
        for row in d['rows']:
            losses, masks, strata, prediction_records = world_inputs(d, row)
            r, p = scoring.world_records(row['world'], losses, masks, strata)
            records += r
            pairs += p
            inputs[row['world_key']] = dict(worker=w, run_id=d['run_id'], batch_gpu_name=d['gpu'],
                completion=record(d['root']/f"scientific/{row['world_key']}/completion.json"), predictions=prediction_records)
    summary = scoring.summarize(records, pairs)
    require(summary['independent_units'] == 8 and len(records) == 8*len(scoring.TREATED)*len(scoring.METRICS)*len(scoring.SCOPES)
            and len(pairs) == 8*len(scoring.PAIRS)*len(scoring.METRICS)*len(scoring.SCOPES), 'Incomplete block-1 score table')
    design = read(ROOT/rt.DESIGN)
    data_manifest = read(ROOT/rt.DATA/'manifest.json')
    result = dict(status='passed_block1_descriptive_scoring', created_utc=datetime.now(timezone.utc).isoformat(),
        experiment_id=rt.EXPERIMENT_ID, design_sha256=rt.DESIGN_SHA, amendment_sha256=rt.AMENDMENT_SHA,
        data_manifest_sha256=rt.DATA_SHA, release_bundle=release['bundle'],
        scorer_sha256=record(ROOT/SCORER)['sha256'], analyzer_sha256=record(ROOT/ANALYZER)['sha256'],
        deliveries={str(w): dict(run_id=d['run_id'], batch_gpu_name=d['gpu'], backup_manifest=d['backup_manifest'],
                                 local_weights_verified=d['local_weights_verified'], weights_inventoried=20,
                                 deep_reverified=bool(deep_reverify)) for w, d in deliveries.items()},
        inputs=inputs, record_count=len(records), pair_record_count=len(pairs),
        preregistered_analysis=design['analysis_preregistered'],
        analysis_map={'per_world_policy_estimands': 'records / summary.estimands',
                      'lambda_X_by_stratum_and_lambda_T_near_far': 'summary.lambdas',
                      'lambda_at_saturation_1_8_vs_1_2': 'summary.saturation',
                      'captured_shares_single_and_pairs': 'summary.captured_shares',
                      'framework_identities_and_complement_cancellation': 'summary.identity_checks'},
        strata=dict(definition=design['similarity']['definition'], upper_bounds=data_manifest['similarity_stratum_upper_bounds']),
        metrics=dict(primary='scaled_mae', secondary='mae', scale='scale_lag7_fixed_pre_context'),
        summary=summary, new_model_execution=False, p_values=None, confidence_intervals=None,
        scope='Eight independent real-data worlds; one training seed per world; additional-training (fine-tuning) exposure, '
              'not pretraining exposure; R1 counterfactual (unrelated real reserve fragment); descriptive only.')
    require(finite_tree(result), 'Non-finite block-1 result')
    return result, records, pairs


def csv_text(rows, fields):
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fields), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ('' if row.get(k) is None else row.get(k)) for k in fields})
    return buffer.getvalue()


def write_outputs(result, records, pairs, json_path, records_csv, pairs_csv):
    paths = [Path(json_path), Path(records_csv), Path(pairs_csv)]
    require(len(set(p.absolute() for p in paths)) == 3 and not any(p.exists() for p in paths), 'Output already exists; refuse to overwrite')
    with paths[0].open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with paths[1].open('x', newline='') as stream:
        stream.write(csv_text(records, scoring.RECORD_FIELDS))
    with paths[2].open('x', newline='') as stream:
        stream.write(csv_text(pairs, scoring.PAIR_FIELDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker1', type=Path, required=True)
    parser.add_argument('--worker2', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--records-csv', type=Path, required=True)
    parser.add_argument('--pairs-csv', type=Path, required=True)
    parser.add_argument('--deep-reverify', action='store_true')
    args = parser.parse_args()
    require(not any(p.exists() for p in (args.json, args.records_csv, args.pairs_csv)), 'Output already exists; refuse to overwrite')
    result, records, pairs = analyze({1: args.worker1, 2: args.worker2}, deep_reverify=args.deep_reverify)
    write_outputs(result, records, pairs, args.json, args.records_csv, args.pairs_csv)
    print(json.dumps(dict(status=result['status'], records=len(records), pair_records=len(pairs),
                          identity_checks=result['summary']['identity_checks']), indent=2))


if __name__ == '__main__':
    main()
