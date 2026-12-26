"""Block 1 (real-data controlled exposure, full Chronos-2): supervised per-world CUDA stages.

Stages per world: preflight (only after this worker run's fresh full-model B8 engineering gate),
evaluate F (frozen base), then for every policy in the frozen counterbalanced order: train
(96 audited AdamW updates, batch 8, 256 fragments x 3 rounds) and evaluate (3 periods x 64
contexts = 192 inputs in 24 forwards of 8, cross_learning=False, native 0.5 quantile).
NumPy-only contracts import without Torch. Training reads only its own policy archive and
schedule; evaluation arrays are opened at preflight (exposure, leak and scale checks) and at
evaluation. No scoring, retry, resume, replay, overwrite or device/dtype fallback.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gc
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
import run_controlled_replication_world_v01 as legacy

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ('protocol/real_exposure_execution_v01_worker1.json', 'protocol/real_exposure_execution_v01_worker2.json')
CONFIG_HASHES = {CONFIGS[0]: 'd418f58c19a7e197b5fd9737cb7bcfcd7f958e8b6392b5d926e201fb2d7277cb', CONFIGS[1]: 'eaedf5c8e55bc14b8a532efaf20bb7e4fe73e9ebd511380f1d018eda1497fbe2'}
DESIGN = 'protocol/real_exposure_design_v01.json'
DESIGN_SHA = '415442d72b1fe651e0b6aaec57c76dc3d97f93f3fe51857a66c654800c23fd0e'
AMENDMENT = 'protocol/real_exposure_design_v01_amendment_a.json'
AMENDMENT_SHA = '6ce89929ddc9b9b3ca3783438f5a735febedd239056fbc80ba18ca73d031a338'
DATA = 'data/controlled/real_exposure_v01'
DATA_SHA = '543e7286203f2b9e4a1049cc42086c9a33d044950b383e2aedfc0130df575fc3'
EXPERIMENT_ID = 'real_exposure_v01'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
MODELS = ('F',) + POLICIES
PERIODS = ('pre', 'post_near', 'post_far')
WORKER_WORLDS = {1: (1, 2, 3, 4), 2: (5, 6, 7, 8)}
UNITS, STRATA, CONTEXT, HORIZON = 64, 4, 128, 16
FRAGMENTS, STEPS, BATCH, ROUNDS = 256, 96, 8, 3
PROBE_OFFSET = 192
EXPOSED_UNITS = {'C': 0, 'Z': 32, 'Z_complement': 32, 'R': 32, 'L': 8}
SATURATION = {'C': 0.0, 'Z': 0.5, 'Z_complement': 0.5, 'R': 0.5, 'L': 0.125}
CANONICAL_DOSE = {p: ROUNDS*n for p, n in EXPOSED_UNITS.items()}
FRAGMENT_KINDS = ['background']*64+['early_history']*64+['internal_pre_context']*64+['probe_slot']*64
SCHEDULE_KEYS = {'policy', 'world', 'fragments', 'batches', 'rounds', 'batch_size', 'fragment_kinds', 'probe_slot_exposed'}
EVALUATION_KEYS = ('pre_context', 'pre_target', 'post_near_context', 'post_near_target',
                   'post_far_context', 'post_far_target', 'scale_lag7_fixed_pre_context')
METADATA_KEYS = {'world', 'world_key', 'units', 'reserve_pages', 'training_seed', 'periods', 'windows', 'policies',
                 'evaluation_sha256', 'assignments_sha256'}
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
MODEL = dict(id='autogluon/chronos-2', revision='60088152a34e242427b44c3100014473a0157d53',
             expected_initial_state_sha256='f0bbb6385210732175906dc4b13db750cb061fef068b60f388f43241d0ec762e',
             artifacts={'config.json': dict(bytes=1067, sha256='ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'),
                        'model.safetensors': dict(bytes=477930472, sha256='ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42')},
             native_quantiles=21, prediction='native 0.5 quantile')
BASE_SHA = MODEL['expected_initial_state_sha256']
CACHE_REPO_DIR = 'models--autogluon--chronos-2'
GATE_SCRIPT = 'smoke_real_exposure_cuda_v01.py'
RUNTIME_SCRIPT = 'controlled_training_cuda_runtime.py'
POLICY_ORDER_RULE = 'canonical order (C, Z, Z_complement, R, L) rotated left by (world - 1) mod 5; fixed before any result'
require = legacy.require
now = legacy.now
file_hash = legacy.file_hash
array_hash = legacy.array_hash
read_json = legacy.read_json
write_json = legacy.write_json
record = legacy.record
verify_record = legacy.verify_record
expected_input_batches = legacy.expected_input_batches
verify_saved_state = legacy.verify_saved_state
extract_native_median = legacy.extract_native_median
validate_prediction_batch = legacy.validate_prediction_batch
reset_seed = legacy.reset_seed


def policy_order(world):
    shift = (int(world)-1) % len(POLICIES)
    return list(POLICIES[shift:]+POLICIES[:shift])


def worker_world_keys(worker):
    return [f'world_{w:02d}' for w in WORKER_WORLDS[worker]]


def _config_relative(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError('Execution config outside the project') from error


def validate_execution_config(config_path=None, root=None):
    """Byte-pinned config, design, amendment, data manifest and every frozen file; no arrays decoded."""
    root = ROOT if root is None else Path(root)
    path = Path(config_path) if config_path is not None else root/CONFIGS[0]
    relative = _config_relative(path, root)
    require(relative in CONFIG_HASHES, 'Unreviewed execution config path')
    require(file_hash(path) == CONFIG_HASHES[relative], 'Frozen execution configuration changed')
    execution = read_json(path)
    require(file_hash(root/DESIGN) == DESIGN_SHA and file_hash(root/AMENDMENT) == AMENDMENT_SHA
            and file_hash(root/DATA/'manifest.json') == DATA_SHA, 'Scientific design, amendment or prepared data manifest changed')
    worker = CONFIGS.index(relative)+1
    require(execution.get('experiment_id') == EXPERIMENT_ID and execution.get('worker_id') == worker
            and execution.get('execution_id') == f'real_exposure_execution_v01_worker{worker}'
            and execution.get('run_prefix') == f'real_exposure_v01_worker{worker}_'
            and execution.get('pairing_handshake') is False, 'Execution identity differs from this worker')
    require(execution['model'] == MODEL, 'Execution base model differs from the reviewed full Chronos-2 pin')
    require(tuple(execution['environment']['gpu_names_allowed_exact']) == ALLOWED_GPUS, 'Reviewed GPU allowlist changed')
    require(execution['policies'] == list(POLICIES) and execution['models'] == list(MODELS)
            and execution['canonical_dose'] == CANONICAL_DOSE, 'Policy roster or canonical dose changed')
    for relative_file, item in execution['frozen_files'].items():
        target = (root/relative_file).resolve()
        require(target.is_relative_to(root.resolve()), 'Frozen input path escaped project')
        verify_record(target, item)
    return execution


def load_world_config(config_path, world_key, root=None):
    root = ROOT if root is None else Path(root)
    path = Path(config_path) if config_path is not None else root/CONFIGS[0]
    execution = validate_execution_config(path, root)
    worker = execution['worker_id']
    design = read_json(root/DESIGN)
    manifest = read_json(root/DATA/'manifest.json')
    keys = worker_world_keys(worker)
    require(design['workers'][f'worker{worker}_worlds'] == [w-1 for w in WORKER_WORLDS[worker]]
            and design['workers']['pairing_handshake'] is False, 'Worker allocation differs from the frozen design')
    require(execution['world_order'] == keys and [w['world_key'] for w in execution['worlds']] == keys
            and execution['world_count'] == len(keys), 'Worker world roster differs from the frozen design')
    rows = [row for row in execution['worlds'] if row.get('world_key') == world_key]
    require(world_key in keys and len(rows) == 1, 'World absent from this worker or duplicated')
    row = rows[0]
    world = WORKER_WORLDS[worker][keys.index(world_key)]
    prepared = [w for w in manifest['worlds'] if w['world'] == world]
    require(len(prepared) == 1, 'World absent from the prepared data manifest')
    seed = prepared[0]['training_seed']
    expected = dict(world_key=world_key, world=world, world_id=f'{EXPERIMENT_ID}_{world_key}', worker_id=worker,
                    training_seed=seed, dataset_dir=f'{DATA}/{world_key}', arm_order=policy_order(world))
    require(row == expected, 'Frozen world row, seed or counterbalanced policy order differs')
    require(type(seed) is int and 0 <= seed < 2**32, 'Invalid NumPy-compatible training seed')
    metadata = read_json(root/DATA/world_key/'world_metadata.json')
    require(metadata['world'] == world and metadata['world_key'] == world_key and metadata['training_seed'] == seed,
            'World metadata seed/identity differs from the execution row')
    t = execution['training']
    d = design['training']
    require(t['steps'] == d['steps'] == STEPS and t['batch_size'] == d['batch_size'] == BATCH
            and t['learning_rate'] == d['learning_rate'] == 1e-06 and d['rounds'] == ROUNDS
            and d['presentations_per_fragment'] == ROUNDS and d['precision'] == 'fp32' and t['dtype'] == 'float32'
            and t['optim'] == 'adamw_torch' and t['fused'] is False and t['gradient_accumulation_steps'] == 1
            and not any(t[k] for k in ('bf16', 'fp16', 'tf32', 'gradient_checkpointing')), 'Training recipe differs from the frozen design')
    training = deepcopy(t)
    training.update(seed=seed, data_seed=seed)
    return dict(config_path=str(path.resolve()), world_key=world_key, world=world, world_id=row['world_id'], worker_id=worker,
                dataset_dir=row['dataset_dir'], arm_order=list(row['arm_order']), training=training, model=execution['model'],
                limits=execution['limits'], environment=execution['environment'], frozen_files=execution['frozen_files'],
                execution=execution)


def stage_identity(config_path, c):
    return dict(config_sha256=file_hash(config_path), execution_config_sha256=file_hash(config_path),
        runner_sha256=file_hash(__file__), design_sha256=DESIGN_SHA, amendment_sha256=AMENDMENT_SHA,
        data_manifest_sha256=DATA_SHA, experiment_id=EXPERIMENT_ID, execution_id=c['execution']['execution_id'],
        worker_id=c['worker_id'], part_id=c['worker_id'], world=c['world'], world_key=c['world_key'], world_id=c['world_id'],
        new_generated_world=True, real_data_world=True, cohort_role='prospective_real_data_controlled_exposure_block1',
        prospective_frozen_design=True, development_only=False, statistical_confirmation_claimed=False,
        base_model_id=c['model']['id'], base_revision=c['model']['revision'], base_initial_state_sha256=BASE_SHA,
        training_seed=c['training']['seed'])


def validate_world_output(path, c, root=None):
    root = ROOT if root is None else Path(root)
    path = Path(path).absolute()
    prefix = c['execution']['run_prefix']
    require(path.name == c['world_key'] and path.parent.name.startswith(prefix) and len(path.parent.name) > len(prefix)
            and path.parent.parent == root/'evidence/controlled_scientific',
            'Output does not identify this block-1 worker run and world')


def _is_int(value, low, high):
    return type(value) is int and low <= value < high


def validate_schedule(meta, fragments, policy, world):
    require(policy in POLICIES and isinstance(meta, dict) and set(meta) == SCHEDULE_KEYS
            and meta['policy'] == policy and meta['world'] == world, 'Unknown, mislabeled or extended policy schedule')
    require(isinstance(fragments, np.ndarray) and fragments.shape == (FRAGMENTS, CONTEXT+HORIZON)
            and fragments.dtype == np.float32 and np.isfinite(fragments).all(), 'Training fragment shape/dtype/nonfinite changed')
    require(meta['fragments'] == FRAGMENTS and meta['rounds'] == ROUNDS and meta['batch_size'] == BATCH
            and meta['fragment_kinds'] == FRAGMENT_KINDS, 'Fragment layout or round structure changed')
    exposed = meta['probe_slot_exposed']
    require(isinstance(exposed, list) and len(exposed) == UNITS and all(_is_int(x, 0, 2) for x in exposed)
            and sum(exposed) == EXPOSED_UNITS[policy], 'Probe-slot exposure list changed')
    batches = meta['batches']
    require(isinstance(batches, list) and len(batches) == STEPS, 'Policy schedule must contain 96 batches')
    per_round = STEPS//ROUNDS
    slots = []
    for index, batch in enumerate(batches):
        require(isinstance(batch, dict) and set(batch) == {'optimizer_step', 'round', 'fragment_ids'}
                and _is_int(batch['optimizer_step'], index, index+1) and _is_int(batch['round'], index//per_round, index//per_round+1),
                'Policy batch step/round changed')
        ids = batch['fragment_ids']
        require(isinstance(ids, list) and len(ids) == BATCH and len(set(ids)) == BATCH
                and all(_is_int(i, 0, FRAGMENTS) for i in ids), 'Policy batch fragment ids changed')
        slots.append(list(ids))
    for r in range(ROUNDS):
        require(sorted(i for ids in slots[r*per_round:(r+1)*per_round] for i in ids) == list(range(FRAGMENTS)),
                'Each round must present every fragment exactly once')
    require(Counter(i for ids in slots for i in ids) == Counter({i: ROUNDS for i in range(FRAGMENTS)}),
            'Each fragment must be presented exactly three times')
    return slots


def load_training(c, policy):
    require(policy in POLICIES, 'Unknown training policy')
    directory = ROOT/c['dataset_dir']/policy
    with np.load(directory/'train.npz', allow_pickle=False) as archive:
        require(set(archive.files) == {'fragments'}, 'Unexpected policy training arrays')
        fragments = archive['fragments'].copy()
    meta = read_json(directory/'schedule.json')
    return fragments, meta, validate_schedule(meta, fragments, policy, c['world'])


def validate_assignments(masks):
    require(isinstance(masks, dict) and set(masks) == set(POLICIES), 'Assignment archive changed')
    for name, mask in masks.items():
        require(isinstance(mask, np.ndarray) and mask.shape == (UNITS,) and mask.dtype == np.int8 and np.isin(mask, [0, 1]).all(),
                'Assignment shape/dtype/values changed: '+name)
    per_pair = lambda m: m.reshape(UNITS//2, 2).sum(axis=1)
    require(not masks['C'].any(), 'C must expose no evaluation unit')
    require(np.all(per_pair(masks['Z']) == 1) and np.all(per_pair(masks['R']) == 1), 'Z and R must expose exactly one unit per en/de pair')
    require(np.array_equal(masks['Z_complement'], (1-masks['Z']).astype(np.int8)), 'Z_complement must equal 1 - Z')
    require(np.all(per_pair(masks['L']) <= 1), 'L must expose at most one unit per pair')
    for name in POLICIES:
        size = UNITS//STRATA
        require(int(masks[name].sum()) == EXPOSED_UNITS[name]
                and all(int(masks[name][size*s:size*s+size].sum()) == EXPOSED_UNITS[name]//STRATA for s in range(STRATA)),
                'Policy saturation differs across similarity strata: '+name)
    return masks


def load_assignments(c):
    with np.load(ROOT/c['dataset_dir']/'assignments.npz', allow_pickle=False) as archive:
        require(set(archive.files) == set(POLICIES), 'Assignment archive changed')
        masks = {key: archive[key].copy() for key in archive.files}
    return validate_assignments(masks)


def frozen_scale(pre_context):
    pc = np.asarray(pre_context).astype(np.float64)
    return np.mean(np.abs(pc[:, 7:]-pc[:, :-7]), axis=1).astype(np.float32)


def validate_evaluation_arrays(ev, c):
    require(isinstance(ev, dict) and set(ev) == set(EVALUATION_KEYS), 'Evaluation fields changed')
    for period in PERIODS:
        for suffix, shape in (('context', (UNITS, CONTEXT)), ('target', (UNITS, HORIZON))):
            a = ev[period+'_'+suffix]
            require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all() and (a >= 0).all(),
                    'Evaluation shape/dtype/finite/nonnegative mismatch: '+period+'_'+suffix)
    scale = ev['scale_lag7_fixed_pre_context']
    require(isinstance(scale, np.ndarray) and scale.dtype == np.float32 and scale.shape == (UNITS,)
            and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid frozen scale')
    require(np.array_equal(scale, frozen_scale(ev['pre_context'])), 'Frozen lag-7 scale changed')
    require(np.array_equal(ev['post_near_context'], np.concatenate([ev['pre_context'][:, HORIZON:], ev['pre_target']], axis=1)),
            'post_near context no longer immediately follows the pre target window')
    return load_assignments(c)


def evaluation_contexts(ev):
    return np.concatenate([ev[period+'_context'] for period in PERIODS], axis=0)


def evaluation_targets(ev):
    return np.stack([ev[period+'_target'] for period in PERIODS])


def validate_world_metadata(c, masks):
    directory = ROOT/c['dataset_dir']
    meta = read_json(directory/'world_metadata.json')
    require(isinstance(meta, dict) and set(meta) == METADATA_KEYS, 'World metadata fields changed')
    require(meta['world'] == c['world'] and meta['world_key'] == c['world_key'] and meta['training_seed'] == c['training']['seed']
            and meta['periods'] == list(PERIODS), 'World metadata identity differs')
    require(meta['windows'] == read_json(ROOT/DESIGN)['windows'], 'World windows differ from the frozen design')
    units = meta['units']
    require(isinstance(units, list) and len(units) == UNITS and len(meta['reserve_pages']) == UNITS, 'Unit or reserve roster changed')
    for i, unit in enumerate(units):
        require(unit['unit_id'] == i and unit['pair_id'] == i//2 and unit['stratum'] == i//(UNITS//STRATA)
                and unit['language'] == ('en', 'de')[i % 2], 'Unit/pair/stratum layout changed')
        if i % 2:
            require(unit['similarity'] == units[i-1]['similarity'] and unit['fetch_order'] == units[i-1]['fetch_order'],
                    'Pair members disagree on similarity/order')
    require(meta['evaluation_sha256'] == file_hash(directory/'evaluation.npz')
            and meta['assignments_sha256'] == file_hash(directory/'assignments.npz'), 'World metadata file binding differs')
    require(set(meta['policies']) == set(POLICIES), 'World metadata policy roster changed')
    for policy in POLICIES:
        audit = meta['policies'][policy]
        require(audit['exposed_units'] == np.flatnonzero(masks[policy]).tolist() and audit['saturation'] == SATURATION[policy]
                and audit['canonical_pre_windows'] == EXPOSED_UNITS[policy]
                and audit['canonical_presentations_planned'] == CANONICAL_DOSE[policy] and audit['post_target_exact_hits'] == 0,
                'World metadata policy audit differs: '+policy)
        for name in ('train.npz', 'schedule.json'):
            require(audit['files'][name]['sha256'] == file_hash(directory/policy/name), 'Policy file binding differs: '+policy+'/'+name)
    return meta


def exact_hits(fragments, targets):
    """Every (fragment, start, target row) where a 16-value window is byte-identical to a target row."""
    index = {}
    for i, row in enumerate(np.ascontiguousarray(targets, dtype=np.float32)):
        index.setdefault(row.tobytes(), []).append(i)
    hits = []
    for f, row in enumerate(np.ascontiguousarray(fragments, dtype=np.float32)):
        for start in range(row.shape[0]-HORIZON+1):
            for i in index.get(row[start:start+HORIZON].tobytes(), ()):
                hits.append((f, start, i))
    return hits


def verify_preflight(output, identity):
    result = read_json(output/'preflight.json')
    require(result['status'] == 'passed' and all(result.get(k) == v for k, v in identity.items()), 'Preflight identity changed')
    verify_record(output/'gate_receipt.json', result['gate_receipt'])
    receipt = read_json(output/'gate_receipt.json')
    run_id = result['batch_run_id']
    relative = 'evidence/controlled_startup/'+run_id+'_b8_gate/result.json'
    prefix = f"real_exposure_v01_worker{identity['worker_id']}_"
    require(isinstance(run_id, str) and run_id.startswith(prefix) and len(run_id) > len(prefix) and Path(run_id).name == run_id
            and result['gate_batch_run_id'] == run_id+'_b8_gate' and result['gate_result_relative_path'] == relative
            and receipt['status'] == 'passed' and receipt['batch_run_id'] == run_id
            and receipt['gate_result_relative_path'] == relative, 'Engineering gate receipt/run identity mismatch')
    require(result['batch_gpu_name'] == validate_gate_hardware(receipt['result']), 'Preflight GPU differs from its engineering gate')
    require(sorted(result['intended_batches']) == sorted(POLICIES), 'Preflight omits a required policy')
    hashes = result['intended_evaluation_context_hashes']
    require(isinstance(hashes, list) and len(hashes) == 24 and all(isinstance(h, str) and len(h) == 64
            and set(h) <= set('0123456789abcdef') for h in hashes), 'Preflight evaluation input hashes differ')
    return result


def validate_gate_hardware(gate):
    """Bind the actual allowed A100 model after the unchanged two-update full-model gate."""
    p = gate['platform']
    probe = gate['cuda_device_probe']
    require(p['cuda_device_name'] in ALLOWED_GPUS and p['cuda_capability'] == [8, 0] and p['visible_gpu_count'] == 1
            and p['cuda_available'] is True and p['python'] == '3.12.11' and p['compiled_cuda'] == '13.2'
            and p['torch_runtime_version'] == '2.15.0+cu132', 'Engineering gate GPU/build differs from the block-1 contract')
    drivers = probe['driver_versions']
    require(probe['arithmetic_probe_passed'] is True and isinstance(drivers, list) and len(drivers) == 1
            and int(str(drivers[0]).split('.')[0]) >= 580, 'Engineering gate driver/probe failed')
    return p['cuda_device_name']


def validate_gate(path, c):
    """Full-model gate: exact base fingerprint, artifacts, gate source and two-update ledger; no study data."""
    path = Path(path)
    gate = read_json(path)
    require(gate['status'] == 'passed' and gate['device'] == 'cuda' and gate['batch_size'] == BATCH and gate['planned_steps'] == 2
            and gate['gradient_accumulation_steps'] == 1 and gate['actual_verified_optimizer_updates'] == 2
            and gate['actual_forward_calls'] == 2 and gate['actual_consumed_training_examples'] == 16
            and gate['base_all_state_unchanged'] is True and gate['base_initial_state_sha256'] == BASE_SHA
            and gate['base_final_state_sha256'] == BASE_SHA and gate['expected_base_initial_state_sha256'] == BASE_SHA,
            'Fresh full-model B8 two-update CUDA engineering gate did not pass')
    require(all(gate[k] is False for k in ['study_dataset_opened', 'evaluation_data_opened', 'scientific_C_E_experiment',
            'effect_metrics_computed']), 'Gate used scientific data/results')
    require(gate['model'] == c['model']['id'] == MODEL['id'] and gate['revision'] == c['model']['revision'] == MODEL['revision']
            and gate['dtype'] == 'float32' and gate['finetune_mode'] == 'full', 'Gate model/settings mismatch')
    require(gate['artifact_hashes'] == {name: item['sha256'] for name, item in MODEL['artifacts'].items()},
            'Gate base artifacts differ from the full Chronos-2 pin')
    quantiles = gate['native_quantiles']
    require(isinstance(quantiles, list) and len(quantiles) == MODEL['native_quantiles'] and quantiles.count(0.5) == 1,
            'Gate native quantile head differs')
    hashes = gate['script_hashes']
    require(set(hashes) == {GATE_SCRIPT, RUNTIME_SCRIPT}
            and all(hashes[name] == c['frozen_files']['scripts/'+name]['sha256'] for name in (GATE_SCRIPT, RUNTIME_SCRIPT)),
            'Gate source differs from frozen version')
    audit = read_json(path.parent/'audit.json')
    expected = read_json(path.parent/'intended_schedule.json')['batches']
    require(len(expected) == 2 and all(len(b['fragment_ids']) == BATCH for b in expected), 'Gate B8 schedule missing')
    background = path.parent/'engineering_background.npz'
    require(file_hash(background) == gate['engineering_data_sha256'], 'Gate engineering data hash differs')
    with np.load(background, allow_pickle=False) as data:
        require(set(data.files) == {'fragments'}, 'Unexpected engineering background fields')
        fragments = data['fragments'].copy()
    require(fragments.shape == (BATCH, CONTEXT+HORIZON) and fragments.dtype == np.float32 and np.isfinite(fragments).all(),
            'Gate engineering fragments are not finite float32 B8/C128/H16')
    require(expected_input_batches(fragments, [list(range(BATCH))]*2) == expected, 'Gate intended input hashes differ from saved engineering data')
    require(legacy.validate_ledger(audit, expected, 2, BATCH, base_sha=BASE_SHA) == gate['clone_final_state_sha256'],
            'Gate terminal state differs')
    return dict(status='passed', result=gate, files={n: record(path.parent/n) for n in
                ['result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz']})


def validate_fresh_gate_path(output, gate_path):
    expected = ROOT/'evidence/controlled_startup'/(Path(output).absolute().parent.name+'_b8_gate')/'result.json'
    supplied = Path(gate_path).absolute()
    require(supplied == expected and supplied.resolve() == supplied,
            'Engineering gate must belong to the same fresh worker run, not a historical result')


def do_preflight(output, c, identity, gate_path):
    validate_fresh_gate_path(output, gate_path)
    gate = validate_gate(gate_path, c)  # before any scientific array load
    batch_gpu_name = validate_gate_hardware(gate['result'])
    require(tuple(c['environment']['gpu_names_allowed_exact']) == ALLOWED_GPUS, 'Reviewed GPU allowlist changed')
    for previous in output.parent.glob('world_*/preflight.json'):
        require(read_json(previous)['batch_gpu_name'] == batch_gpu_name, 'GPU model changed within this worker batch')
    gate.update(batch_run_id=output.parent.name, gate_result_relative_path=Path(gate_path).absolute().relative_to(ROOT).as_posix())
    write_json(output/'gate_receipt.json', gate)
    directory = ROOT/c['dataset_dir']
    with np.load(directory/'evaluation.npz', allow_pickle=False) as archive:
        ev = {key: archive[key].copy() for key in archive.files}
    masks = validate_evaluation_arrays(ev, c)
    validate_world_metadata(c, masks)
    control, _, control_slots = load_training(c, 'C')
    require(np.array_equal(control[128:PROBE_OFFSET, HORIZON:], ev['pre_context']),
            'Internal pre-context fragments no longer end with the evaluation pre context')
    post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
    require(exact_hits(control, ev['pre_target']) == [] and exact_hits(control, post_targets) == [],
            'Control contains an evaluation target window')
    probe_true = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1)
    reports, intended = {}, {}
    for policy in c['arm_order']:
        fragments, meta, slots = load_training(c, policy)
        mask = masks[policy]
        exposed = np.flatnonzero(mask)
        require(meta['probe_slot_exposed'] == mask.tolist(), 'Schedule exposure list differs from the frozen assignment')
        require(slots == control_slots, 'Policy batches differ from the common world schedule')
        expected = control.copy()
        expected[PROBE_OFFSET+exposed] = probe_true[exposed]
        require(np.array_equal(fragments, expected), 'Policy differs from C beyond its assigned probe slots')
        pre_hits = exact_hits(fragments, ev['pre_target'])
        require(pre_hits == [(PROBE_OFFSET+int(i), CONTEXT, int(i)) for i in exposed], 'Unexpected exact pre-target exposure pattern')
        require(exact_hits(fragments, post_targets) == [], 'A post target entered the training set')
        changed = np.any(fragments != control, axis=1)
        reports[policy] = dict(policy_exposed_units=int(mask.sum()), exposed_unit_ids=exposed.tolist(), saturation=SATURATION[policy],
            planned_canonical_window_presentations=CANONICAL_DOSE[policy], exact_pre_target_hits=len(pre_hits),
            post_target_exact_hits=0, changed_fragment_rows_vs_C=int(changed.sum()),
            changed_scalars_vs_C=int(np.count_nonzero(fragments != control)),
            training_file=record(directory/policy/'train.npz'), schedule_file=record(directory/policy/'schedule.json'))
        intended[policy] = expected_input_batches(fragments, slots)
    contexts = evaluation_contexts(ev)
    write_json(output/'preflight.json', dict(status='passed', created_utc=now(), **identity,
        batch_run_id=output.parent.name, batch_gpu_name=batch_gpu_name, gate_batch_run_id=output.parent.name+'_b8_gate',
        gate_result_relative_path=gate['gate_result_relative_path'], gate_receipt=record(output/'gate_receipt.json'),
        arm_order=c['arm_order'], policy_order_rule=POLICY_ORDER_RULE, policies=reports, intended_batches=intended,
        intended_evaluation_context_hashes=[array_hash(contexts[i:i+BATCH]) for i in range(0, len(contexts), BATCH)],
        evaluation_period_order=list(PERIODS), world_metadata_file=record(directory/'world_metadata.json'),
        evaluation_arrays_loaded=True,
        evaluation_load_scope='Frozen real-data provenance, exact exposure/leak and fixed-scale checks only; no scoring',
        actual_training_updates=0, model_predictions_generated=False, scientific_effects_computed=False,
        effect_metrics_computed=False))


def validate_ledger(audit, expected, steps, batch_size, arm=None, world_id=None):
    return legacy.validate_ledger(audit, expected, steps, batch_size, BASE_SHA, arm, world_id)


def ledger_keys(policy, identity):
    return dict(policy_id=policy, world_key=identity['world_key'], worker_id=identity['worker_id'],
                execution_config_sha256=identity['execution_config_sha256'])


def validate_policy_ledger_identity(audit, policy, identity):
    keys = ledger_keys(policy, identity)
    require(all(audit['metadata'].get(k) == v for k, v in keys.items()), 'Ledger policy/world/config metadata mismatch')
    require(audit['metadata'].get('seed') == identity['training_seed'] and audit['metadata'].get('model_revision') == identity['base_revision']
            and audit['metadata'].get('model_id') == identity['base_model_id']
            and audit['metadata'].get('base_initial_state_sha256') == BASE_SHA, 'Ledger seed/base identity mismatch')
    require(all(all(event.get(k) == v for k, v in keys.items()) for event in audit['events']), 'Event lost policy/world/config identity')


def completed_dose(audit, meta, policy):
    require(policy in POLICIES and meta['policy'] == policy, 'Completed dose policy differs')
    commits = [e for e in audit['events'] if e['kind'] == 'update_completed']
    require(len(commits) == STEPS, 'Incomplete committed update count')
    ids = [i for e in commits for i in e['fragment_ids']]
    counts = Counter(ids)
    require(counts == Counter({i: ROUNDS for i in range(FRAGMENTS)}), 'Completed fragment dose differs')
    exposed = meta['probe_slot_exposed']
    require(isinstance(exposed, list) and len(exposed) == UNITS and sum(exposed) == EXPOSED_UNITS[policy], 'Exposure list differs')
    canonical = sum(1 for i in ids if i >= PROBE_OFFSET and exposed[i-PROBE_OFFSET] == 1)
    require(canonical == CANONICAL_DOSE[policy], 'Actual canonical probe dose differs')
    return dict(policy_id=policy, fragment_presentations=len(ids), unique_fragments=len(counts),
        per_fragment_presentations={str(i): counts[i] for i in sorted(counts)}, label_scalar_presentations=len(ids)*HORIZON,
        exposed_evaluation_units=int(sum(exposed)), canonical_target_pre_window_presentations=canonical,
        canonical_target_pre_label_presentations=canonical*HORIZON,
        scope='Only committed optimizer updates counted; canonical = an evaluation pre target in its probe slot under this policy')


def cached_base(c):
    from huggingface_hub import hf_hub_download
    require(c['model'] == MODEL, 'Only the reviewed full Chronos-2 base may be loaded')
    snapshot = None
    for name, entry in MODEL['artifacts'].items():
        cached = Path(hf_hub_download(MODEL['id'], name, revision=MODEL['revision'], local_files_only=True, token=False)).absolute()
        require(cached.name == name and cached.parent.name == MODEL['revision'] and cached.parent.parent.name == 'snapshots'
                and cached.parent.parent.parent.name == CACHE_REPO_DIR, 'Wrong local model cache repository/revision')
        verify_record(cached, entry)
        require(snapshot is None or snapshot == cached.parent, 'Model files came from different snapshots')
        snapshot = cached.parent
    return snapshot


def cuda_runtime(report, c):
    torch, rt = legacy.cuda_runtime(report)
    environment = c['environment']
    name = torch.cuda.get_device_name(0)
    capability = list(torch.cuda.get_device_capability(0))
    require(tuple(environment['gpu_names_allowed_exact']) == ALLOWED_GPUS and name in ALLOWED_GPUS
            and name == c['batch_gpu_name'] and torch.cuda.device_count() == environment['device_count'],
            'GPU differs from the allowlist or from this worker engineering gate')
    for package, expected in environment['required_packages'].items():
        require(version(package) == expected, 'Runtime package differs: '+package)
        report['versions'][package] = version(package)
    require(torch.version.cuda == environment['torch_cuda'], 'CUDA build differs from execution contract')
    driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    report['platform'].update(system=platform.system(), machine=platform.machine())
    report['historical_environment_contract'] = dict(cuda_device_name=name, batch_gpu_name=c['batch_gpu_name'],
        capability=capability, driver_version=driver, device_count=torch.cuda.device_count(),
        historical_driver=environment['historical_driver'], driver_matches_historical=driver == environment['historical_driver'],
        accepted=True, driver_compatibility_gate_passed=True, bitwise_common_random_numbers_verified=False)
    verify_runtime_record(report, c)
    return torch, rt


def verify_runtime_record(report, c, expected_gpu=None):
    expected = c['environment']
    actual = report['historical_environment_contract']
    p = report['platform']
    require(tuple(expected['gpu_names_allowed_exact']) == ALLOWED_GPUS, 'Reviewed GPU allowlist changed')
    bound = actual['batch_gpu_name']
    require(bound in ALLOWED_GPUS and (expected_gpu is None or bound == expected_gpu), 'Recorded GPU differs from this worker engineering gate')
    require(report['versions'] == expected['required_packages'], 'Recorded package provenance differs')
    require(p['python'] == '3.12.11' and p['system'] == 'Linux' and p['machine'] == 'x86_64'
            and p['cuda_device_name'] == actual['cuda_device_name'] == bound and p['compiled_cuda'] == expected['torch_cuda']
            and actual['device_count'] == 1 and p['capability'] == actual['capability'] == [8, 0], 'Recorded platform/GPU differs')
    require(actual['accepted'] is True and actual['driver_compatibility_gate_passed'] is True
            and actual['historical_driver'] == expected['historical_driver']
            and actual['driver_matches_historical'] == (actual['driver_version'] == expected['historical_driver'])
            and int(str(actual['driver_version']).split('.')[0]) >= 580
            and actual['bitwise_common_random_numbers_verified'] is False, 'Recorded driver compatibility differs')
    probe = report['cuda_device_probe']
    precision = report['precision']
    require(probe['arithmetic_probe_passed'] is True and probe['driver_versions'] == [actual['driver_version']]
            and precision['dtype'] == 'float32' and all(precision[k] is False for k in
            ['matmul_tf32', 'cudnn_tf32', 'cudnn_benchmark', 'exact_bitwise_reproducibility_claimed']),
            'Recorded CUDA arithmetic/precision differs')


def bind_batch_gpu(c, preflight):
    name = preflight['batch_gpu_name']
    require(name in c['environment']['gpu_names_allowed_exact'], 'Preflight uses an unreviewed GPU')
    result = dict(c)
    result['batch_gpu_name'] = name
    return result


def verify_serialized_weights(path, state):
    # NumPy backend reads the actual safetensors file; no Torch import or model instantiation.
    from safetensors import safe_open
    with safe_open(str(path), framework='numpy') as saved:
        require(set(saved.keys()) == set(state['tensors']), 'Serialized tensor names differ')
        for name in saved.keys():
            tensor = saved.get_tensor(name)
            require(tensor.dtype == np.float32 and np.isfinite(tensor).all(), 'Serialized weight precision/finite mismatch')
            item = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=array_hash(tensor))
            require(item == state['tensors'][name], 'Serialized weight tensor differs from committed final state')


def verify_arm(output, policy, c, identity):
    require(policy in POLICIES, 'Unknown policy result')
    directory = output/'arms'/policy
    result = read_json(directory/'result.json')
    require(result['status'] == 'passed' and result.get('arm') == policy and result.get('policy_id') == policy
            and all(result.get(k) == v for k, v in identity.items()), 'Training policy identity/status mismatch')
    require(result['configuration'] == c['training'] and result['final_weights_serialization_verified'] is True,
            'Training configuration or serialization verification differs')
    require(result['evaluation_arrays_loaded'] is False and result['effect_metrics_computed'] is False
            and result['resume_supported'] is False, 'Training/evaluation boundary or fresh-run contract changed')
    require(result['actual_verified_optimizer_updates'] == STEPS and result['actual_forward_calls'] == STEPS
            and result['actual_consumed_training_examples'] == STEPS*BATCH and result['base_all_state_unchanged'] is True,
            'Incomplete actual policy training')
    require(result['base_initial_state_sha256'] == result['base_final_state_sha256'] == BASE_SHA, 'Policy base changed')
    preflight = verify_preflight(output, identity)
    verify_runtime_record(result, c, expected_gpu=preflight['batch_gpu_name'])
    for name, item in result['artifacts'].items():
        path = directory/name
        require(path.resolve().is_relative_to(directory.resolve()), 'Training artifact path escaped')
        verify_record(path, item)
    required = {'final_model/config.json', 'final_model/model.safetensors', 'audit.json', 'intended_schedule.json',
                'clone_final_state.json', 'base_initial_state.json', 'base_final_state.json'}
    require(required <= set(result['artifacts']), 'Missing actual weights/state/audit artifacts')
    audit = read_json(directory/'audit.json')
    intended = read_json(directory/'intended_schedule.json')
    require(intended['arm'] == policy and intended['world_id'] == c['world_id'], 'Intended input policy/world differs')
    expected = intended['batches']
    require(expected == preflight['intended_batches'][policy], 'Training inputs differ from frozen preflight')
    validate_policy_ledger_identity(audit, policy, identity)
    final = validate_ledger(audit, expected, STEPS, BATCH, arm=policy, world_id=c['world_id'])
    require(final == result['clone_final_state_sha256'], 'Committed final state differs from serialized result')
    meta = read_json(ROOT/c['dataset_dir']/policy/'schedule.json')
    require(completed_dose(audit, meta, policy) == result['actual_dose'], 'Completed policy dose differs')
    initial = verify_saved_state(directory/'base_initial_state.json', BASE_SHA)
    require(initial == verify_saved_state(directory/'base_final_state.json', BASE_SHA), 'Base state manifest changed')
    state = verify_saved_state(directory/'clone_final_state.json', final)
    verify_serialized_weights(directory/'final_model/model.safetensors', state)
    return result


def require_training_order(output, policy, c, identity):
    require(policy in c['arm_order'], 'Policy outside planned order')
    verify_evaluation(output, 'F', c, identity, _load_predictions=False)
    position = c['arm_order'].index(policy)
    for previous in c['arm_order'][:position]:
        verify_evaluation(output, previous, c, identity, _load_predictions=False)
    for future in c['arm_order'][position+1:]:
        require(not (output/'arms'/future).exists() and not (output/'evaluation'/future).exists(),
                'Future policy exists before its predecessor')


def do_train(output, arm, c, identity):
    preflight = verify_preflight(output, identity)
    require(preflight['batch_run_id'] == output.parent.name, 'Preflight belongs to a different live worker run')
    c = bind_batch_gpu(c, preflight)
    require_training_order(output, arm, c, identity)
    directory = output/'arms'/arm
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    trainer = ledger = base = None
    report = dict(status='initializing', created_utc=now(), arm=arm, policy_id=arm, **identity,
        evaluation_arrays_loaded=False, effect_metrics_computed=False,
        actual_verified_optimizer_updates=0, actual_forward_calls=0, actual_consumed_training_examples=0,
        configuration=c['training'], resume_supported=False, optimizer_checkpoint_saved=False,
        hard_timeout_seconds=c['limits']['train_seconds'])
    path = directory/'result.json'
    write_json(path, report)
    try:
        torch, rt = cuda_runtime(report, c)
        from chronos import Chronos2Pipeline
        from chronos.chronos2.model import Chronos2Model
        from transformers import TrainingArguments
        fragments, meta, schedule = load_training(c, arm)
        intended = rt.expected_batches(fragments, schedule)
        require(intended == verify_preflight(output, identity)['intended_batches'][arm], 'Runtime input expectations differ from preflight')
        write_json(directory/'intended_schedule.json', dict(arm=arm, world_id=c['world_id'], batches=intended))
        reset_seed(torch, c['training']['seed'])
        base = Chronos2Pipeline.from_pretrained(str(cached_base(c)), device_map='cuda:0', dtype=torch.float32,
                                                local_files_only=True).model
        base.eval()
        for p in base.parameters():
            p.requires_grad_(False)
        initial = rt.state_snapshot(base)
        require(initial['sha256'] == BASE_SHA, 'Loaded base differs from the frozen full Chronos-2 initial state')
        write_json(directory/'base_initial_state.json', initial)
        clone = Chronos2Model(deepcopy(base.config)).to(device='cuda:0', dtype=torch.float32)
        clone.load_state_dict(base.state_dict())
        for p in clone.parameters():
            p.requires_grad_(True)
        require(rt.state_snapshot(clone)['sha256'] == BASE_SHA, 'Fresh clone initial state differs')
        base_params = dict(base.named_parameters())
        require(all(p.data_ptr() != base_params[n].data_ptr() for n, p in clone.named_parameters()),
                'Clone shares parameter storage with base')
        report.update(base_initial_state_sha256=BASE_SHA, parameter_count=sum(p.numel() for p in clone.parameters()),
                      trainable_parameter_count=sum(p.numel() for p in clone.parameters() if p.requires_grad))
        keys = ledger_keys(arm, identity)

        class ScientificLedger(rt.AuditLedger):
            def persist(self):
                self.data['scientific_effect_experiment'] = True
                super().persist()

            def event(self, kind, **fields):
                fields.update(arm=arm, world_id=c['world_id'], **keys)
                if kind == 'finite_native_training_loss':
                    fields['scope'] = 'Native training diagnostic only; not a held-out score or exposure-effect estimate'
                super().event(kind, **fields)
        ledger = ScientificLedger(directory/'audit.json', intended,
            dict(arm=arm, world_id=c['world_id'], **keys, base_initial_state_sha256=BASE_SHA,
                 seed=c['training']['seed'], model_revision=c['model']['revision'], model_id=c['model']['id']),
            deadline_seconds=max(1, c['limits']['train_seconds']-(time.monotonic()-started)))
        dataset = rt.ScheduledChronos2Dataset(fragments, schedule, ledger)
        t = c['training']
        kwargs = {k: t[k] for k in ['learning_rate', 'weight_decay', 'adam_beta1', 'adam_beta2', 'adam_epsilon',
            'max_grad_norm', 'lr_scheduler_type', 'warmup_steps', 'optim', 'gradient_accumulation_steps',
            'dataloader_num_workers', 'dataloader_pin_memory', 'dataloader_persistent_workers', 'bf16', 'fp16', 'tf32',
            'gradient_checkpointing', 'remove_unused_columns', 'eval_strategy', 'save_strategy', 'load_best_model_at_end',
            'seed', 'data_seed']}
        args = TrainingArguments(output_dir=str(directory/'trainer'), per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=BATCH, max_steps=STEPS, use_cpu=False, report_to='none', logging_strategy='no',
            logging_nan_inf_filter=False, disable_tqdm=True, **kwargs)
        require(args.device.type == 'cuda', 'Training device fallback is forbidden')
        trainer = rt.AuditedChronos2Trainer(model=clone, args=args, train_dataset=dataset, audit_ledger=ledger)
        report['status'] = 'training'
        write_json(path, report)
        train_start = time.monotonic()
        trainer.train()
        rt.synchronize()
        report['training_elapsed_seconds_including_audit'] = time.monotonic()-train_start
        require(trainer.state.global_step == STEPS and trainer.pending is None, 'Uncommitted or short training')
        final = rt.state_snapshot(clone)
        base_final = rt.state_snapshot(base)
        require(base_final == initial, 'Frozen base changed')
        ledger.data['status'] = 'passed'
        ledger.persist()
        require(validate_ledger(ledger.data, intended, STEPS, BATCH, arm=arm, world_id=c['world_id']) == final['sha256'],
                'Final state differs from actual update chain')
        validate_policy_ledger_identity(ledger.data, arm, identity)
        report['actual_dose'] = completed_dose(ledger.data, meta, arm)
        trainer.close_audit_hooks()
        trainer = None
        write_json(directory/'clone_final_state.json', final)
        write_json(directory/'base_final_state.json', base_final)
        checkpoint_temp = directory/'final_model.tmp'
        clone.save_pretrained(str(checkpoint_temp), safe_serialization=True)
        require((checkpoint_temp/'model.safetensors').is_file(), 'Single safetensors model expected')
        checkpoint_temp.rename(directory/'final_model')
        # Reopen actual serialized tensors independently of the live clone.
        from safetensors.torch import load_file
        saved = load_file(str(directory/'final_model/model.safetensors'), device='cpu')
        saved_records = {n: dict(shape=list(x.shape), dtype=str(x.numpy().dtype), sha256=array_hash(x.numpy()))
                         for n, x in sorted(saved.items())}
        require(saved_records == final['tensors'], 'Serialized final weight tensors differ from trained state')
        del saved, saved_records
        artifacts = {str(p.relative_to(directory)): record(p) for p in sorted(directory.rglob('*'))
                     if p.is_file() and p != path and not p.name.endswith('.tmp')}
        report.update(status='passed', base_final_state_sha256=base_final['sha256'], base_all_state_unchanged=True,
            clone_final_state_sha256=final['sha256'], actual_verified_optimizer_updates=STEPS,
            actual_forward_calls=STEPS, actual_consumed_training_examples=STEPS*BATCH, artifacts=artifacts,
            final_weights_serialization_verified=True, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc(),
                      partial_training_may_exist=True)
        if ledger is not None:
            report.update(actual_verified_optimizer_updates=ledger.data['update_completed'],
                actual_forward_calls=ledger.data['forward_attempted'],
                actual_consumed_training_examples=ledger.data['actual_consumed_training_examples'])
            ledger.data.update(status='failed', error_message=str(exc))
            ledger.persist()
        raise
    finally:
        if trainer is not None:
            trainer.close_audit_hooks()
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic()-started)
        write_json(path, report)
        print(json.dumps({k: report[k] for k in ['status', 'arm', 'actual_verified_optimizer_updates']}), flush=True)


def do_evaluate(output, policy, c, identity):
    preflight = verify_preflight(output, identity)
    require(preflight['batch_run_id'] == output.parent.name, 'Preflight belongs to a different live worker run')
    c = bind_batch_gpu(c, preflight)
    require(policy in MODELS, 'Unknown evaluation model')
    if policy == 'F':
        require(not (output/'arms').exists() and not (output/'evaluation').exists(),
                'Frozen F must be evaluated before any policy or other model')
        trained = None
    else:
        require_training_order(output, policy, c, identity)
        trained = verify_arm(output, policy, c, identity)
    expected_state = BASE_SHA if policy == 'F' else trained['clone_final_state_sha256']
    directory = output/'evaluation'/policy
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(status='initializing', created_utc=now(), arm=policy, policy_id=policy, **identity,
        effect_metrics_computed=False, model_predictions_saved=False, actual_forward_calls=0, independent_univariate_inputs=0,
        model_origin='frozen_base' if policy == 'F' else 'fresh_trained_policy',
        training_result=None if policy == 'F' else record(output/'arms'/policy/'result.json'),
        hard_timeout_seconds=c['limits']['evaluation_seconds'])
    path = directory/'result.json'
    write_json(path, report)
    records = []
    keys = ledger_keys(policy, identity)
    try:
        torch, rt = cuda_runtime(report, c)
        from chronos import Chronos2Pipeline
        with np.load(ROOT/c['dataset_dir']/'evaluation.npz', allow_pickle=False) as archive:
            ev = {key: archive[key].copy() for key in archive.files}
        validate_evaluation_arrays(ev, c)
        contexts = evaluation_contexts(ev)
        total = len(contexts)
        reset_seed(torch, c['training']['seed'])
        checkpoint = cached_base(c) if policy == 'F' else output/'arms'/policy/'final_model'
        pipe = Chronos2Pipeline.from_pretrained(str(checkpoint), device_map='cuda:0', dtype=torch.float32, local_files_only=True)
        pipe.model.eval()
        for parameter in pipe.model.parameters():
            parameter.requires_grad_(False)
        before = rt.state_snapshot(pipe.model)
        require(before['sha256'] == expected_state, 'Reloaded model differs from frozen source state')
        write_json(directory/'evaluation_model_state.json', before)
        offset = [0]

        def hook(model, positional, kwargs):
            require(not positional and not model.training, 'Unreviewed inference calling mode')
            require(time.monotonic()-started < c['limits']['evaluation_seconds'], 'Cooperative evaluation deadline')
            count = len(kwargs['context'])
            start = offset[0]
            require(count == BATCH and start+count <= total, 'Unexpected or repeated inference batch')
            arrays = {key: (value.detach().cpu().numpy() if hasattr(value, 'detach') else value) for key, value in kwargs.items()}
            for key in ['context', 'future_covariates', 'group_ids']:
                require(kwargs[key].device.type == 'cuda', 'Inference device fallback forbidden')
            evidence = validate_prediction_batch(arrays, contexts[start:start+count])
            require(arrays['group_ids'].dtype == np.int64 and arrays['future_covariates'].dtype == np.float32,
                    'Inference isolation dtype changed')
            records.append(dict(arm=policy, world_id=c['world_id'], **keys, utc=now(), input_start=start,
                input_end_exclusive=start+count, device='cuda', group_ids=arrays['group_ids'].tolist(),
                group_ids_dtype='int64', num_output_patches=1, **evidence))
            offset[0] += count
            write_json(directory/'prediction_audit.json', dict(status='running', policy_id=policy, **identity, events=records))
        handle = pipe.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            outputs = pipe.predict([row.copy() for row in contexts], prediction_length=HORIZON, batch_size=BATCH,
                context_length=CONTEXT, cross_learning=False, limit_prediction_length=True)
        finally:
            handle.remove()
        require(offset[0] == total == 192 and len(records) == 24, 'Every evaluation context must be forwarded once')
        median = extract_native_median(outputs, pipe.quantiles, total)
        require(median.dtype == np.float32, 'Native prediction dtype differs')
        predictions = median.reshape(len(PERIODS), UNITS, HORIZON)
        temporary = directory/'predictions.npz.tmp'
        with temporary.open('wb') as stream:
            np.savez(stream, median=predictions)
        temporary.replace(directory/'predictions.npz')
        after = rt.state_snapshot(pipe.model)
        require(after == before, 'Evaluation changed model state')
        write_json(directory/'evaluation_state.json', dict(status='passed', policy_id=policy, **identity,
            sha256=before['sha256'], state_unchanged=True, native_quantiles=list(pipe.quantiles),
            prediction_shape=[3, 64, 16], native_prediction_dtype='float32', forward_calls=24,
            independent_univariate_inputs=192, cross_learning=False, period_order=list(PERIODS)))
        write_json(directory/'prediction_audit.json', dict(status='passed', policy_id=policy, **identity,
            events=records, forward_calls=24, independent_inputs=192, cross_learning=False, period_order=list(PERIODS)))
        report.update(status='passed', model_predictions_saved=True, actual_forward_calls=24,
            independent_univariate_inputs=192, prediction_shape=[3, 64, 16], native_prediction_dtype='float32',
            evaluation_model_state_sha256=before['sha256'], model_state_unchanged=True,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),
            artifacts={item.name: record(item) for item in sorted(directory.iterdir()) if item.is_file() and item != path})
        del outputs, pipe
        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as exc:
        report.update(status='failed', actual_forward_calls=len(records),
            independent_univariate_inputs=sum(event['input_count'] for event in records),
            error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic()-started)
        write_json(path, report)
    print(json.dumps(dict(status='passed', policy_id=policy, actual_forward_calls=24, effect_metrics_computed=False)), flush=True)


def verify_evaluation(output, policy, c, identity, _training=None, _load_predictions=True):
    require(policy in MODELS, 'Unknown evaluation model')
    if policy == 'F':
        require(_training is None and not (output/'arms'/'F').exists(), 'F has no training stage or state')
        trained = None
    else:
        trained = verify_arm(output, policy, c, identity) if _training is None else _training
    expected_state = BASE_SHA if policy == 'F' else trained['clone_final_state_sha256']
    directory = output/'evaluation'/policy
    result = read_json(directory/'result.json')
    require(result['status'] == 'passed' and result['arm'] == result['policy_id'] == policy
            and all(result.get(k) == v for k, v in identity.items()), 'Evaluation identity/status mismatch')
    require(result['model_predictions_saved'] is True and result['effect_metrics_computed'] is False
            and result['actual_forward_calls'] == 24 and result['independent_univariate_inputs'] == 192
            and result['prediction_shape'] == [3, 64, 16] and result['native_prediction_dtype'] == 'float32'
            and result['model_state_unchanged'] is True, 'Incomplete single-model evaluation')
    preflight = verify_preflight(output, identity)
    verify_runtime_record(result, c, expected_gpu=preflight['batch_gpu_name'])
    require(result['model_origin'] == ('frozen_base' if policy == 'F' else 'fresh_trained_policy'), 'Prediction model origin differs')
    if policy == 'F':
        require(result['training_result'] is None, 'F must not masquerade as a trained policy')
    else:
        verify_record(output/'arms'/policy/'result.json', result['training_result'])
    require(set(result['artifacts']) == {'predictions.npz', 'prediction_audit.json', 'evaluation_state.json', 'evaluation_model_state.json'},
            'Missing or extra evaluation artifacts')
    for name, item in result['artifacts'].items():
        verify_record(directory/name, item)
    state = read_json(directory/'evaluation_state.json')
    require(state['status'] == 'passed' and state['policy_id'] == policy and all(state.get(k) == v for k, v in identity.items()),
            'Reloaded model state identity changed')
    require(state['sha256'] == result['evaluation_model_state_sha256'] == expected_state
            and state['state_unchanged'] is True and state['forward_calls'] == 24 and state['independent_univariate_inputs'] == 192
            and state['prediction_shape'] == [3, 64, 16] and state['native_prediction_dtype'] == 'float32'
            and state['cross_learning'] is False and state['period_order'] == list(PERIODS)
            and len(state['native_quantiles']) == MODEL['native_quantiles'] and state['native_quantiles'].count(.5) == 1,
            'Evaluation state/median mismatch')
    verify_saved_state(directory/'evaluation_model_state.json', expected_state)
    if _load_predictions:
        with np.load(directory/'predictions.npz', allow_pickle=False) as archive:
            require(set(archive.files) == {'median'}, 'Unexpected saved prediction fields')
            predictions = archive['median'].copy()
        require(predictions.shape == (3, 64, 16) and predictions.dtype == np.float32 and np.isfinite(predictions).all(),
                'Saved native predictions malformed')
    context_hashes = preflight['intended_evaluation_context_hashes']
    audit = read_json(directory/'prediction_audit.json')
    require(audit['status'] == 'passed' and audit['policy_id'] == policy and all(audit.get(k) == v for k, v in identity.items())
            and audit['forward_calls'] == 24 and audit['independent_inputs'] == 192 and audit['cross_learning'] is False
            and audit['period_order'] == list(PERIODS) and len(audit['events']) == 24, 'Prediction ledger identity/counters changed')
    keys = ledger_keys(policy, identity)
    for k, event in enumerate(audit['events']):
        start = k*BATCH
        groups = np.asarray(event['group_ids'], dtype=np.int64)
        require(event['arm'] == policy and event['world_id'] == c['world_id'] and all(event.get(n) == v for n, v in keys.items())
                and event['input_start'] == start and event['input_end_exclusive'] == start+BATCH and event['input_count'] == BATCH
                and event['device'] == 'cuda' and event['num_output_patches'] == 1 and event['group_ids_dtype'] == 'int64'
                and groups.shape == (BATCH,) and len(np.unique(groups)) == BATCH, 'Evaluation forward context/order/isolation mismatch')
        require(event['context_hash'] == context_hashes[k] and event['group_ids_hash'] == array_hash(groups)
                and event['future_covariates_hash'] == array_hash(np.full((BATCH, HORIZON), np.nan, dtype=np.float32)),
                'Evaluation actual input hashes differ')
    return result


def validate_completed_policy(output, policy, c, identity=None):
    output = Path(output)
    if identity is None:
        identity = stage_identity(Path(c['config_path']), c)
    training = None if policy == 'F' else verify_arm(output, policy, c, identity)
    evaluation = verify_evaluation(output, policy, c, identity, _training=training)
    prediction = output/'evaluation'/policy/'predictions.npz'
    return dict(training=training, evaluation=evaluation, prediction_file=str(prediction), prediction_record=record(prediction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['preflight', 'train', 'evaluate'])
    parser.add_argument('--policy', choices=MODELS)
    parser.add_argument('--world', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gate-result', type=Path)
    args = parser.parse_args()
    require((args.stage != 'preflight') == (args.policy is not None), '--policy required only for train/evaluate')
    require((args.stage == 'preflight') == (args.gate_result is not None), '--gate-result required only for preflight')
    require(args.stage != 'train' or args.policy in POLICIES, 'F cannot be trained')
    c = load_world_config(args.config, args.world)
    validate_world_output(args.output, c)
    identity = stage_identity(args.config, c)
    output = legacy.prepare_run(args.output, create=args.stage == 'preflight', root=ROOT)
    try:
        if args.stage == 'preflight':
            do_preflight(output, c, identity, args.gate_result)
        elif args.stage == 'train':
            do_train(output, args.policy, c, identity)
        else:
            do_evaluate(output, args.policy, c, identity)
    except BaseException as exc:
        failure = output/('failure_'+args.stage+('_'+args.policy if args.policy else '')+'.json')
        if not failure.exists():
            write_json(failure, dict(status='failed', stage=args.stage, policy_id=args.policy, created_utc=now(), **identity,
                                     error_type=type(exc).__name__, error_message=str(exc)))
        raise


if __name__ == '__main__':
    main()
