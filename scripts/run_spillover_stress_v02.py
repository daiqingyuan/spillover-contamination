"""Fresh-world supervised CUDA stages for prospective four-policy validation.

NumPy-only contracts import without Torch. Training reads only its own policy
training archive and schedule; saved evaluation targets are used at preflight
and evaluation only. Every model, including F, is evaluated on this new world; no historical predictions enter this runner.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
import run_controlled_replication_world_v01 as legacy
from spillover_parallel_contract_v02 import validate_binding

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'protocol/spillover_execution_v02_part1.json'
CONFIG_HASHES = {'protocol/spillover_execution_v02_part1.json': 'ca4fc9d54e712bf4f580c03d698a755370fa19628608bbe341fdc6a126a22928', 'protocol/spillover_execution_v02_part2.json': '7f8445e0eb073fd68ff4dab886ea56ceb73886389f40f64d27d0f42bb07992d4'}
DESIGN = 'protocol/spillover_design_v01.json'
DESIGN_SHA = 'a6ea71f7df2c047e07a519b9f55da741103cef911c029ffeb779804de55994b0'
DATA = 'data/controlled/spillover_stress_v01'
DATA_SHA = '93af67ec7e80386c689037d9143819bdfb7f82ed103f31124bc9ee7de7e863a3'
POLICIES = ('C', 'E_original', 'E_complement', 'E_random')
MODELS = ('F',)+POLICIES
ASSIGNMENT_KEYS = ('original_Z', 'E_complement', 'E_random')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
BASE_SHA = legacy.BASE_SHA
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
cached_base = legacy.cached_base
reset_seed = legacy.reset_seed
prepare_run = legacy.prepare_run


def parallel_source():
    source_root=Path(__file__).resolve().parents[1]
    names=['protocol/spillover_design_v01.json','protocol/spillover_execution_v02_part1.json',
           'protocol/spillover_execution_v02_part2.json','scripts/run_spillover_stress_v02.py',
           'scripts/aggregate_spillover_stress_v02.py','scripts/analyze_spillover_factorial_v02.py',
           'scripts/spillover_parallel_contract_v02.py']
    return {p:file_hash(source_root/p) for p in names}

def verify_parallel_receipt(output,identity,result):
    verify_record(output/'parallel_binding.json',result['parallel_binding'])
    binding=read_json(output/'parallel_binding.json')
    gpu=validate_binding(binding,identity['part_id'],result['batch_run_id'],parallel_source())
    require(gpu==result['batch_gpu_name'],'Parallel GPU differs from fresh engineering gate')
    return binding


def validate_execution_config(config_path=None, root=ROOT):
    path = Path(config_path) if config_path is not None else root/CONFIG
    relative=str(path.resolve().relative_to(root.resolve()))
    require(relative in CONFIG_HASHES,'Unreviewed execution config path')
    require(file_hash(path)==CONFIG_HASHES[relative],'Frozen execution configuration changed')
    execution = read_json(path)
    require(file_hash(root/DESIGN) == DESIGN_SHA and file_hash(root/DATA/'manifest.json') == DATA_SHA,
            'Scientific design or prepared data manifest changed')
    for relative, item in execution['frozen_files'].items():
        target = (root/relative).resolve()
        require(target.is_relative_to(root.resolve()), 'Frozen input path escaped project')
        verify_record(target, item)
    return execution


def load_world_config(config_path, world_key, root=ROOT):
    execution = validate_execution_config(config_path, root)
    design = read_json(root/DESIGN)
    manifest = read_json(root/DATA/'manifest.json')
    rows = [row for row in design['worlds'] if row['world_key'] == world_key]
    prepared = [row for row in manifest['worlds'] if row['world_key'] == world_key]
    require(len(rows) == len(prepared) == 1, 'World absent or duplicated in frozen design')
    source, derived = rows[0], prepared[0]
    require(source['part_id']==execution['part_id'] and world_key in execution['world_order'],'Cell belongs to another execution part')
    training = deepcopy(design['training'])
    training.update(seed=source['training_seed'], data_seed=source['training_seed'])
    world_id = 'spillover_stress_v01_'+world_key
    dataset_dir = DATA+'/'+world_key
    require(source['world_id']==derived['world_id']==world_id and source['dataset_dir']==dataset_dir,
            'Historical or wrong-world source identity forbidden')
    require(derived['training_seed']==source['training_seed'] and derived['data_seed']==source['data_seed']
        and derived['arm_order']==source['arm_order'] and sorted(source['arm_order'])==sorted(POLICIES),
        'Prepared seed or four-policy order changed')
    return dict(base_world=source['base_world'],group_level=source['group_level'],part_id=source['part_id'],config_path=str(Path(config_path).resolve()),
        world_key=world_key, world_id=world_id, source_world_id=world_id,
        source_dataset_dir=dataset_dir, dataset_dir=dataset_dir, arm_order=source['arm_order'],
        data_seed=source['data_seed'], new_generated_world=True,
        training=training, model=design['model'], limits=execution['limits'],
        environment=execution['environment'], frozen_files=execution['frozen_files'], execution=execution)

def stage_identity(config_path, c):
    return dict(config_sha256=file_hash(config_path), execution_config_sha256=file_hash(config_path),
        runner_sha256=file_hash(__file__), design_sha256=DESIGN_SHA, data_manifest_sha256=DATA_SHA,
        base_world=c['base_world'],group_level=c['group_level'],part_id=c['part_id'],
        world_key=c['world_key'], world_id=c['world_id'], source_world_id=c['source_world_id'],
        new_generated_world=True, data_seed=c['data_seed'],
        cohort_role='prospective_factorial_spillover_stress',
        independent_validation_design=True, development_only=False,
        statistical_confirmation_claimed=False,
        base_revision=c['model']['revision'], experiment_id='spillover_stress_v01',
        execution_id=c['execution']['execution_id'], training_seed=c['training']['seed'])

def validate_world_output(path, c):
    path = Path(path).absolute()
    require(path.name == c['world_key'] and path.parent.name.startswith(c['execution']['run_prefix'])
        and path.parent.parent == ROOT/'evidence/controlled_scientific', 'Output does not identify new policy experiment/world')


def validate_schedule(meta, fragments, policy):
    require(policy in POLICIES and meta['policy'] == policy, 'Unknown or mislabeled policy')
    require(fragments.shape == (192,144) and fragments.dtype == np.float32 and np.isfinite(fragments).all(),
            'Training shape/dtype/nonfinite changed')
    require(len(meta['units']) == 64 and len(meta['fragments']) == 192 and len(meta['batches']) == 96,
            'Policy schedule dimensions changed')
    require([u['unit_id'] for u in meta['units']] == list(range(64))
        and [f['fragment_id'] for f in meta['fragments']] == list(range(192)), 'Unit/fragment identity order changed')
    for field in ['original_Z', 'policy_exposed']:
        counts = Counter((u['family'], u[field]) for u in meta['units'])
        wanted = Counter({(f,0):16 for f in FAMILIES}) if field=='policy_exposed' and policy=='C' else Counter({(f,z):8 for f in FAMILIES for z in (0,1)})
        require(counts == wanted, 'Family policy balance changed')
    slots = []
    for k, fragment in enumerate(meta['fragments']):
        kind = 'background' if k < 64 else 'early_history' if k < 128 else 'probe'
        unit = 10000+k if k < 64 else k%64
        exposed = None if k < 64 else meta['units'][unit]['policy_exposed']
        original = None if k < 64 else meta['units'][unit]['original_Z']
        labels = 'canonical_early_unscored' if k < 128 else 'canonical_eval_pre' if exposed else 'conditional_alternate'
        require(fragment == dict(fragment_id=k,kind=kind,unit_id=unit,original_Z=original,
                                 policy_exposed=exposed,label_source=labels), 'Fragment policy identity or label provenance changed')
    for index, batch in enumerate(meta['batches']):
        ids = batch['fragment_ids']
        require(batch['optimizer_step'] == index and batch['round'] == index//24 and batch['policy'] == policy
            and len(ids) == len(set(ids)) == 8 and all(type(i) is int and 0 <= i < 192 for i in ids)
            and batch['group_ids'] == list(range(8)), 'Policy batch schedule changed')
        require(array_hash(fragments[ids]) == batch['expected_fragment_batch_array_sha256'], 'Policy batch numerical hash changed')
        slots.append(ids)
    require(Counter(i for ids in slots for i in ids) == Counter({i:4 for i in range(192)}),
            'Each fragment must be presented exactly four times')
    return slots


def load_training(c, policy):
    require(policy in POLICIES, 'Unknown training policy')
    directory = ROOT/c['dataset_dir']/policy
    with np.load(directory/'train.npz', allow_pickle=False) as archive:
        require(set(archive.files) == {'fragments'}, 'Unexpected policy training arrays')
        fragments = archive['fragments'].copy()
    meta = read_json(directory/'schedule.json')
    return fragments, meta, validate_schedule(meta, fragments, policy)


def verify_preflight(output, identity):
    result = read_json(output/'preflight.json')
    require(result['status'] == 'passed' and all(result.get(k) == v for k,v in identity.items()), 'Preflight identity changed')
    verify_record(output/'gate_receipt.json', result['gate_receipt'])
    receipt=read_json(output/'gate_receipt.json')
    run_id=result['batch_run_id']
    relative='evidence/controlled_startup/'+run_id+'_b8_gate/result.json'
    require(run_id.startswith('spillover_stress_v02_part'+str(identity['part_id'])+'_') and Path(run_id).name==run_id
        and result['gate_batch_run_id']==run_id+'_b8_gate' and result['gate_result_relative_path']==relative
        and receipt['status']=='passed' and receipt['batch_run_id']==run_id
        and receipt['gate_result_relative_path']==relative,'Engineering gate receipt/run identity mismatch')
    require(result['batch_gpu_name']==validate_gate_hardware(receipt['result']),
            'Preflight GPU differs from its engineering gate')
    require(sorted(result['intended_batches']) == sorted(POLICIES), 'Preflight omits a required policy')
    verify_parallel_receipt(output,identity,result)
    hashes=result['intended_evaluation_context_hashes']
    require(len(hashes)==24 and all(isinstance(h,str) and len(h)==64
        and set(h)<=set('0123456789abcdef') for h in hashes),'Preflight evaluation input hashes differ')
    return result


def validate_evaluation_arrays(ev, c):
    require(set(ev) == {'pre_context','pre_target','post_context','post_target','repeat_context','repeat_target','assigned_target','scale_lag7_fixed_pre_context'},
            'Evaluation fields changed')
    for period in ['pre','post','repeat']:
        for suffix, shape in [('context',(64,128)),('target',(64,16))]:
            a = ev[period+'_'+suffix]
            require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), 'Evaluation shape/dtype/finite mismatch')
    scale = ev['scale_lag7_fixed_pre_context']
    require(scale.dtype == np.float32 and scale.shape == (64,) and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid frozen scale')
    check = np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    require(np.array_equal(scale, check), 'Frozen lag-7 scale changed')
    with np.load(ROOT/c['dataset_dir']/'assignments.npz', allow_pickle=False) as archive:
        require(set(archive.files) == set(ASSIGNMENT_KEYS), 'Assignment archive changed')
        masks = {key:archive[key].copy() for key in archive.files}
    require(all(a.shape==(64,) and a.dtype==np.int8 and np.isin(a,[0,1]).all() for a in masks.values()),
            'Assignment shape/dtype/values changed')
    for mask in masks.values():
        require(np.all(mask.reshape(32,2).sum(axis=1)==1),'Twin-pair assignment changed')
        require(all(int(mask[i:i+16].sum())==8 for i in range(0,64,16)), 'Family mask balance changed')
    require(np.array_equal(ev['assigned_target'],masks['original_Z']), 'Original evaluation identity changed')
    require(np.array_equal(masks['E_complement'],1-masks['original_Z']), 'Complement assignment changed')
    masks['C'] = np.zeros(64,dtype=np.int8)
    masks['E_original'] = masks['original_Z'].copy()
    return masks


def validate_gate_hardware(gate):
    """Bind the reviewed actual device after the unchanged two-update gate."""
    p=gate['platform']; probe=gate['cuda_device_probe']
    require(p['cuda_device_name'] in ALLOWED_GPUS and p['cuda_capability']==[8,0]
        and p['visible_gpu_count']==1 and p['cuda_available'] is True
        and p['python']=='3.12.11' and p['compiled_cuda']=='13.2'
        and p['torch_runtime_version']=='2.15.0+cu132', 'Engineering gate GPU/build differs from the amended contract')
    require(probe['arithmetic_probe_passed'] is True and len(probe['driver_versions'])==1
        and int(probe['driver_versions'][0].split('.')[0])>=580, 'Engineering gate driver/probe failed')
    return p['cuda_device_name']


def bind_batch_gpu(c, preflight):
    name=preflight['batch_gpu_name']
    require(name in c['environment']['gpu_names_allowed_exact'], 'Preflight uses an unreviewed GPU')
    result=dict(c);result['batch_gpu_name']=name
    return result


def do_preflight(output, c, identity, gate_path, pair_path=None):
    validate_fresh_gate_path(output,gate_path)
    gate = legacy.validate_gate(gate_path,c)  # before any scientific array load
    batch_gpu_name=validate_gate_hardware(gate['result'])
    require(tuple(c['environment']['gpu_names_allowed_exact'])==ALLOWED_GPUS,'Reviewed GPU allowlist changed')
    for previous in output.parent.glob('world_*/preflight.json'):
        require(read_json(previous)['batch_gpu_name']==batch_gpu_name,'GPU model changed within this batch')
    pair_path=Path(pair_path) if pair_path is not None else Path(gate_path).parent/'parallel_pair_binding.json'
    pair=read_json(pair_path)
    paired_gpu=validate_binding(pair,c['part_id'],output.parent.name,parallel_source())
    require(paired_gpu==batch_gpu_name,'Parallel GPU differs from fresh engineering gate')
    write_json(output/'parallel_binding.json',pair)
    gate.update(batch_run_id=output.parent.name,gate_result_relative_path=str(Path(gate_path).relative_to(ROOT)))
    write_json(output/'gate_receipt.json',gate)
    with np.load(ROOT/c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as archive:
        ev = {key:archive[key].copy() for key in archive.files}
    masks = validate_evaluation_arrays(ev,c)
    with np.load(ROOT/c['dataset_dir']/'C/train.npz',allow_pickle=False) as archive:
        control = archive['fragments'].copy()
    from prepare_complement_policy_v01 import replace_probes
    from prepare_spillover_stress_v01 import exact_hits_all as exact_hits
    require(exact_hits(control,ev) == [], 'Common control contains canonical evaluation horizon')
    reports = {}; intended = {}
    for policy in c['arm_order']:
        fragments,meta,slots = load_training(c,policy)
        require(np.array_equal(masks[policy],[u['policy_exposed'] for u in meta['units']])
            and np.array_equal(masks['original_Z'],[u['original_Z'] for u in meta['units']]), 'Metadata differs from policy/original assignments')
        require(np.array_equal(fragments,replace_probes(control,ev['pre_target'],masks[policy])), 'Policy differs beyond its assigned probe labels')
        require(np.array_equal(control[128:,:128],ev['pre_context']), 'Probe contexts differ from evaluation history')
        hits = exact_hits(fragments,ev)
        wanted = [dict(period='pre',unit_id=int(i),fragment_id=128+int(i),start=128,entirely_in_labels=True)
                  for i in np.flatnonzero(masks[policy])]
        require(hits == wanted, 'Unexpected exact evaluation horizon exposure')
        manifest = read_json(ROOT/c['dataset_dir']/policy/'manifest.json')
        require(manifest['policy'] == policy and manifest['world_key'] == c['world_key']
            and manifest['world_id']==c['world_id'] and manifest['training_seed']==c['training']['seed']
            and manifest['design_sha256'] == DESIGN_SHA
            and manifest['evaluation_sha256']==file_hash(ROOT/c['dataset_dir']/'evaluation.npz')
            and manifest['assignments_sha256']==file_hash(ROOT/c['dataset_dir']/'assignments.npz'),
                'Policy manifest identity changed')
        reports[policy] = dict(policy_exposed_units=int(masks[policy].sum()), exact_intended_horizon_hits=len(hits),
            replaced_label_positions=int(masks[policy].sum())*16, actual_changed_scalars=int(np.count_nonzero(fragments != control)),
            training_file=record(ROOT/c['dataset_dir']/policy/'train.npz'), schedule_file=record(ROOT/c['dataset_dir']/policy/'schedule.json'))
        intended[policy] = expected_input_batches(fragments,slots)
    write_json(output/'preflight.json',dict(status='passed',created_utc=now(),**identity,
        batch_run_id=output.parent.name,batch_gpu_name=batch_gpu_name,gate_batch_run_id=output.parent.name+'_b8_gate',
        gate_result_relative_path=gate['gate_result_relative_path'],
        parallel_binding=record(output/'parallel_binding.json'),
        gate_receipt=record(output/'gate_receipt.json'), policies=reports,intended_batches=intended,
        intended_evaluation_context_hashes=[array_hash(np.concatenate([ev['pre_context'],ev['post_context'],ev['repeat_context']])[i:i+8])
            for i in range(0,192,8)],
        evaluation_arrays_loaded=True,evaluation_load_scope='Frozen new-world provenance and exact exposure/scale checks only; no scoring',
        actual_training_updates=0,model_predictions_generated=False,scientific_effects_computed=False,
        effect_metrics_computed=False))


def validate_fresh_gate_path(output, gate_path):
    expected=ROOT/'evidence/controlled_startup'/(output.parent.name+'_b8_gate')/'result.json'
    supplied=Path(gate_path).absolute()
    require(supplied==expected and supplied.resolve()==supplied,
            'Engineering gate must belong to the same fresh batch run, not a historical result')


def validate_ledger(audit, expected, steps, batch_size, base_sha=BASE_SHA, arm=None, world_id=None):
    return legacy.validate_ledger(audit,expected,steps,batch_size,base_sha,arm,world_id)


def validate_policy_ledger_identity(audit, policy, identity):
    keys = dict(policy_id=policy, source_world_key=identity['world_key'], source_world_id=identity['source_world_id'],
                execution_config_sha256=identity['execution_config_sha256'])
    require(all(audit['metadata'].get(k)==v for k,v in keys.items()), 'Ledger policy/source/config metadata mismatch')
    require(audit['metadata'].get('seed')==identity['training_seed']
        and audit['metadata'].get('model_revision')==identity['base_revision']
        and audit['metadata'].get('base_initial_state_sha256')==BASE_SHA,'Ledger seed/base identity mismatch')
    require(all(all(event.get(k)==v for k,v in keys.items()) for event in audit['events']), 'Event lost policy/source/config identity')


def completed_dose(audit, meta, policy):
    require(policy in POLICIES and meta['policy']==policy,'Completed dose policy differs')
    commits=[e for e in audit['events'] if e['kind']=='update_completed']
    require(len(commits)==96,'Incomplete committed update count')
    ids=[i for e in commits for i in e['fragment_ids']]
    counts=Counter(ids)
    require(counts==Counter({i:4 for i in range(192)}),'Completed fragment dose differs')
    canonical=sum(meta['fragments'][i]['label_source']=='canonical_eval_pre' for i in ids)
    require(canonical==(0 if policy=='C' else 128),'Actual canonical probe dose differs')
    return dict(policy_id=policy,fragment_presentations=len(ids),unique_fragments=len(counts),
        per_fragment_presentations={str(i):counts[i] for i in sorted(counts)},label_scalar_presentations=len(ids)*16,
        canonical_target_pre_window_presentations=canonical,canonical_target_pre_label_presentations=canonical*16,
        scope='Only committed optimizer updates counted; policy-specific exposure mask, not original Z')


def cuda_runtime(report,c):
    torch,rt=legacy.cuda_runtime(report)
    environment=c['environment']
    name=torch.cuda.get_device_name(0)
    capability=list(torch.cuda.get_device_capability(0))
    # The exact allowed device contract is frozen in execution configuration.
    require(tuple(environment['gpu_names_allowed_exact'])==ALLOWED_GPUS
        and name in ALLOWED_GPUS and name==c['batch_gpu_name']
        and torch.cuda.device_count()==environment['device_count'],
        'GPU differs from the exact allowlist or this batch engineering gate')
    for package,expected in environment['required_packages'].items():
        require(version(package)==expected, 'Runtime package differs: '+package)
        report['versions'][package]=version(package)
    require(torch.version.cuda==environment['torch_cuda'],'CUDA build differs from execution contract')
    driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
        check=True,capture_output=True,text=True,timeout=10).stdout.strip()
    report['platform'].update(system=platform.system(),machine=platform.machine())
    report['historical_environment_contract']=dict(cuda_device_name=name,batch_gpu_name=c['batch_gpu_name'],capability=capability,driver_version=driver,
        device_count=torch.cuda.device_count(),
        historical_driver=environment['historical_driver'],driver_matches_historical=driver==environment['historical_driver'],
        accepted=True,driver_compatibility_gate_passed=True,bitwise_common_random_numbers_verified=False)
    verify_runtime_record(report,c)
    return torch,rt


def verify_runtime_record(report,c,expected_gpu=None):
    expected=c['environment']; actual=report['historical_environment_contract']; p=report['platform']
    require(tuple(expected['gpu_names_allowed_exact'])==ALLOWED_GPUS, 'Reviewed GPU allowlist changed')
    bound=actual['batch_gpu_name']
    require(bound in ALLOWED_GPUS and (expected_gpu is None or bound==expected_gpu),
        'Recorded GPU differs from this batch engineering gate')
    require(report['versions']==expected['required_packages'],'Recorded package provenance differs')
    require(p['python']=='3.12.11' and p['system']=='Linux' and p['machine']=='x86_64'
        and p['cuda_device_name']==actual['cuda_device_name']==bound
        and p['compiled_cuda']==expected['torch_cuda'] and actual['device_count']==1
        and p['capability']==actual['capability']==[8,0],'Recorded platform/GPU differs')
    require(actual['accepted'] is True and actual['driver_compatibility_gate_passed'] is True
        and actual['historical_driver']==expected['historical_driver']
        and actual['driver_matches_historical']==(actual['driver_version']==expected['historical_driver'])
        and int(actual['driver_version'].split('.')[0])>=580
        and actual['bitwise_common_random_numbers_verified'] is False,'Recorded driver compatibility differs')
    probe=report['cuda_device_probe']; precision=report['precision']
    require(probe['arithmetic_probe_passed'] is True and probe['driver_versions']==[actual['driver_version']]
        and precision['dtype']=='float32' and all(precision[k] is False for k in
            ['matmul_tf32','cudnn_tf32','cudnn_benchmark','exact_bitwise_reproducibility_claimed']),
        'Recorded CUDA arithmetic/precision differs')


def verify_serialized_weights(path,state):
    # NumPy backend reads actual safetensors; no Torch import/model instantiation.
    from safetensors import safe_open
    with safe_open(str(path),framework='numpy') as saved:
        require(set(saved.keys())==set(state['tensors']),'Serialized tensor names differ')
        for name in saved.keys():
            tensor=saved.get_tensor(name)
            require(tensor.dtype==np.float32 and np.isfinite(tensor).all(),'Serialized weight precision/finite mismatch')
            item=dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=array_hash(tensor))
            require(item==state['tensors'][name],'Serialized weight tensor differs from committed final state')


def verify_arm(output,policy,c,identity):
    require(policy in POLICIES,'Unknown policy result')
    directory=output/'arms'/policy
    result=read_json(directory/'result.json')
    require(result['status']=='passed' and result.get('arm')==policy and result.get('policy_id')==policy
        and all(result.get(k)==v for k,v in identity.items()),'Training policy identity/status mismatch')
    require(result['configuration']==c['training'] and result['final_weights_serialization_verified'] is True,
        'Training configuration or serialization verification differs')
    require(result['evaluation_arrays_loaded'] is False and result['effect_metrics_computed'] is False
        and result['resume_supported'] is False,'Training/evaluation boundary or fresh-run contract changed')
    require(result['actual_verified_optimizer_updates']==96 and result['actual_forward_calls']==96
        and result['actual_consumed_training_examples']==768 and result['base_all_state_unchanged'] is True,
        'Incomplete actual policy training')
    require(result['base_initial_state_sha256']==result['base_final_state_sha256']==BASE_SHA,'Policy base changed')
    verify_runtime_record(result,c,expected_gpu=verify_preflight(output,identity)['batch_gpu_name'])
    for name,item in result['artifacts'].items():
        path=directory/name
        require(path.resolve().is_relative_to(directory.resolve()),'Training artifact path escaped')
        verify_record(path,item)
    required={'final_model/config.json','final_model/model.safetensors','audit.json','intended_schedule.json',
              'clone_final_state.json','base_initial_state.json','base_final_state.json'}
    require(required<=set(result['artifacts']),'Missing actual weights/state/audit artifacts')
    audit=read_json(directory/'audit.json')
    intended=read_json(directory/'intended_schedule.json')
    require(intended['arm']==policy and intended['world_id']==c['world_id'],'Intended input policy/world differs')
    expected=intended['batches']
    require(expected==verify_preflight(output,identity)['intended_batches'][policy],'Training inputs differ from frozen preflight')
    validate_policy_ledger_identity(audit,policy,identity)
    final=validate_ledger(audit,expected,96,8,arm=policy,world_id=c['world_id'])
    require(final==result['clone_final_state_sha256'],'Committed final state differs from serialized result')
    meta=read_json(ROOT/c['dataset_dir']/policy/'schedule.json')
    require(completed_dose(audit,meta,policy)==result['actual_dose'],'Completed policy dose differs')
    initial=verify_saved_state(directory/'base_initial_state.json',BASE_SHA)
    require(initial==verify_saved_state(directory/'base_final_state.json',BASE_SHA),'Base state manifest changed')
    state=verify_saved_state(directory/'clone_final_state.json',final)
    verify_serialized_weights(directory/'final_model/model.safetensors',state)
    return result


def require_training_order(output,policy,c,identity):
    require(policy in c['arm_order'],'Policy outside planned order')
    verify_evaluation(output,'F',c,identity,_load_predictions=False)
    position=c['arm_order'].index(policy)
    for previous in c['arm_order'][:position]:
        verify_evaluation(output,previous,c,identity,_load_predictions=False)
    for future in c['arm_order'][position+1:]:
        require(not (output/'arms'/future).exists() and not (output/'evaluation'/future).exists(),
                'Future policy exists before its predecessor')


def do_train(output, arm, c, identity):
    preflight=verify_preflight(output,identity)
    require(preflight['batch_run_id']==output.parent.name,'Preflight belongs to a different live batch')
    c=bind_batch_gpu(c,preflight)
    require_training_order(output,arm,c,identity)
    directory=output/'arms'/arm
    directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); trainer=ledger=base=None
    report=dict(status='initializing',created_utc=now(),arm=arm,policy_id=arm,**identity,
        evaluation_arrays_loaded=False,effect_metrics_computed=False,
        actual_verified_optimizer_updates=0,actual_forward_calls=0,actual_consumed_training_examples=0,
        configuration=c['training'],resume_supported=False,optimizer_checkpoint_saved=False,
        hard_timeout_seconds=c['limits']['train_seconds'])
    path=directory/'result.json'; write_json(path,report)
    try:
        torch,rt=cuda_runtime(report,c)
        from chronos import Chronos2Pipeline
        from chronos.chronos2.model import Chronos2Model
        from transformers import TrainingArguments
        fragments,meta,schedule=load_training(c,arm)
        intended=rt.expected_batches(fragments,schedule)
        require(intended==verify_preflight(output,identity)['intended_batches'][arm],
                'Runtime input expectations differ from preflight')
        write_json(directory/'intended_schedule.json',dict(arm=arm,world_id=c['world_id'],batches=intended))
        reset_seed(torch,c['training']['seed'])
        base=Chronos2Pipeline.from_pretrained(str(cached_base(c)),device_map='cuda:0',dtype=torch.float32,
                                             local_files_only=True).model
        base.eval()
        for p in base.parameters():p.requires_grad_(False)
        initial=rt.state_snapshot(base)
        require(initial['sha256']==BASE_SHA,'Loaded base differs from frozen initial state')
        write_json(directory/'base_initial_state.json',initial)
        clone=Chronos2Model(deepcopy(base.config)).to(device='cuda:0',dtype=torch.float32)
        clone.load_state_dict(base.state_dict())
        for p in clone.parameters():p.requires_grad_(True)
        require(rt.state_snapshot(clone)['sha256']==BASE_SHA,'Fresh clone initial state differs')
        base_params=dict(base.named_parameters())
        require(all(p.data_ptr()!=base_params[n].data_ptr() for n,p in clone.named_parameters()),
                'Clone shares parameter storage with base')
        report.update(base_initial_state_sha256=BASE_SHA,parameter_count=sum(p.numel() for p in clone.parameters()),
                      trainable_parameter_count=sum(p.numel() for p in clone.parameters() if p.requires_grad))
        class ScientificLedger(rt.AuditLedger):
            def persist(self):
                self.data['scientific_effect_experiment']=True
                super().persist()
            def event(self,kind,**fields):
                fields.update(arm=arm,world_id=c['world_id'],policy_id=arm,source_world_key=c['world_key'],
                    source_world_id=c['source_world_id'],execution_config_sha256=identity['execution_config_sha256'])
                if kind=='finite_native_training_loss':
                    fields['scope']='Native training diagnostic only; not a held-out score or exposure-effect estimate'
                super().event(kind,**fields)
        ledger=ScientificLedger(directory/'audit.json',intended,
            dict(arm=arm,world_id=c['world_id'],policy_id=arm,source_world_key=c['world_key'],
                 source_world_id=c['source_world_id'],execution_config_sha256=identity['execution_config_sha256'],base_initial_state_sha256=BASE_SHA,
                 seed=c['training']['seed'],model_revision=c['model']['revision']),
            deadline_seconds=max(1,c['limits']['train_seconds']-(time.monotonic()-started)))
        dataset=rt.ScheduledChronos2Dataset(fragments,schedule,ledger)
        t=c['training']
        kwargs={k:t[k] for k in ['learning_rate','weight_decay','adam_beta1','adam_beta2','adam_epsilon',
            'max_grad_norm','lr_scheduler_type','warmup_steps','optim','gradient_accumulation_steps',
            'dataloader_num_workers','dataloader_pin_memory','dataloader_persistent_workers','bf16','fp16','tf32',
            'gradient_checkpointing','remove_unused_columns','eval_strategy','save_strategy','load_best_model_at_end',
            'seed','data_seed']}
        args=TrainingArguments(output_dir=str(directory/'trainer'),per_device_train_batch_size=8,
            per_device_eval_batch_size=8,max_steps=96,use_cpu=False,report_to='none',logging_strategy='no',
            logging_nan_inf_filter=False,disable_tqdm=True,**kwargs)
        require(args.device.type=='cuda','Training device fallback is forbidden')
        trainer=rt.AuditedChronos2Trainer(model=clone,args=args,train_dataset=dataset,audit_ledger=ledger)
        report['status']='training';write_json(path,report)
        train_start=time.monotonic();trainer.train();rt.synchronize()
        report['training_elapsed_seconds_including_audit']=time.monotonic()-train_start
        require(trainer.state.global_step==96 and trainer.pending is None,'Uncommitted or short training')
        final=rt.state_snapshot(clone); base_final=rt.state_snapshot(base)
        require(base_final==initial,'Frozen base changed')
        ledger.data['status']='passed';ledger.persist()
        require(validate_ledger(ledger.data,intended,96,8,arm=arm,world_id=c['world_id'])==final['sha256'],
                'Final state differs from actual update chain')
        validate_policy_ledger_identity(ledger.data,arm,identity)
        report['actual_dose']=completed_dose(ledger.data,meta,arm)
        trainer.close_audit_hooks(); trainer=None
        write_json(directory/'clone_final_state.json',final)
        write_json(directory/'base_final_state.json',base_final)
        checkpoint_temp=directory/'final_model.tmp'
        clone.save_pretrained(str(checkpoint_temp),safe_serialization=True)
        require((checkpoint_temp/'model.safetensors').is_file(),'Single safetensors model expected')
        checkpoint_temp.rename(directory/'final_model')
        # Reopen actual serialized tensors independently of the live clone.
        from safetensors.torch import load_file
        saved=load_file(str(directory/'final_model/model.safetensors'),device='cpu')
        saved_records={n:dict(shape=list(x.shape),dtype=str(x.numpy().dtype),sha256=array_hash(x.numpy()))
                       for n,x in sorted(saved.items())}
        require(saved_records==final['tensors'],'Serialized final weight tensors differ from trained state')
        del saved,saved_records
        artifacts={str(p.relative_to(directory)):record(p) for p in sorted(directory.rglob('*'))
                   if p.is_file() and p!=path and not p.name.endswith('.tmp')}
        report.update(status='passed',base_final_state_sha256=base_final['sha256'],base_all_state_unchanged=True,
            clone_final_state_sha256=final['sha256'],actual_verified_optimizer_updates=96,
            actual_forward_calls=96,actual_consumed_training_examples=768,artifacts=artifacts,
            final_weights_serialization_verified=True,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0))
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error_message=str(exc),traceback=traceback.format_exc(),
                      partial_training_may_exist=True)
        if ledger is not None:
            report.update(actual_verified_optimizer_updates=ledger.data['update_completed'],
                actual_forward_calls=ledger.data['forward_attempted'],
                actual_consumed_training_examples=ledger.data['actual_consumed_training_examples'])
            ledger.data.update(status='failed',error_message=str(exc));ledger.persist()
        raise
    finally:
        if trainer is not None: trainer.close_audit_hooks()
        report.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
        write_json(path,report)
        print(json.dumps({k:report[k] for k in ['status','arm','actual_verified_optimizer_updates']}),flush=True)


def do_evaluate(output,policy,c,identity):
    preflight=verify_preflight(output,identity)
    require(preflight['batch_run_id']==output.parent.name,'Preflight belongs to a different live batch')
    c=bind_batch_gpu(c,preflight)
    require(policy in MODELS,'Unknown evaluation model')
    if policy=='F':
        require(not (output/'arms').exists() and not (output/'evaluation').exists(),
                'Frozen F must be evaluated before any policy or other model')
        trained=None
    else:
        require_training_order(output,policy,c,identity)
        trained=verify_arm(output,policy,c,identity)
    expected_state=BASE_SHA if policy=='F' else trained['clone_final_state_sha256']
    directory=output/'evaluation'/policy
    directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    report=dict(status='initializing',created_utc=now(),arm=policy,policy_id=policy,**identity,
        effect_metrics_computed=False,
        model_predictions_saved=False,actual_forward_calls=0,independent_univariate_inputs=0,
        model_origin='frozen_base' if policy=='F' else 'fresh_trained_policy',
        training_result=None if policy=='F' else record(output/'arms'/policy/'result.json'),
        hard_timeout_seconds=c['limits']['evaluation_seconds'])
    path=directory/'result.json'
    write_json(path,report)
    records=[]
    try:
        torch,rt=cuda_runtime(report,c)
        from chronos import Chronos2Pipeline
        with np.load(ROOT/c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as archive:
            ev={key:archive[key].copy() for key in archive.files}
        validate_evaluation_arrays(ev,c)
        contexts=np.concatenate([ev['pre_context'],ev['post_context'],ev['repeat_context']],axis=0)
        reset_seed(torch,c['training']['seed'])
        checkpoint=cached_base(c) if policy=='F' else output/'arms'/policy/'final_model'
        pipe=Chronos2Pipeline.from_pretrained(str(checkpoint),
            device_map='cuda:0',dtype=torch.float32,local_files_only=True)
        pipe.model.eval()
        for parameter in pipe.model.parameters():parameter.requires_grad_(False)
        before=rt.state_snapshot(pipe.model)
        require(before['sha256']==expected_state,'Reloaded model differs from frozen source state')
        write_json(directory/'evaluation_model_state.json',before)
        offset=[0]
        def hook(model,positional,kwargs):
            require(not positional and not model.training,'Unreviewed inference calling mode')
            require(time.monotonic()-started<c['limits']['evaluation_seconds'],'Cooperative evaluation deadline')
            count=len(kwargs['context']);start=offset[0]
            require(count==8 and start+count<=192,'Unexpected or repeated inference batch')
            arrays={key:(value.detach().cpu().numpy() if hasattr(value,'detach') else value) for key,value in kwargs.items()}
            for key in ['context','future_covariates','group_ids']:
                require(kwargs[key].device.type=='cuda','Inference device fallback forbidden')
            evidence=validate_prediction_batch(arrays,contexts[start:start+count])
            require(arrays['group_ids'].dtype==np.int64 and arrays['future_covariates'].dtype==np.float32,
                    'Inference isolation dtype changed')
            records.append(dict(arm=policy,policy_id=policy,world_id=c['world_id'],source_world_key=c['world_key'],
                source_world_id=c['source_world_id'],
                execution_config_sha256=identity['execution_config_sha256'],utc=now(),input_start=start,
                input_end_exclusive=start+count,device='cuda',group_ids=arrays['group_ids'].tolist(),
                group_ids_dtype='int64',num_output_patches=1,**evidence))
            offset[0]+=count
            write_json(directory/'prediction_audit.json',dict(status='running',policy_id=policy,**identity,events=records))
        handle=pipe.model.register_forward_pre_hook(hook,with_kwargs=True)
        try:
            outputs=pipe.predict([row.copy() for row in contexts],prediction_length=16,batch_size=8,
                context_length=128,cross_learning=False,limit_prediction_length=True)
        finally:
            handle.remove()
        require(offset[0]==192 and len(records)==24,'Every evaluation context must be forwarded once')
        median=extract_native_median(outputs,pipe.quantiles,192)
        require(median.dtype==np.float32,'Native prediction dtype differs')
        predictions=median.reshape(3,64,16)
        temporary=directory/'predictions.npz.tmp'
        with temporary.open('wb') as stream:np.savez(stream,median=predictions)
        temporary.replace(directory/'predictions.npz')
        after=rt.state_snapshot(pipe.model)
        require(after==before,'Evaluation changed model state')
        write_json(directory/'evaluation_state.json',dict(status='passed',policy_id=policy,**identity,
            sha256=before['sha256'],state_unchanged=True,native_quantiles=list(pipe.quantiles),
            prediction_shape=[3,64,16],native_prediction_dtype='float32',forward_calls=24,
            independent_univariate_inputs=192,cross_learning=False))
        write_json(directory/'prediction_audit.json',dict(status='passed',policy_id=policy,**identity,
            events=records,forward_calls=24,independent_inputs=192,cross_learning=False))
        report.update(status='passed',model_predictions_saved=True,actual_forward_calls=24,
            independent_univariate_inputs=192,prediction_shape=[3,64,16],native_prediction_dtype='float32',
            evaluation_model_state_sha256=before['sha256'],model_state_unchanged=True,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),
            artifacts={item.name:record(item) for item in sorted(directory.iterdir()) if item.is_file() and item!=path})
        del outputs,pipe
        gc.collect();torch.cuda.empty_cache()
    except BaseException as exc:
        report.update(status='failed',actual_forward_calls=len(records),
            independent_univariate_inputs=sum(event['input_count'] for event in records),
            error_type=type(exc).__name__,error_message=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
        write_json(path,report)
    print(json.dumps(dict(status='passed',policy_id=policy,actual_forward_calls=24,effect_metrics_computed=False)),flush=True)


def verify_evaluation(output,policy,c,identity,_training=None,_load_predictions=True):
    require(policy in MODELS,'Unknown evaluation model')
    if policy=='F':
        require(_training is None and not (output/'arms'/'F').exists(),'F has no training stage or state')
        trained=None
    else:
        trained=verify_arm(output,policy,c,identity) if _training is None else _training
    expected_state=BASE_SHA if policy=='F' else trained['clone_final_state_sha256']
    directory=output/'evaluation'/policy
    result=read_json(directory/'result.json')
    require(result['status']=='passed' and result['arm']==result['policy_id']==policy
        and all(result.get(k)==v for k,v in identity.items()),'Evaluation identity/status mismatch')
    require(result['model_predictions_saved'] is True and result['effect_metrics_computed'] is False
        and result['actual_forward_calls']==24 and result['independent_univariate_inputs']==192
        and result['prediction_shape']==[3,64,16] and result['native_prediction_dtype']=='float32'
        and result['model_state_unchanged'] is True,'Incomplete single-policy evaluation')
    verify_runtime_record(result,c,expected_gpu=verify_preflight(output,identity)['batch_gpu_name'])
    require(result['model_origin']==('frozen_base' if policy=='F' else 'fresh_trained_policy'),'Prediction model origin differs')
    if policy=='F':require(result['training_result'] is None,'F must not masquerade as a trained policy')
    else:verify_record(output/'arms'/policy/'result.json',result['training_result'])
    require(set(result['artifacts'])=={'predictions.npz','prediction_audit.json','evaluation_state.json','evaluation_model_state.json'},
            'Missing or extra evaluation artifacts')
    for name,item in result['artifacts'].items():verify_record(directory/name,item)
    state=read_json(directory/'evaluation_state.json')
    require(state['status']=='passed' and state['policy_id']==policy and all(state.get(k)==v for k,v in identity.items()),
            'Reloaded model state identity changed')
    require(state['sha256']==result['evaluation_model_state_sha256']==expected_state
        and state['state_unchanged'] is True and state['forward_calls']==24 and state['independent_univariate_inputs']==192
        and state['prediction_shape']==[3,64,16] and state['native_prediction_dtype']=='float32'
        and state['cross_learning'] is False and state['native_quantiles'].count(.5)==1,'Evaluation state/median mismatch')
    verify_saved_state(directory/'evaluation_model_state.json',expected_state)
    if _load_predictions:
        with np.load(directory/'predictions.npz',allow_pickle=False) as archive:
            require(set(archive.files)=={'median'},'Unexpected saved prediction fields')
            predictions=archive['median'].copy()
        require(predictions.shape==(3,64,16) and predictions.dtype==np.float32 and np.isfinite(predictions).all(),
                'Saved native predictions malformed')
    context_hashes=verify_preflight(output,identity)['intended_evaluation_context_hashes']
    audit=read_json(directory/'prediction_audit.json')
    require(audit['status']=='passed' and audit['policy_id']==policy and all(audit.get(k)==v for k,v in identity.items())
        and audit['forward_calls']==24 and audit['independent_inputs']==192 and audit['cross_learning'] is False
        and len(audit['events'])==24,'Prediction ledger identity/counters changed')
    for k,event in enumerate(audit['events']):
        start=k*8;groups=np.asarray(event['group_ids'],dtype=np.int64)
        require(event['arm']==event['policy_id']==policy and event['world_id']==c['world_id']
            and event['source_world_id']==c['source_world_id']
            and event['source_world_key']==c['world_key'] and event['execution_config_sha256']==identity['execution_config_sha256']
            and event['input_start']==start and event['input_end_exclusive']==start+8 and event['input_count']==8
            and event['device']=='cuda' and event['num_output_patches']==1 and event['group_ids_dtype']=='int64'
            and groups.shape==(8,) and len(np.unique(groups))==8,'Evaluation forward context/order/isolation mismatch')
        require(event['context_hash']==context_hashes[k]
            and event['group_ids_hash']==array_hash(groups)
            and event['future_covariates_hash']==array_hash(np.full((8,16),np.nan,dtype=np.float32)),
            'Evaluation actual input hashes differ')
    return result


def validate_completed_policy(output,policy,c,identity=None):
    output=Path(output)
    if identity is None:identity=stage_identity(Path(c['config_path']),c)
    training=None if policy=='F' else verify_arm(output,policy,c,identity)
    evaluation=verify_evaluation(output,policy,c,identity,_training=training)
    prediction=output/'evaluation'/policy/'predictions.npz'
    return dict(training=training,evaluation=evaluation,prediction_file=str(prediction),prediction_record=record(prediction))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['preflight','train','evaluate'])
    parser.add_argument('--policy',choices=MODELS)
    parser.add_argument('--world',required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gate-result',type=Path)
    parser.add_argument('--parallel-binding',type=Path)
    args=parser.parse_args()
    require((args.stage!='preflight')==(args.policy is not None),'--policy required only for train/evaluate')
    require((args.stage=='preflight')==(args.gate_result is not None),'--gate-result required only for preflight')
    require((args.stage=='preflight')==(args.parallel_binding is not None),'--parallel-binding required only for preflight')
    require(args.stage!='train' or args.policy in POLICIES,'F cannot be trained')
    c=load_world_config(args.config,args.world)
    validate_world_output(args.output,c)
    identity=stage_identity(args.config,c)
    output=prepare_run(args.output,create=args.stage=='preflight')
    try:
        if args.stage=='preflight':do_preflight(output,c,identity,args.gate_result,args.parallel_binding)
        elif args.stage=='train':do_train(output,args.policy,c,identity)
        else:do_evaluate(output,args.policy,c,identity)
    except BaseException as exc:
        failure=output/('failure_'+args.stage+('_'+args.policy if args.policy else '')+'.json')
        if not failure.exists():write_json(failure,dict(status='failed',stage=args.stage,policy_id=args.policy,
            created_utc=now(),**identity,error_type=type(exc).__name__,error_message=str(exc)))
        raise


if __name__=='__main__':main()

