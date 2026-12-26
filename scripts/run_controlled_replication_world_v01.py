"""Frozen independent exploratory replication world, run as supervised stages.

No network, fallback, resume, retries, automatic selection, or inference from a
single world. Preflight audits development arrays only after a B8 CUDA
engineering gate. Training never loads evaluation arrays; scoring waits for both
complete, audited arms. CPU helpers are importable without Torch or Chronos.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASES = ['drawn','training_step_entered','forward_attempted','finite_native_training_loss',
          'backward_completed','finite_gradients_before_optimizer','raw_optimizer_step_attempted',
          'raw_optimizer_step_returned','update_completed']
BASE_SHA = '8ef35054319c8002c037b7f4bcdc93f7f3d08b998a6714ab8a61867e22d548a8'
MODEL_REVISION = '3607918a9fd027d5c465d8213e46b98e2c041cea'
BATCH_CONFIG = 'protocol/controlled_replication_v01.json'
BATCH_SHA256 = '3f64ad969a74b8cab971af60cf9ad1abf5bf3bebe74fecff5f187ca2589515e2'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+json.dumps(a.shape).encode()+a.tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def record(path):
    p = Path(path)
    return dict(bytes=p.stat().st_size,sha256=file_hash(p))


def verify_record(path, expected):
    require(record(path)==expected, 'File content changed: '+str(path))


def verify_frozen(config, root=ROOT):
    """Byte checks only; does not parse evaluation arrays."""
    for relative, expected in config['frozen_files'].items():
        p = (root/relative).resolve()
        require(p.is_relative_to(root.resolve()), 'Frozen path escaped project')
        verify_record(p, expected)


def validate_batch_config(value=None, root=ROOT):
    """Read fixed batch bytes, reject changed in-memory configs, check source pins.

    Accepts no argument, the expected config path, or an already parsed dict.
    Returns the validated parsed batch; no arrays or model libraries are loaded.
    """
    path=root/BATCH_CONFIG
    require(file_hash(path)==BATCH_SHA256, 'Frozen replication batch changed')
    batch=read_json(path)
    if isinstance(value,dict):
        require(value==batch, 'Parsed batch differs from frozen configuration')
    elif value is not None:
        require(Path(value).resolve()==path.resolve(), 'Unreviewed batch configuration path')
    require(batch['batch_id']=='controlled_replication_v01' and batch['master_seed']==2026110501
            and batch['world_count']==8, 'Replication batch identity changed')
    for relative,entry in batch['frozen_source_files'].items():
        verify_record(root/relative,entry)
    return batch


def replication_entry(c, root=ROOT):
    """The pre-outcome batch bytes bind every allowed world, seed and order."""
    batch=validate_batch_config(root=root)
    world_key=c.get('replication',{}).get('world_key')
    found=[w for w in batch['worlds'] if w['world_key']==world_key]
    require(len(found)==1, 'World is not uniquely in the frozen replication batch')
    return found[0]


def validate_config(c):
    require(__debug__, 'Do not disable assertions in the frozen data-integrity verifier')
    w = replication_entry(c)
    original = read_json(ROOT/'protocol/controlled_scientific_pilot_v01.json')
    varying = {'status','world_id','dataset_dir','frozen_files','arm_order','arm_order_provenance','training','repeat_plan','replication'}
    require(set(c)==set(original)|{'replication'}, 'Unexpected or missing world configuration fields')
    require(all(c[k]==original[k] for k in original if k not in varying),
            'A fixed model, evaluation, dose, limit or scientific policy changed')
    require(c['status']=='frozen_exploratory_replication_world_not_executed'
            and c['world_id']==w['world_id'] and c['dataset_dir']==w['dataset_dir']
            and c['arm_order']==w['arm_order'], 'Frozen world, dataset or arm order changed')
    require(c['arm_order_provenance']==dict(source=BATCH_CONFIG+':worlds',
            algorithm='default_rng(SeedSequence([2026110501,0,2])).permutation([0]*4+[1]*4); 0=C,E; 1=E,C',
            source_master_seed=2026110501,source_numpy_version='2.5.4',
            world_key=w['world_key'],rerandomized_after_results=False), 'Arm-order provenance changed')
    required = deepcopy(original['training'])
    required.update(seed=w['training_seed'],data_seed=w['training_seed'])
    require(c['training']==required, 'Unreviewed training configuration or seed')
    require(c['replication']==dict(batch_id='controlled_replication_v01',world_key=w['world_key'],
            batch_config=BATCH_CONFIG,batch_config_sha256=BATCH_SHA256,data_generation_seed=w['data_seed'],
            training_seed=w['training_seed'],training_seeds_per_world=1,
            independent_confirmation=False), 'Replication identity or hierarchy changed')
    require(c['repeat_plan']==dict(current_stage='One of eight frozen exploratory independent worlds',
            independent_world_count=8,training_seeds_per_world=1,
            analysis_unit='world; one fresh paired C/E fit with a world-specific shared training seed',
            old_development_world_included=False,no_inference_from_unit_count=True,
            no_success_condition_on_effect_sign=True), 'Replication analysis scope changed')
    old_frozen=validate_batch_config()['frozen_source_files']
    data_config='protocol/replication_worlds_v01/data_'+w['world_key']+'.json'
    expected_paths=set(old_frozen)|{BATCH_CONFIG,data_config,
        *[w['dataset_dir']+'/'+n for n in ['manifest.json','schedule.json','train_C.npz','train_E.npz','evaluation.npz']]}
    require(set(c['frozen_files'])==expected_paths, 'Frozen source/data inventory changed')
    require(all(c['frozen_files'][k]==v for k,v in old_frozen.items()), 'Frozen legacy dependency changed')
    require(c['frozen_files'][BATCH_CONFIG]==record(ROOT/BATCH_CONFIG), 'Batch record changed')
    require(type(w['training_seed']) is int and 0<=w['training_seed']<2**32,
            'Invalid NumPy-compatible training seed')


def validate_world_output(path, c):
    """Every world has a literal child directory in a fresh batch run."""
    path=Path(path).absolute()
    require(path.name==c['replication']['world_key']
            and path.parent.name.startswith('controlled_replication_v01_')
            and path.parent.parent==ROOT/'evidence/controlled_scientific',
            'Output path does not identify this replication batch/world')


def validate_schedule(meta, fragments, arm):
    require(arm in ('C','E'), 'Unknown arm')
    require(fragments.shape==(192,144) and fragments.dtype==np.float32 and np.isfinite(fragments).all(),
            'Training fragment layout changed')
    require(len(meta['units'])==64 and len(meta['fragments'])==192 and len(meta['batches'])==96,
            'Development schedule dimensions changed')
    require([u['unit_id'] for u in meta['units']]==list(range(64)), 'Unit ordering changed')
    require([f['fragment_id'] for f in meta['fragments']]==list(range(192)), 'Fragment ordering changed')
    families = Counter((u['family'],u['assigned_target']) for u in meta['units'])
    require(len(families)==8 and set(families.values())=={8}, 'Family treatment balance changed')
    slots = []
    for index,b in enumerate(meta['batches']):
        ids = b['fragment_ids']
        require(b['optimizer_step']==index and len(ids)==len(set(ids))==8 and
                all(type(i) is int and 0<=i<192 for i in ids) and b['group_ids']==list(range(8)),
                'Invalid or unisolated scheduled batch')
        require(array_hash(fragments[ids])==b[arm+'_target_hash'], 'Arm batch differs from frozen schedule')
        slots.append(ids)
    require(Counter(i for ids in slots for i in ids)==Counter({i:4 for i in range(192)}),
            'Each fragment must be scheduled exactly four times')
    return slots


def expected_input_batches(fragments, schedule):
    """Pure NumPy expectations; later compared with runtime and actual forwards."""
    result=[]
    for index,ids in enumerate(schedule):
        a=fragments[ids];b=len(ids)
        result.append(dict(schedule_index=index,fragment_ids=list(ids),context_hash=array_hash(a[:,:128]),
            target_hash=array_hash(a[:,128:]),full_window_hash=array_hash(a),
            context_mask_hash=array_hash(np.ones((b,128),dtype=bool)),
            target_mask_hash=array_hash(np.ones((b,16),dtype=bool)),
            future_covariates_hash=array_hash(np.full((b,16),np.nan,dtype=np.float32)),
            group_ids=list(range(b)),group_ids_hash=array_hash(np.arange(b,dtype=np.int64)),
            context_length=128,prediction_length=16,num_output_patches=1))
    return result


def validate_pair(meta, C, E):
    validate_schedule(meta,C,'C'); validate_schedule(meta,E,'E')
    require(np.array_equal(C[:,:128],E[:,:128]), 'C/E contexts differ')
    changed=np.flatnonzero(np.any(C!=E,axis=1)).tolist()
    wanted=[128+u['unit_id'] for u in meta['units'] if u['assigned_target']==1]
    require(changed==wanted and len(changed)==32 and int(np.count_nonzero(C!=E))==512,
            'Differences extend beyond the frozen target-probe labels')
    return dict(changed_fragments=32,changed_label_scalars=512,shared_contexts=True,
                scientific_arrays_loaded=['train_C.npz','train_E.npz'],evaluation_arrays_loaded=False)


def validate_ledger(audit, expected, steps, batch_size, base_sha=BASE_SHA, arm=None, world_id=None):
    require(audit['status']=='passed','Training ledger is incomplete or failed')
    for k in ['drawn_batches','training_steps_entered','forward_attempted','backward_completed',
              'raw_optimizer_step_attempted','raw_optimizer_step_returned','update_completed']:
        require(audit[k]==steps,'Incomplete actual training counter: '+k)
    require(audit['actual_consumed_training_examples']==steps*batch_size, 'Training dose counter mismatch')
    require(audit['intended_batches']==expected,'Saved schedule differs from actual planned ledger')
    events=audit['events']
    require([e['kind'] for e in events]==['training_initialized']+PHASES*steps,
            'Missing, duplicated or reordered update phase')
    require(events[0]['initial_state_sha256']==base_sha and events[0]['fresh_optimizer_state'],
            'Wrong base or nonfresh optimizer')
    chain=base_sha
    for index in range(steps):
        phase=events[1+index*9:1+(index+1)*9]
        require(all(e['schedule_index']==index for e in phase),'Update schedule index changed')
        require(phase[0]['fragment_ids']==expected[index]['fragment_ids'], 'Wrong drawn fragments')
        fwd=phase[2]
        require(fwd['device']=='cuda' and all(fwd['actual_batch_hashes'].get(k)==v
                for k,v in expected[index].items() if k.endswith('_hash')), 'Actual forward hash/device mismatch')
        require(np.isfinite(phase[3]['value']), 'Nonfinite training loss')
        grad=phase[5]
        require(grad['finite'] and grad['gradient_tensors']>0 and grad['gradient_device']=='cuda'
                and np.isfinite(grad['l2_norm_after_native_clipping'])
                and 0<grad['l2_norm_after_native_clipping']<=1.00001,'Invalid finite/clipped gradient evidence')
        require(phase[7]['cuda_synchronized'], 'Optimizer return was not CUDA synchronized')
        end=phase[8]
        require(end['optimizer_step']==index+1 and end['fragment_ids']==expected[index]['fragment_ids']
                and end['state_before']==chain and end['state_after']!=chain
                and end['all_state_finite'] and end['changed_parameter_tensor_count']>0,
                'Incomplete or discontinuous parameter update')
        chain=end['state_after']
    if arm is not None:
        require(audit['scientific_effect_experiment'] is True and audit['metadata']['arm']==arm
                and audit['metadata']['world_id']==world_id, 'Ledger scientific/arm/world identity mismatch')
        require(all(e.get('arm')==arm and e.get('world_id')==world_id for e in events),
                'Event lost arm/world identity')
    return chain


def validate_gate(path, c):
    path=Path(path); gate=read_json(path)
    require(gate['status']=='passed' and gate['device']=='cuda' and gate['batch_size']==8
            and gate['planned_steps']==2 and gate['gradient_accumulation_steps']==1
            and gate['actual_verified_optimizer_updates']==2 and gate['actual_forward_calls']==2
            and gate['actual_consumed_training_examples']==16 and gate['base_all_state_unchanged']
            and gate['base_initial_state_sha256']==BASE_SHA and gate['base_final_state_sha256']==BASE_SHA,
            'Fresh B8 two-update CUDA engineering gate did not pass')
    require(all(gate[k] is False for k in ['study_dataset_opened','evaluation_data_opened',
            'scientific_C_E_experiment','effect_metrics_computed']), 'Gate used scientific data/results')
    require(gate['revision']==c['model']['revision'] and gate['model']==c['model']['id']
            and gate['dtype']=='float32' and gate['finetune_mode']=='full', 'Gate model/settings mismatch')
    for name,digest in gate['script_hashes'].items():
        require(digest==c['frozen_files']['scripts/'+name]['sha256'], 'Gate source differs from frozen version')
    require(set(gate['script_hashes'])=={'smoke_controlled_training_cuda.py','controlled_training_cuda_runtime.py'},
            'Gate source evidence incomplete')
    audit=read_json(path.parent/'audit.json'); expected=read_json(path.parent/'intended_schedule.json')['batches']
    require(len(expected)==2 and all(len(b['fragment_ids'])==8 for b in expected),'Gate B8 schedule missing')
    background=path.parent/'engineering_background.npz'
    require(file_hash(background)==gate['engineering_data_sha256'],'Gate engineering data hash differs')
    with np.load(background,allow_pickle=False) as data:
        require(set(data.files)=={'fragments'},'Unexpected engineering background fields')
        fragments=data['fragments'].copy()
    require(fragments.shape==(8,144) and fragments.dtype==np.float32 and np.isfinite(fragments).all(),
            'Gate engineering fragments are not finite float32 B8/C128/H16')
    require(expected_input_batches(fragments,[list(range(8))]*2)==expected,
            'Gate intended input hashes differ from saved engineering data')
    require(validate_ledger(audit,expected,2,8)==gate['clone_final_state_sha256'],'Gate terminal state differs')
    return dict(status='passed',result=gate,files={n:record(path.parent/n) for n in
                ['result.json','audit.json','intended_schedule.json','engineering_background.npz']})


def prepare_run(path, create=False, root=ROOT):
    allowed=root/'evidence/controlled_scientific'
    require(allowed.resolve()==allowed.absolute(), 'Scientific output parent may not redirect')
    output=Path(path).absolute()
    require(output.resolve()==output and output.is_relative_to(allowed) and output!=allowed,
            'Output must be a literal new child of evidence/controlled_scientific')
    if create: output.mkdir(parents=True,exist_ok=False)
    else: require(output.is_dir(), 'Preflight output directory does not exist')
    return output


def stage_identity(config_path,c):
    return dict(config_sha256=file_hash(config_path),runner_sha256=file_hash(__file__),
                world_id=c['world_id'],base_revision=c['model']['revision'],
                batch_config_sha256=BATCH_SHA256,replication_world=c['replication']['world_key'])


def verify_preflight(output, identity):
    p=read_json(output/'preflight.json')
    require(p['status']=='passed' and all(p.get(k)==v for k,v in identity.items()), 'Preflight identity changed')
    verify_record(output/'gate_receipt.json',p['gate_receipt'])
    require(read_json(output/'gate_receipt.json')['status']=='passed','Engineering gate receipt failed')
    return p


def load_training(c, arm):
    with np.load(ROOT/c['dataset_dir']/('train_'+arm+'.npz'),allow_pickle=False) as data:
        require(set(data.files)=={'fragments'}, 'Unexpected training archive arrays')
        fragments=data['fragments'].copy()
    meta=read_json(ROOT/c['dataset_dir']/'schedule.json')
    return fragments, meta, validate_schedule(meta,fragments,arm)


def validate_world_metadata(c):
    w=replication_entry(c)
    data_path=ROOT/'protocol/replication_worlds_v01'/('data_'+w['world_key']+'.json')
    original=read_json(ROOT/'protocol/controlled_exposure_config_v0.1.json')
    original['seed']=w['data_seed']
    data_config=read_json(data_path)
    require(data_config==original, 'World generation config differs beyond its frozen seed')
    manifest=read_json(ROOT/c['dataset_dir']/'manifest.json')
    require(manifest['config']==data_config and manifest['config_sha256']==file_hash(data_path)
            and manifest['world_id']==w['world_id'] and manifest['run_order']==w['arm_order']
            and manifest['batch_config_sha256']==BATCH_SHA256,
            'World manifest seed, identity, configuration or arm order changed')
    require(manifest['script_sha256']==file_hash(ROOT/'scripts/prepare_controlled_exposure.py')
            and manifest['training_executed'] is False and manifest['model_predictions_generated'] is False,
            'Data preparation provenance changed')
    require(set(manifest['files'])=={'train_C.npz','train_E.npz','evaluation.npz','schedule.json'},
            'World manifest inventory changed')
    for name,digest in manifest['files'].items():
        require(file_hash(ROOT/c['dataset_dir']/name)==digest, 'World manifest file digest changed')
    return manifest


def do_preflight(output,c,identity,gate_path):
    gate=validate_gate(gate_path,c)  # before any scientific array load
    write_json(output/'gate_receipt.json',gate)
    validate_world_metadata(c)
    C,meta,slots=load_training(c,'C'); E,_,_=load_training(c,'E')
    report=validate_pair(meta,C,E)
    # Development integrity checks, not prediction, model selection or scoring.
    from prepare_controlled_exposure import verify
    with np.load(ROOT/c['dataset_dir']/'evaluation.npz',allow_pickle=False) as data:
        ev={k:data[k].copy() for k in data.files}
    old=read_json(ROOT/c['dataset_dir']/'manifest.json')['config']
    report['full_window_isolation']=verify(old,dict(train_C=C,train_E=E,evaluation=ev),meta)
    scale=np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']), 'Saved pre-context scale differs')
    require(np.array_equal(ev['assigned_target'],[u['assigned_target'] for u in meta['units']]),
            'Saved evaluation assignment differs from schedule')
    report['evaluation_arrays_loaded']=True
    report['evaluation_load_scope']='Development provenance, exact-window isolation and fixed-scale integrity only; no model or score'
    write_json(output/'preflight.json',dict(status='passed',created_utc=now(),**identity,**report,
               gate_receipt=record(output/'gate_receipt.json'),training_executed=False,
               intended_batches={a:expected_input_batches(x,slots) for a,x in [('C',C),('E',E)]},
               scientific_effects_computed=False,planned_optimizer_updates_per_arm=96))


def cuda_runtime(report):
    require(platform.python_version()=='3.12.11' and platform.system()=='Linux'
            and platform.machine()=='x86_64','Pinned Linux x86_64 CPython 3.12.11 required')
    require(int(os.environ.get('WORLD_SIZE','1'))==1 and int(os.environ.get('LOCAL_RANK','-1')) in (-1,0),
            'Single-process CUDA only')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false')
    import torch
    import controlled_training_cuda_runtime as rt
    report['versions']=rt.verify_source_pins()
    report['cuda_device_probe']=rt.require_cuda_device()
    torch.backends.cudnn.benchmark=False
    torch.cuda.reset_peak_memory_stats(0)
    report['platform']=dict(python=platform.python_version(),platform=platform.platform(),
        cuda_device_name=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
        compiled_cuda=torch.version.cuda)
    report['precision']=dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,
                             exact_bitwise_reproducibility_claimed=False)
    return torch,rt


def cached_base(c):
    from huggingface_hub import hf_hub_download
    snapshot=None
    for name,entry in c['model']['artifacts'].items():
        cached=Path(hf_hub_download(c['model']['id'],name,revision=c['model']['revision'],
                                   local_files_only=True,token=False)).absolute()
        require(cached.parent.name==c['model']['revision'] and cached.parent.parent.name=='snapshots'
                and cached.parent.parent.parent.name=='models--autogluon--chronos-2-synth','Wrong local model cache')
        verify_record(cached,entry)
        require(snapshot is None or snapshot==cached.parent,'Model files came from different snapshots')
        snapshot=cached.parent
    return snapshot


def reset_seed(torch,seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def completed_dose(audit,meta,arm):
    commits=[e for e in audit['events'] if e['kind']=='update_completed']
    ids=[i for e in commits for i in e['fragment_ids']]
    counts=Counter(ids)
    require(counts==Counter({i:4 for i in range(192)}),'Completed fragment dose differs from plan')
    canonical=sum(1 for i in ids if meta['fragments'][i]['kind']=='probe'
                  and meta['fragments'][i]['assigned_target']==1 and arm=='E')
    require(canonical==(128 if arm=='E' else 0),'Actual canonical dose changed')
    return dict(fragment_presentations=len(ids),unique_fragments=len(counts),
                per_fragment_presentations={str(i):counts[i] for i in sorted(counts)},
                label_scalar_presentations=len(ids)*16,canonical_target_pre_window_presentations=canonical,
                canonical_target_pre_label_presentations=canonical*16,
                scope='Only completed optimizer commits counted; not an isolated individual effect')


def verify_saved_state(path,expected_sha):
    state=read_json(path)
    require(hashlib.sha256(json.dumps(state['tensors'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
            ==state['sha256']==expected_sha,'State manifest aggregate mismatch')
    require(state['tensor_count']==len(state['tensors']),'State tensor count mismatch')
    return state


def verify_arm(output, arm, c, identity):
    directory=output/'arms'/arm
    r=read_json(directory/'result.json')
    require(r['status']=='passed' and r['arm']==arm and all(r.get(k)==v for k,v in identity.items()),
            'Completed training arm identity/status mismatch')
    require(r['configuration']==c['training'] and r['final_weights_serialization_verified'] is True,
            'Arm optimizer settings or saved-weight verification differ')
    require(r['actual_verified_optimizer_updates']==96 and r['actual_forward_calls']==96
            and r['actual_consumed_training_examples']==768 and r['base_all_state_unchanged'],
            'Incomplete arm or changed base')
    require(r['base_initial_state_sha256']==r['base_final_state_sha256']==BASE_SHA,'Arm base differs')
    for name,item in r['artifacts'].items():
        p=directory/name
        require(p.resolve().is_relative_to(directory.resolve()),'Arm artifact escaped directory')
        verify_record(p,item)
    a=read_json(directory/'audit.json'); expected=read_json(directory/'intended_schedule.json')['batches']
    require(expected==verify_preflight(output,identity)['intended_batches'][arm],
            'Arm schedule differs from frozen preflight data expectations')
    require(len(expected)==96 and all(len(x['fragment_ids'])==8 for x in expected),'Arm schedule incomplete')
    require(validate_ledger(a,expected,96,8,arm=arm,world_id=c['world_id'])==r['clone_final_state_sha256'],
            'Final clone differs from committed chain')
    meta=read_json(ROOT/c['dataset_dir']/'schedule.json')
    require(completed_dose(a,meta,arm)==r['actual_dose'], 'Recorded completed exposure dose differs')
    initial=verify_saved_state(directory/'base_initial_state.json',BASE_SHA)
    final=verify_saved_state(directory/'base_final_state.json',BASE_SHA)
    require(initial==final,'Base tensor manifest changed')
    verify_saved_state(directory/'clone_final_state.json',r['clone_final_state_sha256'])
    require({'final_model/config.json','final_model/model.safetensors','audit.json','intended_schedule.json',
             'clone_final_state.json','base_initial_state.json','base_final_state.json'}<=set(r['artifacts']),
             'Final weights or audit artifacts missing')
    return r


def require_training_order(output, arm, c, identity):
    require(arm in c['arm_order'], 'Unknown training arm')
    position=c['arm_order'].index(arm)
    for previous in c['arm_order'][:position]:
        verify_arm(output,previous,c,identity)
    for future in c['arm_order'][position+1:]:
        require(not (output/'arms'/future).exists(), 'Future arm exists before its scheduled predecessor')


def do_train(output, arm, c, identity):
    verify_preflight(output,identity)
    require_training_order(output,arm,c,identity)
    directory=output/'arms'/arm
    directory.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); trainer=ledger=base=None
    report=dict(status='initializing',created_utc=now(),arm=arm,**identity,
        scientific_C_E_experiment=True,evaluation_arrays_loaded=False,effect_metrics_computed=False,
        actual_verified_optimizer_updates=0,actual_forward_calls=0,actual_consumed_training_examples=0,
        configuration=c['training'],resume_supported=False,optimizer_checkpoint_saved=False,
        hard_timeout_seconds=c['limits']['train_seconds'])
    path=directory/'result.json'; write_json(path,report)
    try:
        torch,rt=cuda_runtime(report)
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
                fields.update(arm=arm,world_id=c['world_id'])
                if kind=='finite_native_training_loss':
                    fields['scope']='Native training diagnostic only; not a held-out score or exposure-effect estimate'
                super().event(kind,**fields)
        ledger=ScientificLedger(directory/'audit.json',intended,
            dict(arm=arm,world_id=c['world_id'],base_initial_state_sha256=BASE_SHA,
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


def extract_native_median(outputs, quantiles, n, h=16):
    quantiles=list(quantiles)
    require(quantiles.count(.5)==1,'A unique native median is required; interpolation is forbidden')
    require(len(outputs)==n,'Prediction count differs from independent input count')
    arrays=[]
    for out in outputs:
        a=out.detach().cpu().numpy() if hasattr(out,'detach') else np.asarray(out)
        require(a.shape==(1,len(quantiles),h) and np.isfinite(a).all(),'Prediction shape/nonfinite mismatch')
        arrays.append(a[0,quantiles.index(.5),:])
    return np.stack(arrays)


def validate_prediction_batch(arrays, contexts):
    require(set(arrays)=={'context','future_covariates','group_ids','num_output_patches'},
            'Unexpected inference fields, target leakage or missing isolation')
    c=np.asarray(arrays['context']); g=np.asarray(arrays['group_ids']); f=np.asarray(arrays['future_covariates'])
    require(c.dtype==np.float32 and c.shape==contexts.shape and np.array_equal(c,contexts),
            'Prediction context reordered, changed or truncated')
    require(g.shape==(len(c),) and len(np.unique(g))==len(c),'Independent inference groups are not isolated')
    require(f.shape==(len(c),16) and np.isnan(f).all() and arrays['num_output_patches']==1,
            'Inference received target/future information or extra patches')
    return dict(context_hash=array_hash(c),group_ids_hash=array_hash(g),
                future_covariates_hash=array_hash(f),input_count=len(c))


def evaluate_predictions(predictions, evaluation, meta):
    from controlled_exposure_scoring import score_predictions,decomposition
    # Preserve native saved predictions and stored denominator values. Only
    # arithmetic precision changes; neither outputs nor scales are retuned.
    predictions={a:np.asarray(x,dtype=np.float64) for a,x in predictions.items()}
    evaluation={k:(np.asarray(v,dtype=np.float64) if k in
                ['pre_target','post_target','scale_lag7_fixed_pre_context'] else np.asarray(v))
                for k,v in evaluation.items()}
    report={}
    for scaled in [True,False]:
        name='scaled_mae' if scaled else 'mae'
        score=score_predictions(predictions,evaluation,scaled=scaled)
        score['decomposition']=decomposition(score['cell_losses'])
        report[name]=score
    families={}
    for family in sorted({u['family'] for u in meta['units']}):
        mask=np.array([u['family']==family for u in meta['units']])
        ev={k:v[mask] for k,v in evaluation.items()}
        pred={k:v[:,mask,:] for k,v in predictions.items()}
        families[family]={}
        for scaled in [True,False]:
            score=score_predictions(pred,ev,scaled=scaled)
            families[family]['scaled_mae' if scaled else 'mae']=dict(cell_losses=score['cell_losses'],
                decomposition=decomposition(score['cell_losses']))
    return dict(overall=report,family_descriptive=families,independent_worlds=1,confidence_intervals=None,
        p_values=None,development_only=True,all_signs_retained=True,scoring_dtype='float64',
        interpretation='Single fixed paired-training contrast; no power, population effect or original pretraining-contamination claim')


def do_evaluate(output,c,identity):
    verify_preflight(output,identity)
    arms={a:verify_arm(output,a,c,identity) for a in c['arm_order']}
    require(arms['C']['configuration']==arms['E']['configuration']==c['training'], 'Training arm configurations differ')
    directory=output/'evaluation'; directory.mkdir(exist_ok=False)
    started=time.monotonic(); report=dict(status='initializing',created_utc=now(),**identity,
        scientific_C_E_experiment=True,effect_metrics_computed=False,independent_worlds=1,development_only=True,
        hard_timeout_seconds=c['limits']['evaluation_seconds'])
    path=directory/'result.json';write_json(path,report)
    try:
        torch,rt=cuda_runtime(report)
        from chronos import Chronos2Pipeline
        with np.load(ROOT/c['dataset_dir']/'evaluation.npz',allow_pickle=False) as data:
            ev={k:data[k].copy() for k in data.files}
        meta=read_json(ROOT/c['dataset_dir']/'schedule.json')
        require(set(ev)=={'pre_context','pre_target','post_context','post_target','assigned_target',
                          'scale_lag7_fixed_pre_context'}, 'Unexpected evaluation fields')
        require(np.array_equal(ev['assigned_target'],[u['assigned_target'] for u in meta['units']]),
                'Evaluation assignment differs from fixed schedule')
        for p in ['pre','post']:
            require(ev[p+'_context'].shape==(64,128) and ev[p+'_target'].shape==(64,16)
                    and ev[p+'_context'].dtype==np.float32 and ev[p+'_target'].dtype==np.float32,
                    'Evaluation shape/dtype changed')
        contexts=np.concatenate([ev['pre_context'],ev['post_context']],axis=0)
        prediction_records=[]; predictions={}
        write_json(directory/'prediction_audit.json',dict(status='running',events=prediction_records))
        for arm in c['evaluation']['model_order']:
            require(time.monotonic()-started<c['limits']['evaluation_seconds'],'Cooperative evaluation deadline')
            reset_seed(torch,c['training']['seed'])
            location=cached_base(c) if arm=='F' else output/'arms'/arm/'final_model'
            pipe=Chronos2Pipeline.from_pretrained(str(location),device_map='cuda:0',dtype=torch.float32,local_files_only=True)
            pipe.model.eval()
            for p in pipe.model.parameters():p.requires_grad_(False)
            before=rt.state_snapshot(pipe.model)
            expected_state=BASE_SHA if arm=='F' else arms[arm]['clone_final_state_sha256']
            require(before['sha256']==expected_state,'Reloaded evaluation model differs from final recorded weights')
            offset=[0]
            def hook(model,positional,kwargs):
                require(not positional and not model.training,'Unreviewed inference calling mode')
                require(time.monotonic()-started<c['limits']['evaluation_seconds'],'Cooperative evaluation deadline')
                b=len(kwargs['context']); start=offset[0]
                require(b==8 and start+b<=128,'Unexpected inference batch or repeated forward')
                arrays={k:(v.detach().cpu().numpy() if hasattr(v,'detach') else v) for k,v in kwargs.items()}
                for k in ['context','future_covariates','group_ids']:
                    require(kwargs[k].device.type=='cuda','Inference device fallback forbidden')
                evidence=validate_prediction_batch(arrays,contexts[start:start+b])
                prediction_records.append(dict(arm=arm,world_id=c['world_id'],utc=now(),input_start=start,
                    input_end_exclusive=start+b,device='cuda',**evidence))
                offset[0]+=b
                write_json(directory/'prediction_audit.json',dict(status='running',events=prediction_records))
            handle=pipe.model.register_forward_pre_hook(hook,with_kwargs=True)
            try:
                outputs=pipe.predict([row.copy() for row in contexts],prediction_length=16,batch_size=8,
                    context_length=128,cross_learning=False,limit_prediction_length=True)
            finally:
                handle.remove()
            require(offset[0]==128,'Not every evaluation context was forwarded exactly once')
            median=extract_native_median(outputs,pipe.quantiles,128)
            predictions[arm]=median.reshape(2,64,16)
            # Save successful predictions before scoring or a later model failure.
            partial=directory/(arm+'_predictions.npz.tmp')
            with partial.open('wb') as f:np.savez(f,median=predictions[arm])
            partial.replace(directory/(arm+'_predictions.npz'))
            after=rt.state_snapshot(pipe.model)
            require(after==before,'Evaluation changed model state')
            write_json(directory/(arm+'_evaluation_state.json'),dict(sha256=before['sha256'],
                state_unchanged=True,native_quantiles=list(pipe.quantiles),prediction_shape=[2,64,16],
                forward_calls=16,independent_univariate_inputs=128))
            del outputs,pipe;gc.collect();torch.cuda.empty_cache()
        with (directory/'predictions.npz.tmp').open('wb') as f:np.savez(f,**predictions)
        (directory/'predictions.npz.tmp').replace(directory/'predictions.npz')
        scores=evaluate_predictions(predictions,ev,meta)
        write_json(directory/'scores.json',scores)
        write_json(directory/'prediction_audit.json',dict(status='passed',events=prediction_records,
            forward_calls=48,independent_inputs_per_model=128,cross_learning=False))
        report.update(status='passed',effect_metrics_computed=True,model_predictions_saved=True,
            score_file='scores.json',prediction_shape_per_model=[2,64,16],
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),
            artifacts={p.name:record(p) for p in sorted(directory.iterdir()) if p.is_file() and p!=path})
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error_message=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
        write_json(path,report)
    # Publish whole-run success only after prediction/score evidence is durable.
    write_json(output/'result.json',dict(status='passed',finished_utc=now(),**identity,
        scientific_C_E_experiment=True,development_only=True,independent_worlds=1,
        actual_optimizer_updates_per_arm={a:arms[a]['actual_verified_optimizer_updates'] for a in arms},
        arm_result_files={a:record(output/'arms'/a/'result.json') for a in arms},
        evaluation_result=record(path),effect_metrics_computed=True,model_predictions_saved=True,
        final_model_weights_saved=True,optimizer_checkpoint_saved=False,resume_supported=False,
        inference='Descriptive single development-world contrast only; no CIs, p-values or original-pretraining claim'))
    print(json.dumps(dict(status='passed',independent_worlds=1,scientific_C_E_experiment=True)),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=['preflight','train','evaluate'])
    ap.add_argument('--arm',choices=['C','E'])
    ap.add_argument('--config',type=Path,default=ROOT/'protocol/replication_worlds_v01/world_01.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--gate-result',type=Path)
    args=ap.parse_args()
    require((args.stage=='train')==(args.arm is not None),'--arm is required only for train stage')
    require((args.stage=='preflight')==(args.gate_result is not None),'--gate-result is required only for preflight')
    c=read_json(args.config);validate_config(c);verify_frozen(c)
    require(args.config.resolve()==ROOT/replication_entry(c)['configuration'], 'World configuration path mismatch')
    validate_world_output(args.output,c)
    identity=stage_identity(args.config,c)
    output=prepare_run(args.output,create=args.stage=='preflight')
    try:
        if args.stage=='preflight':do_preflight(output,c,identity,args.gate_result)
        elif args.stage=='train':do_train(output,args.arm,c,identity)
        else:do_evaluate(output,c,identity)
    except BaseException as exc:
        # Never overwrite previous completed result or reuse a failed stage.
        failure=output/('failure_'+args.stage+('_'+args.arm if args.arm else '')+'.json')
        if not failure.exists():write_json(failure,dict(status='failed',stage=args.stage,arm=args.arm,
            created_utc=now(),**identity,error_type=type(exc).__name__,error_message=str(exc)))
        raise


if __name__=='__main__':main()
