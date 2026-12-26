# Public copy (2026-12-23); the original, SHA-256 7ac299d3a2607cd1d59746bd2b1cf1f001c2c8384c585d8c6c932bf35b9c4a52, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build two disjoint, mutually bound B workers without running Colab/models."""
from pathlib import Path, PurePosixPath
import argparse, ast, hashlib, io, json, stat, zipfile
import build_confirmation_colab_bundle_v02 as template

ROOT=Path(__file__).resolve().parents[1]
PREFIX='Pretraining_Exposure_Audit/'
CONFIGS={i:f'protocol/correction_b_execution_v01_worker{i}.json' for i in (1,2)}
RUNNER='scripts/run_correction_b_v01.py'
AGGREGATOR='scripts/aggregate_correction_b_worker_v01.py'
ZIP_NAME='pretraining_exposure_correction_b_v01.zip'
MANIFEST_NAME='correction_b_bundle_manifest_v01.json'
NOTEBOOK_NAMES={i:f'12_colab_correction_b_v01_worker{i}.ipynb' for i in (1,2)}
INSTRUCTIONS_NAMES={i:f'START_HERE_CORRECTION_B_v01_worker{i}.txt' for i in (1,2)}
ARMS=tuple(f'P_{panel}{k}' for panel in ('A','B') for k in range(4))
sha=lambda b:hashlib.sha256(b).hexdigest()

COMPLETION=r'''
_WORLD_READBACK={}
EXPECTED_WORLD_KEYS=__KEYS__
ARMS=__ARMS__
MODELS=['F']+ARMS
WORKER_ID=__WORKER__
REPEAT_ID=__REPEAT__
ALLOWED_GPUS=('NVIDIA A100-SXM4-80GB',)
REQUIRED_DRIVER='580.82.07'

def bound_batch_gpu():
    static=json.loads((EVIDENCE/'preinstall_environment.json').read_text())
    gate=json.loads((STARTUP/'result.json').read_text())
    name=gate.get('platform',{}).get('cuda_device_name')
    drivers=gate.get('cuda_device_probe',{}).get('driver_versions',[])
    if not (static.get('status')=='passed_static_gate' and gate.get('status')=='passed'
        and name in ALLOWED_GPUS and static.get('gpu')==name and static.get('driver')==REQUIRED_DRIVER
        and drivers==[REQUIRED_DRIVER]):
        raise RuntimeError('B requires A100-SXM4-80GB and driver580.82.07 in both workers')
    return name

def expected_cell(world_key):
    config=json.loads((PROJECT_ROOT/__CONFIG__).read_text())
    rows=[w for w in config['worlds'] if w['world_key']==world_key]
    if len(rows)!=1:raise RuntimeError('Unknown or duplicated B worker cell')
    return rows[0]

def world_completion(world_key):
    directory=SCIENTIFIC/world_key;file=directory/'completion.json'
    if not file.is_file():return False
    result=json.loads(file.read_text());cell=expected_cell(world_key)
    if not (result.get('status')=='passed' and result.get('world_key')==world_key
        and result.get('world_id')==cell['world_id'] and result.get('source_world_id')==cell['source_world_id']
        and result.get('source_world_key')==cell['source_world_key'] and result.get('repeat_id')==REPEAT_ID
        and result.get('worker_id')==WORKER_ID and result.get('batch_run_id')==RUN_ID
        and result.get('new_generated_world') is False and result.get('batch_gpu_name')==bound_batch_gpu()
        and result.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/__CONFIG__)
        and result.get('runner_sha256')==stream_hash(PROJECT_ROOT/__RUNNER__)
        and result.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/__AGGREGATOR__)
        and result.get('new_policy_count')==8 and result.get('evaluation_model_count')==9
        and result.get('actual_optimizer_updates_per_policy')=={p:96 for p in ARMS}
        and result.get('actual_evaluation_forwards_per_model')=={p:24 for p in MODELS}
        and result.get('independent_validation_design') is False and result.get('development_only') is True
        and result.get('statistical_confirmation_claimed') is False and result.get('effect_metrics_computed') is False
        and result.get('diagnostic_metrics_computed') is False
        and result.get('scoring_deferred_until_both_workers_locally_validated') is True
        and result.get('model_predictions_saved') is True and result.get('final_model_weights_saved') is True):return False
    binding_path=EVIDENCE/'parallel_pair_binding.json'
    if not binding_path.is_file():return False
    binding=json.loads(binding_path.read_text())
    if result.get('parallel_pair_binding')!=binding:return False
    required=[directory/'arms'/p/'final_model/model.safetensors' for p in ARMS]
    required += [directory/'evaluation'/p/name for p in MODELS for name in
        ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']]
    return all(p.is_file() and p.stat().st_size>0 for p in required)

def final_batch_completion(complete):
    file=SCIENTIFIC/'batch_result.json';binding_path=EVIDENCE/'parallel_pair_binding.json'
    if not file.is_file() or not binding_path.is_file() or sorted(complete)!=EXPECTED_WORLD_KEYS:return False
    summary=json.loads(file.read_text());binding=json.loads(binding_path.read_text())
    if not (summary.get('status')=='passed' and summary.get('worker_id')==WORKER_ID
        and summary.get('repeat_id')==REPEAT_ID and summary.get('world_count')==summary.get('completed_worlds')==6
        and summary.get('batch_run_id')==RUN_ID and summary.get('new_policy_count')==48
        and summary.get('evaluation_model_count')==54 and summary.get('batch_gpu_name')==bound_batch_gpu()
        and summary.get('actual_total_optimizer_updates')==4608 and summary.get('actual_total_evaluation_forwards')==1296
        and summary.get('independent_validation_design') is False and summary.get('development_only') is True
        and summary.get('statistical_confirmation_claimed') is False and summary.get('effect_metrics_computed') is False
        and summary.get('diagnostic_metrics_computed') is False and summary.get('awaiting_peer_and_local_audit') is True
        and summary.get('parallel_pair_binding')==binding
        and summary.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/__CONFIG__)
        and summary.get('runner_sha256')==stream_hash(PROJECT_ROOT/__RUNNER__)
        and summary.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/__AGGREGATOR__)):return False
    if 'comparison_rows' in summary or 'engineering_gate_passed' in summary:return False
    if sorted(w.get('world_key','') for w in summary.get('worlds',[]))!=EXPECTED_WORLD_KEYS:return False
    for world in summary['worlds']:
        if world.get('batch_gpu_name')!=summary['batch_gpu_name']:return False
        path=SCIENTIFIC/world['world_key']/'completion.json'
        if not path.is_file() or json.loads(path.read_text())!=world:return False
        if world.get('diagnostic_metrics_computed') is not False:return False
    return True
'''

REPLAY_GUARD=r'''

def validate_b_admission():
    config=json.loads((PROJECT_ROOT/__CONFIG__).read_text())
    pin=config['admission'];relative=pin['path']
    def bound(relative,expected):
        if relative not in source_manifest or source_manifest[relative]!=expected:
            raise RuntimeError('B admission source binding differs')
        payload=(PROJECT_ROOT/relative).read_bytes()
        if {'bytes':len(payload),'sha256':sha(payload)}!=expected:raise RuntimeError('B admission payload changed')
        return json.loads(payload)
    admission=bound(relative,{k:pin[k] for k in ('bytes','sha256')})
    if admission.get('status')!='passed_A1_A2_audits_admit_fixed_composition_B':raise RuntimeError('B audited admission is not passed')
    roles={'a1_integrity','a1_arithmetic','a2_integrity','a2_arithmetic','a2_download','a2_verification'}
    if set(admission.get('files',{}))!=roles:raise RuntimeError('B admission omits immutable audit copies')
    records={}
    for role,item in admission['files'].items():
        if not item['path'].startswith('data/b_admission_v01/'):raise RuntimeError('B admission copy escaped its directory')
        value=bound(item['path'],{k:item[k] for k in ('bytes','sha256')})
        records[role]=value
        if not (value.get('status','').startswith('passed_') or value.get('audit_passed') is True):
            raise RuntimeError('B admission audit did not pass: '+role)
    if not (records['a1_arithmetic'].get('engineering_gate_passed') is True
        and records['a1_arithmetic'].get('primary_engineering_rows')==180
        and records['a1_arithmetic'].get('maximum_primary_loss_rms')==0
        and records['a2_arithmetic'].get('audit_passed') is True
        and sum(records['a2_arithmetic'].get('diagnostic_row_counts',{}).values())==2040
        and records['a2_arithmetic'].get('seed_sensitivity_gate_applied') is False
        and records['a2_integrity'].get('scientific_updates')==1152
        and records['a2_integrity'].get('denominators',{}).get('trained_policies')=={'planned':12,'passed':12,'failed':0,'missing':0}
        and records['a2_download'].get('manifest_stable_during_local_audit') is True
        and records['a2_download'].get('final_full_readback_passed') is True
        and records['a2_verification'].get('status')=='passed_completed_A2_result_audit'):
        raise RuntimeError('B A1/A2 semantic admission criterion failed')
    return {'path':relative,'record':{k:pin[k] for k in ('bytes','sha256')},'copied_audit_files':admission['files'],
        'verified':True,'scope':'Immutable A1/A2 prerequisites only; not new B model observations'}

def refuse_scientific_replay():
    for directory in (DRIVE_PROJECT/'runs').glob(__RUN_GLOB__):
        if directory==REMOTE_RUN:continue
        prior=directory/'backup_manifest.json'
        value=json.loads(prior.read_text()) if prior.is_file() else {}
        if value.get('scientific_stage_attempted') or value.get('scientific_training_started') or (directory/'parallel_readiness.json').exists():
            raise RuntimeError('This frozen worker was already attempted or registered ready. Preserve its record and request an audit instead of replaying.')
refuse_scientific_replay()
write_json(EVIDENCE/'B_admission_binding.json',validate_b_admission())
mirror_evidence()
'''

PARALLEL=r'''
# Each process writes only inside its own unique run directory. The two
# immutable proposal records acknowledge one pair; this is not a Drive lock.
PARALLEL_TIMEOUT_SECONDS=900
OWN_WORKER=__WORKER__
PEER_WORKER=3-OWN_WORKER
OWN_CONFIG=__CONFIG__
PEER_CONFIG=__PEER_CONFIG__

def parallel_record(path):
    payload=path.read_bytes()
    return {'bytes':len(payload),'sha256':sha(payload)}

def write_once_json(path,value):
    path=Path(path)
    if path.exists():raise RuntimeError('Parallel startup record already exists: '+path.name)
    write_json(path,value)

def write_once_bytes(path,payload):
    path=Path(path)
    with path.open('xb') as stream:stream.write(payload)

def parallel_contract():
    config=json.loads((PROJECT_ROOT/OWN_CONFIG).read_text())
    if config['worker_id']!=OWN_WORKER or config['repeat_id']!=__REPEAT__:raise RuntimeError('Wrong worker assignment')
    design=config['design'];expected_peer=source_manifest.get(PEER_CONFIG)
    if not expected_peer or source_manifest.get(OWN_CONFIG,{}).get('sha256')!=stream_hash(PROJECT_ROOT/OWN_CONFIG):
        raise RuntimeError('Both worker configurations must be pinned in the common package')
    return {'experiment_id':'correction_b_v01','worker_id':OWN_WORKER,'repeat_id':__REPEAT__,
        'own_run_id':RUN_ID,'own_config_sha256':stream_hash(PROJECT_ROOT/OWN_CONFIG),
        'peer_config_sha256':expected_peer['sha256'],'design_sha256':design['sha256'],
        'bundle_sha256':manifest['bundle']['sha256'],'gpu_name':bound_batch_gpu(),'driver_version':'580.82.07'}

def validate_peer_ready(value,own):
    return (value.get('status')=='ready_after_fresh_engineering_gate' and value.get('worker_id')==PEER_WORKER
        and value.get('repeat_id')==('R1' if PEER_WORKER==1 else 'R2')
        and value.get('own_run_id','').startswith('correction_b_v01_worker'+str(PEER_WORKER)+'_')
        and value.get('own_config_sha256')==own['peer_config_sha256']
        and value.get('peer_config_sha256')==own['own_config_sha256']
        and all(value.get(k)==own[k] for k in ('experiment_id','design_sha256','bundle_sha256','gpu_name','driver_version')))

def read_peer_stable(directory,name):
    # DriveFS visibility may lag an otherwise completed producer write. Only
    # consume bytes already bound by the producer's last published manifest.
    try:
        receipt=json.loads((directory/'backup_manifest.json').read_bytes())
        item=receipt.get('files',{}).get(name)
        if not isinstance(item,dict) or item.get('source_stable_during_copy') is not True:return None
        payload=(directory/name).read_bytes()
        if len(payload)!=item.get('bytes') or sha(payload)!=item.get('sha256'):return None
        value=json.loads(payload)
        if not isinstance(value,dict):return None
    except (FileNotFoundError,NotADirectoryError,json.JSONDecodeError,UnicodeDecodeError):
        return None
    if receipt.get('run_id')!=directory.name:raise RuntimeError('Peer stable manifest/run identity differs')
    return value,payload

def peer_candidates(own):
    ready=[]
    for directory in (DRIVE_PROJECT/'runs').glob('correction_b_v01_worker'+str(PEER_WORKER)+'_*'):
        if read_peer_stable(directory,'parallel_startup_failure.json') is not None:continue
        visible=read_peer_stable(directory,'parallel_readiness.json')
        if visible is None:continue
        value,payload=visible
        if validate_peer_ready(value,own):
            if value['own_run_id']!=directory.name:raise RuntimeError('Peer readiness/run path differs')
            ready.append((directory,value,payload))
        elif value.get('bundle_sha256')==own['bundle_sha256']:
            raise RuntimeError('Peer worker hardware, design or configuration differs')
    if len(ready)>1:raise RuntimeError('Duplicate peer registrations; no scientific work may start')
    return ready

def pair_identity(own,peer):
    by_worker={OWN_WORKER:own,PEER_WORKER:peer}
    return {k:own[k] for k in ('experiment_id','design_sha256','bundle_sha256','gpu_name','driver_version')} | {
        'workers':[{'worker_id':i,'run_id':by_worker[i]['own_run_id'],'config_sha256':by_worker[i]['own_config_sha256']} for i in (1,2)]}

def parallel_pair_id(identity):
    return sha(json.dumps(identity,sort_keys=True,separators=(',',':')).encode())

def wait_parallel(predicate,deadline,message):
    next_print=0
    while True:
        value=predicate()
        if value:return value
        if time.monotonic()>=deadline:raise RuntimeError(message)
        if time.monotonic()>=next_print:
            print('Waiting for the other B worker after fresh engineering checks...',flush=True)
            next_print=time.monotonic()+30
        time.sleep(2)

def validate_peer_proposal(value,own,identity,pair_id):
    return (value.get('status')=='proposed_parallel_binding' and value.get('worker_id')==PEER_WORKER
        and value.get('own_run_id')==identity['workers'][PEER_WORKER-1]['run_id']
        and value.get('peer_run_id')==RUN_ID and value.get('peer_worker_id')==OWN_WORKER
        and value.get('pair_id')==pair_id and value.get('pair_identity')==identity
        and value.get('own_config_sha256')==own['peer_config_sha256']
        and value.get('peer_config_sha256')==own['own_config_sha256'])

def bind_parallel_workers():
    own=parallel_contract();deadline=time.monotonic()+PARALLEL_TIMEOUT_SECONDS
    gate=EVIDENCE/'engineering_gate_summary.json'
    if not gate.is_file():raise RuntimeError('Fresh engineering summary required before parallel readiness')
    own_ready=dict(own,status='ready_after_fresh_engineering_gate',created_utc=datetime.now(timezone.utc).isoformat(),
        engineering_gate_record=parallel_record(gate),world_order=json.loads((PROJECT_ROOT/OWN_CONFIG).read_text())['world_order'])
    write_once_json(EVIDENCE/'parallel_readiness.json',own_ready);mirror_evidence(force_verify=True)
    candidates=wait_parallel(lambda:peer_candidates(own),deadline,'Parallel peer did not become ready before900seconds; science not started')
    peer_dir,peer,peer_ready_payload=candidates[0]
    write_once_bytes(EVIDENCE/'parallel_peer_readiness.json',peer_ready_payload)
    identity=pair_identity(own,peer);pid=parallel_pair_id(identity)
    common=dict(own,peer_worker_id=PEER_WORKER,peer_run_id=peer['own_run_id'],pair_identity=identity,pair_id=pid,
        own_readiness_record=parallel_record(EVIDENCE/'parallel_readiness.json'),
        peer_readiness_record=parallel_record(EVIDENCE/'parallel_peer_readiness.json'))
    proposal=dict(common,status='proposed_parallel_binding',created_utc=datetime.now(timezone.utc).isoformat())
    write_once_json(EVIDENCE/'parallel_binding_proposal.json',proposal);mirror_evidence(force_verify=True)
    def peer_proposal():
        if read_peer_stable(peer_dir,'parallel_startup_failure.json') is not None:raise RuntimeError('Peer failed during parallel startup')
        candidates=peer_candidates(own)
        if not candidates:return False
        if candidates[0][0]!=peer_dir:raise RuntimeError('Peer registration changed during parallel startup')
        visible=read_peer_stable(peer_dir,'parallel_binding_proposal.json')
        if visible is None:return False
        value,payload=visible
        if not validate_peer_proposal(value,own,identity,pid):raise RuntimeError('Peer did not acknowledge the same immutable pair')
        return value,payload
    acknowledged_proposal,peer_proposal_payload=wait_parallel(peer_proposal,deadline,'Peer proposal timed out before science')
    write_once_bytes(EVIDENCE/'parallel_peer_proposal.json',peer_proposal_payload)
    binding=dict(common,status='passed_mutual_parallel_binding',created_utc=datetime.now(timezone.utc).isoformat(),
        own_proposal_record=parallel_record(EVIDENCE/'parallel_binding_proposal.json'),
        peer_proposal_record=parallel_record(EVIDENCE/'parallel_peer_proposal.json'),
        physical_gpu_identity_controlled=False,drive_transaction_lock_claimed=False)
    write_once_json(EVIDENCE/'parallel_pair_binding.json',binding);mirror_evidence(force_verify=True)
    def peer_final():
        if not peer_proposal():return False
        visible=read_peer_stable(peer_dir,'parallel_pair_binding.json')
        if visible is None:return False
        value,_=visible
        if not (value.get('status')=='passed_mutual_parallel_binding' and value.get('pair_identity')==identity
            and value.get('pair_id')==pid and value.get('own_run_id')==peer['own_run_id']
            and value.get('peer_run_id')==RUN_ID):raise RuntimeError('Peer final binding differs')
        return value
    wait_parallel(peer_final,deadline,'Peer final acknowledgment timed out before science')
    print('Both fresh engineering gates passed and B workers mutually bound:',pid,flush=True)
    return binding

try:
    PARALLEL_BINDING=bind_parallel_workers()
except BaseException as exc:
    write_json(EVIDENCE/'parallel_startup_failure.json',{'status':'failed_before_science','experiment_id':'correction_b_v01',
        'worker_id':OWN_WORKER,'run_id':RUN_ID,'error_type':type(exc).__name__,'error_message':str(exc),
        'scientific_training_started':False,'bundle_sha256':manifest['bundle']['sha256']})
    mirror_evidence(force_verify=True)
    raise
'''


def replace_function(source,name,replacement):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    old=ast.get_source_segment(source,node)
    if source.count(old)!=1:raise RuntimeError('Ambiguous function '+name)
    return source.replace(old,replacement.strip(),1)

def adapt(source,worker,config_sha):
    config=CONFIGS[worker]
    for a,b in [(template.CONFIG,config),(template.RUNNER_PATH,RUNNER),(template.AGGREGATOR_PATH,AGGREGATOR),
        (template.ZIP_NAME,ZIP_NAME),(template.MANIFEST_NAME,MANIFEST_NAME),
        ('confirmation_policy_v02_',f'correction_b_v01_worker{worker}_'),(template.CONFIG_SHA256,config_sha),
        ('confirmation_progress','b_progress'),('confirmation_backup_failure','b_backup_failure')]:source=source.replace(a,b)
    return source

def render(worker=1):
    if worker not in (1,2):raise RuntimeError('Unknown worker')
    config_path=CONFIGS[worker];config=json.loads((ROOT/config_path).read_text());config_sha=sha((ROOT/config_path).read_bytes())
    keys=sorted(config['world_order']);repeat='R'+str(worker)
    if not (config['worker_id']==worker and config['repeat_id']==repeat and len(keys)==len(set(keys))==6
        and all(k.endswith('_'+repeat) for k in keys)):raise RuntimeError('Frozen worker allocation differs')
    tokens={'__KEYS__':repr(keys),'__ARMS__':repr(list(ARMS)),'__WORKER__':repr(worker),'__REPEAT__':repr(repeat),
        '__CONFIG__':repr(config_path),'__PEER_CONFIG__':repr(CONFIGS[3-worker]),'__RUNNER__':repr(RUNNER),
        '__AGGREGATOR__':repr(AGGREGATOR),'__RUN_GLOB__':repr(f'correction_b_v01_worker{worker}_*')}
    def subst(text):
        for a,b in tokens.items():text=text.replace(a,b)
        return text
    bootstrap=adapt(template.BOOTSTRAP,worker,config_sha)
    first=bootstrap.index('_WORLD_READBACK={}');last=bootstrap.index('def mirror_evidence(',first)
    bootstrap=bootstrap[:first]+subst(COMPLETION)+'\n'+bootstrap[last:]
    for a,b in [("'planned_world_count':8,'planned_trained_models':32","'planned_world_count':6,'planned_trained_models':48"),
        ('len(full_worlds)==8','len(full_worlds)==6'),('all 32 weights','all 48 weights'),
        ('24 * 1024 ** 3','40 * 1024 ** 3'),('over 24 GiB','over 40 GiB'),
        ('Frozen prospective fresh-world validation package; no workload executed by package verification',
         'Frozen parallel B worker package; both workers must complete and pass local audit before diagnostics')]:bootstrap=bootstrap.replace(a,b)
    bootstrap=bootstrap.replace("'copy_readback_passed':True,","'copy_readback_passed':True,'execution_complete':final_passed,'worker_id':WORKER_ID,'diagnostic_metrics_computed':False,'awaiting_peer_and_local_audit':True,")
    bootstrap+='\n'+subst(REPLAY_GUARD)
    supervisor=adapt(template.SUPERVISOR,worker,config_sha)
    supervisor=supervisor.replace("if gpu_name not in ('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'):","if gpu_name != 'NVIDIA A100-SXM4-80GB':")
    supervisor=supervisor.replace('This amended execution accepts only NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB; the full batch must keep one exact GPU model.',
        'B requires NVIDIA A100-SXM4-80GB in both sessions; high RAM does not choose the GPU.')
    needle="    if int(driver_version.split('.')[0]) < 580 or tuple(map(int, compute_cap.split('.'))) != (8, 0):"
    if needle not in supervisor:raise RuntimeError('Static driver gate insertion changed')
    supervisor=supervisor.replace(needle,"    if driver_version != '580.82.07':\n        raise RuntimeError('B requires original driver580.82.07; science will not start in a changed environment.')\n"+needle)
    batch=adapt(template.BATCH,worker,config_sha)
    start=batch.index('def validate_identity(');end=batch.index('def validate_training(',start)
    identity=r'''def validate_identity(result,world):
    if not (result.get('world_key')==world['world_key'] and result.get('world_id')==world['world_id']
        and result.get('source_world_id')==world['source_world_id'] and result.get('source_world_key')==world['source_world_key']
        and result.get('worker_id')==WORKER_ID and result.get('repeat_id')==REPEAT_ID
        and result.get('seed_id')==world['seed_id'] and result.get('training_seed')==world['training_seed']
        and result.get('new_generated_world') is False
        and result.get('execution_config_sha256')==stream_hash(EXEC_CONFIG)
        and result.get('runner_sha256')==stream_hash(RUNNER)):raise RuntimeError('B worker/source/seed/pair identity differs')
    h=result.get('historical_environment_contract',{})
    if not (h.get('batch_gpu_name')==h.get('cuda_device_name')==bound_batch_gpu() and h.get('driver_version')=='580.82.07'):
        raise RuntimeError('B policy GPU/driver differs from the bound pair')

'''
    batch=batch[:start]+identity+batch[end:]
    for a,b in [('run_confirmation_batch','run_b_worker'),('confirmation_execution_v02',f'correction_b_execution_v01_worker{worker}'),
        ("len(config['worlds'])==8","len(config['worlds'])==6"),("len(w['arm_order'])==4","len(w['arm_order'])==8"),
        ("'world_count':8","'world_count':6"),("'independent_validation_design':True","'independent_validation_design':False"),
        ("'development_only':False","'development_only':True"),("get('actual_forward_calls')==16","get('actual_forward_calls')==24"),
        ("get('independent_univariate_inputs')==128","get('independent_univariate_inputs')==192"),
        ("get('prediction_shape')==[2,64,16]","get('prediction_shape')==[3,64,16]"),
        ('Four-arm/F completion incomplete','Eight-policy/F completion incomplete'),("'/ 8:'","'/ 6:'"),
        ('aggregate_all_eight_worlds','aggregate_all_six_worker_cells'),('All-eight scoring completion incomplete','B worker unscored completion incomplete'),
        ('At least 24 GiB local free space is required','At least 40 GiB local free space is required'),
        ('Fresh-world validation completed; all 32 new weights and all eight worlds fully read back.',
         f'B worker{worker} completed; all 48 new weights and six cells fully read back. Return both workers for local audit before diagnostics.')]:batch=batch.replace(a,b)
    batch=batch.replace('    SCIENTIFIC.mkdir(parents=True,exist_ok=False)',
        "    if PARALLEL_BINDING.get('status')!='passed_mutual_parallel_binding':raise RuntimeError('Both worker engineering gates and mutual pair binding required')\n    SCIENTIFIC.mkdir(parents=True,exist_ok=False)\n    binding_payload=(EVIDENCE/'parallel_pair_binding.json').read_bytes()\n    (SCIENTIFIC/'parallel_pair_binding.json').write_bytes(binding_payload)\n    (SCIENTIFIC/'package_receipt.json').write_bytes((EVIDENCE/'package_receipt.json').read_bytes())\n    for original,copy_name in [('parallel_readiness.json','parallel_own_readiness.json'),('parallel_peer_readiness.json','parallel_peer_readiness.json'),('parallel_binding_proposal.json','parallel_own_proposal.json'),('parallel_peer_proposal.json','parallel_peer_proposal.json')]:\n        (SCIENTIFIC/copy_name).write_bytes((EVIDENCE/original).read_bytes())")
    batch=batch.replace("'batch_gpu_name':batch_gpu_name,","'batch_gpu_name':batch_gpu_name,'worker_id':WORKER_ID,'repeat_id':REPEAT_ID,'parallel_pair_id':PARALLEL_BINDING['pair_id'],'peer_run_id':PARALLEL_BINDING['peer_run_id'],")
    parallel=subst(PARALLEL)
    stages=[bootstrap,supervisor,'UV_BOOTSTRAP_CODE = '+repr(template.UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(template.CREATE_TRAINING_ENV_CODE)+'\n'+template.INSTALL,
        template.DOWNLOAD,template.GATE,parallel,batch]
    md=lambda s:dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    intro=f'# 12 B 固定总体组成诊断：Worker {worker}\n\n本会话只负责 {repeat}，涵盖3个训练种子×2个G，每单元训练两组四政策面板。共48个新模型、4608次更新、54次新评价、1296次forward。另一个会话负责另一重复；两个会话均包含两组面板，避免面板与会话混淆。没有新增基础世界。\n\n两边分别选择 **A100-SXM4-80GB**，要求驱动 **580.82.07**，各自运行全部并授权同一Drive。高RAM是系统内存设置，不能决定GPU型号。每份Notebook仅开一个会话；不要开重复的同Worker。宿主Python可以不同，训练由隔离CPython3.12.11执行。\n\n两边先独立通过工程启动，再通过各自不可覆盖记录互相确认，最长等待15分钟，然后进入科学训练。上次并行因40/80GB型号不一致而在训练前停止，本轮双方都只接受80GB。Colab能否同时分配两台所需GPU，以实际账户分配为准。\n\n预计每边约4–6小时，安装、Drive吞吐和回存会波动；两边共约45.7GB权重，建议Drive至少60GB余量、每边本地至少40GiB。来源包只读，每边只写自己的运行目录。此配对不是Drive事务锁。\n\n每个Worker只保存无分数完成记录，等待两边都完成并独立核验后才进行全局比较。重复与映射容差、零值和反向结果均完整保留；本Notebook不计算校正效果、不自动启动下一阶段。'
    cells=[md(intro)]
    headings=['挂载Drive并核验共同源码包与本Worker准入','核验A10080GB与原驱动','建立固定隔离训练环境','下载并核验固定底座','独立两步工程门槛','等待另一会话并互相确认工程完成与身份','运行本Worker48个模型并完成全部回存']
    for i,(heading,source) in enumerate(zip(headings,stages),1):
        ast.parse(source);cells += [md(f'## {i}. {heading}'),dict(cell_type='code',metadata={},source=source.splitlines(keepends=True),execution_count=None,outputs=[])]
    cells.append(md(f'只有出现 **B worker{worker} completed** 并且最终完整回读成功，才表示本Worker执行与回存完成，可以退出。两份Worker均完成后取回本地核验和统一诊断。若配对、型号或工程阶段失败，科学训练不会开始；保存报错及已有目录，不重跑、不改种子、不删记录。'))
    for i,cell in enumerate(cells):cell['id']=f'pea-b-w{worker}-{i:02d}'
    notebook=dict(cells=cells,metadata={'accelerator':'GPU','colab':{'name':NOTEBOOK_NAMES[worker],'provenance':[]},'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
    return dict(worker_id=worker,config=config_path,config_sha=config_sha,keys=keys,notebook=notebook,bootstrap=bootstrap,
        supervisor=supervisor,parallel=parallel,batch=batch,notebook_name=NOTEBOOK_NAMES[worker])


def source_paths():
    paths=set(CONFIGS.values())
    for worker,config_path in CONFIGS.items():
        config=json.loads((ROOT/config_path).read_text())
        for relative,item in config['frozen_files'].items():
            payload=(ROOT/relative).read_bytes()
            if dict(bytes=len(payload),sha256=sha(payload))!=item:raise RuntimeError('Frozen B source changed '+relative)
            paths.add(relative)
    paths.update([RUNNER,AGGREGATOR,'scripts/build_correction_b_colab_v01.py','scripts/verify_correction_b_inputs_v01.py'])
    for name in ('scripts/verify_correction_b_release_v01.py','scripts/correction_b_scoring_v01.py','scripts/analyze_correction_b_v01.py'):
        if (ROOT/name).is_file():paths.add(name)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('test_correction_b_*.py'))
    todo=list(paths);seen=set()
    while todo:
        relative=todo.pop()
        if relative in seen or not relative.endswith('.py'):continue
        seen.add(relative)
        for node in ast.walk(ast.parse((ROOT/relative).read_bytes())):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dep='scripts/'+name.split('.')[0]+'.py'
                if (ROOT/dep).is_file() and dep not in paths:paths.add(dep);todo.append(dep)
    allowed_data=('data/controlled/correction_b_v01/','data/controlled/spillover_correction_v01/','data/b_admission_v01/')
    for p in paths:
        if p.endswith('.safetensors') or p.startswith('evidence/') or (p.startswith('data/') and not p.startswith(allowed_data)):
            raise RuntimeError('Old predictions, weights, logs or unrelated data entered B package: '+p)
    return sorted(paths)

def validate_archive(archive,expected,bootstrap):
    node=next(n for n in ast.parse(bootstrap).body if isinstance(n,ast.FunctionDef) and n.name=='validate_archive')
    ns=dict(Path=Path,PurePosixPath=PurePosixPath,stat=stat,sha=sha)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<b-archive-validator>','exec'),ns);ns['validate_archive'](archive,expected)

def build():
    renders={i:render(i) for i in (1,2)}
    if set(renders[1]['keys'])&set(renders[2]['keys']):raise RuntimeError('Worker jobs overlap')
    contents={};sources={}
    for relative in source_paths():
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Nonregular release source')
        payload=path.read_bytes();sources[relative]=dict(bytes=len(payload),sha256=sha(payload));contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(sources,sort_keys=True,indent=2)+'\n').encode()
    entries={n:dict(bytes=len(b),sha256=sha(b)) for n,b in contents.items()};buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(contents.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,11,6,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(info,b)
    payload=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for render_ in renders.values():validate_archive(z,entries,render_['bootstrap'])
    manifest=dict(experiment_id='correction_b_v01',scientific_training_executed=False,colab_executed=False,source_files=sources,zip_entries=entries,
        training_models=96,scientific_updates=9216,evaluation_models=108,evaluation_forwards=2592,new_independent_base_worlds=0,
        worker_count=2,diagnostic_metrics_computed=False,local_audit_required_before_diagnostics=True,workers={})
    with (ROOT/'dist'/ZIP_NAME).open('xb') as f:f.write(payload)
    manifest['bundle']=dict(file=ZIP_NAME,bytes=len(payload),sha256=sha(payload))
    for i,x in renders.items():
        nb=(json.dumps(x['notebook'],ensure_ascii=False,indent=2)+'\n').encode()
        inst=(f'B固定总体组成并行诊断 Worker{i}\n'+NOTEBOOK_NAMES[i]+f'\n本Worker负责R{i}，另一Notebook负责另一次重复。两边各开一个全新会话，均须A100-SXM4-80GB/580.82.07；分别运行全部并授权Drive。先双方工程通过并互相确认，再训练本Worker48模型/4608更新/1296forward。每边预计4–6小时会波动，共45.7GB权重，Drive至少60GB余量。每份Notebook仅开一个会话，不重复启动。最终完整回读后可退出；两边都完成才统一核验和诊断。失败保留证据，不重跑或改种子。\n').encode()
        row=dict(execution_config=x['config'],execution_config_sha256=x['config_sha'],training_models=48,scientific_updates=4608,evaluation_models=54,evaluation_forwards=1296)
        for key,folder,name,data in [('notebook','notebooks',NOTEBOOK_NAMES[i],nb),('instructions','dist',INSTRUCTIONS_NAMES[i],inst)]:
            with (ROOT/folder/name).open('xb') as f:f.write(data)
            row[key]=dict(file=name,bytes=len(data),sha256=sha(data))
        manifest['workers'][str(i)]=row
    with (ROOT/'dist'/MANIFEST_NAME).open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    return dict(source_files=len(sources),zip_bytes=len(payload),notebooks=list(NOTEBOOK_NAMES.values()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args();print(json.dumps(build()))
