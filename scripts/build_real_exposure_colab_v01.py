# Public copy (2026-12-23); the original, SHA-256 a0ea9bafc1dc76b369666499050842381673d10bb05642f80230659d88d98646, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and a remark on publication is removed; only such text is changed.
"""Build the two block-1 worker notebooks and one common allowlisted ZIP; runs no Colab, GPU or model.

Stages reuse the reviewed template cells of scripts/build_confirmation_colab_bundle_v02.py (Drive
mount and ZIP allowlist verification, static A100 gate, isolated uv CPython 3.12.11 environment,
pinned model download, supervised subprocesses with deadlines, Drive mirroring with full readback),
retargeted to the full Chronos-2 base, the block-1 gate script, four worlds per worker and five
policies. There is no pairing handshake: worlds are the independent units. A worker refuses to
start if a previous run of the same worker already started science.
"""
from pathlib import Path, PurePosixPath
import argparse
import ast
import hashlib
import io
import json
import re
import stat
import zipfile

import build_confirmation_colab_bundle_v02 as template

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'Pretraining_Exposure_Audit/'
WORKERS = (1, 2)
CONFIGS = {i: f'protocol/real_exposure_execution_v01_worker{i}.json' for i in WORKERS}
RUNNER = 'scripts/run_real_exposure_v01.py'
AGGREGATOR = 'scripts/aggregate_real_exposure_worker_v01.py'
GATE_SCRIPT = 'scripts/smoke_real_exposure_cuda_v01.py'
SCORER = 'scripts/real_exposure_scoring_v01.py'
ANALYZER = 'scripts/analyze_real_exposure_v01.py'
BUILDER = 'scripts/build_real_exposure_colab_v01.py'
VERIFIER = 'scripts/verify_real_exposure_release_v01.py'
ZIP_NAME = 'pretraining_exposure_real_exposure_v01.zip'
MANIFEST_NAME = 'real_exposure_bundle_manifest_v01.json'
NOTEBOOK_NAMES = {i: f'13_colab_real_exposure_v01_worker{i}.ipynb' for i in WORKERS}
INSTRUCTIONS_NAMES = {i: f'START_HERE_REAL_EXPOSURE_v01_worker{i}.txt' for i in WORKERS}
ARMS = ('C', 'Z', 'Z_complement', 'R', 'L')
WORKER_WORLDS = {1: ['world_01', 'world_02', 'world_03', 'world_04'], 2: ['world_05', 'world_06', 'world_07', 'world_08']}
MODEL_ID = 'autogluon/chronos-2'
REVISION = '60088152a34e242427b44c3100014473a0157d53'
BASE_SHA = 'f0bbb6385210732175906dc4b13db750cb061fef068b60f388f43241d0ec762e'
ARTIFACTS = {'config.json': (1067, 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'),
             'model.safetensors': (477930472, 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42')}
ALLOWED_DATA = ('data/controlled/real_exposure_v01/',)
ZIP_DATE = (2026, 11, 6, 0, 0, 0)
sha = lambda payload: hashlib.sha256(payload).hexdigest()

COMPLETION = r'''
_WORLD_READBACK={}
WORKER_ID=__WORKER__
EXPECTED_WORLD_KEYS=__KEYS__
ARMS=['C','Z','Z_complement','R','L']
MODELS=['F']+ARMS
ALLOWED_GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB')
CANONICAL_WINDOWS={'C':0,'Z':96,'Z_complement':96,'R':96,'L':24}
EXEC_CONFIG_RELATIVE=__CONFIG__
RUNNER_RELATIVE=__RUNNER__
AGGREGATOR_RELATIVE=__AGGREGATOR__
RUN_PREFIX=__RUN_PREFIX__

def bound_batch_gpu():
    static=json.loads((EVIDENCE/'preinstall_environment.json').read_text())
    gate=json.loads((STARTUP/'result.json').read_text())
    name=gate.get('platform',{}).get('cuda_device_name')
    if not (static.get('status')=='passed_static_gate' and gate.get('status')=='passed'
            and name in ALLOWED_GPUS and static.get('gpu')==name):
        raise RuntimeError('Static GPU and fresh engineering gate must agree on one allowed A100 model')
    return name

def expected_world(world_key):
    config=json.loads((PROJECT_ROOT/EXEC_CONFIG_RELATIVE).read_text())
    rows=[w for w in config['worlds'] if w['world_key']==world_key]
    if len(rows)!=1 or world_key not in EXPECTED_WORLD_KEYS:raise RuntimeError('Unknown or duplicated block-1 world')
    return rows[0]

def world_completion(world_key):
    directory=SCIENTIFIC/world_key;path=directory/'completion.json'
    if not path.is_file():return False
    result=json.loads(path.read_text());world=expected_world(world_key)
    if not (result.get('status')=='passed' and result.get('world_key')==world_key
        and result.get('world_id')==world['world_id'] and result.get('worker_id')==WORKER_ID
        and result.get('batch_run_id')==RUN_ID and result.get('batch_gpu_name')==bound_batch_gpu()
        and result.get('training_seed')==world['training_seed'] and result.get('arm_order')==world['arm_order']
        and result.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/EXEC_CONFIG_RELATIVE)
        and result.get('runner_sha256')==stream_hash(PROJECT_ROOT/RUNNER_RELATIVE)
        and result.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/AGGREGATOR_RELATIVE)
        and result.get('new_policy_count')==5 and result.get('evaluation_model_count')==6
        and result.get('actual_optimizer_updates_per_policy')=={p:96 for p in ARMS}
        and result.get('actual_evaluation_forwards_per_model')=={p:24 for p in MODELS}
        and result.get('actual_canonical_windows_per_policy')==CANONICAL_WINDOWS
        and result.get('statistical_confirmation_claimed') is False and result.get('effect_metrics_computed') is False
        and result.get('comparison_metrics_computed') is False
        and result.get('scoring_deferred_until_both_workers_locally_validated') is True
        and result.get('model_predictions_saved') is True and result.get('final_model_weights_saved') is True):return False
    required=[directory/'arms'/p/'final_model/model.safetensors' for p in ARMS]
    required+=[directory/'evaluation'/p/name for p in MODELS for name in
        ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']]
    return all(p.is_file() and p.stat().st_size>0 for p in required)

def final_batch_completion(complete):
    path=SCIENTIFIC/'batch_result.json'
    if not path.is_file() or sorted(complete)!=sorted(EXPECTED_WORLD_KEYS):return False
    summary=json.loads(path.read_text())
    if not (summary.get('status')=='passed' and summary.get('worker_id')==WORKER_ID
        and summary.get('world_count')==summary.get('completed_worlds')==4
        and summary.get('batch_run_id')==RUN_ID and summary.get('new_policy_count')==20
        and summary.get('evaluation_model_count')==24 and summary.get('batch_gpu_name')==bound_batch_gpu()
        and summary.get('actual_total_optimizer_updates')==1920 and summary.get('actual_total_evaluation_forwards')==576
        and summary.get('actual_total_canonical_windows')==4*sum(CANONICAL_WINDOWS.values())
        and summary.get('final_weight_files')==20
        and summary.get('statistical_confirmation_claimed') is False and summary.get('effect_metrics_computed') is False
        and summary.get('comparison_metrics_computed') is False and summary.get('awaiting_peer_and_local_audit') is True
        and summary.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/EXEC_CONFIG_RELATIVE)
        and summary.get('runner_sha256')==stream_hash(PROJECT_ROOT/RUNNER_RELATIVE)
        and summary.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/AGGREGATOR_RELATIVE)):return False
    if sorted(w.get('world_key','') for w in summary.get('worlds',[]))!=sorted(EXPECTED_WORLD_KEYS):return False
    for world in summary['worlds']:
        if world.get('batch_gpu_name')!=summary['batch_gpu_name'] or world.get('effect_metrics_computed') is not False:return False
        path=SCIENTIFIC/world['world_key']/'completion.json'
        if not path.is_file() or json.loads(path.read_text())!=world:return False
    return True

def mirror_evidence(force_verify=False,verify_world=None):
    if verify_world is not None and verify_world not in EXPECTED_WORLD_KEYS:raise RuntimeError('Unknown world requested for backup')
    hashes={}
    for relative,source in evidence_files().items():
        force_this=bool(force_verify and (verify_world is None or relative.startswith('scientific/'+verify_world+'/') or not relative.startswith('scientific/')))
        hashes[relative]=copy_and_readback(source,REMOTE_RUN/relative,force_verify=force_this)
    complete=[key for key in EXPECTED_WORLD_KEYS if world_completion(key)]
    for key in EXPECTED_WORLD_KEYS:
        world_hashes={p:r for p,r in hashes.items() if p.startswith('scientific/'+key+'/')}
        if force_verify and (verify_world is None or verify_world==key) and key in complete:_WORLD_READBACK[key]=world_hashes
        elif _WORLD_READBACK.get(key)!=world_hashes:_WORLD_READBACK.pop(key,None)
    full_worlds=[key for key in EXPECTED_WORLD_KEYS if key in _WORLD_READBACK and key in complete]
    progress_path=EVIDENCE/'real_exposure_progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    progress_passed=(progress.get('status')=='passed' and progress.get('run_id')==RUN_ID
        and progress.get('current_stage')=='final_readback' and sorted(progress.get('completed_worlds',[]))==sorted(EXPECTED_WORLD_KEYS))
    final_passed=final_batch_completion(complete)
    actual={}
    for key in EXPECTED_WORLD_KEYS:
        actual[key]={}
        for arm in ARMS:
            path=SCIENTIFIC/key/'arms'/arm/'audit.json';ledger=json.loads(path.read_text()) if path.is_file() else {}
            actual[key][arm]={'forward_attempted':ledger.get('forward_attempted',0),'verified_optimizer_updates':ledger.get('update_completed',0)}
    receipt={'run_id':RUN_ID,'copied_utc':datetime.now(timezone.utc).isoformat(),'files':hashes,
        'scientific_stage_attempted':SCIENTIFIC_STARTED,
        'scientific_training_started':any(v['forward_attempted']>0 for w in actual.values() for v in w.values()),
        'actual_scientific_counts':actual,'planned_world_count':4,'planned_trained_models':20,
        'completed_worlds':complete,'world_full_readback_passed':full_worlds,'scientific_result_passed':final_passed,
        'copy_readback_passed':True,'execution_complete':final_passed,'worker_id':WORKER_ID,
        'effect_metrics_computed':False,'awaiting_peer_and_local_audit':True,
        'final_full_readback_passed':bool(force_verify and verify_world is None and final_passed and progress_passed and len(full_worlds)==4),
        'source_snapshot_scope':'Stable all-file snapshots; per-world completion is unscored. Final readback includes every unscored world record and all 20 weights.',
        'resume_supported':False}
    payload=(json.dumps(receipt,indent=2)+'\n').encode()
    atomic_bytes(REMOTE_RUN/'backup_manifest.json',payload)
    if (REMOTE_RUN/'backup_manifest.json').read_bytes()!=payload:raise RuntimeError('Drive receipt readback failed')
    return receipt
'''

REPLAY_GUARD = r'''

def refuse_scientific_replay():
    """A previous run of this worker that started science is never replayed; the other worker is ignored."""
    for directory in sorted((DRIVE_PROJECT/'runs').glob(RUN_PREFIX+'*')):
        if directory==REMOTE_RUN or not directory.is_dir():continue
        prior=directory/'backup_manifest.json'
        value=json.loads(prior.read_text()) if prior.is_file() else {}
        if value.get('scientific_stage_attempted') or value.get('scientific_training_started') or (directory/'scientific').exists():
            raise RuntimeError('Worker run '+directory.name+' already started science. Preserve its record and request an audit instead of replaying.')
refuse_scientific_replay()
mirror_evidence()
'''

BATCH = r'''
EXEC_CONFIG=PROJECT_ROOT/EXEC_CONFIG_RELATIVE
RUNNER=PROJECT_ROOT/RUNNER_RELATIVE
AGGREGATOR=PROJECT_ROOT/AGGREGATOR_RELATIVE
EXPECTED_CONFIG_SHA256=__CONFIG_SHA__
EXPECTED_BASE_SHA256=__BASE_SHA__

def validate_identity(result,world):
    if not (result.get('world_key')==world['world_key'] and result.get('world_id')==world['world_id']
        and result.get('world')==world['world'] and result.get('worker_id')==WORKER_ID
        and result.get('training_seed')==world['training_seed'] and result.get('experiment_id')=='real_exposure_v01'
        and result.get('new_generated_world') is True and result.get('real_data_world') is True
        and result.get('execution_config_sha256')==stream_hash(EXEC_CONFIG)
        and result.get('runner_sha256')==stream_hash(RUNNER)):raise RuntimeError('Block-1 world/worker/config/runner identity mismatch')
    hardware=result.get('historical_environment_contract',{})
    if not (hardware.get('batch_gpu_name')==hardware.get('cuda_device_name')==bound_batch_gpu()):
        raise RuntimeError('Stage GPU differs from this worker engineering gate')

def validate_training(result,policy,world):
    validate_identity(result,world)
    dose=result.get('actual_dose',{})
    if not (result.get('status')=='passed' and result.get('policy_id')==result.get('arm')==policy
        and result.get('actual_verified_optimizer_updates')==96 and result.get('actual_forward_calls')==96
        and result.get('actual_consumed_training_examples')==768 and result.get('base_all_state_unchanged') is True
        and result.get('base_initial_state_sha256')==result.get('base_final_state_sha256')==EXPECTED_BASE_SHA256
        and result.get('final_weights_serialization_verified') is True
        and dose.get('canonical_target_pre_window_presentations')==CANONICAL_WINDOWS[policy]
        and dose.get('fragment_presentations')==768 and dose.get('unique_fragments')==256):raise RuntimeError('Incomplete fresh policy training: '+policy)

def validate_evaluation(result,policy,world):
    validate_identity(result,world)
    if not (result.get('status')=='passed' and result.get('policy_id')==result.get('arm')==policy
        and result.get('model_origin')==('frozen_base' if policy=='F' else 'fresh_trained_policy')
        and result.get('actual_forward_calls')==24 and result.get('independent_univariate_inputs')==192
        and result.get('prediction_shape')==[3,64,16] and result.get('native_prediction_dtype')=='float32'
        and result.get('model_predictions_saved') is True and result.get('effect_metrics_computed') is False
        and result.get('model_state_unchanged') is True):raise RuntimeError('Incomplete fresh evaluation: '+policy)

def run_real_exposure_worker():
    global SCIENTIFIC_STARTED
    config=json.loads(EXEC_CONFIG.read_text())
    if stream_hash(EXEC_CONFIG)!=EXPECTED_CONFIG_SHA256:raise RuntimeError('Frozen execution configuration changed')
    worlds={w['world_key']:w for w in config['worlds']};order=config['world_order']
    if not (config['execution_id']=='real_exposure_execution_v01_worker'+str(WORKER_ID) and config['worker_id']==WORKER_ID
        and config['world_count']==len(config['worlds'])==4 and order==EXPECTED_WORLD_KEYS and sorted(worlds)==sorted(order)
        and config['model']['expected_initial_state_sha256']==EXPECTED_BASE_SHA256
        and all(len(w['arm_order'])==5 and sorted(w['arm_order'])==sorted(ARMS) for w in worlds.values())):
        raise RuntimeError('Frozen world/policy schedule changed')
    if SCIENTIFIC.exists():raise RuntimeError('Scientific batch already started; no replay or overwrite')
    refuse_scientific_replay()
    if shutil.disk_usage(LOCAL_RUN).free<config['limits']['minimum_local_free_bytes']:raise RuntimeError('At least 24 GiB local free space is required')
    if STARTUP.name!=RUN_ID+'_b8_gate' or not (STARTUP/'result.json').is_file():raise RuntimeError('A fresh gate from this exact worker run is required')
    gate=json.loads((EVIDENCE/'engineering_gate_summary.json').read_text())
    if gate.get('status')!='passed' or gate!=json.loads((STARTUP/'result.json').read_text()):
        raise RuntimeError('Engineering gate summary differs from the fresh gate of this run')
    batch_gpu_name=bound_batch_gpu()
    SCIENTIFIC.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+config['limits']['scientific_launch_budget_seconds'];completed=[]
    progress={'status':'running','run_id':RUN_ID,'worker_id':WORKER_ID,'world_count':4,'world_order':order,'completed_worlds':[],
        'resume_supported':False,'execution_config_sha256':stream_hash(EXEC_CONFIG),'prospective_frozen_design':True,
        'statistical_confirmation_claimed':False,'batch_gpu_name':batch_gpu_name,'pairing_handshake':False,
        'budget_semantics':'Launch/subprocess budget includes inter-stage elapsed backups; Drive I/O is not forcibly time bounded.'}
    write_json(EVIDENCE/'real_exposure_progress.json',progress);SCIENTIFIC_STARTED=True
    try:
        for position,key in enumerate(order):
            world=worlds[key];output=SCIENTIFIC/key
            common=[str(PYTHON),str(RUNNER),'--config',str(EXEC_CONFIG),'--world',key,'--output',str(output)]
            prefix='world_'+str(position+1).zfill(2)+'_'+key
            progress.update(current_world=key,current_stage='preflight');write_json(EVIDENCE/'real_exposure_progress.json',progress)
            supervise(prefix+'_preflight',common+['--stage','preflight','--gate-result',str(STARTUP/'result.json')],
                config['limits']['preflight_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            progress.update(current_stage='evaluate_F');write_json(EVIDENCE/'real_exposure_progress.json',progress)
            supervise(prefix+'_evaluate_F',common+['--stage','evaluate','--policy','F'],
                config['limits']['evaluation_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            validate_evaluation(json.loads((output/'evaluation/F/result.json').read_text()),'F',world)
            mirror_evidence(force_verify=True,verify_world=key)
            for policy in world['arm_order']:
                progress.update(current_stage='train_'+policy);write_json(EVIDENCE/'real_exposure_progress.json',progress)
                supervise(prefix+'_train_'+policy,common+['--stage','train','--policy',policy],
                    config['limits']['train_seconds'],TRAIN_ENV,absolute_deadline=deadline)
                validate_training(json.loads((output/'arms'/policy/'result.json').read_text()),policy,world)
                mirror_evidence(force_verify=True,verify_world=key)
                progress.update(current_stage='evaluate_'+policy);write_json(EVIDENCE/'real_exposure_progress.json',progress)
                supervise(prefix+'_evaluate_'+policy,common+['--stage','evaluate','--policy',policy],
                    config['limits']['evaluation_seconds'],TRAIN_ENV,absolute_deadline=deadline)
                validate_evaluation(json.loads((output/'evaluation'/policy/'result.json').read_text()),policy,world)
                mirror_evidence(force_verify=True,verify_world=key)
            progress.update(current_stage='validate_world_unscored');write_json(EVIDENCE/'real_exposure_progress.json',progress)
            supervise(prefix+'_completion',[str(PYTHON),str(AGGREGATOR),'--config',str(EXEC_CONFIG),'--results-dir',str(SCIENTIFIC),
                '--world',key,'--output',str(output/'completion.json')],config['limits']['aggregate_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            if not world_completion(key):raise RuntimeError('Five-policy/F unscored completion incomplete: '+key)
            receipt=mirror_evidence(force_verify=True,verify_world=key)
            if key not in receipt['world_full_readback_passed']:raise RuntimeError('World full readback incomplete: '+key)
            completed.append(key);progress.update(completed_worlds=list(completed),current_stage='world_saved_unscored')
            write_json(EVIDENCE/'real_exposure_progress.json',progress)
            print('Completed and fully saved unscored world',len(completed),'/ 4:',key,flush=True)
        progress.update(current_stage='aggregate_worker');write_json(EVIDENCE/'real_exposure_progress.json',progress)
        supervise('aggregate_worker_unscored',[str(PYTHON),str(AGGREGATOR),'--config',str(EXEC_CONFIG),
            '--results-dir',str(SCIENTIFIC),'--output',str(SCIENTIFIC/'batch_result.json')],
            config['limits']['batch_aggregate_seconds'],TRAIN_ENV,absolute_deadline=deadline)
        if not final_batch_completion(EXPECTED_WORLD_KEYS):raise RuntimeError('Worker unscored completion incomplete')
        progress.update(status='passed',current_stage='final_readback',elapsed_seconds=time.monotonic()-started)
        write_json(EVIDENCE/'real_exposure_progress.json',progress)
        receipt=mirror_evidence(force_verify=True)
        if not receipt['final_full_readback_passed']:raise RuntimeError('Final all-file readback incomplete')
    except BaseException as exc:
        progress.update(status='failed',completed_worlds=list(completed),elapsed_seconds=time.monotonic()-started,
            error_type=type(exc).__name__,error_message=str(exc),incomplete_batch_not_scientific_success=True)
        write_json(EVIDENCE/'real_exposure_progress.json',progress)
        try:mirror_evidence(force_verify=True)
        except BaseException as backup_error:
            write_json(EVIDENCE/'real_exposure_backup_failure.json',{'error_type':type(backup_error).__name__,
                'error_message':str(backup_error),'remote_durability':'unconfirmed','local_results':str(SCIENTIFIC)})
        raise
    print('Real-exposure worker'+str(WORKER_ID)+' completed; all 20 new weights and four worlds fully read back. Return both workers for local audit before scoring.')
    print('Run:',RUN_ID);print('Drive folder:',REMOTE_RUN);print('Backed-up files:',len(receipt['files']))
    print('You may now disconnect and delete this Colab runtime. This completion is not a significance claim.')

run_real_exposure_worker()
'''

HEADINGS = ['挂载Drive，核验共同源码包，拒绝本Worker的重复科学运行', '核验A100（40GB或80GB）、驱动与宿主环境', '建立固定隔离训练环境',
            '下载并核验完整版Chronos-2底座', '完整版底座两步工程门槛（批量8）', '运行本Worker的4个世界（20个新模型）并完成全部回存']


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Reviewed template anchor changed: '+old[:80])
    return text.replace(old, new, 1)


def _tokens(worker, config_path, config_sha):
    return {'__WORKER__': repr(worker), '__KEYS__': repr(WORKER_WORLDS[worker]), '__CONFIG__': repr(config_path),
            '__RUNNER__': repr(RUNNER), '__AGGREGATOR__': repr(AGGREGATOR), '__RUN_PREFIX__': repr(f'real_exposure_v01_worker{worker}_'),
            '__CONFIG_SHA__': repr(config_sha), '__BASE_SHA__': repr(BASE_SHA)}


def _subst(text, tokens):
    for key, value in tokens.items():
        text = text.replace(key, value)
    if re.search(r'__[A-Z][A-Z_]*__', text):
        raise RuntimeError('Unsubstituted notebook token')
    return text


def bootstrap_stage(worker, tokens):
    text = template.BOOTSTRAP
    text = replace_once(text, repr(template.ZIP_NAME), repr(ZIP_NAME))
    text = replace_once(text, repr(template.MANIFEST_NAME), repr(MANIFEST_NAME))
    text = replace_once(text, "'confirmation_policy_v02_%Y%m%dT%H%M%S_%fZ'", f"'real_exposure_v01_worker{worker}_%Y%m%dT%H%M%S_%fZ'")
    start = text.index('_WORLD_READBACK={}')
    end = text.index('def validate_archive(', start)
    text = text[:start]+_subst(COMPLETION, tokens).lstrip('\n')+'\n'+text[end:]
    text = replace_once(text, 'Frozen prospective fresh-world validation package; no workload executed by package verification',
                        'Frozen block-1 real-data exposure package common to both workers; no workload executed by package verification')
    return text+_subst(REPLAY_GUARD, tokens)


def supervisor_stage():
    return replace_once(template.SUPERVISOR,
        'This amended execution accepts only NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB; the full batch must keep one exact GPU model.',
        'Block 1 accepts only NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB; this worker binds the model it receives for all of its worlds.')


def install_stage():
    return ('UV_BOOTSTRAP_CODE = '+repr(template.UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '
            + repr(template.CREATE_TRAINING_ENV_CODE)+'\n'+template.INSTALL)


def download_stage():
    text = replace_once(template.DOWNLOAD, "repo = 'autogluon/chronos-2-synth'", 'repo = '+repr(MODEL_ID))
    text = replace_once(text, "revision = '3607918a9fd027d5c465d8213e46b98e2c041cea'", 'revision = '+repr(REVISION))
    text = replace_once(text, " 'config.json': (971, '01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37'),",
                        f" 'config.json': {ARTIFACTS['config.json']!r},")
    return replace_once(text, " 'model.safetensors': (475963368, '920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e')}",
                        f" 'model.safetensors': {ARTIFACTS['model.safetensors']!r}}}")


def gate_stage():
    text = replace_once(template.GATE, "'scripts/smoke_controlled_training_cuda.py'", repr(GATE_SCRIPT))
    return replace_once(text, "and result['study_dataset_opened'] is False and result['effect_metrics_computed'] is False):",
        "and result['study_dataset_opened'] is False and result['effect_metrics_computed'] is False\n"
        f"            and result['model'] == {MODEL_ID!r} and result['revision'] == {REVISION!r}\n"
        f"            and result['base_initial_state_sha256'] == result['base_final_state_sha256'] == {BASE_SHA!r}\n"
        "            and len(result['native_quantiles']) == 21 and result['native_quantiles'].count(0.5) == 1):")


def intro(worker, keys):
    return (f'# 13 第1块：真实数据受控曝光（完整版 Chronos-2）· Worker {worker}\n\n'
        f'本会话只负责 {", ".join(keys)}。每个世界先评价冻结底座 F，再按冻结的轮换顺序训练并评价 5 个政策（C、Z、Z_complement、R、L）。'
        '本 Worker 共 20 个新模型、1920 次更新、24 次评价、576 次 forward。另一个 Notebook 负责另外 4 个世界；两边互不等待，没有配对握手。\n\n'
        'GPU 选 **A100-SXM4-40GB 或 80GB** 均可；工程门槛实际拿到的型号会绑定到本 Worker 的全部世界（两边型号可以不同）。'
        '高 RAM 是系统内存设置，不能决定 GPU 型号。宿主 Python 可以不同，训练由隔离的 CPython 3.12.11 执行。\n\n'
        '预计约 2–3 小时（安装、Drive 吞吐与回存会波动）。本 Worker 约 9.6 GB 权重，两边共约 19.1 GB；两个 Worker 写入同一个 Drive 时，Drive 合计至少留 24 GB；本地至少 24 GiB。'
        '来源包只读，本会话只写自己的运行目录。若本 Worker 以前的运行已开始科学训练，Notebook 会拒绝重跑。\n\n'
        '本 Notebook 只保存无分数的完成记录；两边都完成并在本地核验后，才用冻结的分析脚本统一打分。零值和反向结果全部保留；不自动启动下一阶段。')


def render(worker=1):
    if worker not in WORKERS:
        raise RuntimeError('Unknown worker')
    config_path = CONFIGS[worker]
    payload = (ROOT/config_path).read_bytes()
    config, config_sha = json.loads(payload), sha(payload)
    keys = WORKER_WORLDS[worker]
    if not (config['worker_id'] == worker and config['world_order'] == keys and [w['world_key'] for w in config['worlds']] == keys
            and config['run_prefix'] == f'real_exposure_v01_worker{worker}_' and config['pairing_handshake'] is False
            and all(sorted(w['arm_order']) == sorted(ARMS) for w in config['worlds'])
            and config['model']['id'] == MODEL_ID and config['model']['revision'] == REVISION
            and config['model']['expected_initial_state_sha256'] == BASE_SHA):
        raise RuntimeError('Frozen worker allocation or base model differs')
    tokens = _tokens(worker, config_path, config_sha)
    stages = dict(bootstrap=bootstrap_stage(worker, tokens), supervisor=supervisor_stage(), install=install_stage(),
                  download=download_stage(), gate=gate_stage(), batch=_subst(BATCH, tokens))
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells = [md(intro(worker, keys))]
    for i, (heading, name) in enumerate(zip(HEADINGS, stages), 1):
        ast.parse(stages[name])
        cells += [md(f'## {i}. {heading}'), dict(cell_type='code', metadata={}, source=stages[name].splitlines(keepends=True),
                                                    execution_count=None, outputs=[])]
    cells.append(md(f'只有出现 **Real-exposure worker{worker} completed** 并且最终完整回读成功，才表示本 Worker 执行与回存完成，可以退出。'
                    '两个 Worker 都完成后，把 Drive 上两个运行目录取回本地核验与统一打分。若 GPU、工程门槛或任何阶段失败，'
                    '科学训练不会开始或会在第一个失败处停止；请保存报错和已有目录，不要重跑、改种子或删除记录。'))
    for i, cell in enumerate(cells):
        cell['id'] = f'pea-b1-w{worker}-{i:02d}'
    notebook = dict(cells=cells, metadata={'accelerator': 'GPU', 'colab': {'name': NOTEBOOK_NAMES[worker], 'provenance': []},
                    'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
                    nbformat=4, nbformat_minor=5)
    return dict(worker_id=worker, config=config_path, config_sha=config_sha, keys=keys, notebook=notebook,
                notebook_name=NOTEBOOK_NAMES[worker], **stages)


def instructions(worker):
    keys = WORKER_WORLDS[worker]
    return (f'第1块 真实数据受控曝光（完整版 Chronos-2） Worker{worker}\n{NOTEBOOK_NAMES[worker]}\n'
            f'本 Worker 负责 {", ".join(keys)}（每个世界：F 评价，加 5 个政策的训练与评价）；另一个 Notebook 负责另外 4 个世界，两边互不等待。\n'
            f'1. 把 {ZIP_NAME} 和 {MANIFEST_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/（与以前相同）。\n'
            '2. 新开一个 Colab 会话打开本 Notebook，GPU 选 A100（40GB 或 80GB 均可），运行全部单元并授权 Drive。每份 Notebook 只开一个会话。\n'
            '3. 本 Worker 共 20 个新模型、1920 次更新、24 次评价、576 次 forward；预计约 2–3 小时，会波动；约 9.6 GB 权重（两边共约 19.1 GB，同一 Drive 合计至少留 24 GB）。\n'
            f'4. 只有出现 "Real-exposure worker{worker} completed" 且最终完整回读成功才可退出。若本 Worker 以前的运行已开始科学训练，会拒绝重跑。\n'
            '5. 失败时保留报错与目录，不要重跑、改种子或删记录。两个 Worker 都完成后，把 Drive 上的 runs/real_exposure_v01_worker1_… 与 worker2_… 取回本地核验和统一打分。\n')


def source_paths(root=ROOT):
    root = Path(root)
    paths = set(CONFIGS.values())
    for config_path in CONFIGS.values():
        config = json.loads((root/config_path).read_text())
        for relative, item in config['frozen_files'].items():
            payload = (root/relative).read_bytes()
            if dict(bytes=len(payload), sha256=sha(payload)) != item:
                raise RuntimeError('Frozen block-1 source changed '+relative)
            paths.add(relative)
    paths.update([RUNNER, AGGREGATOR, GATE_SCRIPT, SCORER, ANALYZER, BUILDER, VERIFIER])
    paths.update(p.relative_to(root).as_posix() for p in (root/'scripts').glob('test_real_exposure_*_v01.py'))
    todo, seen = list(paths), set()
    while todo:
        relative = todo.pop()
        if relative in seen or not relative.endswith('.py'):
            continue
        seen.add(relative)
        for node in ast.walk(ast.parse((root/relative).read_bytes())):
            names = ([n.name for n in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                dep = 'scripts/'+name.split('.')[0]+'.py'
                if (root/dep).is_file() and dep not in paths:
                    paths.add(dep)
                    todo.append(dep)
    for p in paths:
        if (p.endswith('.safetensors') or p.startswith(('evidence/', 'notebooks/', 'dist/', 'runs/'))
                or (p.startswith('data/') and not p.startswith(ALLOWED_DATA))):
            raise RuntimeError('Old predictions, weights, logs or unrelated data entered the block-1 package: '+p)
    return sorted(paths)


def validate_archive(archive, expected, bootstrap):
    node = next(n for n in ast.parse(bootstrap).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_archive')
    ns = dict(Path=Path, PurePosixPath=PurePosixPath, stat=stat, sha=sha)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<block1-archive-validator>', 'exec'), ns)
    ns['validate_archive'](archive, expected)


def archive_bytes(contents):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, payload in sorted(contents.items()):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            z.writestr(info, payload)
    return buffer.getvalue()


def build(output_root=None):
    target = ROOT if output_root is None else Path(output_root)
    renders = {i: render(i) for i in WORKERS}
    if set(renders[1]['keys']) & set(renders[2]['keys']):
        raise RuntimeError('Worker jobs overlap')
    contents, sources = {}, {}
    for relative in source_paths():
        path = ROOT/relative
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Nonregular release source '+relative)
        payload = path.read_bytes()
        sources[relative] = dict(bytes=len(payload), sha256=sha(payload))
        contents[PREFIX+relative] = payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json'] = (json.dumps(sources, sort_keys=True, indent=2)+'\n').encode()
    entries = {name: dict(bytes=len(payload), sha256=sha(payload)) for name, payload in contents.items()}
    payload = archive_bytes(contents)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for x in renders.values():
            validate_archive(z, entries, x['bootstrap'])
    manifest = dict(experiment_id='real_exposure_v01', scientific_training_executed=False, colab_executed=False,
        source_files=sources, zip_entries=entries, training_models=40, scientific_updates=3840, evaluation_models=48,
        evaluation_forwards=1152, worker_count=2, pairing_handshake=False, base_model=dict(id=MODEL_ID, revision=REVISION,
        expected_initial_state_sha256=BASE_SHA), effect_metrics_computed=False, local_audit_required_before_scoring=True,
        scorer=ANALYZER, workers={})
    (target/'dist').mkdir(parents=True, exist_ok=True)
    (target/'notebooks').mkdir(parents=True, exist_ok=True)
    with (target/'dist'/ZIP_NAME).open('xb') as stream:
        stream.write(payload)
    manifest['bundle'] = dict(file=ZIP_NAME, bytes=len(payload), sha256=sha(payload))
    for i, x in renders.items():
        notebook = (json.dumps(x['notebook'], ensure_ascii=False, indent=2)+'\n').encode()
        text = instructions(i).encode()
        row = dict(execution_config=x['config'], execution_config_sha256=x['config_sha'], worlds=x['keys'], training_models=20,
                   scientific_updates=1920, evaluation_models=24, evaluation_forwards=576)
        for key, folder, name, data in (('notebook', 'notebooks', NOTEBOOK_NAMES[i], notebook), ('instructions', 'dist', INSTRUCTIONS_NAMES[i], text)):
            with (target/folder/name).open('xb') as stream:
                stream.write(data)
            row[key] = dict(file=name, bytes=len(data), sha256=sha(data))
        manifest['workers'][str(i)] = row
    with (target/'dist'/MANIFEST_NAME).open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    return dict(source_files=len(sources), zip_bytes=len(payload), zip_sha256=manifest['bundle']['sha256'],
                notebooks=list(NOTEBOOK_NAMES.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build()))
