# Public copy (2026-12-23); the original, SHA-256 355d797a14114a7e8729bf20324da61c28b794642c71ec19d6543afefc08eae7, is not part of this release.
# A remark on publication is removed; only such text is changed.
"""Build 07 fresh-world validation delivery without executing models or Colab."""
from pathlib import Path,PurePosixPath
import argparse
import ast
import contextlib
import hashlib
import io
import json
import stat
import zipfile

import build_controlled_colab_bundle_v02 as engineering
import build_scientific_colab_bundle_v01 as pilot
import build_replication_colab_bundle_v01 as replication
import build_complement_colab_bundle_v01 as previous

ROOT=Path(__file__).resolve().parents[1]
PREFIX=engineering.PREFIX
ZIP_NAME='pretraining_exposure_confirmation_policy_v02.zip'
MANIFEST_NAME='confirmation_policy_bundle_manifest_v02.json'
NOTEBOOK_NAME='07_colab_confirmation_policy_v02.ipynb'
INSTRUCTIONS_NAME='START_HERE_CONFIRMATION_POLICY_v02.txt'
CONFIG='protocol/confirmation_execution_v02.json'
CONFIG_SHA256='0a571eb42c71fe9ca0e40bf01602e6d268a978cd084b1951f5069f819ff79fb3'
RUNNER_PATH='scripts/run_confirmation_policy_v02.py'
AGGREGATOR_PATH='scripts/aggregate_confirmation_policy_v02.py'
ARMS=['C','E_original','E_complement','E_random']
MODELS=['F']+ARMS
EXPECTED_WORLD_KEYS=['world_'+str(i).zfill(2) for i in range(1,9)]
sha=engineering.sha
replace_once=pilot.replace_once

MIRROR=pilot.MIRROR[:pilot.MIRROR.index('def mirror_evidence(')]
MIRROR=replace_once(MIRROR,'3 * 1024 ** 3','24 * 1024 ** 3')
MIRROR=replace_once(MIRROR,'over 3 GiB','over 24 GiB')
MIRROR+=r'''
_WORLD_READBACK={}
EXPECTED_WORLD_KEYS=['world_'+str(i).zfill(2) for i in range(1,9)]
ARMS=['C','E_original','E_complement','E_random']
MODELS=['F']+ARMS
ALLOWED_GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB')

def bound_batch_gpu():
    static=json.loads((EVIDENCE/'preinstall_environment.json').read_text())
    gate=json.loads((STARTUP/'result.json').read_text())
    name=gate.get('platform',{}).get('cuda_device_name')
    if not (static.get('status')=='passed_static_gate' and gate.get('status')=='passed'
            and name in ALLOWED_GPUS and static.get('gpu')==name):
        raise RuntimeError('Static GPU and fresh engineering gate must agree on one allowed A100 model')
    return name

def world_completion(world_key):
    directory=SCIENTIFIC/world_key
    path=directory/'completion.json'
    if not path.is_file():return False
    result=json.loads(path.read_text())
    if not (result.get('status')=='passed' and result.get('world_key')==world_key
        and result.get('world_id')==result.get('source_world_id')=='confirmation_policy_v01_'+world_key
        and result.get('batch_run_id')==RUN_ID and result.get('new_generated_world') is True
        and result.get('batch_gpu_name')==bound_batch_gpu()
        and result.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/'protocol/confirmation_execution_v02.json')
        and result.get('runner_sha256')==stream_hash(PROJECT_ROOT/'scripts/run_confirmation_policy_v02.py')
        and result.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/'scripts/aggregate_confirmation_policy_v02.py')
        and result.get('new_policy_count')==4 and result.get('evaluation_model_count')==5
        and result.get('actual_optimizer_updates_per_policy')=={p:96 for p in ARMS}
        and result.get('actual_evaluation_forwards_per_model')=={p:16 for p in MODELS}
        and result.get('independent_validation_design') is True and result.get('development_only') is False
        and result.get('statistical_confirmation_claimed') is False and result.get('effect_metrics_computed') is False
        and result.get('scoring_deferred_until_all_eight_worlds_validated') is True
        and result.get('model_predictions_saved') is True and result.get('final_model_weights_saved') is True):return False
    required=[directory/'arms'/p/'final_model/model.safetensors' for p in ARMS]
    required += [directory/'evaluation'/p/name for p in MODELS for name in
                 ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']]
    return all(p.is_file() and p.stat().st_size>0 for p in required)

def final_batch_completion(complete):
    path=SCIENTIFIC/'batch_result.json'
    if not path.is_file() or len(complete)!=8:return False
    summary=json.loads(path.read_text())
    if not (summary.get('status')=='passed' and summary.get('world_count')==summary.get('completed_worlds')==8
        and summary.get('batch_run_id')==RUN_ID and summary.get('new_policy_count')==32
        and summary.get('batch_gpu_name')==bound_batch_gpu()
        and summary.get('actual_total_optimizer_updates')==3072 and summary.get('actual_total_evaluation_forwards')==640
        and summary.get('independent_validation_design') is True and summary.get('development_only') is False
        and summary.get('statistical_confirmation_claimed') is False
        and summary.get('effect_metrics_computed') is True and summary.get('all_eight_worlds_validated_before_scoring') is True
        and summary.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/'protocol/confirmation_execution_v02.json')
        and summary.get('runner_sha256')==stream_hash(PROJECT_ROOT/'scripts/run_confirmation_policy_v02.py')
        and summary.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/'scripts/aggregate_confirmation_policy_v02.py')):return False
    if sorted(w.get('world_key','') for w in summary.get('worlds',[]))!=EXPECTED_WORLD_KEYS:return False
    for world in summary['worlds']:
        if world.get('batch_gpu_name')!=summary['batch_gpu_name']:return False
        path=SCIENTIFIC/world['world_key']/'result.json'
        if not path.is_file() or json.loads(path.read_text())!=world:return False
        if world.get('effect_metrics_computed') is not True or world.get('all_eight_worlds_validated_before_scoring') is not True:return False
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
    progress_path=EVIDENCE/'confirmation_progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    progress_passed=(progress.get('status')=='passed' and progress.get('run_id')==RUN_ID
        and progress.get('current_stage')=='final_readback' and sorted(progress.get('completed_worlds',[]))==EXPECTED_WORLD_KEYS)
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
        'actual_scientific_counts':actual,'planned_world_count':8,'planned_trained_models':32,
        'completed_worlds':complete,'world_full_readback_passed':full_worlds,'scientific_result_passed':final_passed,
        'copy_readback_passed':True,'final_full_readback_passed':bool(force_verify and verify_world is None and final_passed and progress_passed and len(full_worlds)==8),
        'source_snapshot_scope':'Stable all-file snapshots; per-world completion is unscored. Final readback includes every saved world score and all 32 weights.',
        'resume_supported':False}
    payload=(json.dumps(receipt,indent=2)+'\n').encode()
    atomic_bytes(REMOTE_RUN/'backup_manifest.json',payload)
    if (REMOTE_RUN/'backup_manifest.json').read_bytes()!=payload:raise RuntimeError('Drive receipt readback failed')
    return receipt
'''
BOOTSTRAP=replace_once(previous.BOOTSTRAP,repr(previous.ZIP_NAME),repr(ZIP_NAME))
BOOTSTRAP=replace_once(BOOTSTRAP,repr(previous.MANIFEST_NAME),repr(MANIFEST_NAME))
BOOTSTRAP=replace_once(BOOTSTRAP,"'complement_policy_v01_%Y%m%dT%H%M%S_%fZ'","'confirmation_policy_v02_%Y%m%dT%H%M%S_%fZ'")
_start=BOOTSTRAP.index('# Stable cache');_end=BOOTSTRAP.index('def validate_archive(',_start)
BOOTSTRAP=BOOTSTRAP[:_start]+MIRROR+'\n'+BOOTSTRAP[_end:]
BOOTSTRAP=replace_once(BOOTSTRAP,'Frozen complementary-policy development package; no workload executed by package verification',
    'Frozen prospective fresh-world validation package; no workload executed by package verification')
SUPERVISOR=replace_once(previous.SUPERVISOR,
    "if gpu_name != 'NVIDIA A100-SXM4-40GB':",
    "if gpu_name not in ('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'):")
SUPERVISOR=replace_once(SUPERVISOR,
    'This frozen comparison requires exactly NVIDIA A100-SXM4-40GB; select that GPU before running.',
    'This amended execution accepts only NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB; the full batch must keep one exact GPU model.')
INSTALL=pilot.INSTALL
DOWNLOAD=pilot.DOWNLOAD
UV_BOOTSTRAP_CODE=pilot.UV_BOOTSTRAP_CODE
CREATE_TRAINING_ENV_CODE=pilot.CREATE_TRAINING_ENV_CODE
GATE=pilot.GATE
BATCH=r'''
EXEC_CONFIG=PROJECT_ROOT/'protocol/confirmation_execution_v02.json'
RUNNER=PROJECT_ROOT/'scripts/run_confirmation_policy_v02.py'
AGGREGATOR=PROJECT_ROOT/'scripts/aggregate_confirmation_policy_v02.py'

def validate_identity(result,world):
    if not (result.get('world_key')==world['world_key']
        and result.get('world_id')==result.get('source_world_id')==world['world_id']
        and result.get('new_generated_world') is True
        and result.get('execution_config_sha256')==stream_hash(EXEC_CONFIG)
        and result.get('runner_sha256')==stream_hash(RUNNER)):raise RuntimeError('Fresh world/config/runner identity mismatch')
    hardware=result.get('historical_environment_contract',{})
    if not (hardware.get('batch_gpu_name')==hardware.get('cuda_device_name')==bound_batch_gpu()):
        raise RuntimeError('Policy GPU differs from this batch engineering gate')

def validate_training(result,policy,world,expected_base):
    validate_identity(result,world)
    if not (result.get('status')=='passed' and result.get('policy_id')==result.get('arm')==policy
        and result.get('actual_verified_optimizer_updates')==96 and result.get('actual_forward_calls')==96
        and result.get('actual_consumed_training_examples')==768 and result.get('base_all_state_unchanged') is True
        and result.get('base_initial_state_sha256')==result.get('base_final_state_sha256')==expected_base
        and result.get('final_weights_serialization_verified') is True):raise RuntimeError('Incomplete fresh policy training: '+policy)

def validate_evaluation(result,policy,world):
    validate_identity(result,world)
    if not (result.get('status')=='passed' and result.get('policy_id')==result.get('arm')==policy
        and result.get('model_origin')==('frozen_base' if policy=='F' else 'fresh_trained_policy')
        and result.get('actual_forward_calls')==16 and result.get('independent_univariate_inputs')==128
        and result.get('prediction_shape')==[2,64,16] and result.get('native_prediction_dtype')=='float32'
        and result.get('model_predictions_saved') is True and result.get('effect_metrics_computed') is False
        and result.get('model_state_unchanged') is True):raise RuntimeError('Incomplete fresh evaluation: '+policy)

def run_confirmation_batch():
    global SCIENTIFIC_STARTED
    config=json.loads(EXEC_CONFIG.read_text())
    if stream_hash(EXEC_CONFIG)!='__CONFIG_SHA256__':raise RuntimeError('Frozen execution configuration changed')
    worlds={w['world_key']:w for w in config['worlds']};order=config['world_order']
    if not (config['execution_id']=='confirmation_execution_v02' and config['world_count']==len(config['worlds'])==8
        and sorted(worlds)==sorted(order)==EXPECTED_WORLD_KEYS
        and all(len(w['arm_order'])==4 and sorted(w['arm_order'])==sorted(ARMS) for w in worlds.values())):raise RuntimeError('Frozen world/arm schedule changed')
    if SCIENTIFIC.exists():raise RuntimeError('Scientific batch already started; no replay or overwrite')
    if shutil.disk_usage(LOCAL_RUN).free<config['limits']['minimum_local_free_bytes']:raise RuntimeError('At least 24 GiB local free space is required')
    if STARTUP.name!=RUN_ID+'_b8_gate' or not (STARTUP/'result.json').is_file():raise RuntimeError('A fresh gate from this exact batch is required')
    batch_gpu_name=bound_batch_gpu()
    SCIENTIFIC.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();deadline=started+config['limits']['scientific_launch_budget_seconds'];completed=[]
    progress={'status':'running','run_id':RUN_ID,'world_count':8,'world_order':order,'completed_worlds':[],
        'resume_supported':False,'execution_config_sha256':stream_hash(EXEC_CONFIG),'independent_validation_design':True,
        'development_only':False,'statistical_confirmation_claimed':False,'batch_gpu_name':batch_gpu_name,
        'budget_semantics':'21600-second launch/subprocess budget includes inter-stage elapsed backups; Drive I/O is not forcibly time bounded.'}
    write_json(EVIDENCE/'confirmation_progress.json',progress);SCIENTIFIC_STARTED=True
    try:
        for position,key in enumerate(order):
            world=worlds[key];output=SCIENTIFIC/key
            common=[str(PYTHON),str(RUNNER),'--config',str(EXEC_CONFIG),'--world',key,'--output',str(output)]
            prefix='world_'+str(position+1).zfill(2)+'_'+key
            progress.update(current_world=key,current_stage='preflight');write_json(EVIDENCE/'confirmation_progress.json',progress)
            supervise(prefix+'_preflight',common+['--stage','preflight','--gate-result',str(STARTUP/'result.json')],
                config['limits']['preflight_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            progress.update(current_stage='evaluate_F');write_json(EVIDENCE/'confirmation_progress.json',progress)
            supervise(prefix+'_evaluate_F',common+['--stage','evaluate','--policy','F'],
                config['limits']['evaluation_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            validate_evaluation(json.loads((output/'evaluation/F/result.json').read_text()),'F',world)
            mirror_evidence(force_verify=True,verify_world=key)
            for policy in world['arm_order']:
                progress.update(current_stage='train_'+policy);write_json(EVIDENCE/'confirmation_progress.json',progress)
                supervise(prefix+'_train_'+policy,common+['--stage','train','--policy',policy],
                    config['limits']['train_seconds'],TRAIN_ENV,absolute_deadline=deadline)
                validate_training(json.loads((output/'arms'/policy/'result.json').read_text()),policy,world,config['model']['expected_initial_state_sha256'])
                mirror_evidence(force_verify=True,verify_world=key)
                progress.update(current_stage='evaluate_'+policy);write_json(EVIDENCE/'confirmation_progress.json',progress)
                supervise(prefix+'_evaluate_'+policy,common+['--stage','evaluate','--policy',policy],
                    config['limits']['evaluation_seconds'],TRAIN_ENV,absolute_deadline=deadline)
                validate_evaluation(json.loads((output/'evaluation'/policy/'result.json').read_text()),policy,world)
                mirror_evidence(force_verify=True,verify_world=key)
            progress.update(current_stage='validate_world_unscored');write_json(EVIDENCE/'confirmation_progress.json',progress)
            supervise(prefix+'_completion',[str(PYTHON),str(AGGREGATOR),'--config',str(EXEC_CONFIG),'--results-dir',str(SCIENTIFIC),
                '--world',key,'--output',str(output/'completion.json')],config['limits']['aggregate_seconds'],TRAIN_ENV,absolute_deadline=deadline)
            if not world_completion(key):raise RuntimeError('Four-arm/F completion incomplete: '+key)
            receipt=mirror_evidence(force_verify=True,verify_world=key)
            if key not in receipt['world_full_readback_passed']:raise RuntimeError('World full readback incomplete: '+key)
            completed.append(key);progress.update(completed_worlds=list(completed),current_stage='world_saved_unscored')
            write_json(EVIDENCE/'confirmation_progress.json',progress)
            print('Completed and fully saved unscored world',len(completed),'/ 8:',key,flush=True)
        progress.update(current_stage='aggregate_all');write_json(EVIDENCE/'confirmation_progress.json',progress)
        supervise('aggregate_all_eight_worlds',[str(PYTHON),str(AGGREGATOR),'--config',str(EXEC_CONFIG),
            '--results-dir',str(SCIENTIFIC),'--output',str(SCIENTIFIC/'batch_result.json')],
            config['limits']['batch_aggregate_seconds'],TRAIN_ENV,absolute_deadline=deadline)
        if not final_batch_completion(EXPECTED_WORLD_KEYS):raise RuntimeError('All-eight scoring completion incomplete')
        progress.update(status='passed',current_stage='final_readback',elapsed_seconds=time.monotonic()-started)
        write_json(EVIDENCE/'confirmation_progress.json',progress)
        receipt=mirror_evidence(force_verify=True)
        if not receipt['final_full_readback_passed']:raise RuntimeError('Final all-file readback incomplete')
    except BaseException as exc:
        progress.update(status='failed',completed_worlds=list(completed),elapsed_seconds=time.monotonic()-started,
            error_type=type(exc).__name__,error_message=str(exc),incomplete_batch_not_scientific_success=True)
        write_json(EVIDENCE/'confirmation_progress.json',progress)
        try:mirror_evidence(force_verify=True)
        except BaseException as backup_error:
            write_json(EVIDENCE/'confirmation_backup_failure.json',{'error_type':type(backup_error).__name__,
                'error_message':str(backup_error),'remote_durability':'unconfirmed','local_results':str(SCIENTIFIC)})
        raise
    print('Fresh-world validation completed; all 32 new weights and all eight worlds fully read back.')
    print('Run:',RUN_ID);print('Drive folder:',REMOTE_RUN);print('Backed-up files:',len(receipt['files']))
    print('You may now disconnect and delete this Colab runtime. This completion is not a significance claim.')

run_confirmation_batch()
'''.replace('__CONFIG_SHA256__',CONFIG_SHA256)


def make_notebook():
    def md(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
    def code(text):
        ast.parse(text)
        return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=text.splitlines(keepends=True))
    cells=[md('# 全新世界的互补曝光独立验证：A100兼容修复v02\n\n原v01因精确40GB名称误拦A100 80GB，尚未进入模型训练。本v02保留原设计、世界、种子、训练步数与分析规则，允许SXM4 40GB或80GB并锁定本批实际型号，不宣称跨硬件逐位一致。使用全新运行ID，保留旧失败记录。\n\n本轮使用8个预先固定的新世界。每世界同期训练C、原分配E、互补E、随机E四臂，每臂96步；F底座只评测。共32次训练、3,072次更新、640次评测前向。原05/06号的世界与预测不参与本批结果。四臂位置和相邻次序已平衡。\n\n选择 **A100（SXM4 40GB或80GB）**，点击运行全部，并授权Drive挂载。高RAM是系统内存选项，不是GPU显存规格。训练使用独立CPython3.12.11和冻结CUDA13.2栈，宿主Python可以不同。\n\n按上轮实际日志推算训练与评测约134分钟；其他科学进程、安装、下载和Drive保存另计。总时长可按约2.5–3小时规划，实际可能更长，不是费用或耗时上界。32份新权重约15.23GB，建议Drive至少20GB余量；本地须24GiB可用空间。\n\n每世界4份权重、5份预测与完整性记录全部回读后才继续，世界间不计算效应。全部8世界深层验证通过后才评分；保留全部零值与反向结果，不能按结果换seed、重跑或停止。\n\n主指标为各配对相对其自身有限政策参考的平方偏离差的八世界均值。负值只表示在本冻结批次方向复现，不意味着统计显著或普遍有效；8世界不是功效保证的充分样本量。')]
    stages=[('## 1. 挂载Drive并核对新数据和发布来源',BOOTSTRAP),('## 2. 检查宿主、A100型号和驱动（兼容40GB/80GB）',SUPERVISOR),
        ('## 3. 建立独立固定训练环境','UV_BOOTSTRAP_CODE = '+repr(UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(CREATE_TRAINING_ENV_CODE)+'\n'+INSTALL),
        ('## 4. 下载并校验冻结底座',DOWNLOAD),('## 5. 独立两步B8工程门槛',GATE),
        ('## 6. 一次完成八世界并核验最终备份\n\n科学单元不可重跑；首次失败即停止并保存部分证据。每训练上限1200秒、评测300秒、最终聚合600秒。启动/子进程预算21600秒含阶段间保存耗时，但Drive I/O不能保证强制限时。',BATCH)]
    for heading,source in stages:cells += [md(heading),code(source)]
    cells.append(md('只有最后出现 **Fresh-world validation completed** 和 **all eight worlds fully read back**，才表示本批执行与最终备份完成。此后可断开并删除运行时。保留完整结果供独立核验，不需要手动再次下载所有权重。'))
    for i,cell in enumerate(cells):cell['id']='pea-confirmation-'+str(i).zfill(2)
    return dict(cells=cells,metadata={'accelerator':'GPU','colab':{'name':NOTEBOOK_NAME,'provenance':[]},
        'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


def source_paths(config):
    if sha((ROOT/CONFIG).read_bytes())!=CONFIG_SHA256:raise RuntimeError('Frozen execution config changed')
    paths=set(config['frozen_files'])
    for relative,expected in config['frozen_files'].items():
        payload=(ROOT/relative).read_bytes()
        if {'sha256':sha(payload),'bytes':len(payload)}!=expected:raise RuntimeError('Frozen input changed: '+relative)
    paths.update([CONFIG,RUNNER_PATH,AGGREGATOR_PATH,'scripts/build_confirmation_colab_bundle_v02.py'])
    for name in ['protocol/CONFIRMATION_POLICY_v01.md','protocol/CONFIRMATION_HARDWARE_AMENDMENT_v02.md']:
        if (ROOT/name).is_file():paths.add(name)
    for path in (ROOT/'scripts').glob('test*confirmation*v02.py'):paths.add(str(path.relative_to(ROOT)))
    pending=list(paths);seen=set()
    while pending:
        relative=pending.pop()
        if relative in seen or not relative.endswith('.py'):continue
        seen.add(relative)
        for node in ast.walk(ast.parse((ROOT/relative).read_bytes(),relative)):
            names=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                candidate='scripts/'+name.split('.')[0]+'.py'
                if (ROOT/candidate).is_file() and candidate not in paths:paths.add(candidate);pending.append(candidate)
    if any(name.endswith('.safetensors') or name.startswith('evidence/colab_') for name in paths):raise RuntimeError('Historical predictions or actual model weights entered package')
    if any(name.startswith('data/controlled/') and not name.startswith('data/controlled/confirmation_policy_v01/') for name in paths):raise RuntimeError('Historical scientific data entered package')
    return sorted(paths)


def validate_archive(archive,expected):
    ns=dict(Path=Path,PurePosixPath=PurePosixPath,stat=stat,sha=sha)
    node=next(n for n in ast.parse(BOOTSTRAP).body if isinstance(n,ast.FunctionDef) and n.name=='validate_archive')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<07-archive-validator>','exec'),ns)
    ns['validate_archive'](archive,expected)


def gpu_gate_self_test():
    """Execute the actual notebook static gate against precise fake device rows."""
    from types import SimpleNamespace
    tree=ast.parse(SUPERVISOR)
    host=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_host')
    gate=next(n for n in tree.body if isinstance(n,ast.Try))
    cases=[('NVIDIA A100-SXM4-40GB, 580.82.07, 8.0',True),
        ('NVIDIA A100-SXM4-80GB, 580.82.07, 8.0',True),
        ('NVIDIA A100-SXM4-80GB, 590.0, 8.0',True),
        ('NVIDIA L4, 580.82.07, 8.9',False),('NVIDIA H100 80GB HBM3, 580.82.07, 9.0',False),
        ('NVIDIA A100-PCIE-40GB, 580.82.07, 8.0',False),('Tesla T4, 580.82.07, 7.5',False),
        ('NVIDIA A100-SXM4-80GB, 550.0, 8.0',False),('NVIDIA A100-SXM4-80GB, 580.82.07, 8.9',False),
        ('NVIDIA A100-SXM4-40GB, 580.82.07, 8.0\nNVIDIA A100-SXM4-80GB, 580.82.07, 8.0',False)]
    for value,success in cases:
        ns=dict(preflight={},platform=SimpleNamespace(python_implementation=lambda:'CPython',system=lambda:'Linux',machine=lambda:'x86_64'),
            sys=SimpleNamespace(version_info=(3,13)),subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=value,stderr='')),
            EVIDENCE=Path('/fake'),write_json=lambda *a:None,mirror_evidence=lambda:None)
        exec(compile(ast.Module(body=[host],type_ignores=[]),'<host-validator>','exec'),ns)
        try:exec(compile(ast.Module(body=[gate],type_ignores=[]),'<static-amended-a100-gate>','exec'),ns)
        except RuntimeError:
            if success:raise
        else:
            if not success:raise AssertionError('Unreviewed GPU accepted')
            if ns['preflight']['gpu']!=value.split(',')[0]:raise AssertionError('Actual GPU not retained')
    return dict(static_a100_gate_cases_passed=len(cases),changed_driver_recorded_without_bitwise_claim=True)


def self_test():
    old_b,old_s=engineering.BOOTSTRAP,engineering.SUPERVISOR
    old_deadline=replication.SUPERVISOR
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            engineering.BOOTSTRAP,engineering.SUPERVISOR=BOOTSTRAP,SUPERVISOR
            result=engineering.self_test();replication.SUPERVISOR=SUPERVISOR
            result.update(replication.batch_deadline_self_test());result.update(gpu_gate_self_test())
        finally:engineering.BOOTSTRAP,engineering.SUPERVISOR=old_b,old_s;replication.SUPERVISOR=old_deadline
    import unittest
    import test_confirmation_bundle_v02 as bundle_tests
    import test_confirmation_aggregate_v02 as aggregate_tests
    import test_confirmation_runner_v02 as runner_tests
    for name,module in [('confirmation_bundle',bundle_tests),('confirmation_aggregate',aggregate_tests),('confirmation_runner',runner_tests)]:
        stream=io.StringIO();tests=unittest.defaultTestLoader.loadTestsFromModule(module)
        tested=unittest.TextTestRunner(stream=stream,verbosity=2).run(tests)
        if not tested.wasSuccessful():raise RuntimeError(stream.getvalue())
        result[name+'_tests_passed']=tested.testsRun
    # The runner suite includes one random, single-layer CPU toy model. Do not
    # carry the engineering-only test suite's broader no-model claims forward.
    result.pop('cuda_or_training_executed',None);result.pop('no_model_or_cuda_execution',None)
    result.update(unexecuted_code_cells_parsed=6,scientific_training_executed=False,
        cuda_executed=False,colab_executed=False,pretrained_model_inference_executed=False,
        tiny_random_cpu_model_interface_test_executed=True)
    for cell in make_notebook()['cells']:
        if cell['cell_type']=='code':assert cell['execution_count'] is None and cell['outputs']==[]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true');parser.add_argument('--test-only',action='store_true')
    parser.add_argument('--replace-development-build',action='store_true',help='Replace only unpublished 07 release artifacts')
    args=parser.parse_args();verification=self_test() if args.self_test or args.test_only else None
    if args.test_only:print(json.dumps(verification,indent=2));return
    config=json.loads((ROOT/CONFIG).read_text());notebook=(json.dumps(make_notebook(),ensure_ascii=False,indent=2)+'\n').encode()
    contents={};records={}
    for relative in source_paths(config):
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Missing or nonregular release file: '+relative)
        payload=path.read_bytes()
        if relative.endswith('.py'):compile(payload,relative,'exec')
        records[relative]={'bytes':len(payload),'sha256':sha(payload)};contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(records,sort_keys=True,indent=2)+'\n').encode()
    entries={name:{'bytes':len(payload),'sha256':sha(payload)} for name,payload in contents.items()};buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(contents.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,11,5,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=(stat.S_IFREG|0o644)<<16;archive.writestr(item,payload)
    archive_bytes=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:validate_archive(archive,entries)
    instructions=('全新世界独立验证：07_colab_confirmation_policy_v02.ipynb\n\n选择A100并运行全部，按提示授权Drive。\n'
        '8个新世界，每世界C/原E/互补E/随机E四臂各96步，F只评测；32次训练3072更新640评测forward。\n'
        '训练评测约134分钟，安装/下载/其他科学进程/Drive另计；总时长约2.5–3小时仅规划，可能更长。\n'
        '32新权重约15.23GB，建议Drive20GB余量，本地至少24GiB；实际Drive剩余额度未读取。\n'
        '固定A100-SXM4（40GB或80GB，全批同一型号）/独立CPython3.12.11/CUDA13.2；不手工改依赖或重跑科学单元。\n'
        '每世界只完成证据与备份，不算效应；全部8世界完整才统一评分。失败停止，保留原始日志。\n'
        '主均值负仅表示本批方向复现，不是统计显著或总体保证；保留不同有限参考与全部反向结果。\n'
        '只有Fresh-world validation completed与all eight worlds fully read back出现后才删除会话。\n').encode()
    manifest=dict(schema_version=1,purpose='Prospectively frozen fresh-world four-arm validation',
        cuda_executed=False,colab_executed=False,scientific_training_executed=False,independent_validation_design=True,
        development_only=False,statistical_confirmation_claimed=False,world_count=8,old_development_worlds_included=0,
        new_policy_count=32,planned_optimizer_updates=3072,planned_evaluation_forwards=640,
        old_predictions_included=False,actual_model_weights_included=False,
        python_bootstrap={'uv':'0.11.8','training_python':'3.12.11','reviewed_source':'scripts/build_controlled_colab_bundle_v02.py'},
        bundle={'file':ZIP_NAME,'bytes':len(archive_bytes),'sha256':sha(archive_bytes)},
        notebook={'file':NOTEBOOK_NAME,'bytes':len(notebook),'sha256':sha(notebook)},
        instructions={'file':INSTRUCTIONS_NAME,'bytes':len(instructions),'sha256':sha(instructions)},
        source_files=records,zip_entries=entries,verification=verification,
        drive_folder_id='1V31eXI4bDytdE0eaBaUfS0YpadrTiRpQ',drive_path='MyDrive/Pretraining_Exposure_Audit',
        execution_config={'file':CONFIG,**records[CONFIG]},limits=config['limits'],world_order=config['world_order'],worlds=config['worlds'],
        planned_final_weight_files=32,planned_final_weight_bytes=15230827776,resume_supported=False)
    outputs={ROOT/'dist'/ZIP_NAME:archive_bytes,ROOT/'notebooks'/NOTEBOOK_NAME:notebook,ROOT/'dist'/INSTRUCTIONS_NAME:instructions,
        ROOT/'dist'/MANIFEST_NAME:(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    for path,data in outputs.items():
        if path.exists() and path.read_bytes()!=data and not args.replace_development_build:raise RuntimeError('Refusing to replace delivery: '+str(path))
    for path,data in outputs.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    report=dict(status='passed_local_package_checks_not_gpu_execution',source_file_count=len(records),zip_entry_count=len(entries),
        verification=verification,bundle=manifest['bundle'],notebook=manifest['notebook'],scientific_training_executed=False,
        artifact_sha256={str(path.relative_to(ROOT)):sha(data) for path,data in outputs.items()})
    (ROOT/'evidence/CONFIRMATION_PACKAGE_VERIFICATION_v02.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
