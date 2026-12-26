# Public copy (2026-12-23); the original, SHA-256 f879c187996d212e102a1223eb6cc1b22f7f0b3a8ba2926885a954550fa830ba, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and a remark on publication is removed; only such text is changed.
"""Build the unexecuted 06 complementary-policy Colab delivery; never run models."""
from pathlib import Path, PurePosixPath
import argparse
import ast
import contextlib
import hashlib
import io
import json
import stat
import tempfile
import zipfile

import build_controlled_colab_bundle_v02 as engineering
import build_scientific_colab_bundle_v01 as pilot
import build_replication_colab_bundle_v01 as replication

ROOT = Path(__file__).resolve().parents[1]
PREFIX = engineering.PREFIX
ZIP_NAME = 'pretraining_exposure_complement_policy_v01.zip'
MANIFEST_NAME = 'complement_policy_bundle_manifest_v01.json'
NOTEBOOK_NAME = '06_colab_complement_policy_v01.ipynb'
INSTRUCTIONS_NAME = 'START_HERE_COMPLEMENT_POLICY_v01.txt'
CONFIG = 'protocol/complement_policy_execution_v01.json'
CONFIG_SHA256 = 'a11af910ef60ecccfeadd571727d1b5d05cff4e28723408672aa498e72621a8f'
RUNNER_PATH = 'scripts/run_complement_policy_v01.py'
AGGREGATOR_PATH = 'scripts/aggregate_complement_policy_v01.py'
EXPECTED_WORLD_KEYS = ['world_' + str(i).zfill(2) for i in range(1, 9)]
POLICIES = ['E_complement', 'E_random']
sha = engineering.sha
replace_once = pilot.replace_once

# Frozen byte-stream copying, independent watchdog, and managed Python bootstrap
# are reused without changing their previously shipped source files.
MIRROR = replication.MIRROR
_start = MIRROR.index('def world_completion(')
_end = MIRROR.index('def mirror_evidence(', _start)
MIRROR = MIRROR[:_start] + r'''
def world_completion(world_key):
    directory = SCIENTIFIC / world_key
    path = directory / 'result.json'
    if not path.is_file(): return False
    result = json.loads(path.read_text())
    if not (result.get('status') == 'passed'
            and result.get('world_id') == 'complement_policy_v01_' + world_key
            and result.get('source_world_id') == 'replication_v01_' + world_key
            and result.get('world_key') == world_key
            and result.get('batch_run_id') == RUN_ID
            and result.get('execution_config_sha256') == stream_hash(PROJECT_ROOT / 'protocol/complement_policy_execution_v01.json')
            and result.get('runner_sha256') == stream_hash(PROJECT_ROOT / 'scripts/run_complement_policy_v01.py')
            and result.get('aggregator_sha256') == stream_hash(PROJECT_ROOT / 'scripts/aggregate_complement_policy_v01.py')
            and result.get('new_policy_count') == 2
            and result.get('actual_optimizer_updates_per_policy') == {'E_complement': 96, 'E_random': 96}
            and result.get('actual_evaluation_forwards_per_policy') == {'E_complement': 16, 'E_random': 16}
            and result.get('development_only') is True
            and result.get('independent_confirmation') is False
            and result.get('effect_metrics_computed') is True
            and result.get('model_predictions_saved') is True
            and result.get('final_model_weights_saved') is True):
        return False
    for policy in ['E_complement', 'E_random']:
        required = [directory / 'arms' / policy / 'final_model' / 'model.safetensors',
                    directory / 'evaluation' / policy / 'predictions.npz',
                    directory / 'evaluation' / policy / 'result.json',
                    directory / 'evaluation' / policy / 'prediction_audit.json',
                    directory / 'evaluation' / policy / 'evaluation_model_state.json']
        if any(not p.is_file() or p.stat().st_size == 0 for p in required): return False
    return True

''' + MIRROR[_end:]
MIRROR = MIRROR.replace("'replication_progress.json'", "'complement_progress.json'")
MIRROR = replace_once(MIRROR, "for arm in ['C', 'E']:", "for arm in ['E_complement', 'E_random']:")
MIRROR = replace_once(MIRROR, "and summary.get('independent_confirmation') is False and len(complete) == 8)",
    "and summary.get('independent_confirmation') is False\n"
    "        and summary.get('batch_run_id') == RUN_ID\n"
    "        and summary.get('execution_config_sha256') == stream_hash(PROJECT_ROOT / 'protocol/complement_policy_execution_v01.json')\n"
    "        and summary.get('runner_sha256') == stream_hash(PROJECT_ROOT / 'scripts/run_complement_policy_v01.py')\n"
    "        and summary.get('aggregator_sha256') == stream_hash(PROJECT_ROOT / 'scripts/aggregate_complement_policy_v01.py')\n"
    "        and len(complete) == 8)")
MIRROR = MIRROR.replace('completed pair and stable full world bytes', 'both new policies and stable full world bytes')
BOOTSTRAP = replace_once(replication.BOOTSTRAP, repr(replication.ZIP_NAME), repr(ZIP_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP, repr(replication.MANIFEST_NAME), repr(MANIFEST_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP, "'controlled_replication_v01_%Y%m%dT%H%M%S_%fZ'",
                         "'complement_policy_v01_%Y%m%dT%H%M%S_%fZ'")
_start = BOOTSTRAP.index('# Stable cache')
_end = BOOTSTRAP.index('def validate_archive(', _start)
BOOTSTRAP = BOOTSTRAP[:_start] + MIRROR + '\n' + BOOTSTRAP[_end:]
BOOTSTRAP = replace_once(BOOTSTRAP, 'Frozen eight-world exploratory replication package; no workload executed by package verification',
    'Frozen complementary-policy development package; no workload executed by package verification')
SUPERVISOR = replace_once(replication.SUPERVISOR,
    "    if int(driver_version.split('.')[0]) < 580 or tuple(map(int, compute_cap.split('.'))) < (7, 5):",
    "    if gpu_name != 'NVIDIA A100-SXM4-40GB':\n"
    "        raise RuntimeError('This frozen comparison requires exactly NVIDIA A100-SXM4-40GB; select that GPU before running.')\n"
    "    if int(driver_version.split('.')[0]) < 580 or tuple(map(int, compute_cap.split('.'))) != (8, 0):")
SUPERVISOR = replace_once(SUPERVISOR,
    "    preflight.update(status='passed_static_gate', gpu=gpu_name, driver=driver_version, compute_capability=compute_cap)",
    "    preflight.update(status='passed_static_gate', gpu=gpu_name, driver=driver_version, compute_capability=compute_cap,\n"
    "        historical_driver='580.82.07', driver_differs_from_historical=(driver_version != '580.82.07'),\n"
    "        runtime_compatibility_gate_still_required=True, exact_bitwise_reproducibility_claimed=False)")
INSTALL = pilot.INSTALL
DOWNLOAD = pilot.DOWNLOAD
UV_BOOTSTRAP_CODE = pilot.UV_BOOTSTRAP_CODE
CREATE_TRAINING_ENV_CODE = pilot.CREATE_TRAINING_ENV_CODE
GATE = pilot.GATE
BATCH = r'''
EXEC_CONFIG = PROJECT_ROOT / 'protocol/complement_policy_execution_v01.json'
RUNNER = PROJECT_ROOT / 'scripts/run_complement_policy_v01.py'
AGGREGATOR = PROJECT_ROOT / 'scripts/aggregate_complement_policy_v01.py'

def validate_identity(result, world):
    if not (result.get('world_key') == world['world_key']
            and result.get('world_id') == 'complement_policy_v01_' + world['world_key']
            and result.get('source_world_id') == world['world_id']
            and result.get('execution_config_sha256') == stream_hash(EXEC_CONFIG)
            and result.get('runner_sha256') == stream_hash(RUNNER)):
        raise RuntimeError('New-policy identity/config/runner mismatch: ' + world['world_key'])

def validate_training(result, policy, world, expected_base):
    validate_identity(result, world)
    if not (result.get('status') == 'passed' and result.get('policy_id') == policy
            and result.get('arm') == policy
            and result.get('actual_verified_optimizer_updates') == 96
            and result.get('actual_forward_calls') == 96
            and result.get('actual_consumed_training_examples') == 768
            and result.get('base_all_state_unchanged') is True
            and result.get('base_initial_state_sha256') == expected_base
            and result.get('base_final_state_sha256') == expected_base
            and result.get('final_weights_serialization_verified') is True):
        raise RuntimeError('Training exited zero but policy evidence is incomplete: ' + policy)

def validate_evaluation(result, policy, world):
    validate_identity(result, world)
    if not (result.get('status') == 'passed' and result.get('policy_id') == policy
            and result.get('arm') == policy
            and result.get('actual_forward_calls') == 16
            and result.get('independent_univariate_inputs') == 128
            and result.get('prediction_shape') == [2, 64, 16]
            and result.get('native_prediction_dtype') == 'float32'
            and result.get('model_predictions_saved') is True
            and result.get('effect_metrics_computed') is False
            and result.get('model_state_unchanged') is True):
        raise RuntimeError('Evaluation exited zero but policy evidence is incomplete: ' + policy)

def run_complement_batch():
    global SCIENTIFIC_STARTED
    config = json.loads(EXEC_CONFIG.read_text())
    if stream_hash(EXEC_CONFIG) != '__CONFIG_SHA256__':
        raise RuntimeError('Execution configuration differs from the frozen design')
    worlds = {w['world_key']: w for w in config['worlds']}
    order = config['world_order']
    if (config['execution_id'] != 'complement_policy_execution_v01'
            or config['world_count'] != 8 or len(config['worlds']) != 8
            or sorted(worlds) != EXPECTED_WORLD_KEYS or sorted(order) != EXPECTED_WORLD_KEYS
            or any(sorted(w['new_arm_order']) != ['E_complement', 'E_random'] for w in worlds.values())):
        raise RuntimeError('Incomplete, duplicated or unreviewed world/policy schedule')
    if SCIENTIFIC.exists():
        raise RuntimeError('Scientific batch already started; do not replay or overwrite it')
    if shutil.disk_usage(LOCAL_RUN).free < config['limits']['minimum_local_free_bytes']:
        raise RuntimeError('At least 12 GiB local free space is required for all 16 new final checkpoints')
    # The gate must belong to this freshly created run; the runner also deeply
    # verifies its evidence before opening scientific arrays.
    if STARTUP.name != RUN_ID + '_b8_gate' or not (STARTUP / 'result.json').is_file():
        raise RuntimeError('A fresh engineering gate from this exact run is required')
    SCIENTIFIC.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + config['limits']['scientific_launch_budget_seconds']
    completed = []
    progress = {'status': 'running', 'run_id': RUN_ID, 'world_count': 8,
        'world_order': order, 'completed_worlds': [], 'resume_supported': False,
        'execution_config_sha256': stream_hash(EXEC_CONFIG),
        'development_only': True, 'independent_confirmation': False,
        'budget_semantics': '10800-second scientific subprocess/launch budget including elapsed inter-stage backups; Drive I/O is not forcibly time bounded.'}
    write_json(EVIDENCE / 'complement_progress.json', progress)
    SCIENTIFIC_STARTED = True
    try:
        for position, key in enumerate(order):
            world = worlds[key]
            output = SCIENTIFIC / key
            common = [str(PYTHON), str(RUNNER), '--config', str(EXEC_CONFIG), '--world', key, '--output', str(output)]
            prefix = 'world_' + str(position + 1).zfill(2) + '_' + key
            progress.update(current_world=key, current_stage='preflight')
            write_json(EVIDENCE / 'complement_progress.json', progress)
            supervise(prefix + '_preflight', common + ['--stage', 'preflight', '--gate-result', str(STARTUP / 'result.json')],
                config['limits']['preflight_seconds'], TRAIN_ENV, absolute_deadline=deadline)
            for policy in world['new_arm_order']:
                progress.update(current_stage='train_' + policy)
                write_json(EVIDENCE / 'complement_progress.json', progress)
                supervise(prefix + '_train_' + policy, common + ['--stage', 'train', '--policy', policy],
                    config['limits']['train_seconds'], TRAIN_ENV, absolute_deadline=deadline)
                result = json.loads((output / 'arms' / policy / 'result.json').read_text())
                validate_training(result, policy, world, config['model']['expected_initial_state_sha256'])
                mirror_evidence(force_verify=True, verify_world=key)
                progress.update(current_stage='evaluate_' + policy)
                write_json(EVIDENCE / 'complement_progress.json', progress)
                supervise(prefix + '_evaluate_' + policy, common + ['--stage', 'evaluate', '--policy', policy],
                    config['limits']['evaluation_seconds'], TRAIN_ENV, absolute_deadline=deadline)
                result = json.loads((output / 'evaluation' / policy / 'result.json').read_text())
                validate_evaluation(result, policy, world)
                mirror_evidence(force_verify=True, verify_world=key)
            progress.update(current_stage='aggregate_world')
            write_json(EVIDENCE / 'complement_progress.json', progress)
            supervise(prefix + '_aggregate', [str(PYTHON), str(AGGREGATOR), '--config', str(EXEC_CONFIG),
                '--results-dir', str(SCIENTIFIC), '--world', key, '--output', str(output / 'result.json')],
                config['limits']['aggregate_seconds'], TRAIN_ENV, absolute_deadline=deadline)
            if not world_completion(key):
                raise RuntimeError('World aggregation did not verify both new policies: ' + key)
            receipt = mirror_evidence(force_verify=True, verify_world=key)
            if key not in receipt['world_full_readback_passed']:
                raise RuntimeError('World full Drive readback is incomplete: ' + key)
            completed.append(key)
            progress.update(completed_worlds=list(completed), current_stage='world_saved')
            write_json(EVIDENCE / 'complement_progress.json', progress)
            print('Completed and fully saved world', len(completed), '/ 8:', key, flush=True)
        progress.update(current_stage='aggregate_all')
        write_json(EVIDENCE / 'complement_progress.json', progress)
        supervise('aggregate_all_eight_worlds', [str(PYTHON), str(AGGREGATOR), '--config', str(EXEC_CONFIG),
            '--results-dir', str(SCIENTIFIC), '--output', str(SCIENTIFIC / 'batch_result.json')],
            config['limits']['aggregate_seconds'], TRAIN_ENV, absolute_deadline=deadline)
        summary = json.loads((SCIENTIFIC / 'batch_result.json').read_text())
        if not (summary.get('status') == 'passed' and summary.get('world_count') == 8
                and summary.get('completed_worlds') == 8 and summary.get('development_only') is True
                and summary.get('independent_confirmation') is False
                and summary.get('batch_run_id') == RUN_ID
                and summary.get('execution_config_sha256') == stream_hash(EXEC_CONFIG)
                and summary.get('runner_sha256') == stream_hash(RUNNER)
                and summary.get('aggregator_sha256') == stream_hash(AGGREGATOR)):
            raise RuntimeError('Aggregate did not verify the full development batch')
        progress.update(status='passed', current_stage='final_readback', elapsed_seconds=time.monotonic()-started)
        write_json(EVIDENCE / 'complement_progress.json', progress)
        receipt = mirror_evidence(force_verify=True)
        if not receipt['final_full_readback_passed']:
            raise RuntimeError('Final full readback did not verify all eight worlds')
    except BaseException as exc:
        progress.update(status='failed', completed_worlds=list(completed), elapsed_seconds=time.monotonic()-started,
                        error_type=type(exc).__name__, error_message=str(exc), incomplete_batch_not_scientific_success=True)
        write_json(EVIDENCE / 'complement_progress.json', progress)
        try: mirror_evidence(force_verify=True)
        except BaseException as backup_error:
            write_json(EVIDENCE / 'complement_backup_failure.json',
                {'error_type': type(backup_error).__name__, 'error_message': str(backup_error),
                 'remote_durability': 'unconfirmed', 'local_results': str(SCIENTIFIC)})
        raise
    print('Complementary-policy development completed; all 16 new weights and all eight worlds fully read back.')
    print('Run:', RUN_ID)
    print('Drive folder:', REMOTE_RUN)
    print('Backed-up files:', len(receipt['files']))
    print('You may now disconnect and delete this Colab runtime. Preserve all zero and opposite effects.')

run_complement_batch()
'''.replace('__CONFIG_SHA256__', CONFIG_SHA256)


def make_notebook():
    def md(s): return dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    def code(s):
        ast.parse(s)
        return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=s.splitlines(keepends=True))
    cells = [md('# 互补曝光政策：8 个已有世界的机制开发\n\n复用已看过的8个世界，新增 **E_complement / E_random 各一臂，每臂96步**；共16次训练、1536次更新，训练后各进行16个评测前向。原 C/E/F 预测随包冻结，旧权重无需上传或重新训练。世界顺序及4组互补先行/4组随机先行在运行前固定。\n\n选择 **A100（NVIDIA A100-SXM4-40GB）** 后点击运行全部。首次挂载 Drive 时完成授权。训练固定使用独立 CPython 3.12.11 和 CUDA 13.2 软件栈，Colab宿主Python可以不同。GPU型号先于安装与科学运行核对；驱动可以不同于历史580.82.07，但必须通过兼容性检查并记录差异。相同名义种子不代表跨运行逐位相同的随机过程。\n\n参考已有A100运行，训练和评测估计66–71分钟，安装/下载/门槛检查/Drive保存另计。16份新权重约7.62GB；建议Drive至少10GB余量，本地至少12GiB。每个世界的两臂、汇总、权重及预测完成全量Drive回读后才进入下一个；末尾再次回读所有世界。\n\n这是基于已见数据的机制开发，**不是独立确认**。互补与随机政策有新的训练访问，成对目标不同；公共背景项抵消也不保证总误差改善。不计算置信区间、p值或功效，不作真实预训练污染成立的结论。零值和反向效应全部保留。')]
    stages = [
        ('## 1. 挂载 Drive，核对冻结源码、数据和旧预测', BOOTSTRAP),
        ('## 2. 检查宿主平台、A100型号和驱动', SUPERVISOR),
        ('## 3. 建立固定训练环境\n\n不修改Colab宿主包。', 'UV_BOOTSTRAP_CODE = '+repr(UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(CREATE_TRAINING_ENV_CODE)+'\n'+INSTALL),
        ('## 4. 下载并核对冻结 Synth 底座', DOWNLOAD),
        ('## 5. 全新的 B8 两步工程门槛\n\n只用独立工程片段；通过后才打开科学数组。', GATE),
        ('## 6. 完成互补/随机政策，并验证全部备份\n\n此单元不可重跑。每臂训练上限1200秒，评测300秒；科学子进程/启动预算10800秒，包含阶段间保存耗时，Drive I/O本身不保证强制限时。安装、下载和工程门槛另计。\n\n任一训练、评测、汇总或备份失败即停止，不重试、续训、改变种子/依赖/精度或使用旧成功收据替代。所有8个世界完整才汇总批次。', BATCH)]
    for title, source in stages: cells += [md(title), code(source)]
    cells.append(md('只有最后显示 **Complementary-policy development completed** 和 **all eight worlds fully read back** 才表示运行与最终备份完成；此后可断开并删除运行时。记下完成状态，再核验，无需重复手动下载权重。'))
    for i,c in enumerate(cells): c['id']='pea-complement-'+str(i).zfill(2)
    return dict(cells=cells, metadata={'accelerator':'GPU','colab':{'name':NOTEBOOK_NAME,'provenance':[]},
        'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


def validate_archive(archive, expected):
    ns={'Path':Path,'PurePosixPath':PurePosixPath,'stat':stat,'sha':sha}
    node=next(n for n in ast.parse(BOOTSTRAP).body if isinstance(n,ast.FunctionDef) and n.name=='validate_archive')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<complement-archive-validator>','exec'),ns)
    ns['validate_archive'](archive,expected)


def source_paths(config):
    """Close pinned data/config inputs and all local Python import dependencies."""
    if sha((ROOT/CONFIG).read_bytes()) != CONFIG_SHA256: raise RuntimeError('Execution contract changed')
    paths=set(config['frozen_files'])
    for relative,expected in config['frozen_files'].items():
        payload=(ROOT/relative).read_bytes()
        if {'sha256':sha(payload),'bytes':len(payload)} != expected:
            raise RuntimeError('Frozen execution input differs: '+relative)
    paths.update([CONFIG,RUNNER_PATH,AGGREGATOR_PATH,'protocol/COMPLEMENT_EXECUTION_v01.md','scripts/build_complement_colab_bundle_v01.py',
        'scripts/build_replication_colab_bundle_v01.py','scripts/build_scientific_colab_bundle_v01.py',
        'scripts/build_controlled_colab_bundle_v02.py'])
    for world in config['worlds']:
        old=json.loads((ROOT/world['configuration']).read_text())
        for relative,expected in old['frozen_files'].items():
            payload=(ROOT/relative).read_bytes()
            if {'sha256':sha(payload),'bytes':len(payload)} != expected:
                raise RuntimeError('Frozen legacy helper input differs: '+relative)
            paths.add(relative)
    for path in (ROOT/'scripts').glob('test*complement*v01.py'): paths.add(str(path.relative_to(ROOT)))
    pending=list(paths); inspected=set()
    while pending:
        relative=pending.pop()
        if relative in inspected or not relative.endswith('.py'): continue
        inspected.add(relative)
        tree=ast.parse((ROOT/relative).read_bytes(),relative)
        for node in ast.walk(tree):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                candidate='scripts/'+name.split('.')[0]+'.py'
                if (ROOT/candidate).is_file() and candidate not in paths:
                    paths.add(candidate); pending.append(candidate)
    if any(p.endswith('.safetensors') for p in paths): raise RuntimeError('Base and old final weights must not enter source bundle')
    return sorted(paths)


def fixture_identity(key, project):
    return dict(status='passed',batch_run_id='fixture',world_key=key,world_id='complement_policy_v01_'+key,
        source_world_id='replication_v01_'+key,execution_config_sha256=sha((project/CONFIG).read_bytes()),
        runner_sha256=sha((project/RUNNER_PATH).read_bytes()),aggregator_sha256=sha((project/AGGREGATOR_PATH).read_bytes()))


def fixture_world(key, project, scientific):
    for policy in POLICIES:
        files={'arms/'+policy+'/final_model/model.safetensors':(key+policy).encode()*1024,
            'evaluation/'+policy+'/predictions.npz':b'fixture predictions',
            'evaluation/'+policy+'/result.json':b'{}',
            'evaluation/'+policy+'/prediction_audit.json':b'{}',
            'evaluation/'+policy+'/evaluation_model_state.json':b'{}'}
        for relative,payload in files.items():
            p=scientific/key/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(payload)
    value=fixture_identity(key,project)
    value.update(new_policy_count=2,actual_optimizer_updates_per_policy={p:96 for p in POLICIES},
        actual_evaluation_forwards_per_policy={p:16 for p in POLICIES},development_only=True,independent_confirmation=False,
        effect_metrics_computed=True,model_predictions_saved=True,final_model_weights_saved=True)
    (scientific/key/'result.json').write_text(json.dumps(value))


def mirror_self_test():
    import os
    from datetime import datetime, timezone
    with tempfile.TemporaryDirectory() as directory:
        base=Path(directory); project=base/'source'; project.mkdir()
        for name in [CONFIG,RUNNER_PATH,AGGREGATOR_PATH]:
            p=project/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
        evidence=base/'evidence';evidence.mkdir()
        startup=base/'gate';startup.mkdir()
        scientific=base/'science';scientific.mkdir()
        remote=base/'remote';remote.mkdir()
        def atomic_bytes(path,payload):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(payload);tmp.replace(path)
        ns=dict(Path=Path,PurePosixPath=PurePosixPath,hashlib=hashlib,json=json,datetime=datetime,timezone=timezone,
            PROJECT_ROOT=project,EVIDENCE=evidence,STARTUP=startup,SCIENTIFIC=scientific,REMOTE_RUN=remote,RUN_ID='fixture',
            SCIENTIFIC_STARTED=False,atomic_bytes=atomic_bytes)
        exec(compile(MIRROR,'<shipped-complement-mirror>','exec'),ns)
        (evidence/'log.txt').write_text('start')
        pending=scientific/'world_01/arms/E_complement/final_model.tmp';pending.mkdir(parents=True)
        (pending/'model.safetensors').write_bytes(b'uncommitted')
        receipt=ns['mirror_evidence'](force_verify=True)
        assert len(receipt['files'])==1 and not receipt['final_full_readback_passed']
        assert not receipt['completed_worlds']
        fixture_world('world_01',project,scientific)
        receipt=ns['mirror_evidence'](force_verify=True,verify_world='world_01')
        assert receipt['world_full_readback_passed']==['world_01'] and not receipt['final_full_readback_passed']
        target=remote/'scientific/world_01/arms/E_complement/final_model/model.safetensors'
        initial=target.stat().st_mtime_ns;ns['mirror_evidence']();assert target.stat().st_mtime_ns==initial
        for key in EXPECTED_WORLD_KEYS[1:]:
            fixture_world(key,project,scientific)
            receipt=ns['mirror_evidence'](force_verify=True,verify_world=key)
            assert key in receipt['world_full_readback_passed'] and not receipt['final_full_readback_passed']
        batch=fixture_identity('world_01',project)
        batch.update(world_count=8,completed_worlds=7,development_only=True,independent_confirmation=False)
        (scientific/'batch_result.json').write_text(json.dumps(batch))
        assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        batch['completed_worlds']=8;(scientific/'batch_result.json').write_text(json.dumps(batch))
        assert not ns['mirror_evidence'](force_verify=True,verify_world='world_08')['final_full_readback_passed']
        assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        (evidence/'complement_progress.json').write_text(json.dumps(dict(status='passed',run_id='fixture',
            current_stage='final_readback',completed_worlds=EXPECTED_WORLD_KEYS)))
        assert ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        before=target.stat();data=bytearray(target.read_bytes());data[0]^=1;target.write_bytes(data)
        os.utime(target,ns=(before.st_atime_ns,before.st_mtime_ns))
        try: ns['mirror_evidence'](force_verify=True)
        except RuntimeError: pass
        else: raise AssertionError('Same-size cached corruption escaped final rehash')
        target.write_bytes((scientific/'world_01/arms/E_complement/final_model/model.safetensors').read_bytes())
        result_path=scientific/'world_08/result.json';result=json.loads(result_path.read_text())
        for field,value in [('world_id','replication_v01_world_08'),('source_world_id','wrong'),
                ('actual_evaluation_forwards_per_policy',dict(E_complement=16,E_random=15)),
                ('execution_config_sha256','wrong'),('aggregator_sha256','wrong')]:
            changed=dict(result);changed[field]=value;result_path.write_text(json.dumps(changed))
            assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        result_path.write_text(json.dumps(result))
        for name in ['arms/E_random/final_model/model.safetensors','evaluation/E_random/predictions.npz']:
            p=scientific/'world_08'/name;payload=p.read_bytes();p.unlink()
            assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
            p.write_bytes(payload)
        link=evidence/'unexpected';link.symlink_to(target)
        try: ns['mirror_evidence']()
        except RuntimeError: pass
        else: raise AssertionError('Evidence symlink accepted')
    return dict(streaming_mirror_cases_passed=16,all_world_final_rehash_required=True,
        old_success_identity_rejected=True,partial_batch_not_completed=True,immutable_weights_cached=True)


def orchestration_self_test():
    """Execute shipped orchestration with fake child results and no ML imports."""
    import time
    from types import SimpleNamespace
    functions=[n for n in ast.parse(BATCH).body if isinstance(n,ast.FunctionDef)]
    world_completion=next(n for n in ast.parse(MIRROR).body if isinstance(n,ast.FunctionDef) and n.name=='world_completion')
    config=json.loads((ROOT/CONFIG).read_text())
    cases=['complete','train_failure','partial_train','partial_eval','wrong_world','wrong_policy',
        'backup_failure','world_aggregate_failure','batch_aggregate_failure','old_gate','insufficient_space']
    for case in cases:
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);project=base/'source';project.mkdir()
            evidence=base/'evidence';evidence.mkdir()
            science=project/'evidence/controlled_scientific/complement_policy_v01_fixture'
            config_path=project/CONFIG;config_path.parent.mkdir(parents=True);config_path.write_bytes((ROOT/CONFIG).read_bytes())
            runner=project/RUNNER_PATH;runner.parent.mkdir();runner.write_text('fixture runner')
            aggregator=project/AGGREGATOR_PATH;aggregator.write_text('fixture aggregator')
            startup=base/('old_gate' if case=='old_gate' else 'fixture_b8_gate');startup.mkdir();(startup/'result.json').write_text('{}')
            worlds={w['world_key']:w for w in config['worlds']};calls=[];mirrored=[];completed=[]
            def stream_hash(path): return sha(Path(path).read_bytes())
            def write_json(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            def fake_supervise(label,command,timeout_seconds,env=None,absolute_deadline=None):
                calls.append(label);assert absolute_deadline is not None and timeout_seconds<=1200
                output=Path(command[command.index('--output')+1])
                if command[1]==str(aggregator):
                    if '--world' in command:
                        key=command[command.index('--world')+1]
                        if case=='world_aggregate_failure': raise RuntimeError('Fixture world aggregation failure')
                        fixture_world(key,project,science);completed.append(key)
                    else:
                        assert len(completed)==8
                        if case=='batch_aggregate_failure': raise RuntimeError('Fixture batch failure')
                        result=fixture_identity('world_01',project)
                        result.update(world_count=8,completed_worlds=8,development_only=True,independent_confirmation=False)
                        write_json(output,result)
                    return
                key=command[command.index('--world')+1];stage=command[command.index('--stage')+1]
                if stage=='preflight': output.mkdir(parents=True,exist_ok=False);return
                policy=command[command.index('--policy')+1]
                result=fixture_identity(key,project);result.update(policy_id=policy,arm=policy)
                if case=='wrong_world': result['world_id']='replication_v01_'+key
                if case=='wrong_policy': result['policy_id']='E'
                if stage=='train':
                    if case=='train_failure': raise RuntimeError('Fixture training failure')
                    expected=config['model']['expected_initial_state_sha256']
                    result.update(actual_verified_optimizer_updates=95 if case=='partial_train' else 96,
                        actual_forward_calls=96,actual_consumed_training_examples=768,base_all_state_unchanged=True,
                        base_initial_state_sha256=expected,base_final_state_sha256=expected,final_weights_serialization_verified=True)
                    write_json(output/'arms'/policy/'result.json',result)
                elif stage=='evaluate':
                    result.update(actual_forward_calls=15 if case=='partial_eval' else 16,independent_univariate_inputs=128,
                        prediction_shape=[2,64,16],native_prediction_dtype='float32',model_predictions_saved=True,
                        effect_metrics_computed=False,model_state_unchanged=True)
                    write_json(output/'evaluation'/policy/'result.json',result)
                else: raise AssertionError(stage)
            def fake_mirror(force_verify=False,verify_world=None):
                mirrored.append((force_verify,verify_world))
                if case=='backup_failure': raise RuntimeError('Fixture Drive failure')
                return dict(world_full_readback_passed=list(completed),files={},
                    final_full_readback_passed=len(completed)==8 and (science/'batch_result.json').exists())
            ns=dict(PROJECT_ROOT=project,SCIENTIFIC=science,EVIDENCE=evidence,LOCAL_RUN=base,EXEC_CONFIG=config_path,
                RUNNER=runner,AGGREGATOR=aggregator,PYTHON=Path('/fake/python'),STARTUP=startup,REMOTE_RUN=base/'drive',
                RUN_ID='fixture',TRAIN_ENV={},SCIENTIFIC_STARTED=False,EXPECTED_WORLD_KEYS=EXPECTED_WORLD_KEYS,json=json,time=time,
                shutil=SimpleNamespace(disk_usage=lambda path:SimpleNamespace(free=1 if case=='insufficient_space' else 64*1024**3)),
                stream_hash=stream_hash,write_json=write_json,supervise=fake_supervise,mirror_evidence=fake_mirror)
            exec(compile(ast.Module(body=[world_completion]+functions,type_ignores=[]),'<shipped-complement-orchestrator>','exec'),ns)
            try: ns['run_complement_batch']()
            except RuntimeError:
                if case=='complete': raise
            else:
                if case!='complete': raise AssertionError('Failure did not stop batch: '+case)
            if case=='complete':
                expected=[]
                for index,key in enumerate(config['world_order']):
                    prefix='world_'+str(index+1).zfill(2)+'_'+key;expected.append(prefix+'_preflight')
                    for policy in worlds[key]['new_arm_order']:
                        expected.extend([prefix+'_train_'+policy,prefix+'_evaluate_'+policy])
                    expected.append(prefix+'_aggregate')
                assert calls==expected+['aggregate_all_eight_worlds'] and len(calls)==49
                assert len([m for m in mirrored if m[1] is not None])==40
                try: ns['run_complement_batch']()
                except RuntimeError: pass
                else: raise AssertionError('Replay accepted')
            elif case!='batch_aggregate_failure':
                assert all(not c.startswith('world_02_') for c in calls)
                assert 'aggregate_all_eight_worlds' not in calls
            if case in ['old_gate','insufficient_space']: assert not calls and not science.exists()
            else:
                progress=json.loads((evidence/'complement_progress.json').read_text())
                assert progress['status']==('passed' if case=='complete' else 'failed')
    return dict(shipped_orchestration_cases_passed=len(cases)+1,fixed_world_and_policy_order_exercised=True,
        failed_policy_or_backup_blocks_next_world=True,fresh_gate_required=True,completed_batch_replay_rejected=True)


def gpu_gate_self_test():
    """Run only shipped static gate statements against fake driver strings."""
    from types import SimpleNamespace
    tree=ast.parse(SUPERVISOR)
    host=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_host')
    gate=next(n for n in tree.body if isinstance(n,ast.Try))
    import platform,sys
    cases=[('NVIDIA A100-SXM4-40GB, 580.82.07, 8.0',True),('NVIDIA A100-SXM4-40GB, 590.0, 8.0',True),
        ('Tesla T4, 580.82.07, 7.5',False),('NVIDIA A100-SXM4-40GB, 550.0, 8.0',False),
        ('NVIDIA A100-SXM4-40GB, 580.82.07, 8.0\nNVIDIA A100-SXM4-40GB, 580.82.07, 8.0',False)]
    for value,success in cases:
        ns=dict(preflight={},platform=SimpleNamespace(python_implementation=lambda:'CPython',system=lambda:'Linux',machine=lambda:'x86_64'),
            sys=SimpleNamespace(version_info=(3,13)),subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=value,stderr='')),
            EVIDENCE=Path('/fake'),write_json=lambda *a:None,mirror_evidence=lambda:None)
        exec(compile(ast.Module(body=[host],type_ignores=[]),'<host-validator>','exec'),ns)
        try: exec(compile(ast.Module(body=[gate],type_ignores=[]),'<static-a100-gate>','exec'),ns)
        except RuntimeError:
            if success: raise
        else:
            if not success: raise AssertionError('GPU mismatch accepted')
    return dict(static_a100_gate_cases_passed=len(cases),changed_driver_recorded_without_bitwise_claim=True)


def self_test():
    old_bootstrap,old_supervisor=engineering.BOOTSTRAP,engineering.SUPERVISOR
    old_deadline_supervisor=replication.SUPERVISOR
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            engineering.BOOTSTRAP,engineering.SUPERVISOR=BOOTSTRAP,SUPERVISOR
            result=engineering.self_test()
            replication.SUPERVISOR=SUPERVISOR
            result.update(replication.batch_deadline_self_test())
        finally:
            engineering.BOOTSTRAP,engineering.SUPERVISOR=old_bootstrap,old_supervisor
            replication.SUPERVISOR=old_deadline_supervisor
        result.update(mirror_self_test());result.update(orchestration_self_test());result.update(gpu_gate_self_test())
    # These integration tests use the actual extracted runner/config/data closure,
    # not a fake GPU guard or a training workload. Invoke this builder with the
    # project's CPU-capable .venv Python so NumPy can validate stored arrays.
    import unittest
    from test_complement_bundle_v01 import BundleIntegrationTests
    output=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(BundleIntegrationTests)
    integrated=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    if not integrated.wasSuccessful(): raise RuntimeError('Source-closure integration failed:\n'+output.getvalue())
    result.update(actual_source_closure_integration_tests_passed=integrated.testsRun,
        actual_new_policy_arrays_verified=16,actual_old_world_metadata_verified=8,actual_gate_path_contracts_verified=8,
        extracted_runner_and_aggregator_cli_verified=True,torch_imported_for_integration=False)
    nb=make_notebook()
    assert all(c['execution_count'] is None and not c['outputs'] for c in nb['cells'] if c['cell_type']=='code')
    result.update(unexecuted_code_cells_parsed=sum(c['cell_type']=='code' for c in nb['cells']),
        scientific_training_executed=False,model_inference_executed=False)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--test-only',action='store_true')
    ap.add_argument('--replace-development-build',action='store_true',help='Replace only unpublished 06 delivery artifacts.')
    args=ap.parse_args();verification=self_test() if args.self_test or args.test_only else None
    if args.test_only: print(json.dumps(verification,indent=2));return
    config=json.loads((ROOT/CONFIG).read_text())
    notebook_bytes=(json.dumps(make_notebook(),ensure_ascii=False,indent=2)+'\n').encode()
    contents={};records={}
    for relative in source_paths(config):
        path=ROOT/relative
        if path.is_symlink() or not path.is_file(): raise RuntimeError('Missing/nonregular source: '+relative)
        payload=path.read_bytes()
        if relative.endswith('.py'): compile(payload,relative,'exec')
        records[relative]={'sha256':sha(payload),'bytes':len(payload)};contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(records,sort_keys=True,indent=2)+'\n').encode()
    expected={name:{'sha256':sha(payload),'bytes':len(payload)} for name,payload in contents.items()}
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(contents.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,11,5,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=(stat.S_IFREG|0o644)<<16;archive.writestr(item,payload)
    zip_bytes=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive: validate_archive(archive,expected)
    instructions=('互补曝光政策：8个已有世界的机制开发\n\n打开06_colab_complement_policy_v01.ipynb，选择A100并点击运行全部。\n'
        '新增E_complement/E_random各96步，共16臂1536次更新、256个评测前向；复用冻结旧C/E/F预测。\n'
        '训练评测预计66–71分钟，安装/下载/工程门槛/Drive保存另计，不是耗时或费用保证。\n'
        '16份新权重约7.62GB，建议Drive至少10GB余量，本地至少12GiB。\n'
        'exact NVIDIA A100-SXM4-40GB单GPU；固定独立CPython3.12.11/CUDA13.2依赖。\n'
        'Colab宿主Python可不同，驱动差异必须记录并通过兼容性门槛；不宣称跨运行逐位相同。\n'
        '每世界两新臂和汇总完整保存/回读后才继续；任何失败停止，无重试或续训。\n'
        '每臂训练1200秒、评测300秒；科学进程/启动预算10800秒，Drive I/O不保证强制限时。\n'
        '8个世界已看过，本轮是机制开发，不是独立确认；所有零值与反向效应均保留。\n'
        '出现Complementary-policy development completed及all eight worlds fully read back后可删除运行时。\n').encode()
    manifest=dict(schema_version=1,purpose='Frozen new complementary/random policies on eight previously viewed worlds',
        cuda_executed=False,colab_executed=False,scientific_training_executed=False,development_only=True,independent_confirmation=False,
        world_count=8,previously_viewed_worlds_reused=8,new_policy_count=16,planned_optimizer_updates=1536,
        planned_evaluation_forwards=256,old_final_weights_included=False,
        python_bootstrap={'uv':'0.11.8','training_python':'3.12.11','reviewed_source':'scripts/build_controlled_colab_bundle_v02.py'},
        bundle={'file':ZIP_NAME,'sha256':sha(zip_bytes),'bytes':len(zip_bytes)},
        notebook={'file':NOTEBOOK_NAME,'sha256':sha(notebook_bytes),'bytes':len(notebook_bytes)},
        instructions={'file':INSTRUCTIONS_NAME,'sha256':sha(instructions),'bytes':len(instructions)},
        source_files=records,zip_entries=expected,verification=verification,
        drive_folder_id='1V31eXI4bDytdE0eaBaUfS0YpadrTiRpQ',drive_path='MyDrive/Pretraining_Exposure_Audit',
        execution_config={'file':CONFIG,**records[CONFIG]},limits=config['limits'],world_order=config['world_order'],worlds=config['worlds'],
        planned_final_weight_files=16,planned_final_weight_bytes=7615413888,resume_supported=False)
    outputs={ROOT/'dist'/ZIP_NAME:zip_bytes,ROOT/'notebooks'/NOTEBOOK_NAME:notebook_bytes,ROOT/'dist'/INSTRUCTIONS_NAME:instructions,
        ROOT/'dist'/MANIFEST_NAME:(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    for path,payload in outputs.items():
        if path.exists() and path.read_bytes()!=payload and not args.replace_development_build:
            raise RuntimeError('Refusing to replace existing delivery artifact: '+str(path))
    for path,payload in outputs.items(): path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    report=dict(status='passed_local_package_checks_not_gpu_execution',source_file_count=len(records),zip_entry_count=len(expected),
        verification=verification,bundle=manifest['bundle'],notebook=manifest['notebook'],scientific_training_executed=False,
        artifact_sha256={str(p.relative_to(ROOT)):sha(b) for p,b in outputs.items()})
    (ROOT/'evidence/COMPLEMENT_PACKAGE_VERIFICATION_v01.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
