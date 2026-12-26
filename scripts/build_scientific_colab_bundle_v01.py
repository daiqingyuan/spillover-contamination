# Public copy (2026-12-23); the original, SHA-256 b369639dbd727aba1593ca3127020c60efb29cdda4c7884670e28f557b531d11, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and a remark on publication is removed; only such text is changed.
"""Build the frozen first development C/E pilot delivery; never run a GPU workload.

The notebook embeds the reviewed v02 bootstrap and supervisor. The new mirror
streams model artifacts, caches stable readback receipts, and fully rechecks the
final source/destination bytes before reporting durable completion.
"""
from pathlib import Path, PurePosixPath
import argparse
import ast
import hashlib
import io
import json
import stat
import tempfile
import zipfile

import build_controlled_colab_bundle_v02 as engineering

ROOT = Path(__file__).resolve().parents[1]
PREFIX = engineering.PREFIX
ZIP_NAME = 'pretraining_exposure_controlled_pilot_v01.zip'
MANIFEST_NAME = 'controlled_pilot_bundle_manifest_v01.json'
NOTEBOOK_NAME = '04_colab_controlled_pilot_v01.ipynb'
INSTRUCTIONS_NAME = 'START_HERE_CONTROLLED_PILOT_v01.txt'
CONFIG = 'protocol/controlled_scientific_pilot_v01.json'
FILES = [
    'scripts/controlled_training_cuda_runtime.py',
    'scripts/smoke_controlled_training_cuda.py',
    'scripts/run_controlled_scientific_pilot.py',
    'scripts/test_controlled_scientific_pilot.py',
    'scripts/build_scientific_colab_bundle_v01.py',
    'scripts/build_controlled_colab_bundle_v02.py',
    'scripts/prepare_controlled_exposure.py',
    'scripts/controlled_exposure_scoring.py',
    'protocol/controlled_exposure_config_v0.1.json',
    'protocol/CONTROLLED_EXPOSURE_PILOT_v0.1.md',
    CONFIG,
    'protocol/CONTROLLED_SCIENTIFIC_PILOT_v01.md',
    'data/controlled/development_v01/manifest.json',
    'data/controlled/development_v01/schedule.json',
    'data/controlled/development_v01/train_C.npz',
    'data/controlled/development_v01/train_E.npz',
    'data/controlled/development_v01/evaluation.npz',
]
sha = engineering.sha


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Reviewed bootstrap text no longer matches: '+old[:70])
    return source.replace(old,new,1)


MIRROR = r'''# Stable cache avoids rereading/reuploading completed ~476 MB weights every 15 s.
# Final force_verify=True rehashes source and destination independently.
_MIRROR_CACHE = {}

def file_signature(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

def stream_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def evidence_files():
    entries = {}
    for source, prefix in [(EVIDENCE, ''), (STARTUP, 'engineering_gate'), (SCIENTIFIC, 'scientific')]:
        if not source.exists(): continue
        if source.is_symlink(): raise RuntimeError('Evidence root must not be a symlink')
        for path in sorted(source.rglob('*')):
            relative = path.relative_to(source)
            # Check every ancestor: checkpoint staging directories stay unpublished.
            if any(part.endswith('.tmp') for part in relative.parts): continue
            if path.is_symlink(): raise RuntimeError('Unexpected evidence symlink')
            if not path.is_file(): continue
            name = (PurePosixPath(prefix) / relative.as_posix()).as_posix()
            if name in entries: raise RuntimeError('Duplicate evidence destination: ' + name)
            size = path.stat().st_size
            if size > 1024 ** 3: raise RuntimeError('Unexpected evidence artifact over 1 GiB: ' + name)
            entries[name] = path
    if sum(path.stat().st_size for path in entries.values()) > 3 * 1024 ** 3:
        raise RuntimeError('Unexpected evidence total over 3 GiB; venv/cache must not be mirrored')
    return entries

def copy_and_readback(source, destination, force_verify=False):
    before = file_signature(source)
    cached = _MIRROR_CACHE.get(str(destination))
    if cached and before == cached['source_signature'] and destination.exists():
        if file_signature(destination) == cached['destination_signature']:
            if not force_verify:
                return dict(cached['record'])
            source_digest = stream_hash(source)
            destination_digest = stream_hash(destination)
            if file_signature(source) != before:
                raise RuntimeError('Source changed during final verification: ' + str(source))
            if source_digest != cached['record']['sha256'] or destination_digest != source_digest:
                raise RuntimeError('Cached artifact failed full readback: ' + str(destination))
            return dict(cached['record'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    digest = hashlib.sha256()
    count = 0
    # Bound the snapshot to the size observed before opening, even for a growing log.
    with source.open('rb') as stream, temporary.open('wb') as target:
        remaining = before[2]
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block: break
            target.write(block)
            digest.update(block)
            count += len(block)
            remaining -= len(block)
    stable = file_signature(source) == before and count == before[2]
    if force_verify and not stable:
        temporary.unlink(missing_ok=True)
        raise RuntimeError('Source changed during final backup: ' + str(source))
    temporary.replace(destination)
    expected = digest.hexdigest()
    if destination.stat().st_size != count or stream_hash(destination) != expected:
        raise RuntimeError('Drive streaming readback mismatch: ' + str(destination))
    record = {'sha256': expected, 'bytes': count, 'source_stable_during_copy': stable}
    _MIRROR_CACHE[str(destination)] = {
        'source_signature': before if stable else None,
        'destination_signature': file_signature(destination), 'record': dict(record)}
    return record

def mirror_evidence(force_verify=False):
    hashes = {}
    for relative, source in evidence_files().items():
        hashes[relative] = copy_and_readback(source, REMOTE_RUN / relative, force_verify=force_verify)
    final = SCIENTIFIC / 'result.json'
    final_passed = final.is_file() and json.loads(final.read_text()).get('status') == 'passed'
    actual = {}
    for arm in ['C', 'E']:
        ledger_path = SCIENTIFIC / 'arms' / arm / 'audit.json'
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        actual[arm] = {'forward_attempted': ledger.get('forward_attempted', 0),
                       'verified_optimizer_updates': ledger.get('update_completed', 0)}
    receipt = {'run_id': RUN_ID, 'copied_utc': datetime.now(timezone.utc).isoformat(),
               'files': hashes, 'scientific_stage_attempted': SCIENTIFIC_STARTED,
               'scientific_training_started': any(v['forward_attempted'] > 0 for v in actual.values()),
               'actual_scientific_counts': actual,
               'scientific_C_E_experiment': SCIENTIFIC_STARTED,
               'scientific_result_passed': final_passed,
               'copy_readback_passed': True,
               'final_full_readback_passed': bool(force_verify and final_passed),
               'source_snapshot_scope': 'Finite file snapshots; final_full_readback_passed requires stable final bytes.',
               'resume_supported': False}
    payload = (json.dumps(receipt, indent=2) + '\n').encode()
    atomic_bytes(REMOTE_RUN / 'backup_manifest.json', payload)
    if (REMOTE_RUN / 'backup_manifest.json').read_bytes() != payload:
        raise RuntimeError('Drive backup receipt readback failed')
    return receipt
'''

BOOTSTRAP = replace_once(engineering.BOOTSTRAP,
    "ZIP_NAME = 'pretraining_exposure_controlled_startup_v02.zip'",
    'ZIP_NAME = '+repr(ZIP_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP,
    "MANIFEST_NAME = 'controlled_colab_bundle_manifest_v02.json'",
    'MANIFEST_NAME = '+repr(MANIFEST_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP, "'cuda_startup_v02_%Y%m%dT%H%M%S_%fZ'", "'controlled_pilot_v01_%Y%m%dT%H%M%S_%fZ'")
BOOTSTRAP = replace_once(BOOTSTRAP, "STARTUP = PROJECT_ROOT / 'evidence/controlled_startup' / RUN_ID",
    "STARTUP = PROJECT_ROOT / 'evidence/controlled_startup' / (RUN_ID + '_b8_gate')\nSCIENTIFIC = PROJECT_ROOT / 'evidence/controlled_scientific' / RUN_ID\nSCIENTIFIC_STARTED = False")
start = BOOTSTRAP.index('def mirror_evidence():')
end = BOOTSTRAP.index('def validate_archive(',start)
BOOTSTRAP = BOOTSTRAP[:start] + MIRROR + '\n' + BOOTSTRAP[end:]
BOOTSTRAP = replace_once(BOOTSTRAP,
    "'scope': 'Two engineering updates only; scientific data present but not opened by startup'",
    "'scope': 'First development C/E pilot package; no workload executed by package verification'")
SUPERVISOR = replace_once(engineering.SUPERVISOR,
    "'scientific_C_E_experiment': False}",
    "'scientific_C_E_experiment': globals().get('SCIENTIFIC_STARTED', False)}")
INSTALL = engineering.INSTALL
DOWNLOAD = engineering.DOWNLOAD
UV_BOOTSTRAP_CODE = engineering.UV_BOOTSTRAP_CODE
CREATE_TRAINING_ENV_CODE = engineering.CREATE_TRAINING_ENV_CODE

GATE = r'''TRAIN_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
command = [str(PYTHON), str(PROJECT_ROOT / 'scripts/smoke_controlled_training_cuda.py'),
           '--device', 'cuda', '--steps', '2', '--batch-size', '8', '--output', str(STARTUP)]
supervise('08_engineering_b8_gate', command, 300, TRAIN_ENV)
try:
    result = json.loads((STARTUP / 'result.json').read_text())
    if not (result['status'] == 'passed' and result['actual_verified_optimizer_updates'] == 2
            and result['actual_forward_calls'] == 2 and result['actual_consumed_training_examples'] == 16
            and result['batch_size'] == 8 and result['base_all_state_unchanged'] is True
            and result['scientific_C_E_experiment'] is False and result['evaluation_data_opened'] is False
            and result['study_dataset_opened'] is False and result['effect_metrics_computed'] is False):
        raise RuntimeError('B8 engineering gate failed; scientific arrays must not be opened.')
    write_json(EVIDENCE / 'engineering_gate_summary.json', result)
    print('B8 gate passed. This gate is not scientific training or an exposure result.')
finally:
    mirror_evidence(force_verify=True)
'''
PREFLIGHT = r'''def validate_completed_arm(result, arm, expected_base):
    if not (result.get('status') == 'passed' and result.get('arm') == arm
            and result.get('actual_verified_optimizer_updates') == 96
            and result.get('actual_forward_calls') == 96
            and result.get('actual_consumed_training_examples') == 768
            and result.get('base_all_state_unchanged') is True
            and result.get('base_initial_state_sha256') == expected_base
            and result.get('base_final_state_sha256') == expected_base
            and result.get('final_weights_serialization_verified') is True):
        raise RuntimeError('Process exited zero but arm evidence is incomplete: ' + arm)

def validate_completed_pair(result):
    if not (result.get('status') == 'passed'
            and result.get('actual_optimizer_updates_per_arm') == {'C': 96, 'E': 96}
            and result.get('development_only') is True and result.get('independent_worlds') == 1
            and result.get('effect_metrics_computed') is True
            and result.get('model_predictions_saved') is True
            and result.get('final_model_weights_saved') is True):
        raise RuntimeError('Evaluation exited zero but paired-pilot result is incomplete')

CONFIG = PROJECT_ROOT / 'protocol/controlled_scientific_pilot_v01.json'
RUNNER = PROJECT_ROOT / 'scripts/run_controlled_scientific_pilot.py'
pilot_config = json.loads(CONFIG.read_text())
if pilot_config['arm_order'] != ['C', 'E']:
    raise RuntimeError('Unexpected frozen arm order')
common_command = [str(PYTHON), str(RUNNER), '--config', str(CONFIG), '--output', str(SCIENTIFIC)]
supervise('09_scientific_preflight', common_command + ['--stage', 'preflight',
          '--gate-result', str(STARTUP / 'result.json')], pilot_config['limits']['preflight_seconds'], TRAIN_ENV)
mirror_evidence(force_verify=True)
print('Frozen development inputs and dose plan checked. C/E optimization has not started.')
'''
TRAIN_C = r'''SCIENTIFIC_STARTED = True
supervise('10_train_C', common_command + ['--stage', 'train', '--arm', 'C'],
          pilot_config['limits']['train_seconds'], TRAIN_ENV)
validate_completed_arm(json.loads((SCIENTIFIC / 'arms/C/result.json').read_text()),
                       'C', pilot_config['model']['expected_initial_state_sha256'])
mirror_evidence(force_verify=True)
print('C stage complete and its final weights read back from Drive; E has not started.')
'''
TRAIN_E = r'''SCIENTIFIC_STARTED = True
supervise('11_train_E', common_command + ['--stage', 'train', '--arm', 'E'],
          pilot_config['limits']['train_seconds'], TRAIN_ENV)
validate_completed_arm(json.loads((SCIENTIFIC / 'arms/E/result.json').read_text()),
                       'E', pilot_config['model']['expected_initial_state_sha256'])
mirror_evidence(force_verify=True)
print('E stage complete and its final weights read back from Drive. Evaluation is a separate final stage.')
'''
EVALUATE = r'''supervise('12_evaluate_fixed_pair', common_command + ['--stage', 'evaluate'],
          pilot_config['limits']['evaluation_seconds'], TRAIN_ENV)
result = json.loads((SCIENTIFIC / 'result.json').read_text())
validate_completed_pair(result)
write_json(EVIDENCE / 'pilot_completion_summary.json', {
    'status': 'passed', 'run_id': RUN_ID, 'scientific_C_E_experiment': True,
    'world_count': 1, 'development_only': True, 'independent_confirmation': False,
    'interpretation': 'One frozen development C/E pair completed; not a population effect, power estimate or paper conclusion.',
    'scientific_result': 'scientific/result.json', 'resume_supported': False})
receipt = mirror_evidence(force_verify=True)
if not receipt['final_full_readback_passed']:
    raise RuntimeError('Final full backup verification did not complete')
print('Development C/E pilot completed; final weights, predictions, scores and audit logs saved and fully read back.')
print('Run:', RUN_ID)
print('Drive folder:', REMOTE_RUN)
print('Backed-up files:', len(receipt['files']))
print('You may now disconnect and delete the Colab runtime. Keep every result, including zero or opposite effects.')
'''


def make_notebook():
    def md(source):return {'cell_type':'markdown','metadata':{},'source':source.splitlines(keepends=True)}
    def code(source):
        ast.parse(source)
        return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[], 'source':source.splitlines(keepends=True)}
    stages = [
      ('## 1. 挂载 Drive 并验证完整源码包', BOOTSTRAP),
      ('## 2. 核对宿主、GPU 与驱动\n\n训练仍使用独立 CPython 3.12.11；不会把宿主 3.13 当成训练解释器。', SUPERVISOR),
      ('## 3. 安装固定依赖\n\n在本次私有目录内安装；不改 Colab 宿主包或系统 PATH。安装与下载耗时不属于训练计时。', 'UV_BOOTSTRAP_CODE = '+repr(UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(CREATE_TRAINING_ENV_CODE)+'\n'+INSTALL),
      ('## 4. 下载固定 Synth 底座并核验 SHA-256', DOWNLOAD),
      ('## 5. 先通过 B8 工程门槛\n\n2 步、8 条独立背景片段，共 16 次呈现；硬上限 300 秒。失败就保存并停止，不自动改 batch、精度、依赖或设备。', GATE),
      ('## 6. 核对冻结开发数据与配对排程\n\n只准备已存在的 development world，不创建或打开新的确认性保留集。', PREFLIGHT),
      ('## 7. 训练 C 组\n\n固定 96 步、B8/G1；最终权重与日志回存并校验后才进入 E。此单元不可重跑。', TRAIN_C),
      ('## 8. 从原始底座独立训练 E 组\n\n同起点、种子、优化器和批次排程，仅改变预定目标组的 pre 标签。此单元不可重跑。', TRAIN_E),
      ('## 9. 验证完整配对后统一预测、评分与最终备份\n\nF/C/E 使用原生中位数、cross_learning=False；预测保留 float32，损失与汇总以 float64 计算。报告原始与缩放 MAE、四单元格和误差分解。不会挑最佳 checkpoint、按效果改剂量或给单 world 生成置信区间。最终大文件回读可能需要额外时间。', EVALUATE),
    ]
    cells=[md('# 受控曝光：第一个 C/E 开发试点\n\n本笔记本会执行**真实研究开发训练和评分**：现有 64 条开发序列、1 个 world、C/E 各 96 次更新。同一模型内的 64 条序列不是 64 次独立训练重复；结果只用于开发效应分解与成本检查，不是独立确认。\n\n先选 GPU 运行时，按顺序运行全部单元。首次挂载 Drive 时，在 Google 界面完成授权。要求单 NVIDIA GPU、计算能力 ≥7.5、驱动 ≥580；环境不足即停止。已通过的 B2 启动不替代本次 B8 工程门槛。\n\nC/E 最终模型各约 476 MB，总回存约 952 MB 权重，另有日志与预测；请保持运行直到最后出现“completed”和“fully read back”。备份约每 15 秒触发，已核验且不变的大文件不会反复上传，阶段结束与最终完成时重新完整核验。断电或删除运行时可能丢失最后一次备份后的工作。失败时保留全部记录；没有自动重试、恢复、设备回退或效果筛选。\n\n每臂训练硬上限 1200 秒、最终评测 300 秒、工程门槛 300 秒、数据预检 60 秒。这些是停止上限，不是预计耗时；依赖安装、模型下载和 Drive 回存另计。')]
    for title,source in stages:cells += [md(title),code(source)]
    cells += [md('完成后记下 run_id 或完成状态，再核验。无论效应正、零、负都保留，不更改种子、步数、标签或学习率重跑。只有最后备份明确通过后，才可断开并删除运行时。')]
    for i,cell in enumerate(cells):cell['id']='pea-pilot-'+str(i).zfill(2)
    return {'cells':cells,'metadata':{'accelerator':'GPU','colab':{'name':NOTEBOOK_NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


def validate_archive(archive, expected):
    namespace={'Path':Path,'PurePosixPath':PurePosixPath,'stat':stat,'sha':sha}
    node=next(x for x in ast.parse(BOOTSTRAP).body if isinstance(x,ast.FunctionDef) and x.name=='validate_archive')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<pilot-archive-validator>','exec'),namespace)
    namespace['validate_archive'](archive,expected)


def mirror_self_test():
    import os
    from datetime import datetime,timezone
    with tempfile.TemporaryDirectory() as directory:
        base=Path(directory)
        evidence=base/'evidence';evidence.mkdir()
        startup=base/'gate';startup.mkdir()
        scientific=base/'science';scientific.mkdir()
        remote=base/'remote';remote.mkdir()
        def atomic_bytes(path,payload):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_name(path.name+'.tmp');temp.write_bytes(payload);temp.replace(path)
        ns=dict(Path=Path,PurePosixPath=PurePosixPath,hashlib=hashlib,json=json,datetime=datetime,timezone=timezone,
                EVIDENCE=evidence,STARTUP=startup,SCIENTIFIC=scientific,REMOTE_RUN=remote,
                RUN_ID='fixture',SCIENTIFIC_STARTED=False,atomic_bytes=atomic_bytes)
        exec(compile(MIRROR,'<shipped-streaming-mirror>','exec'),ns)
        (evidence/'log.txt').write_text('first')
        model=scientific/'arms/C/final_model/model.safetensors';model.parent.mkdir(parents=True);model.write_bytes(b'x'*(10*1024*1024))
        pending=scientific/'arms/E/final_model.tmp';pending.mkdir(parents=True);(pending/'weights').write_bytes(b'pending')
        a=ns['mirror_evidence']();assert len(a['files'])==2 and not a['final_full_readback_passed']
        destination=remote/'scientific/arms/C/final_model/model.safetensors'
        initial=destination.stat().st_mtime_ns
        # Cached immutable weights are not touched by another periodic backup.
        b=ns['mirror_evidence']();assert destination.stat().st_mtime_ns==initial and a['files']==b['files']
        (evidence/'log.txt').write_text('second with more bytes')
        c=ns['mirror_evidence']();assert (remote/'log.txt').read_text()=='second with more bytes'
        assert destination.stat().st_mtime_ns==initial
        (scientific/'result.json').write_text('{"status":"passed"}')
        ns['SCIENTIFIC_STARTED']=True
        d=ns['mirror_evidence'](force_verify=True);assert d['final_full_readback_passed'] and d['scientific_stage_attempted']
        assert d['scientific_training_started'] is False
        assert destination.stat().st_mtime_ns==initial and all(r['source_stable_during_copy'] for r in d['files'].values())
        # Mutating a cached destination while keeping its metadata must be caught by final full hashing.
        saved=destination.stat();payload=bytearray(destination.read_bytes());payload[0]=ord('z');destination.write_bytes(payload)
        os.utime(destination,ns=(saved.st_atime_ns,saved.st_mtime_ns))
        try:ns['mirror_evidence'](force_verify=True)
        except RuntimeError:pass
        else:raise AssertionError('Corrupt cached artifact passed final full verification')
        destination.write_bytes(model.read_bytes())
        link=evidence/'unexpected_link';link.symlink_to(model)
        try:ns['mirror_evidence']()
        except RuntimeError:pass
        else:raise AssertionError('Evidence symlink accepted')
        link.unlink()
    return {'streaming_mirror_cases_passed':6,'cached_weights_not_recopied':True,'pending_checkpoint_directory_excluded':True,'final_full_readback_corruption_rejected':True}


def completion_self_test():
    namespace={}
    functions=[node for node in ast.parse(PREFLIGHT).body if isinstance(node,ast.FunctionDef)]
    exec(compile(ast.Module(body=functions,type_ignores=[]),'<shipped-completion-checks>','exec'),namespace)
    arm=dict(status='passed',arm='C',actual_verified_optimizer_updates=96,actual_forward_calls=96,
             actual_consumed_training_examples=768,base_all_state_unchanged=True,
             base_initial_state_sha256='base',base_final_state_sha256='base',final_weights_serialization_verified=True)
    namespace['validate_completed_arm'](arm,'C','base')
    for change in [{'actual_verified_optimizer_updates':95}, {'final_weights_serialization_verified':False}]:
        try:namespace['validate_completed_arm'](dict(arm,**change),'C','base')
        except RuntimeError:pass
        else:raise AssertionError('Incomplete arm was reported complete')
    pair=dict(status='passed',actual_optimizer_updates_per_arm={'C':96,'E':96},development_only=True,
              independent_worlds=1,effect_metrics_computed=True,model_predictions_saved=True,final_model_weights_saved=True)
    namespace['validate_completed_pair'](pair)
    for change in [{'actual_optimizer_updates_per_arm':{'C':96,'E':95}}, {'model_predictions_saved':False}]:
        try:namespace['validate_completed_pair'](dict(pair,**change))
        except RuntimeError:pass
        else:raise AssertionError('Incomplete pair was reported complete')
    return {'completion_evidence_cases_passed':6,'zero_exit_insufficient_for_completion':True}


def self_test():
    old_bootstrap,old_supervisor=engineering.BOOTSTRAP,engineering.SUPERVISOR
    try:
        engineering.BOOTSTRAP,engineering.SUPERVISOR=BOOTSTRAP,SUPERVISOR
        baseline=engineering.self_test()
    finally:
        engineering.BOOTSTRAP,engineering.SUPERVISOR=old_bootstrap,old_supervisor
    baseline.update(mirror_self_test())
    baseline.update(completion_self_test())
    nb=make_notebook()
    baseline['unexecuted_code_cells_parsed']=sum(cell['cell_type']=='code' for cell in nb['cells'])
    baseline['scientific_training_executed']=False
    return baseline


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--replace-development-build',action='store_true',help='Replace only unpublished scientific-pilot delivery files.')
    args=parser.parse_args()
    verification=self_test() if args.self_test else None
    notebook=make_notebook();notebook_bytes=(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n').encode()
    source_records={};contents={}
    paths=list(FILES)
    optional=ROOT/'scripts/controlled_scientific_runtime.py'
    if optional.exists():paths.append('scripts/controlled_scientific_runtime.py')
    for relative in paths:
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Missing/nonregular source: '+relative)
        payload=path.read_bytes()
        if relative.endswith('.py'):compile(payload,relative,'exec')
        source_records[relative]={'sha256':sha(payload),'bytes':len(payload)};contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(source_records,sort_keys=True,indent=2)+'\n').encode()
    expected={name:{'sha256':sha(payload),'bytes':len(payload)} for name,payload in contents.items()}
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(contents.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,11,5,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=(stat.S_IFREG|0o644)<<16;archive.writestr(item,payload)
    zip_bytes=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:validate_archive(archive,expected)
    instructions=('受控曝光第一个 C/E 开发试点\n\n打开 04_colab_controlled_pilot_v01.ipynb，选择 GPU，按顺序运行。\n'
        '先完成 B8 独立工程门槛，随后对现有 development world 训练 C/E 各 96 步，再统一评分。\n'
        '这次包含真实研究开发训练；一个 world 不构成独立确认或论文结论。\n'
        '固定 Python3.12.11 / CUDA13.2 依赖；要求驱动>=580、计算能力>=7.5。\n'
        '两份最终模型约 952 MB，会自动保存到 MyDrive/Pretraining_Exposure_Audit/runs/<run_id> 并回读。\n'
        '每臂训练硬上限1200秒、评测300秒，安装/下载/回存另计；不是预计耗时。\n'
        '不自动重试、恢复、降 batch 或更换设备。错误、零效应、反向效应全部保留。\n'
        '只有最后显示完成且 full readback passed 后，才可断开并删除运行时。\n').encode()
    config=json.loads((ROOT/CONFIG).read_text())
    manifest={'schema_version':1,'purpose':'One frozen development C/E scientific pilot preceded by an independent B8 engineering gate',
        'cuda_executed':False,'colab_executed':False,'scientific_training_executed':False,
        'development_only':True,'independent_confirmation':False,'world_count':1,
        'python_bootstrap':{'uv':'0.11.8','training_python':'3.12.11','reviewed_source':'scripts/build_controlled_colab_bundle_v02.py'},
        'bundle':{'file':ZIP_NAME,'sha256':sha(zip_bytes),'bytes':len(zip_bytes)},
        'notebook':{'file':NOTEBOOK_NAME,'sha256':sha(notebook_bytes),'bytes':len(notebook_bytes)},
        'instructions':{'file':INSTRUCTIONS_NAME,'sha256':sha(instructions),'bytes':len(instructions)},
        'source_files':source_records,'zip_entries':expected,'verification':verification,
        'drive_folder_id':'1V31eXI4bDytdE0eaBaUfS0YpadrTiRpQ','drive_path':'MyDrive/Pretraining_Exposure_Audit',
        'scientific_config':{'file':CONFIG,**source_records[CONFIG]},'training_scope':config['training'],
        'limits':config['limits'],'arm_order':config['arm_order'],'final_model_weights_saved':True,'resume_supported':False}
    outputs={ROOT/'dist'/ZIP_NAME:zip_bytes,ROOT/'notebooks'/NOTEBOOK_NAME:notebook_bytes,
             ROOT/'dist'/INSTRUCTIONS_NAME:instructions,ROOT/'dist'/MANIFEST_NAME:(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    for path,payload in outputs.items():
        if path.exists() and path.read_bytes()!=payload and not args.replace_development_build:
            raise RuntimeError('Refusing to replace distribution: '+str(path))
    for path,payload in outputs.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    report={'status':'passed_local_package_integrity_only','scientific_training_executed':False,
        'source_files_verified':len(source_records),'archive_entries_verified':len(expected),
        'verification':verification,'bundle':manifest['bundle'],'notebook':manifest['notebook'],
        'artifact_sha256':{str(p.relative_to(ROOT)):sha(b) for p,b in outputs.items()}}
    (ROOT/'evidence/COLAB_SCIENTIFIC_PACKAGE_VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
