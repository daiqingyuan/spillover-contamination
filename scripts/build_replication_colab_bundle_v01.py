# Public copy (2026-12-23); the original, SHA-256 ab878c265e2287da4d077025a7a5eafae6095db9021ef20ebe240f0203b29edb, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and a remark on publication is removed; only such text is changed.
"""Build the frozen eight-world exploratory Colab package; never run models."""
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
import build_scientific_colab_bundle_v01 as pilot

ROOT = Path(__file__).resolve().parents[1]
PREFIX = engineering.PREFIX
ZIP_NAME = 'pretraining_exposure_controlled_replication_v01.zip'
MANIFEST_NAME = 'controlled_replication_bundle_manifest_v01.json'
NOTEBOOK_NAME = '05_colab_controlled_replication_v01.ipynb'
INSTRUCTIONS_NAME = 'START_HERE_CONTROLLED_REPLICATION_v01.txt'
CONFIG = 'protocol/controlled_replication_v01.json'
EXPECTED_WORLD_KEYS = ['world_' + str(i).zfill(2) for i in range(1, 9)]
sha = engineering.sha
replace_once = pilot.replace_once

# Keep the proven streaming writer, but bound this batch explicitly and certify
# individual worlds without repeatedly reading all earlier model files.
MIRROR = pilot.MIRROR[:pilot.MIRROR.index('def mirror_evidence(')]
MIRROR = replace_once(MIRROR, '3 * 1024 ** 3', '12 * 1024 ** 3')
MIRROR = replace_once(MIRROR, 'over 3 GiB', 'over 12 GiB')
MIRROR += r'''
_WORLD_READBACK = {}
EXPECTED_WORLD_KEYS = ['world_' + str(i).zfill(2) for i in range(1, 9)]

def world_completion(world_key):
    directory = SCIENTIFIC / world_key
    path = directory / 'result.json'
    if not path.is_file(): return False
    result = json.loads(path.read_text())
    if not (result.get('status') == 'passed'
            and result.get('world_id') == 'replication_v01_' + world_key
            and result.get('actual_optimizer_updates_per_arm') == {'C': 96, 'E': 96}
            and result.get('independent_worlds') == 1 and result.get('development_only') is True
            and result.get('effect_metrics_computed') is True
            and result.get('model_predictions_saved') is True
            and result.get('final_model_weights_saved') is True):
        return False
    for arm in ['C', 'E']:
        required = directory / 'arms' / arm / 'final_model' / 'model.safetensors'
        if not required.is_file() or required.stat().st_size == 0: return False
    return True

def mirror_evidence(force_verify=False, verify_world=None):
    if verify_world is not None and verify_world not in EXPECTED_WORLD_KEYS:
        raise RuntimeError('Unknown world requested for backup verification')
    hashes = {}
    for relative, source in evidence_files().items():
        force_this = bool(force_verify and (verify_world is None
            or relative.startswith('scientific/' + verify_world + '/')
            or not relative.startswith('scientific/')))
        hashes[relative] = copy_and_readback(source, REMOTE_RUN / relative, force_verify=force_this)
    complete = [key for key in EXPECTED_WORLD_KEYS if world_completion(key)]
    for key in EXPECTED_WORLD_KEYS:
        prefix = 'scientific/' + key + '/'
        world_hashes = {p: r for p, r in hashes.items() if p.startswith(prefix)}
        if force_verify and (verify_world is None or verify_world == key) and key in complete:
            _WORLD_READBACK[key] = world_hashes
        elif _WORLD_READBACK.get(key) != world_hashes:
            _WORLD_READBACK.pop(key, None)
    full_worlds = [key for key in EXPECTED_WORLD_KEYS if key in _WORLD_READBACK and key in complete]
    final = SCIENTIFIC / 'batch_result.json'
    summary = json.loads(final.read_text()) if final.is_file() else {}
    progress_path = EVIDENCE / 'replication_progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    progress_passed = (progress.get('status') == 'passed' and progress.get('run_id') == RUN_ID
        and progress.get('current_stage') == 'final_readback'
        and sorted(progress.get('completed_worlds', [])) == EXPECTED_WORLD_KEYS)
    final_passed = (summary.get('status') == 'passed' and summary.get('world_count') == 8
        and summary.get('completed_worlds') == 8 and summary.get('development_only') is True
        and summary.get('independent_confirmation') is False and len(complete) == 8)
    actual = {}
    for key in EXPECTED_WORLD_KEYS:
        actual[key] = {}
        for arm in ['C', 'E']:
            path = SCIENTIFIC / key / 'arms' / arm / 'audit.json'
            ledger = json.loads(path.read_text()) if path.is_file() else {}
            actual[key][arm] = {'forward_attempted': ledger.get('forward_attempted', 0),
                               'verified_optimizer_updates': ledger.get('update_completed', 0)}
    receipt = {'run_id': RUN_ID, 'copied_utc': datetime.now(timezone.utc).isoformat(),
        'files': hashes, 'scientific_stage_attempted': SCIENTIFIC_STARTED,
        'scientific_training_started': any(v['forward_attempted'] > 0 for w in actual.values() for v in w.values()),
        'actual_scientific_counts': actual, 'planned_world_count': 8,
        'completed_worlds': complete, 'world_full_readback_passed': full_worlds,
        'scientific_result_passed': final_passed, 'copy_readback_passed': True,
        'final_full_readback_passed': bool(force_verify and verify_world is None and final_passed and progress_passed and len(full_worlds) == 8),
        'source_snapshot_scope': 'Finite snapshots; world receipts require completed pair and stable full world bytes; final receipt rehashes all eight worlds.',
        'resume_supported': False}
    payload = (json.dumps(receipt, indent=2) + '\n').encode()
    atomic_bytes(REMOTE_RUN / 'backup_manifest.json', payload)
    if (REMOTE_RUN / 'backup_manifest.json').read_bytes() != payload:
        raise RuntimeError('Drive backup receipt readback failed')
    return receipt
'''

BOOTSTRAP = replace_once(pilot.BOOTSTRAP, repr(pilot.ZIP_NAME), repr(ZIP_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP, repr(pilot.MANIFEST_NAME), repr(MANIFEST_NAME))
BOOTSTRAP = replace_once(BOOTSTRAP, "'controlled_pilot_v01_%Y%m%dT%H%M%S_%fZ'",
                         "'controlled_replication_v01_%Y%m%dT%H%M%S_%fZ'")
start = BOOTSTRAP.index('# Stable cache')
end = BOOTSTRAP.index('def validate_archive(', start)
BOOTSTRAP = BOOTSTRAP[:start] + MIRROR + '\n' + BOOTSTRAP[end:]
BOOTSTRAP = replace_once(BOOTSTRAP, '16 * 1024 * 1024', '64 * 1024 * 1024')
BOOTSTRAP = replace_once(BOOTSTRAP,
    'First development C/E pilot package; no workload executed by package verification',
    'Frozen eight-world exploratory replication package; no workload executed by package verification')

SUPERVISOR = replace_once(pilot.SUPERVISOR,
    'def supervise(label, command, timeout_seconds, env=None):',
    'def supervise(label, command, timeout_seconds, env=None, absolute_deadline=None):')
SUPERVISOR = replace_once(SUPERVISOR, "    try:\n        with log_path.open('w') as log:",
    "    try:\n        if absolute_deadline is not None:\n"
    "            remaining = absolute_deadline - time.monotonic()\n"
    "            if remaining <= 0: raise TimeoutError('Scientific batch launch budget exhausted before ' + label)\n"
    "            timeout_seconds = min(timeout_seconds, remaining)\n"
    "            record['effective_timeout_seconds'] = timeout_seconds\n"
    "            record['batch_absolute_deadline_monotonic'] = absolute_deadline\n"
    "        with log_path.open('w') as log:")
INSTALL = pilot.INSTALL
DOWNLOAD = pilot.DOWNLOAD
UV_BOOTSTRAP_CODE = pilot.UV_BOOTSTRAP_CODE
CREATE_TRAINING_ENV_CODE = pilot.CREATE_TRAINING_ENV_CODE
GATE = pilot.GATE

# Completion predicates are identical to the executed pilot. Added identity
# validation prevents a valid result from a different world being accepted.
VALIDATORS = '\n'.join(ast.get_source_segment(pilot.PREFLIGHT, node)
    for node in ast.parse(pilot.PREFLIGHT).body if isinstance(node, ast.FunctionDef))
BATCH = VALIDATORS + r'''

BATCH_CONFIG_PATH = PROJECT_ROOT / 'protocol/controlled_replication_v01.json'
RUNNER = PROJECT_ROOT / 'scripts/run_controlled_replication_world_v01.py'
AGGREGATOR = PROJECT_ROOT / 'scripts/aggregate_controlled_replication_v01.py'

def validate_world_identity(result, world, config_path):
    if (result.get('world_id') != world['world_id']
            or result.get('config_sha256') != stream_hash(config_path)
            or result.get('runner_sha256') != stream_hash(RUNNER)):
        raise RuntimeError('World/config/runner identity mismatch: ' + world['world_key'])

def run_replication_batch():
    global SCIENTIFIC_STARTED
    batch_config = json.loads(BATCH_CONFIG_PATH.read_text())
    if stream_hash(BATCH_CONFIG_PATH) != '3f64ad969a74b8cab971af60cf9ad1abf5bf3bebe74fecff5f187ca2589515e2':
        raise RuntimeError('Batch configuration differs from the frozen design')
    worlds = {w['world_key']: w for w in batch_config['worlds']}
    order = batch_config['world_order']
    if (batch_config['batch_id'] != 'controlled_replication_v01'
            or batch_config['world_count'] != 8 or len(worlds) != 8
            or sorted(worlds) != EXPECTED_WORLD_KEYS or sorted(order) != EXPECTED_WORLD_KEYS):
        raise RuntimeError('Incomplete, duplicated or unreviewed world schedule')
    if SCIENTIFIC.exists():
        raise RuntimeError('Scientific batch already started; do not replay or overwrite it')
    if shutil.disk_usage(LOCAL_RUN).free < batch_config['limits']['minimum_local_free_bytes']:
        raise RuntimeError('Insufficient local free space for all16 final checkpoints')
    SCIENTIFIC.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + batch_config['limits']['scientific_launch_budget_seconds']
    completed = []
    progress = {'status': 'running', 'run_id': RUN_ID, 'world_count': 8,
                'world_order': order, 'completed_worlds': [], 'resume_supported': False,
                'batch_config_sha256': stream_hash(BATCH_CONFIG_PATH),
                'budget_semantics': '10800-second scientific subprocess/launch budget from batch start, including elapsed time between stages; Drive I/O cannot be forcibly timed out.'}
    write_json(EVIDENCE / 'replication_progress.json', progress)
    SCIENTIFIC_STARTED = True
    try:
        for position, key in enumerate(order):
            world = worlds[key]
            config_path = PROJECT_ROOT / world['configuration']
            config = json.loads(config_path.read_text())
            if config['world_id'] != world['world_id'] or config['arm_order'] != world['arm_order']:
                raise RuntimeError('Frozen world identity or arm order mismatch')
            output = SCIENTIFIC / key
            common = [str(PYTHON), str(RUNNER), '--config', str(config_path), '--output', str(output)]
            prefix = 'world_' + str(position + 1).zfill(2) + '_' + key
            progress.update(current_world=key, current_stage='preflight')
            write_json(EVIDENCE / 'replication_progress.json', progress)
            supervise(prefix + '_preflight', common + ['--stage', 'preflight',
                '--gate-result', str(STARTUP / 'result.json')], config['limits']['preflight_seconds'], TRAIN_ENV,
                absolute_deadline=deadline)
            for arm in world['arm_order']:
                progress.update(current_stage='train_' + arm)
                write_json(EVIDENCE / 'replication_progress.json', progress)
                supervise(prefix + '_train_' + arm, common + ['--stage', 'train', '--arm', arm],
                    config['limits']['train_seconds'], TRAIN_ENV, absolute_deadline=deadline)
                result = json.loads((output / 'arms' / arm / 'result.json').read_text())
                validate_completed_arm(result, arm, config['model']['expected_initial_state_sha256'])
                validate_world_identity(result, world, config_path)
                mirror_evidence(force_verify=True, verify_world=key)
            progress.update(current_stage='evaluate')
            write_json(EVIDENCE / 'replication_progress.json', progress)
            supervise(prefix + '_evaluate', common + ['--stage', 'evaluate'],
                config['limits']['evaluation_seconds'], TRAIN_ENV, absolute_deadline=deadline)
            result = json.loads((output / 'result.json').read_text())
            validate_completed_pair(result)
            validate_world_identity(result, world, config_path)
            receipt = mirror_evidence(force_verify=True, verify_world=key)
            if key not in receipt['world_full_readback_passed']:
                raise RuntimeError('World full Drive readback is incomplete: ' + key)
            completed.append(key)
            progress.update(completed_worlds=list(completed), current_stage='world_saved')
            write_json(EVIDENCE / 'replication_progress.json', progress)
            print('Completed and fully saved world', len(completed), '/ 8:', key, flush=True)
        progress.update(current_stage='aggregate')
        write_json(EVIDENCE / 'replication_progress.json', progress)
        supervise('aggregate_all_eight_worlds', [str(PYTHON), str(AGGREGATOR), '--config', str(BATCH_CONFIG_PATH),
            '--results-dir', str(SCIENTIFIC), '--output', str(SCIENTIFIC / 'batch_result.json')],
            batch_config['limits']['aggregate_seconds'], TRAIN_ENV, absolute_deadline=deadline)
        summary = json.loads((SCIENTIFIC / 'batch_result.json').read_text())
        if not (summary.get('status') == 'passed' and summary.get('world_count') == 8
                and summary.get('completed_worlds') == 8 and summary.get('development_only') is True
                and summary.get('independent_confirmation') is False):
            raise RuntimeError('Aggregate did not verify the full exploratory batch')
        progress.update(status='passed', current_stage='final_readback', elapsed_seconds=time.monotonic()-started)
        write_json(EVIDENCE / 'replication_progress.json', progress)
        receipt = mirror_evidence(force_verify=True)
        if not receipt['final_full_readback_passed']:
            raise RuntimeError('Final full readback did not verify all eight worlds')
    except BaseException as exc:
        progress.update(status='failed', completed_worlds=list(completed), elapsed_seconds=time.monotonic()-started,
                        error_type=type(exc).__name__, error_message=str(exc),
                        incomplete_batch_not_scientific_success=True)
        write_json(EVIDENCE / 'replication_progress.json', progress)
        try:
            mirror_evidence(force_verify=True)
        except BaseException as backup_error:
            write_json(EVIDENCE / 'replication_backup_failure.json',
                {'error_type': type(backup_error).__name__, 'error_message': str(backup_error),
                 'remote_durability': 'unconfirmed', 'local_results': str(SCIENTIFIC)})
        raise
    print('Eight-world exploratory replication completed; all final weights, predictions, scores and logs fully read back.')
    print('Run:', RUN_ID)
    print('Drive folder:', REMOTE_RUN)
    print('Backed-up files:', len(receipt['files']))
    print('You may now disconnect and delete this Colab runtime. Preserve all zero and opposite effects.')

run_replication_batch()
'''


def make_notebook():
    def md(source): return {'cell_type': 'markdown', 'metadata': {}, 'source': source.splitlines(keepends=True)}
    def code(source):
        ast.parse(source)
        return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': source.splitlines(keepends=True)}
    cells = [md('# 受控曝光：8 个独立世界的探索性重复\n\n本次运行 **8 个新世界，每世界 C/E 各 96 次更新**。保持首轮的四类序列、曝光剂量、学习率、精度和评分；每个世界从同一个冻结底座开始，C/E 共用该世界的训练种子。数据种子、训练种子、世界顺序和4组C→E/4组E→C均在结果前固定。原先看过的开发世界不纳入这8次重复。\n\n选择 GPU 后按顺序运行全部单元；首次挂载 Drive 时完成授权。要求单 NVIDIA GPU、驱动≥580、计算能力≥7.5。沿用独立 CPython3.12.11 与固定 CUDA13.2 依赖，宿主 Python 可以不同。\n\n首轮 A100 实测推算，8次训练与评测约1小时，安装、模型准备及Drive保存另计，并非费用保证。保留16份最终权重约7.62GB，加日志/预测；建议确认Drive有至少10GB余量。每个完整世界保存并全量回读后才进入下一个。最终回读全部文件可能需要额外时间。\n\n这是探索性重复，用于估计独立世界间的变异，不能据8个世界直接声称总体方法有效或真实预训练污染成立。失败、零值和反向效应均保留；没有自动换种子、补抽世界、调学习率、挑选checkpoint、重试或续训。')]
    stages = [
        ('## 1. 挂载 Drive 并验证源码、配置和8个世界数据', BOOTSTRAP),
        ('## 2. 核对宿主平台、GPU 和驱动', SUPERVISOR),
        ('## 3. 建立固定训练环境\n\n不修改Colab宿主Python包。', 'UV_BOOTSTRAP_CODE = '+repr(UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(CREATE_TRAINING_ENV_CODE)+'\n'+INSTALL),
        ('## 4. 下载并校验冻结 Synth 底座', DOWNLOAD),
        ('## 5. 新的 B8 两步工程检查\n\n只用独立工程背景；失败即停止。', GATE),
        ('## 6. 按冻结顺序完成8个世界、统一汇总并保存\n\n此单元不可重跑。每臂训练硬上限1200秒，评测300秒。科学批次的进程/启动预算为10800秒，从本单元开始计时并包含阶段间耗时；Drive挂载I/O本身不能保证强制限时。到期不启动后续阶段，当前训练子进程受独立watchdog约束。安装、下载、工程门槛另计。\n\n各世界的评测只在C/E完整并通过核验后运行；所有8个世界完成后才生成批次统计。若中断，保留已完成世界与部分日志，不将它们报告成完整批次。', BATCH),
    ]
    for title, source in stages: cells += [md(title), code(source)]
    cells.append(md('只有最后出现 **Eight-world exploratory replication completed** 和 **fully read back**，才表示8个世界及最终备份完成。之后可断开并删除运行时。记下完成状态，再核验，无需再次手动下载已保存过的权重。'))
    for i, cell in enumerate(cells): cell['id'] = 'pea-replication-' + str(i).zfill(2)
    return {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'name': NOTEBOOK_NAME, 'provenance': []},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
        'nbformat': 4, 'nbformat_minor': 5}


def validate_archive(archive, expected):
    ns = {'Path': Path, 'PurePosixPath': PurePosixPath, 'stat': stat, 'sha': sha}
    node = next(n for n in ast.parse(BOOTSTRAP).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_archive')
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<replication-archive-validator>', 'exec'), ns)
    ns['validate_archive'](archive, expected)


def mirror_self_test():
    import os
    from datetime import datetime, timezone
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        evidence = base/'evidence'; evidence.mkdir()
        startup = base/'gate'; startup.mkdir()
        scientific = base/'science'; scientific.mkdir()
        remote = base/'remote'; remote.mkdir()
        def atomic_bytes(path, payload):
            path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name+'.tmp'); tmp.write_bytes(payload); tmp.replace(path)
        ns = dict(Path=Path, PurePosixPath=PurePosixPath, hashlib=hashlib, json=json, datetime=datetime, timezone=timezone,
            EVIDENCE=evidence, STARTUP=startup, SCIENTIFIC=scientific, REMOTE_RUN=remote, RUN_ID='fixture',
            SCIENTIFIC_STARTED=False, atomic_bytes=atomic_bytes)
        exec(compile(MIRROR, '<shipped-eight-world-mirror>', 'exec'), ns)
        (evidence/'log.txt').write_text('start')
        pending = scientific/'world_01/arms/E/final_model.tmp'; pending.mkdir(parents=True)
        (pending/'model.safetensors').write_bytes(b'uncommitted')
        receipt = ns['mirror_evidence'](force_verify=True)
        assert len(receipt['files']) == 1 and not receipt['final_full_readback_passed']
        assert receipt['completed_worlds'] == []
        def finish_world(key):
            for arm in ['C', 'E']:
                folder = scientific/key/'arms'/arm/'final_model'; folder.mkdir(parents=True, exist_ok=True)
                (folder/'model.safetensors').write_bytes((key+arm).encode()*1024)
            (scientific/key/'result.json').write_text(json.dumps(dict(status='passed', world_id='replication_v01_'+key,
                actual_optimizer_updates_per_arm={'C':96,'E':96}, independent_worlds=1, development_only=True,
                effect_metrics_computed=True, model_predictions_saved=True, final_model_weights_saved=True)))
        finish_world('world_01')
        receipt = ns['mirror_evidence'](force_verify=True, verify_world='world_01')
        assert receipt['world_full_readback_passed'] == ['world_01'] and not receipt['final_full_readback_passed']
        target = remote/'scientific/world_01/arms/C/final_model/model.safetensors'
        initial = target.stat().st_mtime_ns
        ns['mirror_evidence']()
        assert target.stat().st_mtime_ns == initial
        for key in EXPECTED_WORLD_KEYS[1:]:
            finish_world(key)
            receipt = ns['mirror_evidence'](force_verify=True, verify_world=key)
            assert key in receipt['world_full_readback_passed'] and not receipt['final_full_readback_passed']
        (scientific/'batch_result.json').write_text(json.dumps(dict(status='passed', world_count=8, completed_worlds=7,
            development_only=True, independent_confirmation=False)))
        assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        (scientific/'batch_result.json').write_text(json.dumps(dict(status='passed', world_count=8, completed_worlds=8,
            development_only=True, independent_confirmation=False)))
        assert not ns['mirror_evidence'](force_verify=True, verify_world='world_08')['final_full_readback_passed']
        assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        (evidence/'replication_progress.json').write_text(json.dumps(dict(status='passed',run_id='fixture',
            current_stage='final_readback',completed_worlds=EXPECTED_WORLD_KEYS)))
        receipt = ns['mirror_evidence'](force_verify=True)
        assert receipt['final_full_readback_passed'] and len(receipt['world_full_readback_passed']) == 8
        # Cached earlier world files must be rehashed during the final all-world check.
        stat_before = target.stat(); data = bytearray(target.read_bytes()); data[0] ^= 1; target.write_bytes(data)
        os.utime(target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
        try: ns['mirror_evidence'](force_verify=True)
        except RuntimeError: pass
        else: raise AssertionError('Cached earlier world corruption escaped final readback')
        target.write_bytes((scientific/'world_01/arms/C/final_model/model.safetensors').read_bytes())
        missing = scientific/'world_08/arms/E/final_model/model.safetensors'; missing.unlink()
        assert not ns['mirror_evidence'](force_verify=True)['final_full_readback_passed']
        link = evidence/'unexpected'; link.symlink_to(target)
        try: ns['mirror_evidence']()
        except RuntimeError: pass
        else: raise AssertionError('Evidence symlink was accepted')
    return {'streaming_batch_mirror_cases_passed': 10, 'all_world_final_rehash_required': True,
            'partial_batch_not_completed': True, 'immutable_weights_cached': True}


def orchestration_self_test():
    """Execute the shipped orchestration with fake process results, never models."""
    import shutil, time
    from types import SimpleNamespace
    functions = [n for n in ast.parse(BATCH).body if isinstance(n, ast.FunctionDef)]
    batch = json.loads((ROOT/CONFIG).read_text())
    cases = ['complete', 'train_failure', 'partial_arm', 'partial_pair', 'wrong_world', 'backup_failure', 'aggregate_failure']
    for case in cases:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); project = base/'source'; project.mkdir()
            evidence = base/'evidence'; evidence.mkdir()
            science = project/'evidence/controlled_scientific/controlled_replication_v01_fixture'
            config_path = project/CONFIG; config_path.parent.mkdir(parents=True)
            config_path.write_bytes((ROOT/CONFIG).read_bytes())
            runner = project/'scripts/run_controlled_replication_world_v01.py'; runner.parent.mkdir()
            runner.write_text('fake runner fixture')
            worlds = {w['world_key']: w for w in batch['worlds']}
            for key, world in worlds.items():
                p = project/world['configuration']; p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({'world_id':world['world_id'], 'arm_order':world['arm_order'],
                    'model': {'expected_initial_state_sha256':'base'},
                    'limits': {'preflight_seconds':60,'train_seconds':1200,'evaluation_seconds':300}}))
            calls = []; mirrored = []; completed = []
            def stream_hash(path): return sha(Path(path).read_bytes())
            def write_json(path, payload):
                path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload))
            def fake_supervise(label, command, timeout_seconds, env=None, absolute_deadline=None):
                calls.append(label)
                assert absolute_deadline is not None and timeout_seconds <= 1200
                if label == 'aggregate_all_eight_worlds':
                    assert len(completed) == 8
                    if case == 'aggregate_failure': raise RuntimeError('Fixture aggregate failure')
                    write_json(science/'batch_result.json', dict(status='passed',world_count=8,completed_worlds=8,
                        development_only=True,independent_confirmation=False)); return
                output = Path(command[command.index('--output')+1]); key = output.name; world = worlds[key]
                stage = command[command.index('--stage')+1]
                result = dict(status='passed',world_id=world['world_id'],
                    config_sha256=stream_hash(project/world['configuration']),runner_sha256=stream_hash(runner))
                if stage == 'preflight': output.mkdir(parents=True, exist_ok=False); return
                if stage == 'train':
                    if case == 'train_failure': raise RuntimeError('Fixture training failure')
                    arm = command[command.index('--arm')+1]
                    result.update(arm=arm,actual_verified_optimizer_updates=96,actual_forward_calls=96,
                        actual_consumed_training_examples=768,base_all_state_unchanged=True,
                        base_initial_state_sha256='base',base_final_state_sha256='base',final_weights_serialization_verified=True)
                    if case == 'partial_arm': result['actual_verified_optimizer_updates']=95
                    if case == 'wrong_world': result['world_id']='other_world'
                    write_json(output/'arms'/arm/'result.json',result)
                else:
                    assert stage == 'evaluate'
                    result.update(actual_optimizer_updates_per_arm={'C':96,'E':95 if case=='partial_pair' else 96},
                        development_only=True,independent_worlds=1,effect_metrics_computed=True,
                        model_predictions_saved=True,final_model_weights_saved=True)
                    write_json(output/'result.json',result); completed.append(key)
            def fake_mirror(force_verify=False, verify_world=None):
                mirrored.append((force_verify,verify_world))
                if case == 'backup_failure': raise RuntimeError('Fixture Drive failure')
                return {'world_full_readback_passed':list(completed), 'files':{},
                    'final_full_readback_passed':len(completed)==8 and (science/'batch_result.json').exists()}
            ns = dict(PROJECT_ROOT=project, SCIENTIFIC=science, EVIDENCE=evidence, LOCAL_RUN=base,
                BATCH_CONFIG_PATH=config_path, RUNNER=runner, AGGREGATOR=project/'scripts/aggregate_controlled_replication_v01.py',
                PYTHON=Path('/fake/python'), STARTUP=base/'gate', REMOTE_RUN=base/'drive', RUN_ID='fixture', TRAIN_ENV={},
                SCIENTIFIC_STARTED=False, EXPECTED_WORLD_KEYS=EXPECTED_WORLD_KEYS, json=json, time=time,
                shutil=SimpleNamespace(disk_usage=lambda path:SimpleNamespace(free=64*1024**3)),
                stream_hash=stream_hash, write_json=write_json, supervise=fake_supervise,mirror_evidence=fake_mirror)
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<shipped-batch-orchestrator>','exec'),ns)
            try: ns['run_replication_batch']()
            except RuntimeError:
                if case == 'complete': raise
            else:
                if case != 'complete': raise AssertionError('Failure was not propagated: '+case)
            if case == 'complete':
                expected = []
                for index,key in enumerate(batch['world_order']):
                    prefix='world_'+str(index+1).zfill(2)+'_'+key
                    expected += [prefix+'_preflight']+[prefix+'_train_'+a for a in worlds[key]['arm_order']]+[prefix+'_evaluate']
                assert calls == expected+['aggregate_all_eight_worlds']
                assert len([x for x in mirrored if x[1] is not None])==24
                try: ns['run_replication_batch']()
                except RuntimeError: pass
                else: raise AssertionError('Completed batch could be replayed')
            elif case != 'aggregate_failure':
                assert all(not x.startswith('world_02_') for x in calls)
                assert 'aggregate_all_eight_worlds' not in calls
            progress=json.loads((evidence/'replication_progress.json').read_text())
            assert progress['status']==('passed' if case=='complete' else 'failed')
    return {'shipped_orchestration_cases_passed': len(cases)+1, 'fixed_world_and_balanced_arm_order_exercised': True,
            'failed_pair_or_backup_blocks_next_world': True, 'completed_batch_replay_rejected': True}


def batch_deadline_self_test():
    import os, signal, subprocess, threading, time, sys
    from datetime import datetime, timezone
    fn = next(n for n in ast.parse(SUPERVISOR).body if isinstance(n, ast.FunctionDef) and n.name=='supervise')
    with tempfile.TemporaryDirectory() as directory:
        base=Path(directory); evidence=base/'evidence'; evidence.mkdir()
        ns=dict(EVIDENCE=evidence,PROJECT_ROOT=base,datetime=datetime,timezone=timezone,time=time,
            subprocess=subprocess,os=os,signal=signal,threading=threading,
            write_json=lambda path,value:path.write_text(json.dumps(value)),mirror_evidence=lambda:None)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<shipped-batch-deadline-supervisor>','exec'),ns)
        marker=base/'should_not_exist'
        try: ns['supervise']('expired',[sys.executable,'-c','from pathlib import Path; Path('+repr(str(marker))+').touch()'],
                            5,absolute_deadline=time.monotonic()-1)
        except TimeoutError: pass
        else: raise AssertionError('Expired batch launched a new process')
        assert not marker.exists()
        try: ns['supervise']('clamped',[sys.executable,'-c','import time; time.sleep(20)'],5,
                            absolute_deadline=time.monotonic()+0.2)
        except TimeoutError: pass
        else: raise AssertionError('Batch deadline did not clamp subprocess')
        record=json.loads((evidence/'clamped_process.json').read_text())
        assert record['effective_timeout_seconds']<=0.2 and record['independent_deadline_fired']
    return {'batch_deadline_real_subprocess_cases_passed':2,'no_model_or_cuda_execution':True}


def self_test():
    import contextlib
    old_bootstrap, old_supervisor = engineering.BOOTSTRAP, engineering.SUPERVISOR
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            engineering.BOOTSTRAP,engineering.SUPERVISOR=BOOTSTRAP,SUPERVISOR
            result=engineering.self_test()
        finally:
            engineering.BOOTSTRAP,engineering.SUPERVISOR=old_bootstrap,old_supervisor
        result.update(mirror_self_test()); result.update(orchestration_self_test()); result.update(batch_deadline_self_test())
    nb=make_notebook()
    assert all(c['execution_count'] is None and not c['outputs'] for c in nb['cells'] if c['cell_type']=='code')
    result['unexecuted_code_cells_parsed']=sum(c['cell_type']=='code' for c in nb['cells'])
    result['scientific_training_executed']=False
    return result


def source_paths(config):
    paths=set(config['frozen_source_files'])
    paths.update([CONFIG, 'protocol/CONTROLLED_REPLICATION_v01.md',
        'scripts/run_controlled_replication_world_v01.py','scripts/prepare_controlled_replication_v01.py',
        'scripts/test_controlled_replication_v01.py','scripts/aggregate_controlled_replication_v01.py',
        'scripts/test_replication_aggregate_v01.py',
        'scripts/build_replication_colab_bundle_v01.py','scripts/build_scientific_colab_bundle_v01.py',
        'scripts/build_controlled_colab_bundle_v02.py'])
    for world in config['worlds']:
        paths.add(world['configuration'])
        c=json.loads((ROOT/world['configuration']).read_text())
        paths.update(c['frozen_files'])
        for relative, expected in c['frozen_files'].items():
            payload=(ROOT/relative).read_bytes()
            if {'sha256':sha(payload),'bytes':len(payload)}!=expected:
                raise RuntimeError('World frozen dependency differs: '+relative)
        for name in ['manifest.json','schedule.json','train_C.npz','train_E.npz','evaluation.npz']:
            paths.add(world['dataset_dir']+'/'+name)
    for relative,expected in config['frozen_source_files'].items():
        payload=(ROOT/relative).read_bytes()
        if {'sha256':sha(payload),'bytes':len(payload)}!=expected:
            raise RuntimeError('Batch frozen dependency differs: '+relative)
    return sorted(paths)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--test-only',action='store_true')
    ap.add_argument('--replace-development-build',action='store_true',help='Only replace unpublished replication artifacts.')
    args=ap.parse_args(); verification=self_test() if args.self_test or args.test_only else None
    if args.test_only:
        print(json.dumps(verification,indent=2));return
    config=json.loads((ROOT/CONFIG).read_text())
    notebook_bytes=(json.dumps(make_notebook(),ensure_ascii=False,indent=2)+'\n').encode()
    contents={}; records={}
    for relative in source_paths(config):
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Missing/nonregular source: '+relative)
        payload=path.read_bytes()
        if relative.endswith('.py'):compile(payload,relative,'exec')
        records[relative]={'sha256':sha(payload),'bytes':len(payload)};contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(records,sort_keys=True,indent=2)+'\n').encode()
    expected={name:{'sha256':sha(payload),'bytes':len(payload)} for name,payload in contents.items()}
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(contents.items()):
            item=zipfile.ZipInfo(name,date_time=(2026,11,5,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=(stat.S_IFREG|0o644)<<16;archive.writestr(item,payload)
    zip_bytes=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:validate_archive(archive,expected)
    instructions=('受控曝光8世界探索性重复\n\n打开05_colab_controlled_replication_v01.ipynb，选择GPU并按顺序运行全部单元。\n'
        '固定8个新世界、各一对C/E、各96步；保持四类序列、剂量和优化器。\n'
        '按首轮A100实测推算训练与评测约1小时，安装/下载/Drive保存另计。\n'
        '16份最终权重约7.62GB，建议Drive至少10GB余量，本地至少12GiB。\n'
        '保持固定CPython3.12.11及CUDA13.2依赖，要求驱动>=580、计算能力>=7.5。\n'
        '每完整世界保存/回读后才继续；任一训练、完整性或备份失败即停止，无重试、续训或替换种子。\n'
        '每臂1200秒、评测300秒；科学进程/启动预算10800秒，Drive I/O本身不保证强制限时。\n'
        '原开发世界不纳入统计，8世界为探索性重复，未作功效保证或确认性结论。\n'
        '最终显示Eight-world exploratory replication completed及fully read back后才可删除运行时。\n').encode()
    manifest={'schema_version':1,'purpose':'Frozen eight-world exploratory C/E replication with per-world Drive verification',
        'cuda_executed':False,'colab_executed':False,'scientific_training_executed':False,'development_only':True,
        'independent_confirmation':False,'world_count':8,'original_pilot_included':False,
        'python_bootstrap':{'uv':'0.11.8','training_python':'3.12.11','reviewed_source':'scripts/build_controlled_colab_bundle_v02.py'},
        'bundle':{'file':ZIP_NAME,'sha256':sha(zip_bytes),'bytes':len(zip_bytes)},
        'notebook':{'file':NOTEBOOK_NAME,'sha256':sha(notebook_bytes),'bytes':len(notebook_bytes)},
        'instructions':{'file':INSTRUCTIONS_NAME,'sha256':sha(instructions),'bytes':len(instructions)},
        'source_files':records,'zip_entries':expected,'verification':verification,
        'drive_folder_id':'1V31eXI4bDytdE0eaBaUfS0YpadrTiRpQ','drive_path':'MyDrive/Pretraining_Exposure_Audit',
        'batch_config':{'file':CONFIG,**records[CONFIG]},'limits':config['limits'],
        'world_order':config['world_order'],'worlds':config['worlds'],'final_model_weights_saved':True,'resume_supported':False}
    outputs={ROOT/'dist'/ZIP_NAME:zip_bytes,ROOT/'notebooks'/NOTEBOOK_NAME:notebook_bytes,
        ROOT/'dist'/INSTRUCTIONS_NAME:instructions,ROOT/'dist'/MANIFEST_NAME:(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    for path,payload in outputs.items():
        if path.exists() and path.read_bytes()!=payload and not args.replace_development_build:
            raise RuntimeError('Refusing to replace existing delivery artifact: '+str(path))
    for path,payload in outputs.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    report={'status':'passed_local_package_checks_not_gpu_execution','source_file_count':len(records),
        'zip_entry_count':len(expected),'verification':verification,'bundle':manifest['bundle'],'notebook':manifest['notebook'],
        'scientific_training_executed':False,'artifact_sha256':{str(p.relative_to(ROOT)):sha(b) for p,b in outputs.items()}}
    (ROOT/'evidence/REPLICATION_PACKAGE_VERIFICATION_v01.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
