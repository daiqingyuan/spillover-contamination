# Public copy (2026-12-23); the original, SHA-256 05f765b94341de80c75008e420762872136507386222c97c3d549109b4279ea3, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build an allowlisted Drive/Colab CUDA startup package; never execute training."""
from pathlib import Path, PurePosixPath
import argparse
import ast
import hashlib
import io
import json
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'Pretraining_Exposure_Audit/'
ZIP_NAME = 'pretraining_exposure_controlled_startup_v02.zip'
MANIFEST_NAME = 'controlled_colab_bundle_manifest_v02.json'
NOTEBOOK_NAME = '03_colab_controlled_startup_v02.ipynb'
FILES = [
    'scripts/controlled_training_cuda_runtime.py',
    'scripts/smoke_controlled_training_cuda.py',
    'scripts/test_controlled_cuda_runtime.py',
    'scripts/prepare_controlled_exposure.py',
    'scripts/controlled_exposure_scoring.py',
    'scripts/test_controlled_exposure.py',
    'protocol/controlled_exposure_config_v0.1.json',
    'protocol/CONTROLLED_EXPOSURE_PILOT_v0.1.md',
    'protocol/COLAB_CONTROLLED_STARTUP_v02.md',
    'data/controlled/development_v01/manifest.json',
    'data/controlled/development_v01/schedule.json',
    'data/controlled/development_v01/train_C.npz',
    'data/controlled/development_v01/train_E.npz',
    'data/controlled/development_v01/evaluation.npz',
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


BOOTSTRAP = r'''from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from google.colab import drive
import hashlib, json, os, platform, re, shutil, signal, stat, subprocess, sys, threading, time, zipfile

if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
else:
    print('Reusing the existing authorized Drive mount.')
DRIVE_PROJECT = Path('/content/drive/MyDrive/Pretraining_Exposure_Audit')
ZIP_NAME = 'pretraining_exposure_controlled_startup_v02.zip'
MANIFEST_NAME = 'controlled_colab_bundle_manifest_v02.json'
if not DRIVE_PROJECT.is_dir():
    raise RuntimeError('Project Drive folder is missing. Mount the same account used for the uploaded package.')
manifest = json.loads((DRIVE_PROJECT / MANIFEST_NAME).read_text())
zip_bytes = (DRIVE_PROJECT / ZIP_NAME).read_bytes()
def sha(data): return hashlib.sha256(data).hexdigest()
if manifest['bundle']['file'] != ZIP_NAME or len(zip_bytes) != manifest['bundle']['bytes'] or sha(zip_bytes) != manifest['bundle']['sha256']:
    raise RuntimeError('Drive ZIP differs from the uploaded manifest; do not execute it.')
RUN_ID = datetime.now(timezone.utc).strftime('cuda_startup_v02_%Y%m%dT%H%M%S_%fZ')
LOCAL_RUN = Path('/content/pea_controlled_runs') / RUN_ID
LOCAL_RUN.mkdir(parents=True, exist_ok=False)
EVIDENCE = LOCAL_RUN / 'evidence'
EVIDENCE.mkdir()
REMOTE_RUN = DRIVE_PROJECT / 'runs' / RUN_ID
REMOTE_RUN.mkdir(parents=True, exist_ok=False)
EXTRACT_ROOT = LOCAL_RUN / 'source'
EXTRACT_ROOT.mkdir()
PROJECT_ROOT = EXTRACT_ROOT / 'Pretraining_Exposure_Audit'
STARTUP = PROJECT_ROOT / 'evidence/controlled_startup' / RUN_ID

def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)

def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())

def mirror_evidence():
    # Only evidence folders are copied. The venv, model cache and research data are excluded.
    if STARTUP.exists():
        for path in sorted(STARTUP.rglob('*')):
            if path.name.endswith('.tmp'): continue
            if path.is_symlink(): raise RuntimeError('Unexpected evidence symlink')
            if path.is_file():
                payload = path.read_bytes()
                if len(payload) > 64 * 1024 * 1024:
                    raise RuntimeError('Unexpected oversized startup evidence; stop before copying model weights')
                atomic_bytes(EVIDENCE / 'startup' / path.relative_to(STARTUP), payload)
    hashes = {}
    for path in sorted(EVIDENCE.rglob('*')):
        if path.name.endswith('.tmp'): continue
        if path.is_symlink(): raise RuntimeError('Unexpected evidence symlink')
        if path.is_file():
            relative = path.relative_to(EVIDENCE).as_posix()
            payload = path.read_bytes()
            destination = REMOTE_RUN / relative
            atomic_bytes(destination, payload)
            actual = destination.read_bytes()
            if len(actual) != len(payload) or sha(actual) != sha(payload):
                raise RuntimeError('Drive readback mismatch: ' + relative)
            hashes[relative] = {'sha256': sha(payload), 'bytes': len(payload)}
    receipt = {'run_id': RUN_ID, 'copied_utc': datetime.now(timezone.utc).isoformat(),
               'files': hashes, 'scientific_C_E_experiment': False, 'copy_readback_passed': True}
    payload = (json.dumps(receipt, indent=2) + '\n').encode()
    atomic_bytes(REMOTE_RUN / 'backup_manifest.json', payload)
    if (REMOTE_RUN / 'backup_manifest.json').read_bytes() != payload:
        raise RuntimeError('Drive backup receipt readback failed')
    return receipt

def validate_archive(archive, expected):
    entries = archive.infolist()
    names = [x.filename for x in entries]
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise RuntimeError('ZIP entries are duplicated, missing, or not allowlisted')
    if sum(x.file_size for x in entries) > 16 * 1024 * 1024:
        raise RuntimeError('Unexpected package size')
    for item in entries:
        path = PurePosixPath(item.filename)
        if path.is_absolute() or '..' in path.parts or '\\' in item.filename or not item.filename.startswith('Pretraining_Exposure_Audit/'):
            raise RuntimeError('Unsafe ZIP path: ' + item.filename)
        if stat.S_ISLNK(item.external_attr >> 16) or item.is_dir():
            raise RuntimeError('Only regular allowlisted ZIP files are accepted')
        payload = archive.read(item)
        if len(payload) != expected[item.filename]['bytes'] or sha(payload) != expected[item.filename]['sha256']:
            raise RuntimeError('ZIP entry checksum mismatch: ' + item.filename)

import io
with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
    validate_archive(archive, manifest['zip_entries'])
    archive.extractall(EXTRACT_ROOT)
source_manifest = json.loads((PROJECT_ROOT / 'SOURCE_CHECKSUMS.json').read_text())
if source_manifest != manifest['source_files']:
    raise RuntimeError('Internal and external source manifests disagree')
for relative, record in source_manifest.items():
    payload = (PROJECT_ROOT / relative).read_bytes()
    if sha(payload) != record['sha256'] or len(payload) != record['bytes']:
        raise RuntimeError('Extracted source checksum mismatch: ' + relative)
write_json(EVIDENCE / 'package_receipt.json', {'zip': manifest['bundle'], 'source_files': source_manifest,
           'run_id': RUN_ID, 'scope': 'Two engineering updates only; scientific data present but not opened by startup',
           'scientific_C_E_experiment': False, 'cuda_execution_verified': False})
mirror_evidence()
print('Verified package:', manifest['bundle']['sha256'])
print('Evidence will persist to:', REMOTE_RUN)
'''

SUPERVISOR = r'''def supervise(label, command, timeout_seconds, env=None):
    """Persist success/failure/timeout evidence inside this cell; kill the whole child process group."""
    log_path = EVIDENCE / (label + '.log')
    record_path = EVIDENCE / (label + '_process.json')
    if log_path.exists() or record_path.exists():
        raise RuntimeError('This stage already ran. Create a new RUN_ID instead of overwriting evidence.')
    record = {'label': label, 'command': command, 'timeout_seconds': timeout_seconds,
              'status': 'starting', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'scientific_C_E_experiment': False}
    write_json(record_path, record)
    mirror_evidence()
    process = None
    watchdog = None
    process_lock = threading.Lock()
    deadline_fired = threading.Event()
    failure = None
    started = time.monotonic()
    next_mirror = started
    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       text=True, env=env, start_new_session=True)
            # The independent watchdog never reads or writes Drive. Its process lock
            # prevents concurrent reaping from turning killpg into a reused-PID race.
            def enforce_deadline():
                with process_lock:
                    if process.poll() is None:
                        deadline_fired.set()
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
            watchdog = threading.Timer(timeout_seconds, enforce_deadline)
            watchdog.daemon = True
            watchdog.start()
            record.update(status='running', pid=process.pid)
            write_json(record_path, record)
            while True:
                with process_lock:
                    returncode = process.poll()
                if returncode is not None: break
                elapsed = time.monotonic() - started
                if deadline_fired.is_set():
                    raise TimeoutError(label + ' exceeded independent process deadline')
                if time.monotonic() >= next_mirror:
                    log.flush()
                    record['elapsed_seconds'] = elapsed
                    write_json(record_path, record)
                    mirror_evidence()
                    next_mirror = time.monotonic() + 15
                time.sleep(0.5)
            record['returncode'] = process.returncode
            if deadline_fired.is_set():
                raise TimeoutError(label + ' exceeded independent process deadline')
            if process.returncode:
                raise RuntimeError(label + ' failed with return code ' + str(process.returncode))
            record['status'] = 'process_completed'
    except BaseException as exc:
        failure = exc
        record.update(status='failed', error_type=type(exc).__name__, error_message=str(exc))
        if process is not None:
            with process_lock:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                record['returncode'] = process.returncode
    finally:
        if watchdog is not None:
            watchdog.cancel()
            watchdog.join(timeout=15)
        record['independent_deadline_fired'] = deadline_fired.is_set()
        record['elapsed_seconds'] = time.monotonic() - started
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(record_path, record)
        try:
            mirror_evidence()
        except BaseException as backup_error:
            write_json(EVIDENCE / (label + '_backup_failure.json'),
                       {'error_type': type(backup_error).__name__, 'error_message': str(backup_error),
                        'local_evidence': str(EVIDENCE), 'remote_durability': 'unconfirmed'})
            if failure is None: failure = backup_error
    if failure is not None:
        if log_path.exists(): print(log_path.read_text(errors='replace')[-6000:])
        print('Local evidence:', EVIDENCE)
        raise failure
    return record

def validate_host(implementation, version, system, machine):
    if implementation != 'CPython' or tuple(version) < (3, 11) or system != 'Linux' or machine != 'x86_64':
        raise RuntimeError('Notebook host requires CPython >=3.11 on Linux x86_64; training uses a separate pinned CPython 3.12.11.')

# Fail before downloading packages when the runtime is clearly incompatible.
preflight = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(),
             'python_implementation': platform.python_implementation(), 'training_python_expected': '3.12.11',
             'host_python_is_not_training_python': True, 'cuda_runtime_executed': False, 'training_started': False}
try:
    validate_host(platform.python_implementation(), sys.version_info[:2], platform.system(), platform.machine())
    driver = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,compute_cap', '--format=csv,noheader'],
                            text=True, capture_output=True, timeout=15)
    preflight['nvidia_smi'] = driver.stdout
    preflight['nvidia_smi_stderr'] = driver.stderr
    if driver.returncode: raise RuntimeError('nvidia-smi failed; select a GPU runtime.')
    rows = [r.strip() for r in driver.stdout.splitlines() if r.strip()]
    if len(rows) != 1: raise RuntimeError('Exactly one visible NVIDIA GPU is required.')
    gpu_name, driver_version, compute_cap = [x.strip() for x in rows[0].split(',')]
    if int(driver_version.split('.')[0]) < 580 or tuple(map(int, compute_cap.split('.'))) < (7, 5):
        raise RuntimeError('Pinned CUDA 13.2 requires driver >=580 and GPU capability >=7.5; this Colab runtime does not qualify.')
    preflight.update(status='passed_static_gate', gpu=gpu_name, driver=driver_version, compute_capability=compute_cap)
except BaseException as exc:
    preflight.update(status='failed', error_type=type(exc).__name__, error_message=str(exc))
    raise
finally:
    write_json(EVIDENCE / 'preinstall_environment.json', preflight)
    mirror_evidence()
print(json.dumps(preflight, indent=2))
'''

UV_BOOTSTRAP_CODE = r'''import hashlib, json, os, subprocess, sys, tarfile, urllib.request
from pathlib import Path, PurePosixPath

UV_URL = 'https://github.com/astral-sh/uv/releases/download/0.11.8/uv-x86_64-unknown-linux-gnu.tar.gz'
UV_SHA = '56dd1b66701ecb62fe896abb919444e4b83c5e8645cca953e6ddd496ff8a0feb'
UV_SIZE = 24147124

def verify_uv_archive(path):
    payload = Path(path).read_bytes()
    if len(payload) != UV_SIZE or hashlib.sha256(payload).hexdigest() != UV_SHA:
        raise RuntimeError('Pinned uv archive size or SHA256 mismatch; executable was not extracted')

if __name__ == '__main__':
    tools_dir = Path(sys.argv[1]).resolve()
    tools_dir.mkdir(parents=True, exist_ok=False)
    archive_path = tools_dir / 'uv-0.11.8-linux-x86_64.tar.gz'
    with urllib.request.urlopen(UV_URL, timeout=60) as response, archive_path.open('xb') as stream:
        count = 0
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > UV_SIZE: raise RuntimeError('uv archive exceeds pinned size')
            stream.write(block)
    verify_uv_archive(archive_path)
    with tarfile.open(archive_path, mode='r:gz') as archive:
        matches = [m for m in archive.getmembers() if PurePosixPath(m.name).parts == ('uv-x86_64-unknown-linux-gnu', 'uv')]
        if len(matches) != 1 or not matches[0].isfile():
            raise RuntimeError('Pinned uv archive has an unexpected executable member')
        member_stream = archive.extractfile(matches[0])
        if member_stream is None: raise RuntimeError('uv executable cannot be read')
        executable = tools_dir / 'uv'
        with executable.open('xb') as target: target.write(member_stream.read())
    executable.chmod(0o755)
    reported = subprocess.check_output([str(executable), '--version'], text=True, timeout=15).strip()
    if reported.split()[:2] != ['uv', '0.11.8']: raise RuntimeError('Unexpected uv executable version')
    print(json.dumps({'uv_version': reported, 'url': UV_URL, 'archive_bytes': UV_SIZE,
        'archive_sha256': UV_SHA, 'executable_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
        'host_python': sys.version, 'training_started': False}, indent=2))
'''

CREATE_TRAINING_ENV_CODE = r'''import hashlib, json, platform, subprocess, sys
from pathlib import Path

PYTHON_REQUEST = 'cpython-3.12.11-linux-x86_64-gnu'
PYTHON_ARCHIVE_SHA = 'f98121eb1fb2b05a25c1f3d2fe7cf08c3a2468c350785df3d84c2516e7280d3f'

def validate_training_python(info):
    if info['implementation'] != 'CPython' or tuple(info['version']) != (3, 12, 11):
        raise RuntimeError('Training interpreter must be exactly CPython 3.12.11')

if __name__ == '__main__':
    uv, managed_root, venv, evidence = map(Path, sys.argv[1:])
    managed_root = managed_root.resolve()
    found = subprocess.check_output([str(uv), '--no-config', 'python', 'find', '--managed-python',
        '--no-python-downloads', PYTHON_REQUEST], text=True, timeout=30).strip()
    interpreter = Path(found).resolve()
    if not interpreter.is_relative_to(managed_root) or not interpreter.is_file():
        raise RuntimeError('Resolved training interpreter is outside this run managed-Python directory')
    probe = "import json,platform,sys; print(json.dumps({'implementation':platform.python_implementation(),'version':list(sys.version_info[:3]),'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix}))"
    base_info = json.loads(subprocess.check_output([str(interpreter), '-I', '-c', probe], text=True, timeout=30))
    validate_training_python(base_info)
    if venv.exists(): raise RuntimeError('Refusing to reuse an existing training venv')
    subprocess.run([str(interpreter), '-I', '-m', 'venv', str(venv)], check=True, timeout=120)
    venv_info = json.loads(subprocess.check_output([str(venv / 'bin/python'), '-I', '-c', probe], text=True, timeout=30))
    validate_training_python(venv_info)
    if Path(venv_info['prefix']).resolve() != venv.resolve() or venv_info['prefix'] == venv_info['base_prefix']:
        raise RuntimeError('Training interpreter did not enter the isolated venv')
    if 'include-system-site-packages = false' not in (venv / 'pyvenv.cfg').read_text():
        raise RuntimeError('Training venv is unexpectedly sharing host packages')
    record = {'host_python': sys.version, 'managed_python_request': PYTHON_REQUEST,
        'managed_python_archive_sha256_expected': PYTHON_ARCHIVE_SHA,
        'managed_python_archive_hash_verification': 'Enforced by SHA-pinned uv 0.11.8 built-in download metadata',
        'base_interpreter': base_info, 'venv_interpreter': venv_info,
        'interpreter_sha256': hashlib.sha256(interpreter.read_bytes()).hexdigest(),
        'training_started': False}
    destination = evidence / 'training_python.json'
    destination.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
'''

INSTALL = r'''VENV = LOCAL_RUN / 'venv'
PYTHON = VENV / 'bin/python'
CACHE = LOCAL_RUN / 'hf_cache'
TOOLS_DIR = LOCAL_RUN / 'bootstrap_tools'
UV = TOOLS_DIR / 'uv'
MANAGED_PYTHON = LOCAL_RUN / 'managed_python'
ENV = dict(os.environ)
# Keep credentials and unrelated package paths out of the isolated child environment.
for name in ['PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
             'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']:
    ENV.pop(name, None)
# Remove all inherited uv options, including Python download metadata/mirror overrides.
for name in list(ENV):
    if name.startswith('UV_'): ENV.pop(name)
ENV.update(HF_HOME=str(CACHE), HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
           CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
           UV_PYTHON_INSTALL_DIR=str(MANAGED_PYTHON), UV_CACHE_DIR=str(LOCAL_RUN / 'uv_cache'), UV_NO_CONFIG='1')
supervise('00a_bootstrap_uv', [sys.executable, '-I', '-c', UV_BOOTSTRAP_CODE, str(TOOLS_DIR)], 300, ENV)
supervise('00b_install_python312', [str(UV), '--no-config', 'python', 'install', '--no-bin', '--no-registry',
          'cpython-3.12.11-linux-x86_64-gnu'], 600, ENV)
supervise('01_create_venv', [sys.executable, '-I', '-c', CREATE_TRAINING_ENV_CODE,
          str(UV), str(MANAGED_PYTHON), str(VENV), str(EVIDENCE)], 180, ENV)
TORCH_PIN = 'torch==2.15.0+cu132'
TORCH_SHA = '84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96'
supervise('02_install_torch', [str(PYTHON), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
          '--index-url', 'https://download.pytorch.org/whl/cu132', '--report', str(EVIDENCE / 'torch_install_report.json'), TORCH_PIN], 1800, ENV)
install_report = json.loads((EVIDENCE / 'torch_install_report.json').read_text())
torch_records = [r for r in install_report['install'] if r['metadata']['name'].lower() == 'torch']
if len(torch_records) != 1 or torch_records[0]['download_info']['archive_info']['hashes']['sha256'] != TORCH_SHA:
    write_json(EVIDENCE / 'torch_wheel_failure.json', {'status': 'unexpected_wheel', 'training_started': False})
    mirror_evidence()
    raise RuntimeError('Installed torch wheel differs from reviewed cp312 Linux CUDA wheel.')
PACKAGES = ['chronos-forecasting==2.3.2', 'transformers==5.22.1', 'accelerate==1.15.0',
            'numpy==2.5.4', 'pandas==3.1.0', 'einops==0.8.2', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']
constraint = EVIDENCE / 'torch_constraint.txt'
constraint.write_text(TORCH_PIN + '\n')
supervise('03_install_packages', [str(PYTHON), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
          '--index-url', 'https://pypi.org/simple', '--constraint', str(constraint), '--report', str(EVIDENCE / 'packages_install_report.json')] + PACKAGES, 1800, ENV)
supervise('04_pip_check', [str(PYTHON), '-m', 'pip', 'check'], 120, ENV)
supervise('05_pip_freeze', [str(PYTHON), '-m', 'pip', 'freeze', '--all'], 120, ENV)
CUDA_CHECK = """import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path('scripts').resolve()))
from controlled_training_cuda_runtime import verify_source_pins
versions = verify_source_pins()
assert torch.version.cuda == '13.2' and torch.cuda.is_available(), 'CUDA 13.2 device unavailable'
assert torch.cuda.device_count() == 1
x = torch.arange(64, device='cuda', dtype=torch.float32).reshape(8,8)
y = x @ x.T
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print(json.dumps({'versions': versions, 'cuda_build': torch.version.cuda,
 'device': torch.cuda.get_device_name(0), 'capability': torch.cuda.get_device_capability(0),
 'arch_list': torch.cuda.get_arch_list(), 'fp32_matmul_finite': True,
 'training_started': False}, indent=2))
"""
supervise('06_cuda_environment_check', [str(PYTHON), '-c', CUDA_CHECK], 120, ENV)
print('Isolated CUDA dependency check completed. Model training has not started.')
'''

DOWNLOAD = r'''DOWNLOAD_CODE = """import hashlib, json
from pathlib import Path
from huggingface_hub import hf_hub_download
repo = 'autogluon/chronos-2-synth'
revision = '3607918a9fd027d5c465d8213e46b98e2c041cea'
expected = {
 'config.json': (971, '01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37'),
 'model.safetensors': (475963368, '920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e')}
records = {}
for name, (size, digest) in expected.items():
 path = Path(hf_hub_download(repo, name, revision=revision, token=False))
 h = hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
 if path.stat().st_size != size or h.hexdigest() != digest: raise RuntimeError('Model hash mismatch: '+name)
 records[name] = {'bytes': size, 'sha256': digest}
print(json.dumps({'model': repo, 'revision': revision, 'files': records, 'training_started': False}, indent=2))
"""
supervise('07_download_pinned_model', [str(PYTHON), '-c', DOWNLOAD_CODE], 900, ENV)
print('Fixed model files downloaded and checked. No training or research scoring has run.')
'''

TRAIN = r'''TRAIN_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
command = [str(PYTHON), str(PROJECT_ROOT / 'scripts/smoke_controlled_training_cuda.py'),
           '--device', 'cuda', '--steps', '2', '--batch-size', '2', '--output', str(STARTUP)]
# The supervisor backs up logs on success, error, interrupt, and the 300-second hard deadline.
supervise('08_engineering_startup', command, 300, TRAIN_ENV)
try:
    result = json.loads((STARTUP / 'result.json').read_text())
    if not (result['status'] == 'passed' and result['actual_verified_optimizer_updates'] == 2
            and result['actual_forward_calls'] == 2 and result['actual_consumed_training_examples'] == 4
            and result['base_all_state_unchanged'] is True and result['scientific_C_E_experiment'] is False
            and result['evaluation_data_opened'] is False and result['study_dataset_opened'] is False
            and result['effect_metrics_computed'] is False):
        raise RuntimeError('Process exited successfully but startup evidence did not meet the engineering gate.')
    summary = {key: result[key] for key in ['status', 'actual_verified_optimizer_updates',
        'actual_forward_calls', 'actual_consumed_training_examples', 'base_all_state_unchanged',
        'elapsed_seconds_including_loading_and_audit', 'scientific_C_E_experiment']}
    summary['interpretation'] = 'Engineering startup only; no scientific exposure estimate or C/E training.'
    write_json(EVIDENCE / 'engineering_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
except BaseException as exc:
    write_json(EVIDENCE / 'startup_result_check_failure.json',
               {'error_type': type(exc).__name__, 'error_message': str(exc), 'scientific_C_E_experiment': False})
    raise
finally:
    receipt = mirror_evidence()
    print('Saved and read back', len(receipt['files']), 'evidence files at', REMOTE_RUN)
'''


def make_notebook():
    def md(source): return {'cell_type':'markdown','metadata':{},'source':source.splitlines(keepends=True)}
    def code(source):
        ast.parse(source)
        return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[], 'source':source.splitlines(keepends=True)}
    cells = [
      md('# 受控曝光审计：Colab CUDA 两步工程启动\n\nv02修复宿主Python与训练Python的混淆；v01曾在Colab的Python3.13.16环境检查阶段停止，未训练。本v02尚未实机执行。选择 **GPU** 运行时后按顺序运行；首次挂载 Drive 时，在 Google 界面完成授权。只运行两步、batch size 2 的独立合成背景训练，不执行研究 C/E 对照或读取评测数据。已有 64 条开发序列随包留档，未用于本次训练。\n\n宿主支持 CPython ≥3.11（包括3.13）、Linux x86_64、单个 NVIDIA GPU（计算能力 ≥7.5）与驱动 ≥580。条件不足会先停止。用固定官方uv在本次目录安装CPython3.12.11，再创建隔离venv及固定CUDA13.2依赖，不修改 Colab 的原有 Python 包。下载量包含 PyTorch/CUDA 依赖和约 476 MB 模型；运行时间及可用性尚未实测。\n\n结果和失败日志每约15秒及阶段结束时复制到 Drive 的 `Pretraining_Exposure_Audit/runs/<run_id>` 并回读校验。若 Colab 整个虚拟机突然消失，最后一次备份之后的工作仍可能丢失；Drive 不可写时停止本次执行。不要在同一 run_id 重跑已执行阶段。'),
      md('## 1. 挂载 Drive、验证包并建立新运行目录\n\n同目录需要 ZIP 和 JSON manifest。初次授权后，此单元只校验文件，不安装依赖或训练。'), code(BOOTSTRAP),
      md('## 2. 检查宿主平台、GPU 与驱动\n\n宿主Python只用于编排，训练进程会固定为CPython3.12.11。通过静态门槛不等于CUDA训练成功，失败时保留记录。'), code(SUPERVISOR),
      md('## 3. 安装隔离环境并执行 CUDA 小运算\n\n先校验固定uv归档，安装受管CPython3.12.11并核对解释器与venv；随后安装已固定的CUDA13.2 wheel与应用依赖。不会修改Colab宿主Python或系统PATH。安装和下载各有独立超时；不计入训练耗时。'), code('UV_BOOTSTRAP_CODE = ' + repr(UV_BOOTSTRAP_CODE) + '\nCREATE_TRAINING_ENV_CODE = ' + repr(CREATE_TRAINING_ENV_CODE) + '\n' + INSTALL),
      md('## 4. 下载并校验固定 Synth 底座\n\n只下载指定 revision 的 config 与权重。训练阶段改成离线加载。'), code(DOWNLOAD),
      md('## 5. 执行两步真实训练并保存证据\n\n训练进程硬上限 300 秒；退出码成功还须检查更新次数、前向次数、底座不变与研究数据未打开。没有梯度累积、恢复、科学 C/E 实验或效果筛选。'), code(TRAIN),
      md('完成后只可报告“CUDA 两步工程启动通过/失败”。不能据此报告曝光效应、论文结论或正式实验 GPU 预算。下一步须先审查实际硬件、耗时、峰值显存、训练审计链，再固定科学实验配置。')]
    for index, cell in enumerate(cells): cell['id'] = 'pea-controlled-' + str(index).zfill(2)
    return {'cells':cells,'metadata':{'accelerator':'GPU','colab':{'name':NOTEBOOK_NAME,'provenance':[]},
            'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


def validate_archive(archive, expected):
    namespace = {'Path':Path, 'PurePosixPath':PurePosixPath, 'stat':stat, 'sha':sha}
    module = ast.parse(BOOTSTRAP)
    fn = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == 'validate_archive')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<notebook-archive-validator>', 'exec'), namespace)
    namespace['validate_archive'](archive, expected)


def self_test():
    # Exercise actual shipped guards: host 3.13 may orchestrate, but may not train.
    host_module = ast.parse(SUPERVISOR)
    host_fn = next(x for x in host_module.body if isinstance(x, ast.FunctionDef) and x.name == 'validate_host')
    guard_namespace = {}
    exec(compile(ast.Module(body=[host_fn], type_ignores=[]), '<host-guard>', 'exec'), guard_namespace)
    guard_namespace['validate_host']('CPython', (3, 13), 'Linux', 'x86_64')
    guard_namespace['validate_host']('CPython', (3, 12), 'Linux', 'x86_64')
    for args in [('CPython', (3, 10), 'Linux', 'x86_64'), ('CPython', (3, 13), 'Darwin', 'arm64')]:
        try: guard_namespace['validate_host'](*args)
        except RuntimeError: pass
        else: raise AssertionError('Unsupported notebook host accepted')
    env_module = ast.parse(CREATE_TRAINING_ENV_CODE)
    env_fn = next(x for x in env_module.body if isinstance(x, ast.FunctionDef) and x.name == 'validate_training_python')
    exec(compile(ast.Module(body=[env_fn], type_ignores=[]), '<training-python-guard>', 'exec'), guard_namespace)
    guard_namespace['validate_training_python']({'implementation':'CPython','version':[3,12,11]})
    for version in [[3,13,16], [3,12,10]]:
        try: guard_namespace['validate_training_python']({'implementation':'CPython','version':version})
        except RuntimeError: pass
        else: raise AssertionError('Unpinned training Python accepted')
    uv_module = ast.parse(UV_BOOTSTRAP_CODE)
    uv_fn = next(x for x in uv_module.body if isinstance(x, ast.FunctionDef) and x.name == 'verify_uv_archive')
    uv_namespace = {'Path':Path,'hashlib':hashlib,'UV_SIZE':3,'UV_SHA':sha(b'abc')}
    exec(compile(ast.Module(body=[uv_fn], type_ignores=[]), '<uv-archive-guard>', 'exec'), uv_namespace)
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / 'uv.tar.gz'
        archive.write_bytes(b'abc'); uv_namespace['verify_uv_archive'](archive)
        archive.write_bytes(b'abd')
        try: uv_namespace['verify_uv_archive'](archive)
        except RuntimeError: pass
        else: raise AssertionError('Wrong uv SHA accepted at matching byte count')
    # Exercise the exact validator shipped inside the notebook, including hostile paths.
    for kind in ['valid', 'traversal', 'backslash', 'duplicate', 'symlink', 'corrupt_hash', 'extra']:
        stream = io.BytesIO()
        name = PREFIX + 'ok.txt'
        if kind == 'traversal': name = PREFIX + '../outside.txt'
        if kind == 'backslash': name = PREFIX + 'dir\\outside.txt'
        with zipfile.ZipFile(stream, 'w') as archive:
            item = zipfile.ZipInfo(name)
            item.external_attr = (stat.S_IFLNK | 0o777) << 16 if kind == 'symlink' else (stat.S_IFREG | 0o644) << 16
            archive.writestr(item, b'abc')
            if kind == 'duplicate': archive.writestr(item, b'abc')
            if kind == 'extra': archive.writestr(PREFIX + 'extra.txt', b'abc')
        expected = {name: {'sha256': sha(b'wrong' if kind == 'corrupt_hash' else b'abc'), 'bytes':3}}
        try:
            with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as archive: validate_archive(archive, expected)
        except RuntimeError:
            if kind == 'valid': raise
        else:
            if kind != 'valid': raise AssertionError('Unsafe ZIP accepted: ' + kind)
    # Run the exact supervisor against real trivial subprocesses and a local copy/readback stand-in.
    module = ast.parse(SUPERVISOR)
    fn = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == 'supervise')
    import os, signal, subprocess, threading, time
    from datetime import datetime, timezone
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        evidence = base / 'evidence'; evidence.mkdir()
        mirrors = []
        def write_json(path, value): path.write_text(json.dumps(value))
        def mirror(): mirrors.append(True)
        namespace = dict(EVIDENCE=evidence, PROJECT_ROOT=base, datetime=datetime, timezone=timezone,
                         write_json=write_json, mirror_evidence=mirror, time=time, subprocess=subprocess,
                         os=os, signal=signal, threading=threading)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<notebook-supervisor>', 'exec'), namespace)
        import sys
        for label, code, timeout, wanted in [('ok','print(123)',5,'process_completed'),
              ('fail','raise RuntimeError("fixture")',5,'failed'),('timeout','import time; time.sleep(20)',.1,'failed')]:
            count = len(mirrors)
            try: namespace['supervise'](label,[sys.executable,'-c',code],timeout)
            except (RuntimeError, TimeoutError):
                if wanted != 'failed': raise
            record = json.loads((evidence/(label+'_process.json')).read_text())
            assert record['status'] == wanted and len(mirrors) > count
            if label == 'timeout': assert record['error_type'] == 'TimeoutError' and record['returncode'] < 0
        # A slow Drive mirror must not postpone termination of the child process.
        calls = []
        killed_before_mirror_returns = []
        pidfile = base / 'blocked_child.pid'
        def blocking_mirror():
            calls.append(True)
            if len(calls) == 2:
                time.sleep(0.8)
                assert pidfile.exists()
                pid = int(pidfile.read_text())
                try: os.kill(pid, 0)
                except ProcessLookupError: killed_before_mirror_returns.append(True)
                else: raise AssertionError('Watchdog did not terminate child while mirror was blocked')
        namespace['mirror_evidence'] = blocking_mirror
        code = 'import os,time; from pathlib import Path; Path(' + repr(str(pidfile)) + ').write_text(str(os.getpid())); time.sleep(20)'
        try: namespace['supervise']('blocked_mirror',[sys.executable,'-c',code],0.2)
        except TimeoutError: pass
        else: raise AssertionError('Blocked mirror concealed timeout')
        record = json.loads((evidence/'blocked_mirror_process.json').read_text())
        assert record['independent_deadline_fired'] and record['returncode'] < 0
        assert killed_before_mirror_returns == [True]
    return {'archive_cases_passed':7,'supervisor_real_subprocess_cases_passed':4,
            'blocked_mirror_watchdog_passed':True,'host_platform_guard_cases_passed':4,
            'training_python_guard_cases_passed':3,'uv_archive_hash_cases_passed':2,
            'cuda_or_training_executed':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace-development-build', action='store_true', help='Explicitly replace only the new unpublished v02 distribution artifacts.')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    verification = self_test() if args.self_test else None
    notebook = make_notebook()
    notebook_bytes = (json.dumps(notebook,ensure_ascii=False,indent=2)+'\n').encode()
    source_records = {}
    contents = {}
    for relative in FILES:
        path = ROOT / relative
        if path.is_symlink() or not path.is_file(): raise RuntimeError('Missing/nonregular allowlisted source: '+relative)
        payload = path.read_bytes()
        if relative.endswith('.py'): compile(payload, relative, 'exec')
        contents[PREFIX+relative] = payload
        source_records[relative] = {'sha256':sha(payload),'bytes':len(payload)}
    contents[PREFIX+'SOURCE_CHECKSUMS.json'] = (json.dumps(source_records,sort_keys=True,indent=2)+'\n').encode()
    expected = {name:{'sha256':sha(payload),'bytes':len(payload)} for name,payload in contents.items()}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(contents.items()):
            info = zipfile.ZipInfo(name, date_time=(2026,11,4,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info,payload)
    zip_bytes = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive: validate_archive(archive,expected)
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    instructions = ('Colab CUDA 两步工程启动包\n\n打开同目录 03_colab_controlled_startup_v02.ipynb，用 Colab 选择 GPU 运行时，按顺序运行。\n'
        '首次挂载 Drive 时完成授权；代码读取 MyDrive/Pretraining_Exposure_Audit 的 ZIP 和 JSON manifest。\n'
        'v02修复宿主Python3.13兼容性；训练仍固定独立CPython3.12.11。要求驱动>=580、GPU能力>=7.5。\n'
        '固定依赖在隔离 venv 中安装；只跑2步独立合成背景训练，300秒训练上限，不运行研究 C/E 对照。\n'
        '结果与失败日志自动保存并回读核验到 Drive 项目目录 runs/<唯一运行名>。\n'
        '详细协议见 ZIP 中 protocol/COLAB_CONTROLLED_STARTUP_v02.md。\n').encode()
    manifest = {'schema_version':2,'purpose':'Engineering-only CUDA two-update startup and archived development preparation',
        'cuda_executed':False,'colab_executed':False,'scientific_C_E_experiment':False,
        'prior_v01_failure':'Host Python 3.13.16 rejected before package installation or training',
        'python_bootstrap':{'uv':'0.11.8','uv_sha256':'56dd1b66701ecb62fe896abb919444e4b83c5e8645cca953e6ddd496ff8a0feb','training_python':'3.12.11','python_archive_sha256':'f98121eb1fb2b05a25c1f3d2fe7cf08c3a2468c350785df3d84c2516e7280d3f'},
        'bundle':{'file':ZIP_NAME,'sha256':sha(zip_bytes),'bytes':len(zip_bytes)},
        'notebook':{'file':NOTEBOOK_NAME,'sha256':sha(notebook_bytes),'bytes':len(notebook_bytes)},
        'instructions':{'file':'START_HERE_CONTROLLED_COLAB_v02.txt','sha256':sha(instructions),'bytes':len(instructions)},
        'source_files':source_records,'zip_entries':expected,
        'verification':verification,'drive_folder_id':'1V31eXI4bDytdE0eaBaUfS0YpadrTiRpQ',
        'drive_path':'MyDrive/Pretraining_Exposure_Audit','training_scope':{'steps':2,'batch_size':2,'gradient_accumulation_steps':1,'timeout_seconds':300}}
    outputs = {dist/ZIP_NAME:zip_bytes, ROOT/'notebooks'/NOTEBOOK_NAME:notebook_bytes,
               dist/'START_HERE_CONTROLLED_COLAB_v02.txt':instructions,
               dist/MANIFEST_NAME:(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()}
    for path,payload in outputs.items():
        if path.exists() and path.read_bytes()!=payload and not args.replace_development_build:
            raise RuntimeError('Refusing to change an existing distribution: '+str(path))
    for path,payload in outputs.items(): path.write_bytes(payload)
    print(json.dumps({'bundle':manifest['bundle'],'notebook':manifest['notebook'],'verification':verification},indent=2))


if __name__=='__main__': main()
