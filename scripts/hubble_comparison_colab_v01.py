"""Driver of the three Colab notebooks of the Hubble comparison evaluation (design
protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, sections 3, 5, 14 and 15). It follows the driver of the registered
evaluation (scripts/hubble_eval_colab_v02.py) step by step, with the models, batches and analysis of the comparison.

self_check   builds the frozen environment, checks the GPU, the packages, the optional Hugging Face token, the task
             configuration, the test sets, the frozen item mapping (the harness with its dummy model on every item of the
             eight tasks, through the runner), runs every simulation test, downloads the 17 models at their pinned
             commits, checks every file and loads their structure on the meta device (each model's files are removed
             from the local disk after its check), runs the format check with four randomly initialised models of the
             four architectures, and the capacity pass with an 8B calibration model on random tokens, which must fit:
             the self-check runs on a GPU of batch 2 (A100). No forward pass of any Hubble model is run on any item.
evaluate     after registration and a passed self-check of the same bundle: the models of one batch in the order of
             section 5, each on its eight tasks, followed by its environment check (shown in full for calibration
             models, as passed or not for the held-out models). Batch 2 first runs the capacity pass on its GPU. When
             all 136 model-task pairs are done and every model has its environment check, the frozen analysis runs:
             export and code check, calibration with the environment checks of the calibration models (its SHA-256
             recorded), export of the held-out models, held-out stage, report. Resumable: a pair that is done is
             skipped; a recorded result is reused only while it belongs to the outputs on storage and to this bundle.

Hugging Face token: optional, read-only, from Colab Secrets (HF_TOKEN), as in the registered driver.
Standard library only.
"""
import datetime
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402

UV_URL = 'https://github.com/astral-sh/uv/releases/download/0.11.8/uv-x86_64-unknown-linux-gnu.tar.gz'
UV_SHA256 = '56dd1b66701ecb62fe896abb919444e4b83c5e8645cca953e6ddd496ff8a0feb'
UV_BYTES = 24147124
PYTHON_REQUEST = 'cpython-3.12.11-linux-x86_64-gnu'
PYTHON_VERSION = '3.12.11'
EXCLUDE_NEWER = '2025-07-01T00:00:00Z'  # also bounds the build dependencies of the harness, installed from git
MAX_ATTEMPTS_PER_SESSION = 3
RETRY_WAITS_S = (60, 300)
EXPORT_PART_BYTES = 3_500_000
TOKEN_RE = re.compile(r'hf_[A-Za-z0-9]{20,200}')
EXAMPLE_REGISTRATION_URL = 'https://osf.io/xxxxx'
REGISTRATION_RE = re.compile(r'(https://osf\.io/[a-z0-9]{5,6}|https://doi\.org/10\.17605/osf\.io/[a-z0-9]{5,6})/?')
SELF_CHECK_RUN_RE = re.compile(r'hubble_comparison_self_check_\d{8}T\d{6}_\d{6}Z_[0-9a-f]{4}')
HEX64 = re.compile(r'[0-9a-f]{64}')
CAPACITY_ROLE = C.BATCHES[2][0]
CAPACITY_BATCH, CAPACITY_TOKENS = 32, 2048
TINY_ARCHS = ('1b', 'half', 'double', '8b')
GPU_CHECKS = ('gpu', 'gpu_bfloat16_in_environment', 'capacity_pass_8b_random_tokens')
MODEL_CHECKS = tuple(f'model_{r}_pinned_files_and_structure' for r in C.ROLE_ORDER) + tuple(
    f'format_check_random_model_{a}_first_8_items' for a in TINY_ARCHS) + ('capacity_pass_8b_random_tokens',)
REQUIRED_CHECKS = ('gpu', 'environment', 'hugging_face_token', 'gpu_bfloat16_in_environment', 'task_configuration_files',
                   'test_set_files', 'frozen_mapping_through_runner_with_dummy_model', 'simulation_tests_runner',
                   'simulation_tests_analysis', 'simulation_tests_driver') + MODEL_CHECKS
MIN_TESTS = dict(simulation_tests_runner=24, simulation_tests_analysis=23, simulation_tests_driver=15)
ANALYSIS_NAMES = (['CODE_CHECK.json', 'CALIBRATION.json', 'HELDOUT.json', 'REPORT.json'] +
                  [f'SCORES_{r}.csv.gz' for r in C.ROLE_ORDER] + [f'SCORES_{r}.csv.gz.sources.json' for r in C.ROLE_ORDER])


def env_names(role):
    return [f'SCORES_{role}.csv.gz', f'SCORES_{role}.csv.gz.sources.json', 'ENV_CHECK.json']


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


class StageFailed(RuntimeError):
    pass


def holds_token(path, token):
    """True when the file holds the token, in its bytes or, for a .gz file, in its decompressed bytes."""
    if not token:
        return False
    data = Path(path).read_bytes()
    if token.encode() in data:
        return True
    if str(path).endswith('.gz'):
        try:
            return token.encode() in gzip.decompress(data)
        except (OSError, EOFError):
            return False
    return False


def colab_secret_token(name='HF_TOKEN'):
    """The token kept in Colab Secrets under name, or None. Runs in the notebook kernel and never prints the value."""
    try:
        from google.colab import userdata
    except ImportError:
        return None
    try:
        value = userdata.get(name)
    except Exception as exc:  # noqa: BLE001  SecretNotFoundError, NotebookAccessError, TimeoutException
        print(f'Hugging Face token: none ({type(exc).__name__}); every download is anonymous', flush=True)
        return None
    value = (value or '').strip()
    if not value:
        print('Hugging Face token: the secret is empty; every download is anonymous', flush=True)
        return None
    print('Hugging Face token: found in Colab Secrets; its permission is checked after the environment is built',
          flush=True)
    return value


class Session:
    """One notebook session: local working directory, records mirrored to persistent storage with read-back."""

    def __init__(self, project, persistent_base, local_base, mode, bundle_sha256, hf_token=None):
        if hf_token is not None and not (isinstance(hf_token, str) and TOKEN_RE.fullmatch(hf_token.strip())):
            raise StageFailed('the secret HF_TOKEN does not look like a Hugging Face access token (hf_...); remove it '
                              'from Colab Secrets or replace it with a token of type Read')
        self._token = hf_token.strip() if hf_token else ''
        self.project = Path(project)
        self.mode = mode
        self.bundle_sha256 = bundle_sha256
        self.run_id = (f'hubble_comparison_{mode}_' + datetime.datetime.now(datetime.timezone.utc).strftime(
            '%Y%m%dT%H%M%S_%fZ') + '_' + os.urandom(2).hex())
        self.local = Path(local_base) / self.run_id
        self.records = self.local / 'records'
        (self.records / 'logs').mkdir(parents=True, exist_ok=False)
        self.base = Path(persistent_base)
        self.session_dir = self.base / 'sessions' / self.run_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.eval_root = self.base / 'evaluation'
        self.stages = []
        self.mirrored = {}
        env = dict(os.environ)
        for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
                     'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_TOKEN_PATH', 'HF_HUB_DISABLE_IMPLICIT_TOKEN',
                     'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
            env.pop(name, None)
        for name in list(env):
            if name.startswith('UV_'):
                env.pop(name)
        env.update(HF_HOME=str(self.local / 'hf_home'), HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                   CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1', BUNDLE_SHA256=bundle_sha256,
                   UV_PYTHON_INSTALL_DIR=str(self.local / 'managed_python'), UV_CACHE_DIR=str(self.local / 'uv_cache'),
                   UV_NO_CONFIG='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')  # anonymous until a read-only token is accepted
        self.env = env
        self.py = None
        self.token_record = dict(provided=bool(self._token), used=False, permission=None)
        self.write('session', dict(run_id=self.run_id, mode=mode, bundle_sha256=bundle_sha256, started_utc=utc_now(),
                                   host_python=sys.version, hugging_face_token_provided=bool(self._token)))

    def scripts(self, name):
        return str(self.project / 'scripts' / name)

    def token_used(self):
        return bool(self._token) and self.env.get('HF_TOKEN') == self._token

    def write(self, name, value):
        path = self.records / f'{name}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        C.write_json_atomic(path, value)
        C.remove_credential(path, self._token)
        self.mirror()

    def mirror(self):
        """Copy new or changed records to the session directory on persistent storage and read each copy back. A record
        that holds the token is cleaned first."""
        for p in sorted(self.records.rglob('*')):
            if not p.is_file() or p.name.endswith('.tmp'):
                continue
            data = p.read_bytes()
            if self._token and self._token.encode() in data:
                C.remove_credential(p, self._token)
                data = p.read_bytes()
            rel = p.relative_to(self.records).as_posix()
            digest = C.sha256_bytes(data)
            if self.mirrored.get(rel) == digest:
                continue
            dest = self.session_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            if C.sha256_file(dest) != digest:
                raise StageFailed('read-back of a mirrored record differs: ' + rel)
            self.mirrored[rel] = digest

    def run(self, name, cmd, timeout, check=True, env=None):
        t0 = time.monotonic()
        log = self.records / 'logs' / f'{name}.log'
        with open(log, 'w') as f:
            try:
                code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                                      env=env or self.env).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        C.remove_credential(log, self._token)
        self.stages.append(dict(stage=name, returncode=code, seconds=round(time.monotonic() - t0, 1), utc=utc_now()))
        self.write('stages', self.stages)
        print(f'{name}: {code} ({round(time.monotonic() - t0, 1)} s)', flush=True)
        if check and code != 0:
            raise StageFailed(f'stage {name} failed ({code}); last lines:\n' +
                              log.read_text(errors='replace')[-2500:])
        return code, log

    def output(self, name, cmd, timeout, env=None):
        """Run a step and return its standard output (the step must print JSON on its last line)."""
        _, log = self.run(name, cmd, timeout, env=env)
        lines = [line for line in log.read_text(errors='replace').splitlines() if line.strip()]
        return json.loads(lines[-1])

    def output_retry(self, name, cmd, timeout, sleep=time.sleep, env=None):
        """A step that reaches the Hub: up to three attempts (waits of 1 and 5 minutes) when it fails."""
        for attempt in range(MAX_ATTEMPTS_PER_SESSION):
            if attempt:
                sleep(RETRY_WAITS_S[attempt - 1])
            try:
                return self.output(f'{name}_{attempt + 1}', cmd, timeout, env=env)
            except StageFailed:
                if attempt == MAX_ATTEMPTS_PER_SESSION - 1:
                    raise


# ------------------------------------------------------------------------------------------------------------- GPU
def gpu_check(s, min_memory_mib=C.MIN_GPU_MEMORY_MIB[1]):
    q = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,compute_cap',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60, check=True)
    rows = [r.strip() for r in q.stdout.splitlines() if r.strip()]
    if len(rows) != 1:
        raise StageFailed('exactly one GPU is required: ' + repr(rows))
    name, driver, memory, cap = [x.strip() for x in rows[0].split(',')]
    info = dict(name=name, driver=driver, memory_mib=int(float(memory)), compute_capability=cap)
    s.write('gpu', info)
    if float(cap) < 8.0:
        raise StageFailed(f'a GPU with compute capability 8.0 or higher (for example L4 or A100) is required; got '
                          f'{name} ({cap}). Disconnect and delete the runtime, choose L4 or A100, and run again.')
    if info['memory_mib'] < min_memory_mib:
        raise StageFailed(f'at least {min_memory_mib} MiB of GPU memory is required here; got {memory} MiB. '
                          'Batch 2 (the 8B models) needs an A100.')
    print('GPU', name, cap, memory, 'MiB, driver', driver, flush=True)
    return info


# ------------------------------------------------------------------------------------------------------ environment
def bootstrap_uv(s):
    tools = s.local / 'bootstrap_tools'
    tools.mkdir()
    archive = tools / 'uv-0.11.8-linux-x86_64.tar.gz'
    with urllib.request.urlopen(UV_URL, timeout=120) as r, open(archive, 'xb') as f:
        n = 0
        while block := r.read(1 << 20):
            n += len(block)
            if n > UV_BYTES:
                raise StageFailed('uv archive exceeds its pinned size')
            f.write(block)
    if archive.stat().st_size != UV_BYTES or C.sha256_file(archive) != UV_SHA256:
        raise StageFailed('uv archive differs from its pin; nothing was extracted')
    with tarfile.open(archive, 'r:gz') as t:
        members = [m for m in t.getmembers() if PurePosixPath(m.name).parts == ('uv-x86_64-unknown-linux-gnu', 'uv')]
        if len(members) != 1 or not members[0].isfile():
            raise StageFailed('unexpected uv archive layout')
        (tools / 'uv').write_bytes(t.extractfile(members[0]).read())
    (tools / 'uv').chmod(0o755)
    version = subprocess.check_output([str(tools / 'uv'), '--version'], text=True, timeout=30).strip()
    if version.split()[:2] != ['uv', '0.11.8']:
        raise StageFailed('unexpected uv version: ' + version)
    return tools / 'uv', version


def build_environment(s, uv=None):
    """Managed CPython 3.12.11, a new virtual environment, the 92 pinned packages; pip freeze must equal the lock."""
    if uv is None:
        uv, uv_version = bootstrap_uv(s)
    else:
        uv_version = subprocess.check_output([str(uv), '--version'], text=True, timeout=30).strip()
    s.run('env_01_install_python', [str(uv), '--no-config', 'python', 'install', '--no-bin', '--no-registry',
                                    PYTHON_REQUEST], 900)
    found = subprocess.check_output([str(uv), '--no-config', 'python', 'find', '--managed-python',
                                     '--no-python-downloads', PYTHON_REQUEST], text=True, timeout=60,
                                    env=s.env).strip()
    venv = s.local / 'venv'
    s.run('env_02_create_venv', [str(uv), '--no-config', 'venv', '--python', found, str(venv)], 300)
    py = venv / 'bin' / 'python'
    lock = s.project / C.LOCK_FILE
    s.run('env_03_install_lock', [str(uv), '--no-config', 'pip', 'install', '--python', str(py), '--no-deps',
                                  '--exclude-newer', EXCLUDE_NEWER, '-r', str(lock)], 3600)
    _, log = s.run('env_04_freeze', [str(uv), '--no-config', 'pip', 'freeze', '--python', str(py)], 300)
    freeze = [line.strip() for line in log.read_text().splitlines()
              if re.match(r'^[A-Za-z0-9][A-Za-z0-9_.\-]*(==| @ )', line.strip())]  # uv also prints a status line
    want = [line.strip() for line in lock.read_text().splitlines() if line.strip() and not line.strip().startswith('#')]

    def norm(line):
        name, sep, rest = line.partition(' @ ') if ' @ ' in line else line.partition('==')
        return name.strip().lower().replace('_', '-').replace('.', '-'), rest.strip()
    got_map, want_map = dict(map(norm, freeze)), dict(map(norm, want))
    lm_got = got_map.pop('lm-eval', '')
    lm_want = want_map.pop('lm-eval', '')
    problems = []
    if got_map != want_map:
        problems.append(dict(missing=sorted(set(want_map) - set(got_map)), extra=sorted(set(got_map) - set(want_map)),
                             different=sorted(k for k in want_map if k in got_map and got_map[k] != want_map[k])))
    if C.LM_EVAL_COMMIT not in lm_got or C.LM_EVAL_COMMIT not in lm_want:
        problems.append(dict(lm_eval=lm_got))
    probe = ("import json, sys, importlib.metadata as md, torch, transformers, datasets, accelerate, huggingface_hub, "
             "numpy, lm_eval; d = md.distribution('lm_eval'); "
             "print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, "
             "cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(), "
             "bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), transformers=transformers.__version__, "
             "datasets=datasets.__version__, accelerate=accelerate.__version__, hub=huggingface_hub.__version__, "
             "numpy=numpy.__version__, lm_eval_direct_url=json.loads(d.read_text('direct_url.json')))))")
    info = s.output('env_05_imports', [str(py), '-I', '-B', '-c', probe], 600)
    record = dict(uv=uv_version, python_request=PYTHON_REQUEST, packages=len(freeze), freeze=freeze,
                  lock_sha256=C.sha256_file(lock), imports=info, problems=problems)
    s.write('environment', record)
    if problems or info['python'] != PYTHON_VERSION or len(freeze) != 92:
        raise StageFailed('the environment differs from the lock: ' + json.dumps(problems)[:2000])
    if info['lm_eval_direct_url'].get('vcs_info', {}).get('commit_id') != C.LM_EVAL_COMMIT:
        raise StageFailed('lm_eval is not installed from the pinned commit')
    s.py = py
    return py, record


def gpu_runtime_check(s):
    code = ("import json, torch; x = torch.ones(64, 64, device='cuda:0', dtype=torch.bfloat16); y = (x @ x).float(); "
            "print(json.dumps(dict(device=torch.cuda.get_device_name(0), capability=list("
            "torch.cuda.get_device_capability(0)), bf16_supported=torch.cuda.is_bf16_supported(), "
            "matmul_ok=bool(torch.all(y == 64.0).item()))))")
    info = s.output('env_06_gpu_bf16', [str(s.py), '-I', '-B', '-c', code], 600)
    s.write('gpu_runtime', info)
    if not (info['bf16_supported'] and info['matmul_ok'] and tuple(info['capability']) >= (8, 0)):
        raise StageFailed('bfloat16 does not run natively on this GPU: ' + json.dumps(info))
    return info


# ------------------------------------------------------------------------------------------- optional Hugging Face token
TOKEN_CODE = r"""
import json, os, sys
from requests import HTTPError
from huggingface_hub import HfApi
try:
    info = HfApi().whoami(token=os.environ['HF_TOKEN'])
except HTTPError as exc:
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    print(json.dumps(dict(checked=False, http_status=status, error=type(exc).__name__)))
    sys.exit(0 if status in (401, 403) else 1)
except Exception as exc:
    print(json.dumps(dict(checked=False, http_status=None, error=type(exc).__name__)))
    sys.exit(1)
auth = info.get('auth') if isinstance(info, dict) else None
access = (auth or {}).get('accessToken') or {}
print(json.dumps(dict(checked=True, permission=access.get('role'))))
"""


def token_permission(s):
    out = s.output_retry('hf_token_permission', [str(s.py), '-I', '-B', '-c', TOKEN_CODE], 600,
                         env=dict(s.env, HF_TOKEN=s._token))
    return out.get('permission') if out.get('checked') else None


def enable_token(s, permission=None):
    """Use the token from Colab Secrets for this session if the Hub reports it as read-only."""
    if not s._token:
        s.token_record = dict(provided=False, used=False, permission=None)
        s.write('hugging_face_token', s.token_record)
        print('Hugging Face token: none; every download is anonymous', flush=True)
        return s.token_record
    role = (permission or token_permission)(s)
    s.token_record = dict(provided=True, used=role == 'read', permission=role)
    s.write('hugging_face_token', s.token_record)
    if role != 'read':
        raise StageFailed('the token in Colab Secrets (HF_TOKEN) is ' + (
            'not accepted by the Hub' if role is None else f'of type {role}') + '; use a token of type Read, or remove '
            'the secret to run anonymously')
    s.env.pop('HF_HUB_DISABLE_IMPLICIT_TOKEN', None)
    s.env['HF_TOKEN'] = s._token
    print('Hugging Face token: read-only token in use', flush=True)
    return s.token_record


# -------------------------------------------------------------------------------------------- test sets and models
DATASET_CODE = r"""
import hashlib, json, sys
from huggingface_hub import hf_hub_download
pins, out = json.loads(sys.argv[1]), {}
for ds, p in pins.items():
    path = hf_hub_download(p['repo'], p['file'], repo_type='dataset', revision=p['revision'])
    data = open(path, 'rb').read()
    out[ds] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                   ok=len(data) == p['bytes'] and hashlib.sha256(data).hexdigest() == p['sha256'])
print(json.dumps(out))
"""


def verify_datasets(s):
    out = s.output_retry('data_01_test_sets', [str(s.py), '-I', '-B', '-c', DATASET_CODE, json.dumps(C.DATASETS)], 1800)
    s.write('test_sets', out)
    bad = [k for k, v in out.items() if not v['ok']]
    if bad or len(out) != 6:
        raise StageFailed('test-set files differ from their pins: ' + ', '.join(bad))
    return out


MODEL_CODE = r"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
repo, commit, tag, weights, others = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), json.loads(sys.argv[5])
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''): h.update(b)
    return h.hexdigest()
rec, ok = {}, True
listed = sorted(f.rfilename for f in HfApi().model_info(repo, revision=commit, files_metadata=False).siblings)
expected = sorted(list(others) + list(weights))
rec['files_at_commit'] = listed
ok &= listed == expected
for name in expected:
    link = Path(hf_hub_download(repo, name, revision=commit))
    p = link.resolve()
    if name in weights:
        r = dict(bytes=p.stat().st_size, sha256=sha256(p))
        r['ok'] = [r['sha256'], r['bytes']] == list(weights[name])
    else:
        data = p.read_bytes()
        r = dict(bytes=len(data), git_blob=hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest())
        r['ok'] = [r['git_blob'], r['bytes']] == list(others[name])
    ok &= r['ok']
    rec[name] = r
    snapshot = str(link.parent)
rec['snapshot_is_commit'] = Path(snapshot).name == commit
refs = HfApi().list_repo_refs(repo)
rec['tag_now'] = next((t.target_commit for t in refs.tags if t.name == tag), None)
rec['snapshot'] = snapshot
rec['ok'] = bool(ok and rec['snapshot_is_commit'])
print(json.dumps(rec))
"""

STRUCTURE_CODE = r"""
import glob, json, sys, torch, transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
snap = sys.argv[1]
cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
cls = getattr(transformers, cfg.architectures[0])  # import the class before the meta-device context
with torch.device('meta'):
    model = cls(cfg)
expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
got, dtypes = {}, set()
for path in sorted(glob.glob(snap + '/*.safetensors')):
    with safe_open(path, framework='pt') as f:
        for k in f.keys():
            assert k not in got, k
            got[k] = tuple(f.get_slice(k).get_shape())
            dtypes.add(f.get_slice(k).get_dtype())
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
missing, unexpected = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))
shape_diff = sorted(k for k in expected if k in got and expected[k] != got[k])
n = 0
for shape in got.values():
    m = 1
    for d in shape: m *= d
    n += m
print(json.dumps(dict(architecture=cfg.architectures, model_type=cfg.model_type, layers=cfg.num_hidden_layers,
                      head_dim=getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads,
                      tensors=len(got), parameters=n, dtypes=sorted(dtypes),
                      missing=missing, unexpected=unexpected, shape_differs=shape_diff, tokenizer_size=len(tok),
                      eos=tok.eos_token, forward_pass_run=False,
                      ok=not missing and not unexpected and not shape_diff)))
"""

CAPACITY_CODE = r"""
import json, sys, time, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
snap, batch, tokens = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = dict(batch=batch, tokens=tokens, outputs_kept=False,
           gpu_memory_mib=round(torch.cuda.get_device_properties(0).total_memory / 2**20))
t0 = time.monotonic()
try:
    model = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda:0')
    model.eval()
    out['load_seconds'] = round(time.monotonic() - t0, 1)
    torch.cuda.reset_peak_memory_stats(0)
    gen = torch.Generator(device='cpu').manual_seed(0)
    ids = torch.randint(0, model.config.vocab_size, (batch, tokens), generator=gen).to('cuda:0')
    t0 = time.monotonic()
    with torch.no_grad():
        lp = F.log_softmax(model(ids).logits, dim=-1, dtype=None)  # the call of the pinned harness (softmax_dtype unset)
        torch.cuda.synchronize(0)
        out['log_softmax_dtype'] = str(lp.dtype)
        del lp
    out.update(fits=True, peak_memory_mib=round(torch.cuda.max_memory_allocated(0) / 2**20),
               seconds=round(time.monotonic() - t0, 2))
except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
    if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
            w in str(exc) for w in ('out of memory', 'ALLOC_FAILED')):
        raise
    out.update(fits=False, peak_memory_mib=round(torch.cuda.max_memory_allocated(0) / 2**20), seconds=None,
               error=type(exc).__name__)
print(json.dumps(out))
"""


def fetch_model(s, role, structure=False):
    m = C.MODELS[role]
    weights = {k: list(v) for k, v in m['weights'].items()}
    others = {k: list(v) for k, v in C.other_files(role).items()}
    rec = s.output_retry(f'model_{role}_download', [str(s.py), '-I', '-B', '-c', MODEL_CODE, m['repo'], m['commit'],
                                                  m['tag'], json.dumps(weights), json.dumps(others)], 7200)
    if structure:
        rec['structure'] = s.output(f'model_{role}_structure', [str(s.py), '-I', '-B', '-c', STRUCTURE_CODE,
                                                                rec['snapshot']], 1800)
    rec['tag_moved'] = rec['tag_now'] != m['commit']
    s.write(f'model_{role}', rec)
    if not rec['ok'] or (structure and not (rec['structure']['ok'] and structure_as_expected(role, rec['structure']))):
        raise StageFailed(f'model {role} differs from its pins: ' + json.dumps(rec)[:2000])
    return rec


def structure_as_expected(role, structure):
    """The layers and head dimension of a model's architecture, as the format check of the self-check assumes."""
    arch = C.MODELS[role]['arch']
    return (structure.get('layers'), structure.get('head_dim')) == (C.LAYERS[arch], C.HEAD_DIM[arch])


def free_model(s, role):
    """Remove a model's files from the local Hugging Face cache (the 8B models need 16.5 GB each)."""
    d = Path(s.env['HF_HOME']) / 'hub' / ('models--' + C.MODELS[role]['repo'].replace('/', '--'))
    if d.exists():
        shutil.rmtree(d)
    return not d.exists()


def capacity_pass(s, role, required=True, snapshot=None):
    """Design section 3: one forward pass of an 8B model on random tokens at batch 32 and 2,048 tokens, followed by the
    log-softmax over the vocabulary as the pinned harness computes it (softmax dtype unset, so in the dtype of the
    logits, bfloat16); only its peak memory and duration are kept."""
    snap = snapshot or fetch_model(s, role)['snapshot']
    rec = s.output(f'capacity_{role}', [str(s.py), '-I', '-B', '-c', CAPACITY_CODE, snap, str(CAPACITY_BATCH),
                                        str(CAPACITY_TOKENS)], 3600)
    rec['role'] = role
    s.write(f'capacity_{role}', rec)
    if required and not rec['fits']:
        raise StageFailed(f'the capacity pass of batch 2 does not fit on this GPU ({rec["gpu_memory_mib"]} MiB); '
                          'choose an A100 and run again')
    return rec


# ---------------------------------------------------------------------------------------------------- model-task runs
def runner_cmd(s, root, work, role, task, kind='hubble', model_path=None, device=None, dtype=None, limit=None,
               harness=None):
    cmd = [str(s.py), '-I', '-B', s.scripts('hubble_comparison_runner_v01.py'), 'run', '--root', str(root),
           '--work', str(work), '--role', role, '--task', task, '--kind', kind, '--task-dir', str(s.project / C.TASK_DIR),
           '--mapping', str(s.project / C.MAPPING_DIR)]
    if model_path:
        cmd += ['--model-path', str(model_path)]
    if device:
        cmd += ['--device', device]
    if dtype:
        cmd += ['--dtype', dtype]
    if limit is not None:
        cmd += ['--limit', str(limit)]
    return cmd + ['--harness'] + (harness or [str(s.py), '-I', '-B', '-m', 'lm_eval'])


def run_pair_with_retries(s, root, role, task, sleep=time.sleep, **kw):
    """Up to three attempts in one session; every attempt is recorded by the runner (failed ones moved aside later)."""
    outcomes = []
    for attempt in range(MAX_ATTEMPTS_PER_SESSION):
        if attempt:
            sleep(RETRY_WAITS_S[attempt - 1])
        name = f'run_{role}_{task}_{attempt + 1}'
        code, log = s.run(name, runner_cmd(s, root, s.local / 'work', role, task, **kw), 14 * 3600, check=False)
        text = log.read_text(errors='replace')
        lines = [line for line in text.splitlines() if line.startswith('RUNNER_RESULT ')]
        if len(lines) == 1:
            out = json.loads(lines[0][len('RUNNER_RESULT '):])
        else:
            out = dict(outcome='runner_error', returncode=code, tail=text[-1500:])
        outcomes.append(out)
        s.write(f'pairs/{role}_{task}', outcomes)
        if out.get('outcome') in ('complete', 'already_done'):
            return out
        if out.get('outcome') == 'runner_error' and 'more than one complete attempt' in out.get('tail', ''):
            raise StageFailed(f'{role}/{task}: two complete attempts on persistent storage; decide by hand which '
                              'one stays (move the other aside)')
    raise StageFailed(f'{role}/{task} did not complete in {MAX_ATTEMPTS_PER_SESSION} attempts; see '
                      f'records/pairs/{role}_{task}.json. Run the notebook again later; done pairs are kept.')


MANIFESTS_CODE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import hubble_comparison_common_v01 as C, hubble_comparison_runner_v01 as R
mp = R.load_mapping_with_hash(sys.argv[3])
out = {}
for role in sys.argv[4].split(','):
    for task in C.TASK_ORDER:
        rep = R.inspect_pair(sys.argv[2], role, task, mp, R.model_spec('hubble', role=role))
        out[role + '/' + task] = (C.sha256_file(R.pair_dir(sys.argv[2], role, task) /
                                                (rep['valid'][0]['attempt'] + '.manifest.json'))
                                  if len(rep['valid']) == 1 else None)
print(json.dumps(out))
"""


def current_manifests(s, roles):
    """{role/task: SHA-256 of the manifest of its single valid attempt, or None} for every task of the roles."""
    return s.output('manifests_' + ('all' if len(roles) > 3 else '_'.join(roles)),
                    [str(s.py), '-I', '-B', '-c', MANIFESTS_CODE, str(s.project / 'scripts'), str(s.eval_root),
                     str(s.project / C.MAPPING_DIR), ','.join(roles)], 3600)


# ------------------------------------------------------------------------------------------------------- records
def record_state(directory, names, binding):
    """'current' when RECORD.json lists exactly these files with matching SHA-256 and the same binding; 'stale' when
    the files match but the binding differs; 'absent' or 'invalid' otherwise."""
    rp = Path(directory) / 'RECORD.json'
    if not rp.exists():
        return 'absent'
    try:
        rec = json.loads(rp.read_text())
        files = rec['files'] if isinstance(rec, dict) else None
        if not (isinstance(files, dict) and sorted(files) == sorted(names) and all(
                (Path(directory) / n).is_file() and C.sha256_file(Path(directory) / n) == h for n, h in files.items())):
            return 'invalid'
    except Exception:  # noqa: BLE001
        return 'invalid'
    return 'current' if rec.get('binding') == binding else 'stale'


def write_record(directory, names, extra, binding, token=''):
    files = {n: C.sha256_file(Path(directory) / n) for n in names}
    value = dict(files=files, recorded_utc=utc_now(), binding=binding, **extra)
    if token and token in json.dumps(value):
        raise StageFailed('the record would hold the Hugging Face token; it was not written')
    C.write_json_atomic(Path(directory) / 'RECORD.json', value)
    if record_state(directory, names, binding) != 'current':
        raise StageFailed('read-back of a record differs: ' + str(directory))


def move_aside(s, target, kind, state):
    aside = s.eval_root / 'moved_aside' / f'{kind}_{utc_stamp()}_{os.urandom(2).hex()}'
    aside.parent.mkdir(parents=True, exist_ok=True)
    os.replace(target, aside)
    print(kind, f'recorded result moved aside ({state}); computed again', flush=True)


def copy_checked(s, tmp, target, names):
    held = [n for n in names if holds_token(tmp / n, s._token)]
    if held:
        raise StageFailed('an analysis file holds the Hugging Face token; nothing was copied: ' + ', '.join(held))
    target.mkdir(parents=True)
    for n in names:
        shutil.copyfile(tmp / n, target / n)


def analysis_cmd(s, *args):
    return [str(s.py), '-I', '-B', s.scripts('hubble_comparison_analysis_v01.py')] + [str(a) for a in args]


def env_check_step(s, role, quiet=False):
    """Section 5 for one model: its exported item scores and its environment check, recorded together with the
    manifests of its eight pairs. Calibration models are shown in full, held-out models as passed or not; with quiet,
    a check already recorded is not shown again."""
    target = s.eval_root / 'env_check' / role
    names = env_names(role)
    manifests = current_manifests(s, [role])
    binding = dict(manifests=dict(sorted(manifests.items())))
    state = record_state(target, names, binding)
    if state == 'current' and quiet:
        return None
    if state != 'current':
        if target.exists():
            move_aside(s, target, f'env_check_{role}', state)
        tmp = s.local / f'env_{role}_{os.urandom(3).hex()}'
        tmp.mkdir()
        s.run(f'env_check_{role}_export', analysis_cmd(s, 'export', '--root', s.eval_root, '--mapping',
                                                       s.project / C.MAPPING_DIR, '--roles', role, '--out-dir', tmp), 3600)
        s.run(f'env_check_{role}_run', analysis_cmd(s, 'env-check', '--scores', tmp / f'SCORES_{role}.csv.gz', '--role',
                                                    role, '--mapping', s.project / C.MAPPING_DIR, '--table',
                                                    s.project / C.PUBLIC_TABLE, '--out', tmp / 'ENV_CHECK.json'), 3600)
        copy_checked(s, tmp, target, names)
        write_record(target, names, dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256, role=role), binding,
                     token=s._token)
    ec = json.loads((target / 'ENV_CHECK.json').read_text())['environment_check']
    if role in C.HELD_OUT:
        print(f'environment check {role}:', 'passed' if ec['status'] == 'passed' else 'not passed', flush=True)
        return dict(role=role, status=ec['status'])
    print(f'environment check {role}:', ec['status'], {k: ec.get(k) for k in ('rows_within_half_point',
                                                                             'cells_within_1_point')}, flush=True)
    return dict(role=role, status=ec['status'], rows_within_half_point=ec.get('rows_within_half_point'),
                cells_within_1_point=ec.get('cells_within_1_point'))


def analysis_step(s):
    """Section 15, once all 136 model-task pairs are done: the environment check of every model that lacks a current
    one; export of the calibration models and code check; calibration with the environment checks of the
    calibration models, whose SHA-256 is recorded before any held-out item score is exported or read; export of the
    held-out models; held-out stage; report. Recorded with the manifests of all pairs and the bundle."""
    target = s.eval_root / 'analysis'
    manifests = current_manifests(s, list(C.ROLE_ORDER))
    if any(v is None for v in manifests.values()):
        missing = sorted(k for k, v in manifests.items() if v is None)
        print('analysis waits for', len(missing), 'model-task pairs:', ', '.join(missing[:8]), flush=True)
        return None
    for role in C.ROLE_ORDER:
        env_check_step(s, role, quiet=True)
    binding = dict(bundle_sha256=s.bundle_sha256, manifests=dict(sorted(manifests.items())))
    state = record_state(target, ANALYSIS_NAMES, binding)
    if state == 'current':
        print('analysis already recorded for the outputs on storage', flush=True)
        return json.loads((target / 'REPORT.json').read_text())
    if target.exists():
        move_aside(s, target, 'analysis', state)
    tmp = s.local / f'analysis_tmp_{os.urandom(3).hex()}'
    tmp.mkdir()
    mapping, table = s.project / C.MAPPING_DIR, s.project / C.PUBLIC_TABLE
    reg_scores, reg_result = s.project / C.REGISTERED_SCORES, s.project / C.REGISTERED_RESULT
    calib = [r for r in C.ROLE_ORDER if r not in C.HELD_OUT]
    s.run('analysis_01_export_calibration', analysis_cmd(s, 'export', '--root', s.eval_root, '--mapping', mapping,
                                                         '--roles', ','.join(calib), '--out-dir', tmp), 7200)
    s.run('analysis_02_code_check', analysis_cmd(s, 'code-check', '--registered-scores', reg_scores,
                                                 '--registered-result', reg_result, '--mapping', mapping, '--table',
                                                 table, '--out', tmp / 'CODE_CHECK.json'), 7200)
    code = json.loads((tmp / 'CODE_CHECK.json').read_text())
    if code['status'] != 'passed':
        raise StageFailed('the code check of section 8 did not pass; the analysis stops for a decision by hand: '
                          + json.dumps(code['differences'][:5]))
    s.run('analysis_03_calibrate', analysis_cmd(s, 'calibrate', '--scores-dir', tmp, '--registered-scores', reg_scores,
                                                '--mapping', mapping, '--table', table, '--env-checks',
                                                s.eval_root / 'env_check', '--out', tmp / 'CALIBRATION.json'), 14400)
    cal_sha = C.sha256_file(tmp / 'CALIBRATION.json')
    s.write('calibration_recorded', dict(calibration_sha256=cal_sha, recorded_utc=utc_now()))
    s.run('analysis_04_export_held_out', analysis_cmd(s, 'export', '--root', s.eval_root, '--mapping', mapping,
                                                      '--roles', ','.join(C.HELD_OUT), '--out-dir', tmp), 7200)
    s.run('analysis_05_held_out', analysis_cmd(s, 'held-out', '--scores-dir', tmp, '--registered-scores', reg_scores,
                                               '--mapping', mapping, '--calibration', tmp / 'CALIBRATION.json',
                                               '--calibration-sha256', cal_sha, '--env-checks', s.eval_root / 'env_check',
                                               '--out', tmp / 'HELDOUT.json'), 14400)
    s.run('analysis_06_report', analysis_cmd(s, 'report', '--code-check', tmp / 'CODE_CHECK.json', '--calibration',
                                             tmp / 'CALIBRATION.json', '--held-out', tmp / 'HELDOUT.json', '--out',
                                             tmp / 'REPORT.json'), 3600)
    exported = {}
    for role in C.ROLE_ORDER:
        src = json.loads((tmp / f'SCORES_{role}.csv.gz.sources.json').read_text())['sources']
        exported.update({k: (v.get('manifest_sha256') if v.get('complete') else None) for k, v in src.items()})
    if exported != binding['manifests']:
        raise StageFailed('the outputs on storage changed while the item scores were exported; run the notebook again')
    copy_checked(s, tmp, target, ANALYSIS_NAMES)
    write_record(target, ANALYSIS_NAMES, dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256,
                                              calibration_sha256=cal_sha), binding, token=s._token)
    return json.loads((target / 'REPORT.json').read_text())


def export_for_local_check(s):
    """Manifests, records and results of the evaluation, packed and split into parts for transfer."""
    s.mirror()
    members = [(p, 'evaluation/' + p.relative_to(s.eval_root).as_posix()) for p in sorted(s.eval_root.rglob('*'))
               if p.is_file() and (p.name.endswith('.manifest.json') or
                                   p.relative_to(s.eval_root).parts[0] in ('env_check', 'analysis'))]
    members += [(p, 'session/' + p.relative_to(s.records).as_posix()) for p in sorted(s.records.rglob('*'))
                if p.is_file() and not p.name.endswith('.tmp')]
    held = [name for p, name in members if holds_token(p, s._token)]
    if held:
        raise StageFailed('files to export hold the Hugging Face token; nothing was exported: ' + ', '.join(held[:5]))
    export = s.local / 'export'
    export.mkdir()
    archive = export / 'hubble_comparison_v01_results.tar.xz'
    with tarfile.open(archive, 'w:xz') as t:
        for p, name in members:
            t.add(p, arcname=name, recursive=False)
    data = archive.read_bytes()
    parts = []
    for k in range(0, len(data), EXPORT_PART_BYTES):
        part = export / f'hubble_comparison_v01_results.tar.xz.part{len(parts):02d}'
        part.write_bytes(data[k:k + EXPORT_PART_BYTES])
        parts.append(dict(name=part.name, bytes=part.stat().st_size, sha256=C.sha256_file(part)))
    archive.unlink()
    index = dict(run_id=s.run_id, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data),
                 parts=parts)
    C.write_json_atomic(export / 'export_index.json', index)
    dest = s.base / 'export' / s.run_id
    dest.mkdir(parents=True)
    for p in sorted(export.iterdir()):
        shutil.copyfile(p, dest / p.name)
        if C.sha256_file(dest / p.name) != C.sha256_file(p):
            raise StageFailed('read-back of an export part differs: ' + p.name)
    return index


# ------------------------------------------------------------------------------------------------------ self-check
def verify_task_config(s):
    rec = json.loads((s.project / C.TASK_CONFIG_RECORD).read_text())
    base = s.project / C.TASK_DIR
    files = sorted(p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file())
    if files != sorted(rec['files']):
        raise StageFailed('task configuration files differ from the record')
    for rel, e in rec['files'].items():
        if C.sha256_file(base / rel) != e['copy_sha256']:
            raise StageFailed('task configuration file differs: ' + rel)
    return dict(files=len(files))


def self_check(s, uv=None, check_gpu=True, device='cuda:0', dtype='bfloat16', fetch_models=True):
    """Every check before registration; no Hubble model is evaluated on any item."""
    checks = []
    required = [c for c in REQUIRED_CHECKS if (check_gpu or c not in GPU_CHECKS) and (fetch_models or
                                                                                      c not in MODEL_CHECKS)]

    def check(name, fn):
        t0 = time.monotonic()
        try:
            detail = fn()
            checks.append(dict(check=name, passed=True, seconds=round(time.monotonic() - t0, 1), detail=detail))
        except Exception as exc:  # noqa: BLE001
            checks.append(dict(check=name, passed=False, seconds=round(time.monotonic() - t0, 1),
                               error=f'{type(exc).__name__}: {exc}'[-3000:]))
        s.write('self_check_progress', checks)
        print(('PASS ' if checks[-1]['passed'] else 'FAIL ') + name, flush=True)
        return checks[-1]['passed']

    if check_gpu and not check('gpu', lambda: gpu_check(s, C.MIN_GPU_MEMORY_MIB[2])):   # batch 2 must fit (section 14)
        return finish_self_check(s, checks, required)
    if not check('environment', lambda: {k: v for k, v in build_environment(s, uv=uv)[1].items() if k != 'freeze'}):
        return finish_self_check(s, checks, required)
    if not check('hugging_face_token', lambda: enable_token(s)):
        return finish_self_check(s, checks, required)
    if check_gpu:
        check('gpu_bfloat16_in_environment', lambda: gpu_runtime_check(s))
    check('task_configuration_files', lambda: verify_task_config(s))
    check('test_set_files', lambda: verify_datasets(s))
    root = s.base / 'self_checks' / s.run_id

    def dummy_all():
        out = {}
        for task in C.TASK_ORDER:
            r = run_pair_with_retries(s, root, 'DUMMY', task, kind='dummy', device='cpu')
            out[task] = r['outcome']
        return out
    check('frozen_mapping_through_runner_with_dummy_model', dummy_all)

    def tests(name, script, extra):
        rep = s.records / f'{name}.json'
        s.run(name, [str(s.py), '-I', '-B', s.scripts(script), '--report', str(rep)] + extra, 14400)
        r = json.loads(rep.read_text())
        s.mirror()
        if r['failed']:
            raise StageFailed(f"{r['failed']} of {r['tests']} tests failed")
        return dict(tests=r['tests'], failed=r['failed'])
    check('simulation_tests_runner', lambda: tests('tests_runner', 'test_hubble_comparison_runner_v01.py', [
        '--real-harness', str(s.py), '--task-dir', str(s.project / C.TASK_DIR), '--mapping',
        str(s.project / C.MAPPING_DIR)]))
    check('simulation_tests_analysis', lambda: tests('tests_analysis', 'test_hubble_comparison_analysis_v01.py', [
        '--mapping', str(s.project / C.MAPPING_DIR), '--table', str(s.project / C.PUBLIC_TABLE),
        '--registered-scores', str(s.project / C.REGISTERED_SCORES),
        '--registered-result', str(s.project / C.REGISTERED_RESULT)]))
    check('simulation_tests_driver', lambda: tests('tests_driver', 'test_hubble_comparison_driver_v01.py', [
        '--python', str(s.py)]))
    tok_dir = s.local / 'tokenizer'
    if fetch_models:
        freed_record = {}
        for role in C.ROLE_ORDER:
            snapshot = {}

            def one(role=role, snapshot=snapshot):
                rec = fetch_model(s, role, structure=True)
                snapshot['path'] = rec['snapshot']
                if not tok_dir.exists():
                    tok_dir.mkdir()
                    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
                        shutil.copyfile(Path(rec['snapshot']) / name, tok_dir / name)
                return dict(structure=rec['structure'], tag_moved=rec['tag_moved'])
            try:
                if check(f'model_{role}_pinned_files_and_structure', one) and role == CAPACITY_ROLE and check_gpu:
                    check('capacity_pass_8b_random_tokens',
                          lambda role=role: capacity_pass(s, role, required=True, snapshot=snapshot['path']))
            finally:
                freed_record[role] = free_model(s, role)
            s.write('models_freed', freed_record)
            if not freed_record[role]:
                checks.append(dict(check=f'model_{role}_removed_from_local_cache', passed=False, seconds=0.0,
                                   error='the files of the model could not be removed from the local cache'))
                s.write('self_check_progress', checks)
                break

    def tiny(arch):
        tdir = s.local / f'tiny_model_{arch}'
        s.run(f'tiny_model_build_{arch}', [str(s.py), '-I', '-B', s.scripts('hubble_comparison_tiny_model_v01.py'),
                                           '--tokenizer-dir', str(tok_dir), '--head-dim', str(C.HEAD_DIM[arch]),
                                           '--out', str(tdir)], 1800)
        out = {}
        for task in C.TASK_ORDER:
            r = run_pair_with_retries(s, root, f'TINY_{arch}', task, kind='local', model_path=tdir, device=device,
                                      dtype=dtype, limit=8)
            out[task] = r['outcome']
        return out
    if tok_dir.exists():
        for arch in TINY_ARCHS:
            check(f'format_check_random_model_{arch}_first_8_items', lambda arch=arch: tiny(arch))
    return finish_self_check(s, checks, required)


def finish_self_check(s, checks, required):
    names = [c['check'] for c in checks]
    passed = (bool(checks) and all(c['passed'] for c in checks) and set(required) <= set(names)
              and len(names) == len(set(names)))
    report = dict(run_id=s.run_id, mode=s.mode, bundle_sha256=s.bundle_sha256, finished_utc=utc_now(), passed=passed,
                  required_checks=list(required), checks=checks, hugging_face_token=s.token_record,
                  hubble_models_evaluated=False)
    s.write('SELF_CHECK_REPORT', report)
    if report['passed']:
        marker = s.base / f'SELF_CHECK_PASSED_{s.bundle_sha256[:16]}.json'
        value = dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256, finished_utc=report['finished_utc'],
                     report=f'sessions/{s.run_id}/SELF_CHECK_REPORT.json',
                     report_sha256=C.sha256_file(s.records / 'SELF_CHECK_REPORT.json'))
        if s._token and s._token in json.dumps(value):
            raise StageFailed('the self-check marker would hold the Hugging Face token; it was not written')
        C.write_json_atomic(marker, value)
        if json.loads(marker.read_text()) != value:
            raise StageFailed('read-back of the self-check marker differs')
    return report


# -------------------------------------------------------------------------------------------------------- evaluation
def check_registration_url(registration_url):
    url = (registration_url or '').strip()
    if not url:
        raise StageFailed('enter the address of the registration (https://osf.io/...) before evaluating')
    if url.lower().rstrip('/') == EXAMPLE_REGISTRATION_URL:
        raise StageFailed('the registration address is still the example (' + EXAMPLE_REGISTRATION_URL + '); enter the '
                          'address of the registration')
    if not REGISTRATION_RE.fullmatch(url.lower()):
        raise StageFailed('the registration address must look like https://osf.io/<id> or '
                          'https://doi.org/10.17605/OSF.IO/<id>; got ' + json.dumps(url)[:120])
    return url


def read_self_check(s):
    """The passed self-check of this bundle, read back from persistent storage and checked."""
    marker = s.base / f'SELF_CHECK_PASSED_{s.bundle_sha256[:16]}.json'
    if not marker.is_file():
        raise StageFailed('no passed self-check of this bundle on persistent storage; run the self-check first')
    try:
        m = json.loads(marker.read_text())
    except Exception as exc:  # noqa: BLE001
        raise StageFailed('the self-check marker is unreadable: ' + type(exc).__name__) from None
    if not (isinstance(m, dict) and m.get('bundle_sha256') == s.bundle_sha256 and isinstance(m.get('run_id'), str)
            and SELF_CHECK_RUN_RE.fullmatch(m['run_id']) and isinstance(m.get('report_sha256'), str)
            and HEX64.fullmatch(m['report_sha256']) and m.get('report') == f"sessions/{m['run_id']}/SELF_CHECK_REPORT.json"):
        raise StageFailed('the self-check marker does not name a self-check of this bundle')
    report_path = s.base / m['report']
    if not report_path.is_file() or C.sha256_file(report_path) != m['report_sha256']:
        raise StageFailed('the self-check report is missing or differs from the SHA-256 in its marker')
    try:
        r = json.loads(report_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise StageFailed('the self-check report is unreadable: ' + type(exc).__name__) from None
    problems = []
    if not isinstance(r, dict):
        raise StageFailed('the self-check report is not an object')
    if (r.get('run_id'), r.get('mode'), r.get('bundle_sha256')) != (m['run_id'], 'self_check', s.bundle_sha256):
        problems.append('run, mode or bundle of the report')
    if r.get('passed') is not True or r.get('hubble_models_evaluated') is not False:
        problems.append('the report does not record a passed self-check without model evaluation')
    checks = r.get('checks') if isinstance(r.get('checks'), list) else []
    by_name = {}
    for c in checks:
        if isinstance(c, dict) and isinstance(c.get('check'), str):
            by_name.setdefault(c['check'], []).append(c)
    for name in REQUIRED_CHECKS:
        got = by_name.get(name, [])
        if len(got) != 1 or got[0].get('passed') is not True:
            problems.append(f'step {name} missing or not passed')
    if any(not (isinstance(c, dict) and c.get('passed') is True) for c in checks):
        problems.append('a step of the report did not pass')
    gpu = (by_name.get('gpu') or [{}])[0].get('detail') or {}
    bf16 = (by_name.get('gpu_bfloat16_in_environment') or [{}])[0].get('detail') or {}
    try:
        gpu_ok = float(gpu.get('compute_capability')) >= 8.0 and int(gpu.get('memory_mib')) >= C.MIN_GPU_MEMORY_MIB[1]
    except (TypeError, ValueError):
        gpu_ok = False
    if not (gpu_ok and bf16.get('bf16_supported') is True and bf16.get('matmul_ok') is True):
        problems.append('the GPU checks of the report')
    for name, want in MIN_TESTS.items():
        d = (by_name.get(name) or [{}])[0].get('detail') or {}
        if not (isinstance(d.get('tests'), int) and d['tests'] >= want and d.get('failed') == 0):
            problems.append(f'the test counts of {name}')
    if problems:
        raise StageFailed('the self-check of this bundle does not qualify: ' + '; '.join(problems))
    return dict(marker=m, report_checks=len(checks))


def check_gates(s, registration_url):
    """The evaluation starts only with the address of the registration and a passed self-check of this bundle."""
    url = check_registration_url(registration_url)
    passed = read_self_check(s)
    return dict(registration=url, **passed)


def evaluate(s, registration_url, batch, harness=None, kind='hubble', fetch=fetch_model, sleep=time.sleep,
             capacity=capacity_pass, free=free_model):
    """Section 5 for one batch, then the analysis when all 136 pairs are done. Resumable."""
    if batch not in C.BATCHES:
        raise StageFailed(f'unknown batch {batch!r}')
    gates = check_gates(s, registration_url)
    s.write('evaluation_start', dict(registration=gates['registration'], self_check=gates['marker'], batch=batch,
                                     started_utc=utc_now(), hugging_face_token=s.token_record))
    s.eval_root.mkdir(parents=True, exist_ok=True)
    env_checks = []
    capacity_done = False
    for role in C.BATCHES[batch]:
        done = current_manifests(s, [role])
        todo = [t for t in C.TASK_ORDER if done[f'{role}/{t}'] is None]
        if todo:
            rec = fetch(s, role)
            if batch == 2 and not capacity_done:
                capacity(s, role, required=True, snapshot=rec['snapshot'])
                capacity_done = True
        for task in todo:
            run_pair_with_retries(s, s.eval_root, role, task, sleep=sleep, kind=kind, harness=harness)
        env_checks.append(env_check_step(s, role))
        free(s, role)
    report = analysis_step(s)
    index = export_for_local_check(s)
    s.write('evaluation_end', dict(finished_utc=utc_now(), batch=batch, export=index, environment_checks=env_checks,
                                   analysis_complete=report is not None))
    return dict(batch=batch, environment_checks=env_checks, report=report)
