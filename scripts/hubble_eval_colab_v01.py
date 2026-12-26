"""Driver of the two Colab notebooks of the Hubble 1B/100B evaluation (design v03, sections 3, 5, 8 and 10).

self_check   builds the frozen environment, checks the GPU, the packages, the task configuration, the test sets, the
             frozen item mapping (the harness with its dummy model on every item of the eight tasks, through the runner),
             runs every simulation test, runs the format check with a randomly initialised model on the GPU, and
             downloads the four models at their pinned commits, checks every file and loads their structure on the
             meta device. No Hubble model is evaluated: no forward pass of any Hubble model is run.
evaluate     after registration and a passed self-check of the same bundle: P (eight tasks), the environment check
             (recorded before S starts), S, C1, C2, then the frozen analysis. Resumable: a pair that is done is
             skipped; a pair that is not is run again from the start.

Standard library only: it runs under the host Python of Colab and starts every step that needs the evaluation
environment as a subprocess of the virtual environment it builds.
"""
import datetime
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
import hubble_eval_common_v01 as C  # noqa: E402

UV_URL = 'https://github.com/astral-sh/uv/releases/download/0.11.8/uv-x86_64-unknown-linux-gnu.tar.gz'
UV_SHA256 = '56dd1b66701ecb62fe896abb919444e4b83c5e8645cca953e6ddd496ff8a0feb'
UV_BYTES = 24147124
PYTHON_REQUEST = 'cpython-3.12.11-linux-x86_64-gnu'
PYTHON_VERSION = '3.12.11'
EXCLUDE_NEWER = '2025-07-01T00:00:00Z'  # also bounds the build dependencies of the harness, installed from git
MAX_ATTEMPTS_PER_SESSION = 3
RETRY_WAITS_S = (60, 300)
MIN_GPU_MEMORY_MIB = 15000
EXPORT_PART_BYTES = 3_500_000


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


class StageFailed(RuntimeError):
    pass


class Session:
    """One notebook session: local working directory, records mirrored to persistent storage with read-back."""

    def __init__(self, project, persistent_base, local_base, mode, bundle_sha256):
        self.project = Path(project)
        self.mode = mode
        self.bundle_sha256 = bundle_sha256
        self.run_id = (f'hubble_eval_{mode}_' + datetime.datetime.now(datetime.timezone.utc).strftime(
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
                     'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
                     'HF_DATASETS_OFFLINE'):
            env.pop(name, None)
        for name in list(env):
            if name.startswith('UV_'):
                env.pop(name)
        env.update(HF_HOME=str(self.local / 'hf_home'), HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                   CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1', BUNDLE_SHA256=bundle_sha256,
                   UV_PYTHON_INSTALL_DIR=str(self.local / 'managed_python'), UV_CACHE_DIR=str(self.local / 'uv_cache'),
                   UV_NO_CONFIG='1')
        self.env = env
        self.py = None
        self.write('session', dict(run_id=self.run_id, mode=mode, bundle_sha256=bundle_sha256, started_utc=utc_now(),
                                   host_python=sys.version))

    def scripts(self, name):
        return str(self.project / 'scripts' / name)

    def write(self, name, value):
        (self.records / f'{name}.json').parent.mkdir(parents=True, exist_ok=True)
        C.write_json_atomic(self.records / f'{name}.json', value)
        self.mirror()

    def mirror(self):
        """Copy new or changed records to the session directory on persistent storage and read each copy back."""
        for p in sorted(self.records.rglob('*')):
            if not p.is_file() or p.name.endswith('.tmp'):
                continue
            rel = p.relative_to(self.records).as_posix()
            digest = C.sha256_file(p)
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
        self.stages.append(dict(stage=name, returncode=code, seconds=round(time.monotonic() - t0, 1), utc=utc_now()))
        self.write('stages', self.stages)
        print(f'{name}: {code} ({round(time.monotonic() - t0, 1)} s)', flush=True)
        if check and code != 0:
            raise StageFailed(f'stage {name} failed ({code}); last lines:\n' +
                              log.read_text(errors='replace')[-2500:])
        return code, log

    def output(self, name, cmd, timeout):
        """Run a step and return its standard output (the step must print JSON on its last line)."""
        _, log = self.run(name, cmd, timeout)
        lines = [line for line in log.read_text(errors='replace').splitlines() if line.strip()]
        return json.loads(lines[-1])

    def output_retry(self, name, cmd, timeout, sleep=time.sleep):
        """A step that downloads from the Hub: up to three attempts (waits of 1 and 5 minutes) when it fails."""
        for attempt in range(MAX_ATTEMPTS_PER_SESSION):
            if attempt:
                sleep(RETRY_WAITS_S[attempt - 1])
            try:
                return self.output(f'{name}_{attempt + 1}', cmd, timeout)
            except StageFailed:
                if attempt == MAX_ATTEMPTS_PER_SESSION - 1:
                    raise


# ------------------------------------------------------------------------------------------------------------- GPU
def gpu_check(s):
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
    if info['memory_mib'] < MIN_GPU_MEMORY_MIB:
        raise StageFailed(f'at least 16 GB of GPU memory is required; got {memory} MiB')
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
    freeze = [l.strip() for l in log.read_text().splitlines()
              if re.match(r'^[A-Za-z0-9][A-Za-z0-9_.\-]*(==| @ )', l.strip())]  # uv also prints a status line
    want = [l.strip() for l in lock.read_text().splitlines() if l.strip() and not l.strip().startswith('#')]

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


# -------------------------------------------------------------------------------------------- test sets and models
DATASET_CODE = r"""
import hashlib, json, sys
from huggingface_hub import hf_hub_download
pins, out = json.loads(sys.argv[1]), {}
for ds, p in pins.items():
    path = hf_hub_download(p['repo'], p['file'], repo_type='dataset', revision=p['revision'], token=False)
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
repo, commit, weights_sha, weights_bytes, others = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5])
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''): h.update(b)
    return h.hexdigest()
rec, ok = {}, True
listed = sorted(f.rfilename for f in HfApi().model_info(repo, revision=commit, files_metadata=False, token=False).siblings)
expected = sorted(list(others) + ['model.safetensors'])
rec['files_at_commit'] = listed
ok &= listed == expected
for name in expected:
    link = Path(hf_hub_download(repo, name, revision=commit, token=False))
    p = link.resolve()
    if name == 'model.safetensors':
        r = dict(bytes=p.stat().st_size, sha256=sha256(p))
        r['ok'] = r['bytes'] == weights_bytes and r['sha256'] == weights_sha
    else:
        data = p.read_bytes()
        r = dict(bytes=len(data), git_blob=hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest())
        r['ok'] = [r['git_blob'], r['bytes']] == list(others[name])
    ok &= r['ok']
    rec[name] = r
    snapshot = str(link.parent)
rec['snapshot_is_commit'] = Path(snapshot).name == commit
refs = HfApi().list_repo_refs(repo, token=False)
rec['tag_step48000_now'] = next((t.target_commit for t in refs.tags if t.name == 'step48000'), None)
rec['snapshot'] = snapshot
rec['ok'] = bool(ok and rec['snapshot_is_commit'])
print(json.dumps(rec))
"""

STRUCTURE_CODE = r"""
import json, sys, torch, transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
snap = sys.argv[1]
cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
cls = getattr(transformers, cfg.architectures[0])  # import the class before the meta-device context
with torch.device('meta'):
    model = cls(cfg)
expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
with safe_open(snap + '/model.safetensors', framework='pt') as f:
    got = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    dtypes = sorted({f.get_slice(k).get_dtype() for k in f.keys()})
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
missing, unexpected = sorted(set(expected) - set(got)), sorted(set(got) - set(expected))
shape_diff = sorted(k for k in expected if k in got and expected[k] != got[k])
n = 0
for shape in got.values():
    m = 1
    for d in shape: m *= d
    n += m
print(json.dumps(dict(architecture=cfg.architectures, model_type=cfg.model_type, tensors=len(got), parameters=n,
                      dtypes=dtypes, missing=missing, unexpected=unexpected, shape_differs=shape_diff,
                      tokenizer_size=len(tok), eos=tok.eos_token, forward_pass_run=False,
                      ok=not missing and not unexpected and not shape_diff)))
"""


def fetch_model(s, role, structure=False):
    m = C.MODELS[role]
    others = {k: list(v) for k, v in C.MODEL_OTHER_FILES.items()}
    rec = s.output_retry(f'model_{role}_download', [str(s.py), '-I', '-B', '-c', MODEL_CODE, m['repo'], m['commit'],
                                              m['weights_sha256'], str(C.WEIGHTS_BYTES), json.dumps(others)], 7200)
    if structure:
        rec['structure'] = s.output(f'model_{role}_structure', [str(s.py), '-I', '-B', '-c', STRUCTURE_CODE,
                                                                rec['snapshot']], 1800)
    rec['tag_moved'] = rec['tag_step48000_now'] != m['commit']
    s.write(f'model_{role}', rec)
    if not rec['ok'] or (structure and not rec['structure']['ok']):
        raise StageFailed(f'model {role} differs from its pins: ' + json.dumps(rec)[:2000])
    return rec


# ---------------------------------------------------------------------------------------------------- model-task runs
def runner_cmd(s, root, work, role, task, kind='hubble', model_path=None, device=None, dtype=None, limit=None,
               harness=None):
    cmd = [str(s.py), '-I', '-B', s.scripts('hubble_eval_runner_v01.py'), 'run', '--root', str(root), '--work', str(work),
           '--role', role, '--task', task, '--kind', kind, '--task-dir', str(s.project / C.TASK_DIR),
           '--mapping', str(s.project / C.MAPPING_DIR)]
    if model_path:
        cmd += ['--model-path', str(model_path)]
    if device:
        cmd += ['--device', device]
    if dtype:
        cmd += ['--dtype', dtype]
    if limit is not None:
        cmd += ['--limit', str(limit)]
    return cmd + ['--harness'] + (harness or [str(s.py), '-I', '-B', '-B', '-m', 'lm_eval'])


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


def pair_done(s, root, role, task):
    cmd = [str(s.py), '-I', '-B', '-c', 'import json, sys; sys.path.insert(0, sys.argv[1]); '
           'import hubble_eval_runner_v01 as R; mp = R.load_mapping_with_hash(sys.argv[3]); '
           'rep = R.inspect_pair(sys.argv[2], sys.argv[4], sys.argv[5], mp, R.model_spec("hubble", role=sys.argv[4])); '
           'print(json.dumps(dict(done=len(rep["valid"]) == 1)))',
           str(s.project / 'scripts'), str(root), str(s.project / C.MAPPING_DIR), role, task]
    return s.output(f'status_{role}_{task}', cmd, 1800)['done']


# ------------------------------------------------------------------------------------------------------- analysis
def recorded(directory, names):
    """A record directory is valid when RECORD.json lists exactly these files with matching SHA-256."""
    rp = Path(directory) / 'RECORD.json'
    if not rp.exists():
        return False
    try:
        rec = json.loads(rp.read_text())
        return sorted(rec['files']) == sorted(names) and all(
            C.sha256_file(Path(directory) / n) == h for n, h in rec['files'].items())
    except Exception:  # noqa: BLE001
        return False


def write_record(directory, names, extra):
    files = {n: C.sha256_file(Path(directory) / n) for n in names}
    C.write_json_atomic(Path(directory) / 'RECORD.json', dict(files=files, recorded_utc=utc_now(), **extra))
    if not recorded(directory, names):
        raise StageFailed('read-back of a record differs: ' + str(directory))


def analysis_step(s, kind, roles):
    """kind 'env_check' (P only) or 'analysis' (four models). Exported item scores and the result, recorded together."""
    target = s.eval_root / kind
    stage = 'env-check' if kind == 'env_check' else 'full'
    out_name = 'ENV_CHECK.json' if kind == 'env_check' else 'RESULT.json'
    names = ['SCORES.csv.gz', 'SCORES.csv.gz.sources.json', out_name]
    if recorded(target, names):
        print(kind, 'already recorded', flush=True)
        return json.loads((target / out_name).read_text())
    if target.exists():
        aside = s.eval_root / 'moved_aside' / f'{kind}_{utc_stamp()}'
        aside.parent.mkdir(parents=True, exist_ok=True)
        os.replace(target, aside)
    tmp = s.local / f'{kind}_tmp'
    tmp.mkdir()
    a = s.scripts('hubble_eval_analysis_v01.py')
    s.run(f'{kind}_export', [str(s.py), '-I', '-B', a, 'export', '--root', str(s.eval_root), '--mapping',
                             str(s.project / C.MAPPING_DIR), '--out', str(tmp / 'SCORES.csv.gz'),
                             '--roles', ','.join(roles)], 3600)
    s.run(f'{kind}_run', [str(s.py), '-I', '-B', a, stage, '--scores', str(tmp / 'SCORES.csv.gz'), '--mapping',
                          str(s.project / C.MAPPING_DIR), '--table', str(s.project / C.PUBLIC_TABLE),
                          '--out', str(tmp / out_name)], 7200)
    target.mkdir(parents=True)
    for n in names:
        shutil.copyfile(tmp / n, target / n)
    write_record(target, names, dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256, roles=list(roles)))
    return json.loads((target / out_name).read_text())


def export_for_local_check(s):
    """Manifests, records and results of the evaluation, packed and split into parts for transfer."""
    export = s.local / 'export'
    export.mkdir()
    archive = export / 'hubble_eval_v01_results.tar.xz'
    with tarfile.open(archive, 'w:xz') as t:
        for p in sorted(s.eval_root.rglob('*')):
            rel = p.relative_to(s.eval_root)
            if p.is_file() and (p.name.endswith('.manifest.json') or rel.parts[0] in ('env_check', 'analysis')):
                t.add(p, arcname='evaluation/' + rel.as_posix(), recursive=False)
        for p in sorted(s.records.rglob('*')):
            if p.is_file():
                t.add(p, arcname='session/' + p.relative_to(s.records).as_posix(), recursive=False)
    data = archive.read_bytes()
    parts = []
    for k in range(0, len(data), EXPORT_PART_BYTES):
        part = export / f'hubble_eval_v01_results.tar.xz.part{len(parts):02d}'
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
def self_check(s, uv=None, check_gpu=True, device='cuda:0', dtype='bfloat16', fetch_models=True):
    """Every check before registration; no Hubble model is evaluated."""
    checks = []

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

    if check_gpu and not check('gpu', lambda: gpu_check(s)):
        return finish_self_check(s, checks)
    if not check('environment', lambda: {k: v for k, v in build_environment(s, uv=uv)[1].items() if k != 'freeze'}):
        return finish_self_check(s, checks)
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
        s.run(name, [str(s.py), '-I', '-B', s.scripts(script), '--report', str(rep)] + extra, 10800)
        r = json.loads(rep.read_text())
        s.mirror()
        if r['failed']:
            raise StageFailed(f"{r['failed']} of {r['tests']} tests failed")
        return dict(tests=r['tests'], failed=r['failed'])
    check('simulation_tests_runner', lambda: tests('tests_runner', 'test_hubble_eval_runner_v01.py', [
        '--real-harness', str(s.py), '--task-dir', str(s.project / C.TASK_DIR), '--mapping',
        str(s.project / C.MAPPING_DIR)]))
    check('simulation_tests_analysis', lambda: tests('tests_analysis', 'test_hubble_eval_analysis_v01.py', [
        '--mapping', str(s.project / C.MAPPING_DIR), '--table', str(s.project / C.PUBLIC_TABLE)]))
    check('simulation_tests_driver', lambda: tests('tests_driver', 'test_hubble_eval_driver_v01.py', [
        '--python', str(s.py)]))
    model_records = {}
    if fetch_models:
        for role in C.ROLE_ORDER:
            check(f'model_{role}_pinned_files_and_structure',
                  lambda role=role: model_records.setdefault(role, fetch_model(s, role, structure=True)))
    tok_dir = model_records.get('P', {}).get('snapshot')

    def tiny():
        tdir = s.local / 'tiny_model'
        s.run('tiny_model_build', [str(s.py), '-I', '-B', s.scripts('hubble_eval_tiny_model_v01.py'), '--tokenizer-dir',
                                   str(tok_dir or s.local / 'tokenizer'), '--out', str(tdir)], 1800)
        out = {}
        for task in C.TASK_ORDER:
            r = run_pair_with_retries(s, root, 'TINY', task, kind='local', model_path=tdir, device=device,
                                      dtype=dtype, limit=8)
            out[task] = r['outcome']
        return out
    if tok_dir or (s.local / 'tokenizer').exists():
        check('format_check_random_model_first_8_items', tiny)
    return finish_self_check(s, checks)


def verify_task_config(s):
    rec = json.loads((s.project / 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json').read_text())
    base = s.project / C.TASK_DIR
    files = sorted(p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file())
    if files != sorted(rec['files']):
        raise StageFailed('task configuration files differ from the record')
    for rel, e in rec['files'].items():
        if C.sha256_file(base / rel) != e['copy_sha256']:
            raise StageFailed('task configuration file differs: ' + rel)
    return dict(files=len(files))


def finish_self_check(s, checks):
    passed = bool(checks) and all(c['passed'] for c in checks)
    names = {c['check'] for c in checks}
    complete = {'environment', 'task_configuration_files', 'test_set_files',
                'frozen_mapping_through_runner_with_dummy_model', 'simulation_tests_runner',
                'simulation_tests_analysis', 'simulation_tests_driver'} <= names
    report = dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256, finished_utc=utc_now(), passed=passed and complete,
                  checks=checks, hubble_models_evaluated=False)
    s.write('SELF_CHECK_REPORT', report)
    if report['passed']:
        C.write_json_atomic(s.base / f'SELF_CHECK_PASSED_{s.bundle_sha256[:16]}.json',
                            dict(run_id=s.run_id, bundle_sha256=s.bundle_sha256, finished_utc=report['finished_utc'],
                                 report_sha256=C.sha256_file(s.records / 'SELF_CHECK_REPORT.json')))
    return report


# -------------------------------------------------------------------------------------------------------- evaluation
def check_gates(s, registration_url):
    """The evaluation starts only with the address of the registration and a passed self-check of this bundle."""
    if not (registration_url.startswith('https://osf.io/') or registration_url.startswith('https://doi.org/')):
        raise StageFailed('enter the address of the registration (https://osf.io/...) before evaluating')
    marker = s.base / f'SELF_CHECK_PASSED_{s.bundle_sha256[:16]}.json'
    if not marker.exists() or json.loads(marker.read_text())['bundle_sha256'] != s.bundle_sha256:
        raise StageFailed('no passed self-check of this bundle on persistent storage; run the self-check first')
    return json.loads(marker.read_text())


P_MANIFEST_CODE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import hubble_eval_common_v01 as C, hubble_eval_runner_v01 as R
mp = R.load_mapping_with_hash(sys.argv[3])
out = {}
for task in C.TASK_ORDER:
    rep = R.inspect_pair(sys.argv[2], 'P', task, mp, R.model_spec('hubble', role='P'))
    out[task] = (C.sha256_file(R.pair_dir(sys.argv[2], 'P', task) / (rep['valid'][0]['attempt'] + '.manifest.json'))
                 if len(rep['valid']) == 1 else None)
print(json.dumps(out))
"""


def env_check_is_current(s):
    """The recorded environment check was computed from the outputs of P that are on storage now."""
    rec = json.loads((s.eval_root / 'env_check' / 'SCORES.csv.gz.sources.json').read_text())
    now = s.output('p_manifests', [str(s.py), '-I', '-B', '-c', P_MANIFEST_CODE, str(s.project / 'scripts'),
                                   str(s.eval_root), str(s.project / C.MAPPING_DIR)], 3600)
    return all(now[t] is not None and rec['sources'].get(f'P/{t}', {}).get('manifest_sha256') == now[t]
               for t in C.TASK_ORDER)


def evaluate(s, registration_url, harness=None, kind='hubble', fetch=fetch_model, sleep=time.sleep):
    """Section 5 order: P, the environment check (recorded), S, C1, C2, the analysis. Resumable."""
    passed = check_gates(s, registration_url)
    s.write('evaluation_start', dict(registration=registration_url, self_check=passed, started_utc=utc_now()))
    s.eval_root.mkdir(parents=True, exist_ok=True)
    for role in C.ROLE_ORDER:
        if role != 'P' and not recorded(s.eval_root / 'env_check', ['SCORES.csv.gz', 'SCORES.csv.gz.sources.json',
                                                                     'ENV_CHECK.json']):
            raise StageFailed('the environment check is not recorded; S, C1 and C2 wait for it')
        if role != 'P' and not env_check_is_current(s):
            raise StageFailed('the outputs of P on storage differ from those of the recorded environment check; '
                              'decide by hand before S, C1 and C2 continue')
        todo = [t for t in C.TASK_ORDER if not pair_done(s, s.eval_root, role, t)]
        if todo:
            fetch(s, role)
        for task in todo:
            run_pair_with_retries(s, s.eval_root, role, task, sleep=sleep, kind=kind, harness=harness)
        if role == 'P':
            env = analysis_step(s, 'env_check', ['P'])
            print('environment check:', env['environment_check']['status'], flush=True)
    result = analysis_step(s, 'analysis', list(C.ROLE_ORDER))
    index = export_for_local_check(s)
    s.write('evaluation_end', dict(finished_utc=utc_now(), export=index,
                                   hypotheses={h['id']: h['status'] for h in result['hypotheses']}))
    return result
