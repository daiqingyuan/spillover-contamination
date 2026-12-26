# Public copy (2026-12-23); the original, SHA-256 caecc7a7d32168983fecd35fe2c085586aa517abe4a2587e5ebc3b9dc588084a, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the TPAMI learning-rate pilot bundle (one ZIP) and its single Colab notebook; runs no model.

Reuses the reviewed uv/CPython bootstrap code of scripts/build_scientific_colab_bundle_v01.py and the Block-1
pinned CUDA torch wheel. Two isolated environments: 'chronos' (exact Block-1 stack, native Chronos-2 path) and
'newfam' (TimesFM 2.5, Moirai-2, TiRex adapters). Jobs come from scripts/run_tpami_lr_pilot_v01.py --list; the first
failed job stops the run. Results are packed on Drive in parts of at most 3.5 MB for local verification.
Usage (project root): python3 scripts/build_tpami_lr_pilot_colab_v01.py
"""
from pathlib import Path
import hashlib, io, json, re, stat, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_scientific_colab_bundle_v01 as reviewed  # UV_BOOTSTRAP_CODE, CREATE_TRAINING_ENV_CODE

PREFIX = 'Pretraining_Exposure_Audit/'
ZIP_NAME = 'pretraining_exposure_tpami_lr_pilot_v01.zip'
MANIFEST_NAME = 'tpami_lr_pilot_bundle_manifest_v01.json'
NOTEBOOK_NAME = '16_colab_tpami_lr_pilot_v01.ipynb'
INSTRUCTIONS_NAME = 'START_HERE_TPAMI_LR_PILOT_v01.txt'
ZIP_DATE = (2026, 11, 7, 0, 0, 0)
FILES = ['protocol/tpami_lr_pilot_design_v01.json',
         'scripts/run_tpami_lr_pilot_v01.py', 'scripts/tpami_model_adapters_v01.py',
         'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py',
         'data/controlled/real_exposure_v01/world_01/evaluation.npz', 'data/controlled/real_exposure_v01/world_01/world_metadata.json',
         'data/controlled/real_exposure_v01/world_01/C/train.npz', 'data/controlled/real_exposure_v01/world_01/C/schedule.json']
DATA_DIRS = ['data/controlled/tpami_lr_pilot_v01']
MODELS = {
    'autogluon/chronos-2': ('60088152a34e242427b44c3100014473a0157d53', {
        'config.json': (1067, 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'),
        'model.safetensors': (477930472, 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42')}),
    'google/timesfm-2.5-200m-pytorch': ('1d952420fba87f3c6dee4f240de0f1a0fbc790e3', {
        'config.json': (475, 'cd3315b760d5cc7e278d7afdf41b897031ced888fc6c115bd9b3ac0ea2c47408'),
        'model.safetensors': (925181104, '2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8')}),
    'Salesforce/moirai-2.0-R-small': ('30f43ff08c8494f4943ae1521e9d4e94a0fbb389', {
        'config.json': (291, '6b74b03c8ec199fabc352c0203465958142ca468183da68549652734836f853d'),
        'model.safetensors': (45557824, 'fb5652a3db8ea572606221b7cb1e77bb8962b168e4d4cc752cf31ceb04074669')}),
    'NX-AI/TiRex': ('63c740922493f5fbe60b277609ec62babfba2762', {
        'model.ckpt': (141230262, 'b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314'),
        'LICENSE': (7362, '1e5c072a7193944da8366ebbdf857e572eb6ce5916a219ee66961749d92a0e4e')}),
}
TORCH_PIN, TORCH_SHA = 'torch==2.15.0+cu132', '84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96'
CHRONOS_PACKAGES = ['chronos-forecasting==2.3.2', 'transformers==5.22.1', 'accelerate==1.15.0', 'numpy==2.5.4', 'pandas==3.1.0',
                    'einops==0.8.2', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']
NEW_PACKAGES = ['numpy==2.5.4', 'pandas==2.3.3', 'timesfm==3.0.2', 'tirex-ts==1.4.2', 'einops==0.8.2', 'jaxtyping==0.3.11',
                'gluonts==0.17.0', 'lightning==2.6.6', 'huggingface-hub==2.4.0', 'safetensors==0.8.0', 'scipy==1.18.1',
                'scikit-learn==1.9.1', 'orjson==3.13.0']
NO_DEPS_PACKAGES = ['uni2ts==2.0.0']
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
sha = lambda b: hashlib.sha256(b).hexdigest()

SETUP = r'''import datetime, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path, PurePosixPath
from google.colab import drive
drive.mount('/content/drive')
DRIVE_PROJECT = Path('/content/drive/MyDrive/Pretraining_Exposure_Audit')
ZIP_NAME, ZIP_SHA = __ZIP_NAME__, __ZIP_SHA__
RUN_PREFIX = 'tpami_lr_pilot_v01_'
RUNS = DRIVE_PROJECT / 'runs'
previous = sorted(p.parent.name for p in RUNS.glob(RUN_PREFIX + '*/SCIENCE_STARTED')) if RUNS.exists() else []
if previous:
    raise RuntimeError('A previous pilot run already started its jobs; do not rerun: ' + ', '.join(previous))
payload = (DRIVE_PROJECT / ZIP_NAME).read_bytes()
if hashlib.sha256(payload).hexdigest() != ZIP_SHA:
    raise RuntimeError('Bundle SHA-256 differs from the notebook pin; nothing was extracted')
RUN_ID = RUN_PREFIX + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
LOCAL = Path('/content') / RUN_ID
BUNDLE, EVIDENCE, OUT = LOCAL / 'bundle', LOCAL / 'evidence', LOCAL / 'out'
for p in (BUNDLE, EVIDENCE / 'logs', OUT):
    p.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    names = z.namelist()
    if any(not n.startswith('Pretraining_Exposure_Audit/') or '..' in PurePosixPath(n).parts for n in names):
        raise RuntimeError('Unexpected path in bundle')
    z.extractall(BUNDLE)
PROJECT = BUNDLE / 'Pretraining_Exposure_Audit'
CHECKS = json.loads((PROJECT / 'SOURCE_CHECKSUMS.json').read_text())
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''): h.update(block)
    return h.hexdigest()
for rel, digest in CHECKS.items():
    if sha_file(PROJECT / rel) != digest: raise RuntimeError('Bundle file differs: ' + rel)
extracted = sorted(str(p.relative_to(PROJECT)) for p in PROJECT.rglob('*') if p.is_file())
if extracted != sorted(list(CHECKS) + ['SOURCE_CHECKSUMS.json']): raise RuntimeError('Bundle file list differs')
(PROJECT / 'evidence/controlled_startup').mkdir(parents=True)
for p in PROJECT.rglob('*'):
    if p.is_file(): p.chmod(0o444)
DRIVE_RUN = RUNS / RUN_ID
DRIVE_RUN.mkdir(parents=True, exist_ok=False)
def write_json(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n'); tmp.replace(path)
MIRRORED = {}
def mirror():
    """Copy new or changed evidence/output files to Drive and read each copy back."""
    copied = 0
    for base, name in ((EVIDENCE, 'evidence'), (OUT, 'out')):
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.name.endswith('.tmp'): continue
            rel = name + '/' + str(p.relative_to(base))
            digest = sha_file(p)
            if MIRRORED.get(rel) == digest: continue
            dest = DRIVE_RUN / rel; dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            if sha_file(dest) != digest: raise RuntimeError('Drive readback differs: ' + rel)
            MIRRORED[rel] = digest; copied += 1
    write_json(DRIVE_RUN / 'MIRROR_RECEIPT.json', dict(files=MIRRORED, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return copied
STAGES = []
def supervise(name, cmd, timeout, env):
    t0 = time.monotonic(); log = EVIDENCE / 'logs' / (name + '.log')
    with open(log, 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    STAGES.append(dict(stage=name, returncode=rc, seconds=round(time.monotonic() - t0, 1)))
    write_json(EVIDENCE / 'stages.json', STAGES)
    tail = log.read_text(errors='replace')[-1500:]
    print(name, rc, round(time.monotonic() - t0, 1), 's');
    if rc != 0:
        mirror()
        raise RuntimeError(f'Stage {name} failed ({rc}); log tail:\n' + tail)
    return log
write_json(EVIDENCE / 'run.json', dict(run_id=RUN_ID, zip_name=ZIP_NAME, zip_sha256=ZIP_SHA, host_python=sys.version,
                                        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print('bundle verified;', len(CHECKS), 'files; run', RUN_ID, '; mirrored', mirror())
'''

GPU = r'''ALLOWED_GPUS = __ALLOWED_GPUS__
q = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                   capture_output=True, text=True, timeout=30, check=True)
rows = [r.strip() for r in q.stdout.splitlines() if r.strip()]
if len(rows) != 1: raise RuntimeError('Exactly one GPU is required: ' + repr(rows))
GPU_NAME, DRIVER, MEMORY = [x.strip() for x in rows[0].split(',')]
if GPU_NAME not in ALLOWED_GPUS: raise RuntimeError('Allocate an A100 (SXM4 40GB or 80GB); got ' + GPU_NAME)
if int(DRIVER.split('.')[0]) < 580: raise RuntimeError('NVIDIA driver >= 580 required for CUDA 13.2; got ' + DRIVER)
write_json(EVIDENCE / 'gpu.json', dict(name=GPU_NAME, driver=DRIVER, memory=MEMORY, bound_for_all_jobs=True))
print('GPU', GPU_NAME, 'driver', DRIVER); mirror()
'''

INSTALL = r'''UV_BOOTSTRAP_CODE = __UV_BOOTSTRAP_CODE__
CREATE_TRAINING_ENV_CODE = __CREATE_TRAINING_ENV_CODE__
TOOLS_DIR, MANAGED_PYTHON = LOCAL / 'bootstrap_tools', LOCAL / 'managed_python'
UV = TOOLS_DIR / 'uv'
ENV = dict(os.environ)
for name in ['PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
             'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']:
    ENV.pop(name, None)
for name in list(ENV):
    if name.startswith('UV_'): ENV.pop(name)
ENV.update(HF_HOME=str(LOCAL / 'hf_cache'), HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
           CUDA_VISIBLE_DEVICES='0', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1',
           UV_PYTHON_INSTALL_DIR=str(MANAGED_PYTHON), UV_CACHE_DIR=str(LOCAL / 'uv_cache'), UV_NO_CONFIG='1')
supervise('00a_bootstrap_uv', [sys.executable, '-I', '-c', UV_BOOTSTRAP_CODE, str(TOOLS_DIR)], 300, ENV)
supervise('00b_install_python312', [str(UV), '--no-config', 'python', 'install', '--no-bin', '--no-registry',
          'cpython-3.12.11-linux-x86_64-gnu'], 600, ENV)
TORCH_PIN, TORCH_SHA = __TORCH_PIN__, __TORCH_SHA__
PY = {}
for env_name, packages, no_deps in (('chronos', __CHRONOS_PACKAGES__, []), ('newfam', __NEW_PACKAGES__, __NO_DEPS__)):
    venv, ev = LOCAL / ('venv_' + env_name), EVIDENCE / ('env_' + env_name)
    ev.mkdir()
    supervise(f'01_create_venv_{env_name}', [sys.executable, '-I', '-c', CREATE_TRAINING_ENV_CODE, str(UV), str(MANAGED_PYTHON), str(venv), str(ev)], 180, ENV)
    py = venv / 'bin/python'; PY[env_name] = py
    supervise(f'02_install_torch_{env_name}', [str(py), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
              '--index-url', 'https://download.pytorch.org/whl/cu132', '--report', str(ev / 'torch_install_report.json'), TORCH_PIN], 1800, ENV)
    rep = json.loads((ev / 'torch_install_report.json').read_text())
    recs = [r for r in rep['install'] if r['metadata']['name'].lower() == 'torch']
    if len(recs) != 1 or recs[0]['download_info']['archive_info']['hashes']['sha256'] != TORCH_SHA:
        mirror(); raise RuntimeError('Installed torch wheel differs from the reviewed CUDA 13.2 wheel')
    (ev / 'torch_constraint.txt').write_text(TORCH_PIN + '\n')
    supervise(f'03_install_packages_{env_name}', [str(py), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
              '--index-url', 'https://pypi.org/simple', '--constraint', str(ev / 'torch_constraint.txt'),
              '--report', str(ev / 'packages_install_report.json')] + packages, 1800, ENV)
    if no_deps:
        supervise(f'03b_install_no_deps_{env_name}', [str(py), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--no-deps',
                  '--index-url', 'https://pypi.org/simple'] + no_deps, 600, ENV)
    check = subprocess.run([str(py), '-m', 'pip', 'check'], capture_output=True, text=True, timeout=120, env=ENV)
    lines = [l for l in (check.stdout + check.stderr).splitlines() if l.strip() and not l.startswith('No broken requirements')]
    (ev / 'pip_check.txt').write_text(check.stdout + check.stderr)
    unexpected = [l for l in lines if not l.startswith('uni2ts 2.0.0 ')]
    if unexpected: mirror(); raise RuntimeError(f'pip check ({env_name}) reports unexpected problems: ' + repr(unexpected))
    freeze = subprocess.run([str(py), '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True, timeout=120, env=ENV, check=True)
    (ev / 'pip_freeze.txt').write_text(freeze.stdout)
print('environments ready:', {k: str(v) for k, v in PY.items()}); mirror()
'''

DOWNLOAD = r'''MODELS = __MODELS__
DOWNLOAD_CODE = r"""import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
models, out = json.loads(sys.argv[1]), Path(sys.argv[2])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''): h.update(block)
    return h.hexdigest()
record = {}
for repo, (rev, files) in models.items():
    for name, (size, digest) in files.items():
        p = Path(hf_hub_download(repo, name, revision=rev, token=False)).resolve()
        got = dict(revision=rev, bytes=p.stat().st_size, sha256=sha(p))
        record[repo + '/' + name] = got
        if got['bytes'] != size or got['sha256'] != digest:
            out.write_text(json.dumps(record, indent=1)); raise SystemExit('Model file differs from pin: ' + repo + '/' + name)
out.write_text(json.dumps(record, indent=1) + '\n'); print('verified', len(record), 'model files')
"""
supervise('04_download_models', [str(PY['newfam']), '-I', '-c', DOWNLOAD_CODE, json.dumps(MODELS), str(EVIDENCE / 'models.json')], 3600, ENV)
JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
mirror()
'''

GATES = r'''RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01.py'
JOBS = json.loads(subprocess.run([str(PY['newfam']), str(RUNNER), '--list'], capture_output=True, text=True, check=True,
                                 timeout=120, env=JOB_ENV).stdout)
write_json(EVIDENCE / 'job_list.json', JOBS)
for job in [j for j in JOBS if j['kind'] == 'gate']:
    supervise(job['id'], [str(PY['newfam']), str(RUNNER), '--job', job['id'], '--out', str(OUT)], 1800, JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    if r['status'] != 'passed' or r.get('gate_passed') is not True or r['environment']['gpu'] != GPU_NAME:
        mirror(); raise RuntimeError('Gate did not pass: ' + job['id'])
gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_pilot_chronos2_gate_' + RUN_ID)
supervise('gate_chronos2_two_updates', [str(PY['chronos']), str(PROJECT / 'scripts/smoke_real_exposure_cuda_v01.py'), '--output', str(gate_dir)], 300, JOB_ENV)
g = json.loads((gate_dir / 'result.json').read_text())
shutil.copytree(gate_dir, EVIDENCE / 'chronos2_gate')
if g['status'] != 'passed': mirror(); raise RuntimeError('Chronos-2 two-update gate did not pass')
print('all engineering gates passed on', GPU_NAME); mirror()
'''

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
TIMEOUTS = dict(chronos2=1800, timesfm25=1500, moirai2=1500, tirex=2400)
t_start = time.monotonic()
for i, job in enumerate([j for j in JOBS if j['kind'] != 'gate'], 1):
    py = PY['chronos'] if job['family'] == 'chronos2' else PY['newfam']
    supervise(job['id'], [str(py), str(RUNNER), '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    if r['status'] != 'passed' or r['environment']['gpu'] != GPU_NAME:
        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])
    mirror()
    print(f'[{i}] {job["id"]} passed; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
mirror()
'''

EXPORT = r'''import tarfile
EXPORT = LOCAL / 'export'; EXPORT.mkdir()
archive = EXPORT / 'tpami_lr_pilot_results.tar.xz'
with tarfile.open(archive, 'w:xz') as tar:
    for base, name in ((OUT, 'out'), (EVIDENCE, 'evidence')):
        for p in sorted(base.rglob('*')):
            if p.is_file(): tar.add(p, arcname=name + '/' + str(p.relative_to(base)), recursive=False)
data = archive.read_bytes(); PART = 3_500_000
parts = []
for k in range(0, len(data), PART):
    part = EXPORT / f'tpami_lr_pilot_results.tar.xz.part{len(parts):02d}'
    part.write_bytes(data[k:k + PART]); parts.append(dict(name=part.name, bytes=part.stat().st_size, sha256=sha_file(part)))
index = dict(run_id=RUN_ID, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data), parts=parts,
             mirrored_files=len(MIRRORED), gpu=GPU_NAME)
write_json(EXPORT / 'export_index.json', index)
dest = DRIVE_RUN / 'export'; dest.mkdir()
for p in sorted(EXPORT.iterdir()):
    shutil.copyfile(p, dest / p.name)
    if sha_file(dest / p.name) != sha_file(p): raise RuntimeError('Drive readback differs: ' + p.name)
print(json.dumps(index, indent=1))
print('TPAMI LR pilot completed:', RUN_ID)
'''

HEADINGS = ['挂载 Drive，核验源码包，拒绝重复运行', '核验 A100 与驱动', '建立两个隔离环境（Chronos-2 / 三个新模型）',
            '下载并核验四个模型的固定版本', '工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', '运行全部 53 个作业（每完成一个就回存 Drive）',
            '打包结果（每份 ≤ 3.5 MB）供本地核验']
INTRO = ('# 16 TPAMI 学习率试跑（四个模型族，只用储备页面）\n\n'
         '这个 Notebook 不碰任何评测单位，只用第1块的储备页面组成两个试跑世界。它做四件事：'
         '三个新模型（TimesFM 2.5、Moirai-2、TiRex）在 GPU 上的自检；按冻结规则为每个新模型选学习率所需的训练与评价；'
         '重跑第1块 world_01 的 C 模型，检查可复现性；比较 TimesFM 两种推理配置。\n\n'
         'GPU 选 **A100（SXM4 40GB 或 80GB）**，点"全部运行"，授权 Drive。共 45 次训练（每次训练后评价一次）和 8 次底座评价，预计 1.5–2.5 小时（安装与下载另计）。'
         '不保存模型权重，Drive 只需约 1 GB 余量。\n\n'
         '任何一步失败都会停在那里并保留记录；请不要重跑、改种子或删除记录，并保存报错。')


def subst(text, tokens):
    for k, v in tokens.items():
        text = text.replace(k, v)
    if re.search(r'__[A-Z][A-Z_]*__', text):
        raise RuntimeError('Unsubstituted token')
    return text


def source_paths():
    paths = list(FILES)
    for d in DATA_DIRS:
        paths += sorted(str(p.relative_to(ROOT)) for p in (ROOT / d).rglob('*') if p.is_file())
    for p in paths:
        if not (ROOT / p).is_file():
            raise RuntimeError('Missing bundle file: ' + p)
    return paths


def zip_bytes(contents):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(contents):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.external_attr = (stat.S_IFREG | 0o444) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, contents[name])
    return buf.getvalue()


def build():
    paths = source_paths()
    checks = {p: sha((ROOT / p).read_bytes()) for p in paths}
    contents = {PREFIX + p: (ROOT / p).read_bytes() for p in paths}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = zip_bytes(contents)
    zip_sha = sha(payload)
    tokens = {'__ZIP_NAME__': repr(ZIP_NAME), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(TORCH_PIN), '__TORCH_SHA__': repr(TORCH_SHA), '__CHRONOS_PACKAGES__': repr(CHRONOS_PACKAGES),
              '__NEW_PACKAGES__': repr(NEW_PACKAGES), '__NO_DEPS__': repr(NO_DEPS_PACKAGES), '__MODELS__': repr(MODELS)}
    stages = [subst(s, tokens) for s in (SETUP, GPU, INSTALL, DOWNLOAD, GATES, JOBS_STAGE, EXPORT)]
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells = [md(INTRO)]
    import ast
    for i, (h, s) in enumerate(zip(HEADINGS, stages), 1):
        ast.parse(s)
        cells += [md(f'## {i}. {h}'), dict(cell_type='code', metadata={}, source=s.splitlines(keepends=True), execution_count=None, outputs=[])]
    cells.append(md('只有出现 **TPAMI LR pilot completed** 才表示全部完成。把 Drive 上 `runs/tpami_lr_pilot_v01_…/export/` 里的文件取回本地核验。'))
    for i, c in enumerate(cells):
        c['id'] = f'tpami-pilot-{i:02d}'
    nb = dict(cells=cells, metadata={'accelerator': 'GPU', 'colab': {'name': NOTEBOOK_NAME, 'provenance': []},
                                    'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
              nbformat=4, nbformat_minor=5)
    nb_bytes = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()
    manifest = dict(zip_name=ZIP_NAME, zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebook=NOTEBOOK_NAME,
                    notebook_sha256=sha(nb_bytes), builder_sha256=sha(Path(__file__).read_bytes()),
                    reviewed_template=dict(module='scripts/build_scientific_colab_bundle_v01.py',
                                           sha256=sha((ROOT / 'scripts/build_scientific_colab_bundle_v01.py').read_bytes())))
    instructions = ('TPAMI 学习率试跑（16 号）\n'
                    f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n'
                    f'2. 在 Colab 打开 {NOTEBOOK_NAME}，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。\n'
                    '3. 预计 1.5–2.5 小时；出现 "TPAMI LR pilot completed" 才算完成。\n'
                    '4. 失败时保留报错与目录，不要重跑或改设置。完成后从 Drive 取回 export/ 里的文件。\n')
    return payload, nb_bytes, manifest, instructions


def main():
    payload, nb_bytes, manifest, instructions = build()
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    for path, data in ((dist / ZIP_NAME, payload), (ROOT / 'notebooks' / NOTEBOOK_NAME, nb_bytes),
                       (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()), (dist / INSTRUCTIONS_NAME, instructions.encode())):
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebook_sha256=manifest['notebook_sha256']), indent=1))


if __name__ == '__main__':
    main()
