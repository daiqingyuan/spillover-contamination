# Public copy (2026-12-23); the original, SHA-256 8c1cd2a5abfe0906928dcc86506b2e94352b160c98e4bf12a8cfbf827c21f2b8, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the bundle and the Colab notebooks of the pilot of the language-model module; runs no model.

  --rehearsal   one notebook that runs the gate job of the three families (LLM_PILOT_REHEARSAL=1; before the pilot design
                is frozen; the gate reads background and reserve fragments only)
  default       one notebook per session <family>_pilot; requires the frozen pilot design and its pinned worlds
The bundle holds the pilot design, the runner and the worlds without their text files (the runner reads token ids only).
The environment is the one of the earlier sessions of the project (scripts/build_tpami_lr_pilot_colab_v01.py: reviewed
uv bootstrap, CPython 3.12.11, the pinned CUDA torch wheel). Results are packed on Drive in parts of at most 3.5 MB.
Usage (project root): python3 scripts/build_llm_module_pilot_colab_v01.py [--rehearsal]
"""
from pathlib import Path
import argparse, ast, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B          # the reviewed bootstrap code, the torch pin, zip_bytes, subst, sha
import run_llm_module_pilot_v01 as R

PREFIX = B.PREFIX
FILES = ['protocol/llm_module_pilot_design_v01.json', 'protocol/llm_module_pilot_worlds_design_v01.json', 'scripts/run_llm_module_pilot_v01.py']
WORLD_FILES = ('world_metadata.json', 'arrays.npz')
PACKAGES = ['transformers==5.22.1', 'accelerate==1.15.0', 'numpy==2.5.4', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']
NOTEBOOK_START = 70          # 70: rehearsal of the gates; 71-73: the three pilot sessions
NAMES = dict(rehearsal=dict(zip='pretraining_exposure_llm_pilot_rehearsal_v01.zip', manifest='llm_pilot_rehearsal_bundle_manifest_v01.json',
                            instructions='START_HERE_LLM_PILOT_REHEARSAL_v01.txt'),
             pilot=dict(zip='pretraining_exposure_llm_pilot_v01.zip', manifest='llm_pilot_bundle_manifest_v01.json', instructions='START_HERE_LLM_PILOT_v01.txt'))
FAMILY_NAMES = dict(qwen3_17b='Qwen3-1.7B-Base', eurollm_17b='EuroLLM-1.7B', granite4_1b='Granite-4.0-1B-Base')

SETUP = B.SETUP.replace("RUN_PREFIX = 'tpami_lr_pilot_v01_'", 'RUN_PREFIX = __RUN_PREFIX__').replace(
    "    raise RuntimeError('A previous pilot run already started its jobs; do not rerun: ' + ', '.join(previous))",
    "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))")

INSTALL = r'''UV_BOOTSTRAP_CODE = __UV_BOOTSTRAP_CODE__
CREATE_TRAINING_ENV_CODE = __CREATE_TRAINING_ENV_CODE__
TOOLS_DIR, MANAGED_PYTHON = LOCAL / 'bootstrap_tools', LOCAL / 'managed_python'
UV = TOOLS_DIR / 'uv'
ENV = dict(os.environ)
for name in ['PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV', 'CONDA_PREFIX',
             'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'LLM_PILOT_TEST', 'LLM_PILOT_REHEARSAL']:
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
venv, ev = LOCAL / 'venv_lm', EVIDENCE / 'env_lm'
ev.mkdir()
supervise('01_create_venv', [sys.executable, '-I', '-c', CREATE_TRAINING_ENV_CODE, str(UV), str(MANAGED_PYTHON), str(venv), str(ev)], 180, ENV)
PY = venv / 'bin/python'
supervise('02_install_torch', [str(PY), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
          '--index-url', 'https://download.pytorch.org/whl/cu132', '--report', str(ev / 'torch_install_report.json'), TORCH_PIN], 1800, ENV)
rep = json.loads((ev / 'torch_install_report.json').read_text())
recs = [r for r in rep['install'] if r['metadata']['name'].lower() == 'torch']
if len(recs) != 1 or recs[0]['download_info']['archive_info']['hashes']['sha256'] != TORCH_SHA:
    mirror(); raise RuntimeError('Installed torch wheel differs from the reviewed CUDA 13.2 wheel')
(ev / 'torch_constraint.txt').write_text(TORCH_PIN + '\n')
supervise('03_install_packages', [str(PY), '-m', 'pip', '--isolated', 'install', '--only-binary=:all:',
          '--index-url', 'https://pypi.org/simple', '--constraint', str(ev / 'torch_constraint.txt'),
          '--report', str(ev / 'packages_install_report.json')] + __PACKAGES__, 1800, ENV)
check = subprocess.run([str(PY), '-m', 'pip', 'check'], capture_output=True, text=True, timeout=120, env=ENV)
(ev / 'pip_check.txt').write_text(check.stdout + check.stderr)
problems = [l for l in (check.stdout + check.stderr).splitlines() if l.strip() and not l.startswith('No broken requirements')]
if problems: mirror(); raise RuntimeError('pip check reports problems: ' + repr(problems))
freeze = subprocess.run([str(PY), '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True, timeout=120, env=ENV, check=True)
(ev / 'pip_freeze.txt').write_text(freeze.stdout)
print('environment ready:', PY); mirror()
'''

DOWNLOAD = B.DOWNLOAD.replace("[str(PY['newfam']), '-I', '-c', DOWNLOAD_CODE,", "[str(PY), '-I', '-c', DOWNLOAD_CODE,").replace(
    "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')", "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', **__EXTRA_ENV__)")

GATES = r'''RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'
SESSIONS = __SESSIONS__
JOBS = {}
for session in SESSIONS:
    JOBS[session] = json.loads(subprocess.run([str(PY), str(RUNNER), '--session', session, '--list'], capture_output=True, text=True, check=True,
                                              timeout=120, env=JOB_ENV).stdout)
write_json(EVIDENCE / 'job_list.json', JOBS)
CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = __CONTINUE__, []
for session in SESSIONS:
    for job in [j for j in JOBS[session] if j['kind'] == 'gate']:
        try:
            supervise(job['id'], [str(PY), str(RUNNER), '--session', session, '--job', job['id'], '--out', str(OUT)], 2400, JOB_ENV)
            r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
            if r['status'] != 'passed' or r.get('gate_passed') is not True or r['environment']['gpu'] != GPU_NAME:
                raise RuntimeError('Gate did not pass: ' + job['id'])
            print(job['id'], 'passed;', json.dumps(r['gate']['differences']), 'peak GPU memory', round(r['peak_cuda_allocated_bytes'] / 2**30, 1), 'GB',
                  'seconds', round(r['elapsed_seconds']))
        except RuntimeError as exc:
            mirror()
            if not CONTINUE_AFTER_A_FAILED_GATE: raise
            FAILED_GATES.append(dict(job=job['id'], error=str(exc)[-3000:]))
            print('GATE FAILED:', job['id'], '\n', str(exc)[-2000:])
        mirror()
write_json(EVIDENCE / 'gates.json', dict(failed=FAILED_GATES, gpu=GPU_NAME)); mirror()
print('engineering gates passed on', GPU_NAME) if not FAILED_GATES else print('FAILED GATES:', [f['job'] for f in FAILED_GATES])
'''

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
SESSION = SESSIONS[0]
TIMEOUTS = dict(f_eval=1200, train=1800, select=300)
t_start, done, ended = time.monotonic(), 0, 'all jobs'
for job in [j for j in JOBS[SESSION] if j['kind'] != 'gate']:
    supervise(job['id'], [str(PY), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['kind']], JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    allowed = ('passed', 'nonfinite') if job['kind'] == 'train' and job.get('stage') == 'A' else ('passed',)
    if r['status'] not in allowed or (job['kind'] != 'select' and r['environment']['gpu'] != GPU_NAME):
        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])
    mirror(); done += 1
    print(f'[{done}] {job["id"]} {r["status"]}; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
    if job['kind'] == 'select':
        print('selection:', json.dumps({k: r['selection'][k] for k in ('selected_lr', 'selected_index', 'flag')}))
        if r['selection']['selected_lr'] is None:
            ended = 'no admissible learning rate: the family does not enter stage B'
            break
write_json(EVIDENCE / 'jobs_completed.json', dict(count=done, ended=ended, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
mirror(); print('session ended:', ended)
'''

EXPORT = B.EXPORT.replace('tpami_lr_pilot_results', '__EXPORT_NAME__').replace(
    "print('TPAMI LR pilot completed:', RUN_ID)", "print(__DONE__, RUN_ID, '' if not FAILED_GATES else '-- WITH FAILED GATES: ' + ', '.join(f['job'] for f in FAILED_GATES))")


def models_of(d, families):
    return {d['families'][f]['repo']: (d['families'][f]['revision'], {n: tuple(v) for n, v in d['families'][f]['files'].items()}) for f in families}


def source_paths(d):
    wdir = d['worlds']['folder']
    man = json.loads((ROOT / wdir / 'manifest.json').read_text())
    paths = list(FILES) + [f'{wdir}/manifest.json'] + [f'{wdir}/{w}/{name}' for w in man['world_keys'] for name in WORLD_FILES]
    for rel in paths[len(FILES) + 1:]:
        B_sha = B.sha((ROOT / rel).read_bytes())
        if B_sha != man['files'][rel[len(wdir) + 1:]]:
            raise RuntimeError('World file differs from the worlds manifest: ' + rel)
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError('Missing bundle files: ' + ', '.join(missing))
    return paths, man


def notebook(name, intro, headings, stages, closing):
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells = [md(intro)]
    for i, (h, s) in enumerate(zip(headings, stages), 1):
        ast.parse(s)
        cells += [md(f'## {i}. {h}'), dict(cell_type='code', metadata={}, source=s.splitlines(keepends=True), execution_count=None, outputs=[])]
    cells.append(md(closing))
    for i, c in enumerate(cells):
        c['id'] = f'llm-pilot-{i:02d}'
    nb = dict(cells=cells, metadata={'accelerator': 'GPU', 'colab': {'name': name, 'provenance': []},
                                    'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}},
              nbformat=4, nbformat_minor=5)
    return (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def build(rehearsal):
    design_raw = (ROOT / FILES[0]).read_bytes()
    d = json.loads(design_raw)
    names = NAMES['rehearsal' if rehearsal else 'pilot']
    if not rehearsal:
        if R.DESIGN_SHA is None or B.sha(design_raw) != R.DESIGN_SHA or not d['status'].startswith('frozen'):
            raise RuntimeError('The pilot design is not frozen; only the rehearsal bundle can be built')
    paths, man = source_paths(d)
    if not rehearsal and B.sha((ROOT / d['worlds']['folder'] / 'manifest.json').read_bytes()) != d['input_pins']['worlds_manifest_sha256']:
        raise RuntimeError('The worlds manifest differs from the pin of the pilot design')
    checks = {p: B.sha((ROOT / p).read_bytes()) for p in paths}
    contents = {PREFIX + p: (ROOT / p).read_bytes() for p in paths}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha = B.sha(payload)
    families = list(d['families'])
    common = {'__ZIP_NAME__': repr(names['zip']), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(PACKAGES)}
    notebooks = {}
    if rehearsal:
        tokens = dict(common, **{'__RUN_PREFIX__': repr('llm_pilot_rehearsal_v01_'), '__MODELS__': repr(models_of(d, families)),
                                 '__EXTRA_ENV__': repr(dict(LLM_PILOT_REHEARSAL='1')), '__SESSIONS__': repr([f'{f}_pilot' for f in families]), '__CONTINUE__': 'True',
                                 '__EXPORT_NAME__': 'llm_pilot_rehearsal_results', '__DONE__': repr('LLM pilot rehearsal completed:')})
        stages = [B.subst(s, tokens) for s in (SETUP, B.GPU, INSTALL, DOWNLOAD, GATES, EXPORT)]
        name = f'{NOTEBOOK_START}_colab_llm_pilot_rehearsal_v01.ipynb'
        intro = (f'# {NOTEBOOK_START} 语言模型模块试点：预演（只做工程自检）\n\n'
                 '这个 Notebook 不做任何正式训练，也不读任何评价单位的文字。它依次下载三个语言模型（'
                 + '、'.join(FAMILY_NAMES[f] for f in families) + '），各做一次工程自检：权重文件的哈希、分批计算是否一致、同样的三步训练跑两遍是否逐位相同。'
                 '用到的文字只有背景条目和储备条目。目的是在正式会话之前发现环境或显存的问题。\n\n'
                 'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。要下载约 10 GB 的模型，预计 30–45 分钟。Drive 只需很少的空间。\n\n'
                 '某个模型的自检不通过时会记下来、接着做下一个模型，最后一并列出；其他步骤失败会停在那里。请保存输出。预演可以重跑。')
        headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验三个模型的固定版本', '三个模型的工程自检', '打包结果供本地查看']
        closing = '只有出现 **LLM pilot rehearsal completed** 才表示预演完成。完成后从 Drive 的 `runs/llm_pilot_rehearsal_v01_…/export/` 取回记录。'
        notebooks[name] = notebook(name, intro, headings, stages, closing)
    else:
        jobs = 8 + 20 + 1 + 2 * man['worlds']
        for k, f in enumerate(families, 1):
            session = f'{f}_pilot'
            tokens = dict(common, **{'__RUN_PREFIX__': repr(f'llm_pilot_{session}_v01_'), '__MODELS__': repr(models_of(d, [f])), '__EXTRA_ENV__': repr({}), '__CONTINUE__': 'False',
                                     '__SESSIONS__': repr([session]), '__EXPORT_NAME__': f'llm_pilot_{session}_results',
                                     '__DONE__': repr(f'LLM pilot session {session} completed:')})
            stages = [B.subst(s, tokens) for s in (SETUP, B.GPU, INSTALL, DOWNLOAD, GATES, JOBS_STAGE, EXPORT)]
            name = f'{NOTEBOOK_START + k}_colab_llm_pilot_{session}_v01.ipynb'
            intro = (f'# {NOTEBOOK_START + k} 语言模型模块试点：{FAMILY_NAMES[f]}\n\n'
                     f'这个 Notebook 是试点的一个会话（共三个，每个模型一个）。它先做工程自检，然后依次运行：发布权重在 {man["worlds"]} 个世界上的评价；'
                     'A 阶段（2 个世界 × 5 档学习率 × 对照和半饱和政策，共 20 次训练）；按冻结的规则选出一档学习率；'
                     f'B 阶段（{man["worlds"]} 个世界 × 对照和四分之一饱和政策，共 {2 * man["worlds"]} 次训练）。自检之外共 {jobs} 个作业。\n\n'
                     'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。预计 1–2 小时（安装与下载另计）。不保存模型权重，Drive 只需很少的空间。\n\n'
                     '任何一步失败都会停在那里并保留记录；请不要重跑、改种子或删除记录，并保存报错。')
            headings = ['挂载 Drive，核验源码包，拒绝重复运行', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                        f'运行全部 {jobs} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
            closing = (f'只有出现 **LLM pilot session {session} completed** 才表示这个会话完成。把 Drive 上 `runs/llm_pilot_{session}_v01_…/export/` 里的文件取回本地核验。')
            notebooks[name] = notebook(name, intro, headings, stages, closing)
    manifest = dict(mode='rehearsal' if rehearsal else 'pilot', zip_name=names['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks,
                    notebooks={n: B.sha(b) for n, b in notebooks.items()}, builder_sha256=B.sha(Path(__file__).read_bytes()),
                    design_sha256=B.sha(design_raw), design_frozen=R.DESIGN_SHA is not None, worlds_manifest_sha256=checks[d['worlds']['folder'] + '/manifest.json'],
                    packages=PACKAGES, torch=B.TORCH_PIN, base_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=B.sha(Path(B.__file__).read_bytes())))
    listing = '\n'.join(f'   {n}' for n in notebooks)
    if rehearsal:
        instructions = ('语言模型模块试点：预演\n'
                        f"1. 把 {names['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                        f'2. 在 Colab 打开下面这个 Notebook，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                        '3. 预计 30–45 分钟；出现 "LLM pilot rehearsal completed" 才算完成。\n'
                        '4. 失败时保留报错；预演可以重跑。\n')
    else:
        instructions = ('语言模型模块试点：三个会话\n'
                        f"1. 把 {names['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                        f'2. 依次（或同时在三个 Colab 会话里）打开下面三个 Notebook，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                        '3. 每个预计 1–2 小时；出现 "LLM pilot session … completed" 才算完成。\n'
                        '4. 失败时保留报错与目录，不要重跑或改设置。完成后从 Drive 取回 export/ 里的文件。\n')
    return payload, notebooks, manifest, instructions, names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--rehearsal', action='store_true')
    args = ap.parse_args(argv)
    payload, notebooks, manifest, instructions, names = build(args.rehearsal)
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    outputs = [(dist / names['zip'], payload), (dist / names['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / names['instructions'], instructions.encode())] + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.write_bytes(data)
    print(json.dumps(dict(mode=manifest['mode'], zip=names['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
