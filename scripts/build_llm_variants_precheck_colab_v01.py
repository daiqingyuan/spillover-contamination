"""Build the bundle and the three Colab notebooks of the calculation without training of the language-model variants study
(E9; protocol/llm_variants_precheck_design_v01.json); runs no model. Draft; frozen with that design.

One notebook per session <family>_precheck (151-153). The bundle holds the frozen design, the worlds pin, the runner, the
pilot runner, the emulation module and the pinned worlds without their text files (the runner reads token ids only). The
cells are those of the pilot notebooks (scripts/build_llm_module_pilot_colab_v01.py: the reviewed bootstrap, the pinned
torch wheel and packages, the download of the pinned model revision, the gate cell, the export in parts) with these changes:
  setup cell    a session may be started again: the earlier runs of the session on Drive are listed and kept
  gate cell     calls the runner of this calculation
  job cell      runs the jobs of the session; an emulation job that ends non-finite is recorded and the session goes on
  export cell   packs nothing unless the job cell recorded that all jobs ended
Usage (project root): python3 scripts/build_llm_variants_precheck_colab_v01.py
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import run_llm_variants_precheck_v01 as X
import verify_llm_variants_precheck_session_v01 as Y

B, R = P.B, P.R
PREFIX = P.PREFIX
DESIGN, RUNNER, PILOT_RUNNER, EMULATION = Y.DESIGN, Y.RUNNER, Y.PILOT_RUNNER, Y.EMULATION
NOTEBOOK_START = 151                             # 151-153: one session per family
NAMES = dict(zip='pretraining_exposure_llm_variants_precheck_v01.zip', manifest='llm_variants_precheck_bundle_manifest_v01.json',
             instructions='START_HERE_LLM_VARIANTS_PRECHECK_v01.txt')
BASE_BUILDERS = ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def replace_once(text, old, new):
    require(text.count(old) == 1, 'A cell of the pilot builder does not hold this text once: ' + old)
    return text.replace(old, new)


require(Y.MANIFEST == ROOT / 'dist' / NAMES['manifest'], 'The verifier expects another bundle manifest')
SETUP = replace_once(P.SETUP, "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))",
                     "    print('earlier runs of this session on Drive (kept; a session may be started again as a new run):', ', '.join(previous))")
GATES = replace_once(P.GATES, "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'", "RUNNER = PROJECT / 'scripts/run_llm_variants_precheck_v01.py'")

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
SESSION = SESSIONS[0]
TIMEOUTS = dict(f_eval=1200, emu=2400, emu10=2400)
TODO = [j for j in JOBS[SESSION] if j['kind'] != 'gate']
t_start, done, NONFINITE = time.monotonic(), 0, []
for job in TODO:
    supervise(job['id'], [str(PY), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['kind']], JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    allowed = ('passed', 'nonfinite') if job['kind'] in ('emu', 'emu10') else ('passed',)
    if r['status'] not in allowed or r['environment']['gpu'] != GPU_NAME:
        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])
    if r['status'] == 'nonfinite': NONFINITE.append(job['id'])
    mirror(); done += 1
    print(f'[{done}/{len(TODO)}] {job["id"]} {r["status"]}; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
write_json(EVIDENCE / 'jobs_completed.json', dict(count=done, ended='all jobs', nonfinite=NONFINITE, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
mirror(); print('session ended: all jobs;', len(NONFINITE), 'non-finite job(s)', NONFINITE)
'''

EXPORT_GUARD = r'''_completed = EVIDENCE / 'jobs_completed.json'
if not _completed.is_file() or json.loads(_completed.read_text()).get('ended') != 'all jobs':
    raise RuntimeError('作业还没有全部跑完，这一格不打包。上一格跑完之后再运行这一格。 (The jobs of this session have not all ended; nothing is packed.)')
'''
EXPORT = EXPORT_GUARD + P.EXPORT


def read_design(require_frozen):
    raw = (ROOT / DESIGN).read_bytes()
    d = json.loads(raw)
    if require_frozen:
        require(X.DESIGN_SHA is not None and B.sha(raw) == X.DESIGN_SHA and d['status'].startswith('frozen'), 'The design is not frozen; nothing is built')
    require(B.sha((ROOT / PILOT_RUNNER).read_bytes()) == d['base']['pilot_runner_sha256'] and B.sha((ROOT / EMULATION).read_bytes()) == d['base']['emulation_sha256'],
            'The pilot runner or the emulation module differs from the pins of the design')
    return raw, d


def read_worlds(d, d_raw, pin, require_frozen, worlds=None):
    """The manifest of the worlds, checked against the worlds pin and the design; `worlds` (tests only) is read instead of the project folder."""
    src = Path(worlds) if worlds is not None else ROOT / d['worlds']['folder']
    man = json.loads((src / 'manifest.json').read_text())
    require(B.sha((src / 'manifest.json').read_bytes()) == pin['worlds_manifest_sha256'], 'The worlds manifest differs from the worlds pin')
    if require_frozen:
        require(pin['design_sha256'] == B.sha(d_raw) and man['mode'] == 'precheck' and man['status'] == 'built' and man['design_frozen'] is True, 'The worlds are not built worlds of the frozen design')
    require(man['master_seed'] == d['master_seed'] and set(man['families']) == set(d['families']) and man['world_keys'] == d['worlds']['keys'], 'The worlds belong to another design')
    return src, man


def texts(number, session, d, man, jobs):
    """Chinese introduction, cell headings and closing line of the notebook of a session."""
    family = session[:-len(X.SUFFIX)]
    model, todo, worlds = P.FAMILY_NAMES[family], len(jobs) - 1, len(man['world_keys'])
    work = sum(1 for j in jobs if j['kind'] == 'emu' and 'same_as' not in j)
    intro = (f'# {number} 语言模型的基准题变体（E9）：不训练的预检，{model}\n\n'
             '这个 Notebook 是预检的一个会话（共三个，每个模型一个）。预检不训练任何模型：每个作业在发布的权重上取梯度，把 96 步训练配方在梯度上重放，'
             '得到一个“预测的模型”，再在 64 个评价单位上算损失；同一个位移乘 10 之后再算一次。预检不是证据，只用来决定是否为这类兄弟设计正式实验。\n\n'
             f'它先做工程自检，然后依次运行：发布权重在 {worlds} 个世界上的评价；{worlds} 个世界 × {len(d["policies"])} 种政策，共 {work} 个仿真作业；'
             f'把第一个仿真作业重跑一遍（必须逐位相同）；一个直接用 10 倍学习率做的仿真（用来和“位移乘 10”比较）。自检之外共 {todo} 个作业。\n\n'
             'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。运行期间请保持这个页面开着。不保存模型权重，Drive 只需很少的空间。'
             '三个会话可以同时开，也可以依次跑。\n\n'
             '任何一步失败或中途断开，都停在那里并保留记录。中断的会话可以从头重新运行这个 Notebook（预检不训练模型，重跑得到相同的数）；'
             '每次运行的记录都留在 Drive 上，不删除。')
    headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                f'运行全部 {todo} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
    closing = (f'只有出现 **LLM variants session {session} completed** 才表示这个会话完成。结果在 Drive 的 `runs/{Y.run_prefix(session)}…/export/` 里，供本地核验。')
    return intro, headings, closing


def cells(d, family, session, zip_name, zip_sha):
    """The seven code cells of a notebook."""
    tokens = {'__ZIP_NAME__': repr(zip_name), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES),
              '__RUN_PREFIX__': repr(Y.run_prefix(session)), '__MODELS__': repr(P.models_of(d, [family])), '__EXTRA_ENV__': repr({}), '__CONTINUE__': 'False',
              '__SESSIONS__': repr([session]), '__EXPORT_NAME__': f'llm_variants_{session}_results', '__DONE__': repr(f'LLM variants session {session} completed:')}
    return [B.subst(s, tokens) for s in (SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, JOBS_STAGE, EXPORT)]


def build(require_frozen=True, worlds=None, files=None):
    """The bundle, the notebooks, the manifest and the instructions. The last two arguments are for the tests only (everything
    is built in memory; `files` maps a bundle path to the file read for it); main() uses none."""
    d_raw, d = read_design(require_frozen)
    wdir, files = d['worlds']['folder'], dict(files or {})
    source = lambda rel: Path(files[rel]) if rel in files else ROOT / rel
    require(source(d['worlds']['pin']).is_file(), 'The worlds are not pinned; nothing is built')
    pin = json.loads(source(d['worlds']['pin']).read_text())
    src, man = read_worlds(d, d_raw, pin, require_frozen, worlds)
    paths = {p: source(p) for p in (DESIGN, d['worlds']['pin'], RUNNER, PILOT_RUNNER, EMULATION)}
    paths[f'{wdir}/manifest.json'] = src / 'manifest.json'
    for w in man['world_keys']:
        for name in P.WORLD_FILES:
            paths[f'{wdir}/{w}/{name}'] = src / w / name
            require(paths[f'{wdir}/{w}/{name}'].is_file() and B.sha(paths[f'{wdir}/{w}/{name}'].read_bytes()) == man['files'][f'{w}/{name}'], f'World file missing or different from the worlds manifest: {w}/{name}')
    missing = [p for p, q in paths.items() if not q.is_file()]
    require(not missing, 'Missing bundle files: ' + ', '.join(missing))
    blobs = {p: q.read_bytes() for p, q in paths.items()}
    checks = {p: B.sha(b) for p, b in blobs.items()}
    contents = {PREFIX + p: b for p, b in blobs.items()}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha, notebooks, job_counts = B.sha(payload), {}, {}
    for k, session in enumerate(X.sessions(d)):
        family = session[:-len(X.SUFFIX)]
        jobs = X.job_list(session, d, man)
        number = NOTEBOOK_START + k
        file_name = f'{number}_colab_llm_variants_{session}_v01.ipynb'
        intro, headings, closing = texts(number, session, d, man, jobs)
        notebooks[file_name], job_counts[session] = P.notebook(file_name, intro, headings, cells(d, family, session, NAMES['zip'], zip_sha), closing), len(jobs)
    manifest = dict(mode='precheck', zip_name=NAMES['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    sessions=job_counts, builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(d_raw), design_frozen=X.DESIGN_SHA is not None,
                    worlds_manifest_sha256=checks[f'{wdir}/manifest.json'], worlds=len(man['world_keys']), packages=P.PACKAGES, torch=B.TORCH_PIN,
                    base_builders={m: B.sha((ROOT / m).read_bytes()) for m in BASE_BUILDERS})
    listing = '\n'.join(f'   {n}' for n in notebooks)
    instructions = ('语言模型的基准题变体（E9）：不训练的预检（三个会话）\n'
                    f"1. 把 {NAMES['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 打开下面三个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                    '3. 运行期间保持页面开着；出现 "LLM variants session … completed" 才算完成。\n'
                    '4. 失败或中断时保留报错与目录。中断的会话从头重新运行同一个 Notebook；每次运行的记录都留着。\n'
                    '5. 三个会话都完成后，取回 Drive 上 runs/…/export/ 里的文件做本地核验。\n')
    return payload, notebooks, manifest, instructions


def write(outputs):
    for path, data in outputs:
        require(not path.exists() or path.read_bytes() == data, 'Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    payload, notebooks, manifest, instructions = build()
    dist = ROOT / 'dist'
    write([(dist / NAMES['zip'], payload), (dist / NAMES['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / NAMES['instructions'], instructions.encode())]
          + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=NAMES['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          sessions=manifest['sessions'], notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
