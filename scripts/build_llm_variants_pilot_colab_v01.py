"""Build the bundle and the six Colab notebooks of the pilot with training of the language-model variants study (E9;
protocol/llm_variants_pilot_design_v01.json); runs no model. Draft; frozen with that design.

One notebook per session <family>_variants_pilot_<cell> (160-165). The bundle holds the frozen design, the runner, the pilot
runner of the module, the answers module, the three token-piece tables and the six pinned worlds without their text files
(the runner reads token ids only). The cells are those of the notebooks of the calculation without training
(scripts/build_llm_variants_precheck_colab_v01.py: the reviewed bootstrap, the pinned torch wheel and packages, the download
of the pinned model revision, a setup cell that lets a session be started again as a new run, the gate cell, the export in
parts that packs nothing unless all jobs ended) with these changes:
  gate cell   calls the runner of the pilot
  job cell    runs the jobs of the session; a training job that ends non-finite is recorded and the session goes on
The runtime is released when the session ends: the release code of the notebooks of the exposure-intensity study is added
by with_release of scripts/build_llm_variants_precheck_colab_release_v01.py, unchanged (after the export, and after any
cell that fails once the records are mirrored to Drive).
Usage (project root): python3 scripts/build_llm_variants_pilot_colab_v01.py
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import build_llm_variants_precheck_colab_v01 as L
import build_llm_variants_precheck_colab_release_v01 as LR
import run_llm_variants_pilot_v01 as X
import verify_llm_variants_pilot_session_v01 as Y

B, R = P.B, P.R
PREFIX = P.PREFIX
DESIGN, RUNNER, PILOT_RUNNER, ANSWERS = Y.DESIGN, Y.RUNNER, Y.PILOT_RUNNER, Y.ANSWERS
NOTEBOOK_START = 160                             # 160-165: one session per family and cell
NAMES = dict(zip='pretraining_exposure_llm_variants_pilot_v01.zip', manifest='llm_variants_pilot_bundle_manifest_v01.json', instructions='START_HERE_LLM_VARIANTS_PILOT_v01.txt')
BASE_BUILDERS = ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/build_llm_variants_precheck_colab_v01.py',
                 'scripts/build_llm_variants_precheck_colab_release_v01.py', 'scripts/build_intensity_wiki_colab_v01.py')
CELL_NAMES = dict(a='A 格（片段带解题过程，目标是解题过程和答案）', b='B 格（片段只有答案，目标是答案）')
require, replace_once = L.require, L.replace_once

require(Y.MANIFEST == ROOT / 'dist' / NAMES['manifest'], 'The verifier expects another bundle manifest')
SETUP = L.SETUP
GATES = replace_once(P.GATES, "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'", "RUNNER = PROJECT / 'scripts/run_llm_variants_pilot_v01.py'")
EXPORT = L.EXPORT

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
SESSION = SESSIONS[0]
TIMEOUTS = dict(f_eval=5400, train=7200)
TODO = [j for j in JOBS[SESSION] if j['kind'] != 'gate']
t_start, done, NONFINITE = time.monotonic(), 0, []
for job in TODO:
    supervise(job['id'], [str(PY), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['kind']], JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    allowed = ('passed', 'nonfinite') if job['kind'] == 'train' else ('passed',)
    if r['status'] not in allowed or r['environment']['gpu'] != GPU_NAME:
        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])
    if r['status'] == 'nonfinite': NONFINITE.append(job['id'])
    mirror(); done += 1
    print(f'[{done}/{len(TODO)}] {job["id"]} {r["status"]}; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
write_json(EVIDENCE / 'jobs_completed.json', dict(count=done, ended='all jobs', nonfinite=NONFINITE, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
mirror(); print('session ended: all jobs;', len(NONFINITE), 'non-finite job(s)', NONFINITE)
'''


def read_design(require_frozen):
    raw = (ROOT / DESIGN).read_bytes()
    d = json.loads(raw)
    if require_frozen:
        require(X.DESIGN_SHA is not None and B.sha(raw) == X.DESIGN_SHA and d['status'].startswith('frozen'), 'The design is not frozen; nothing is built')
    require(B.sha((ROOT / PILOT_RUNNER).read_bytes()) == d['base']['pilot_runner_sha256'] and B.sha((ROOT / ANSWERS).read_bytes()) == d['base']['answers_sha256'],
            'The pilot runner of the module or the answers module differs from the pins of the design')
    return raw, d


def read_worlds(d, require_frozen, worlds=None):
    """The manifest of the worlds, checked against the design; `worlds` (tests only) is read instead of the project folder."""
    src = Path(worlds) if worlds is not None else ROOT / d['worlds']['folder']
    man = json.loads((src / 'manifest.json').read_text())
    if require_frozen:
        require(B.sha((src / 'manifest.json').read_bytes()) == d['worlds']['manifest_sha256'] and man['mode'] == 'precheck' and man['status'] == 'built' and man['design_frozen'] is True,
                'The worlds are not the pinned worlds of the design')
    keys = [w for cell in d['cells'] for w in d['worlds']['cells'][cell]]
    require(man['master_seed'] == d['worlds']['master_seed'] and set(man['families']) == set(d['families']) and all(w in man['world_keys'] for w in keys), 'The worlds belong to another design')
    return src, man, keys


def texts(number, session, d, jobs):
    """Chinese introduction, cell headings and closing line of the notebook of a session."""
    family, cell = X.parts(session)
    model, todo, worlds = P.FAMILY_NAMES[family], len(jobs) - 1, len(d['worlds']['cells'][cell])
    work = sum(1 for j in jobs if j['kind'] == 'train' and 'same_as' not in j)
    intro = (f'# {number} 语言模型的基准题变体（E9）：带训练的试点，{model}，{CELL_NAMES[cell]}\n\n'
             f'这个 Notebook 是试点的一个会话（共六个：三个模型，每个模型两个格子）。试点是探索性的：它用来选定正式实验的强曝光学习率，并决定哪个格子进入正式实验。\n\n'
             f'它先做工程自检，然后依次运行：发布权重在 {worlds} 个世界上的评测；{worlds} 个世界 × {X.RATES} 档学习率 × {len(X.POLICIES)} 种策略，共 {work} 次训练；'
             f'把第一个训练作业重跑一遍（必须逐位相同）。自检之外共 {todo} 个作业。每个模型评测三样：词元损失、给定参考前文时每个词元是否答对、贪心生成的答案。\n\n'
             'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。运行期间请保持这个页面开着。不保存模型权重，Drive 只需很少的空间。'
             '六个会话可以同时开，也可以依次跑。\n\n'
             '任何一步失败或中途断开，都停在那里并保留记录。中断的会话从头重新运行这个 Notebook，作为一次新的运行；每次运行的记录都留在 Drive 上，不删除。')
    headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                f'运行全部 {todo} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
    closing = (f'只有出现 **LLM variants pilot session {session} completed** 才表示这个会话完成。结果在 Drive 的 `runs/{Y.run_prefix(session)}…/export/` 里，供本地核验。')
    return intro, headings, closing


def cells(d, family, session, zip_name, zip_sha):
    """The seven code cells of a notebook."""
    tokens = {'__ZIP_NAME__': repr(zip_name), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES),
              '__RUN_PREFIX__': repr(Y.run_prefix(session)), '__MODELS__': repr(P.models_of(d, [family])), '__EXTRA_ENV__': repr({}), '__CONTINUE__': 'False',
              '__SESSIONS__': repr([session]), '__EXPORT_NAME__': f'llm_{session}_results', '__DONE__': repr(f'LLM variants pilot session {session} completed:')}
    return [B.subst(s, tokens) for s in (SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, JOBS_STAGE, EXPORT)]


def build(require_frozen=True, worlds=None, files=None):
    """The bundle, the notebooks, the manifest and the instructions. The last two arguments are for the tests only (everything
    is built in memory; `files` maps a bundle path to the file read for it); main() uses none."""
    d_raw, d = read_design(require_frozen)
    wdir, files = d['worlds']['folder'], dict(files or {})
    source = lambda rel: Path(files[rel]) if rel in files else ROOT / rel
    src, man, keys = read_worlds(d, require_frozen, worlds)
    pieces = d['generation']['pieces']
    paths = {p: source(p) for p in (DESIGN, RUNNER, PILOT_RUNNER, ANSWERS)}
    for family, spec in pieces['files'].items():
        rel = f"{pieces['folder']}/{spec['file']}"
        paths[rel] = source(rel)
        require(paths[rel].is_file() and (rel in files or B.sha(paths[rel].read_bytes()) == spec['sha256']), 'A token-piece table is missing or differs from the design: ' + family)
    paths[f'{wdir}/manifest.json'] = src / 'manifest.json'
    for w in keys:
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
        family, cell = X.parts(session)
        jobs = X.job_list(session, d, man)
        number = NOTEBOOK_START + k
        file_name = f'{number}_colab_llm_variants_pilot_{family}_{cell}_v01.ipynb'
        intro, headings, closing = texts(number, session, d, jobs)
        notebooks[file_name] = LR.with_release(P.notebook(file_name, intro, headings, cells(d, family, session, NAMES['zip'], zip_sha), closing))
        job_counts[session] = len(jobs)
    manifest = dict(mode='pilot', zip_name=NAMES['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    sessions=job_counts, builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(d_raw), design_frozen=X.DESIGN_SHA is not None,
                    worlds_manifest_sha256=checks[f'{wdir}/manifest.json'], worlds=keys, packages=P.PACKAGES, torch=B.TORCH_PIN,
                    base_builders={m: B.sha((ROOT / m).read_bytes()) for m in BASE_BUILDERS})
    listing = '\n'.join(f'   {n}' for n in notebooks)
    instructions = ('语言模型的基准题变体（E9）：带训练的试点（六个会话）\n'
                    f"1. 把 {NAMES['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 打开下面六个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                    '3. 运行期间保持页面开着；出现 "LLM variants pilot session … completed" 才算完成。\n'
                    '4. 失败或中断时保留报错与目录。中断的会话从头重新运行同一个 Notebook；每次运行的记录都留着。\n'
                    '5. 六个会话都完成后，取回 Drive 上 runs/…/export/ 里的文件做本地核验。\n' + LR.INSTRUCTION)
    return payload, notebooks, manifest, instructions


def main():
    payload, notebooks, manifest, instructions = build()
    dist = ROOT / 'dist'
    L.write([(dist / NAMES['zip'], payload), (dist / NAMES['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / NAMES['instructions'], instructions.encode())]
            + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=NAMES['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          sessions=manifest['sessions'], notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
