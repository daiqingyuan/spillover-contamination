# Public copy (2026-12-23); the original, SHA-256 6c2d445e024a711c1e34999e78b10998e3cb2139a2e4b7546531b5ea3424f535, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
# E4 copy of scripts/build_llm_module_formal_colab_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/build_llm_module_formal_colab_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Build the bundles and the Colab notebooks of the formal run of the language-model module; runs no model.
Draft; frozen with the formal design (protocol/llm_module_strength_design_v01.json).

  emu            the emulation bundle and one notebook per session <family>_emu_a, <family>_emu_b
  train          the training bundle and one notebook per session <family>_train_a, <family>_train_b. Requires the
                 prediction archive (scripts/compare_llm_module_strength_predictions_v01.py archive): its manifest goes
                 into the bundle, and every file that the manifest lists must be unchanged
  continuation --session S --part K
                 the notebook that continues an interrupted session from the resume point of the verification record of
                 the part before (scripts/verify_llm_module_strength_session_v01.py). It uses the bundle of the session
                 unchanged and accepts only the GPU model of the interrupted parts
  rehearsal      before the freeze only, not evidence: a bundle and one notebook per family with the cells of the
                 session notebooks, run with LLM_FORMAL_REHEARSAL=1 on the first pinned pilot world (five jobs, the
                 control policy only); a rehearsal may be run again
A bundle holds the frozen formal design, the worlds pin, the formal runner, the pilot runner, the emulation module and
the pinned formal worlds without their text files (the runners read token ids only). The cells are those of the pilot
notebooks (scripts/build_llm_module_pilot_colab_v01.py: the reviewed bootstrap, the pinned torch wheel and packages, the
download of the pinned model revision, the gate cell, the export in parts) with three changes:
  gate cell     calls the formal runner, with the continuation arguments in a continuation notebook
  job cell      runs the jobs of the session; a job that ends non-finite is recorded and the session goes on (formal
                design, sessions.nonfinite)
  export cell   packs nothing unless the job cell recorded that all jobs ended
A session that is interrupted leaves no export; its Drive mirror is repacked locally
(scripts/repack_llm_module_strength_mirror_v01.py) and verified as an incomplete run.
Usage (project root): python3 scripts/build_llm_module_strength_colab_v01.py emu | train | rehearsal | continuation --session S --part K
"""
from pathlib import Path
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import run_llm_module_strength_v01 as X
import verify_llm_module_strength_session_v01 as Y

B, R = P.B, P.R
PREFIX = P.PREFIX
DESIGN, RUNNER, PILOT_RUNNER, EMULATION = Y.DESIGN, Y.RUNNER, Y.PILOT_RUNNER, Y.EMULATION
ARCHIVE_FILE = 'evidence/llm_strength_v01/predictions/ARCHIVE_MANIFEST.json'
NOTEBOOK_START = dict(emu=124, train=130)        # 124-129: the six emulation sessions; 130-135: the six training sessions
NAMES = dict(emu=dict(zip='pretraining_exposure_llm_strength_emulation_v01.zip', manifest='llm_strength_emulation_bundle_manifest_v01.json',
                      instructions='START_HERE_LLM_STRENGTH_EMULATION_v01.txt'),
             train=dict(zip='pretraining_exposure_llm_strength_training_v01.zip', manifest='llm_strength_training_bundle_manifest_v01.json',
                        instructions='START_HERE_LLM_STRENGTH_TRAINING_v01.txt'))
REHEARSAL_START = 90                             # 90-92: the engineering rehearsal, one notebook per family
REHEARSAL_NAMES = dict(zip='pretraining_exposure_llm_strength_rehearsal_v01.zip', manifest='llm_strength_rehearsal_bundle_manifest_v01.json',
                       instructions='START_HERE_LLM_STRENGTH_REHEARSAL_v01.txt')
KIND_NAMES = dict(emu='梯度仿真', train='训练')
BASE_BUILDERS = ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py')
MINUTES = dict(setup=15.0, gate=2.4, f_eval=0.6, emu=3.5, train=3.1)          # per job, from the pilot sessions and the rehearsal of this runner on the A100-SXM4-40GB


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def replace_once(text, old, new):
    require(text.count(old) == 1, 'A cell of the pilot builder does not hold this text once: ' + old)
    return text.replace(old, new)


require(all(Y.MANIFESTS[k] == ROOT / 'dist' / NAMES[k]['manifest'] for k in NAMES), 'The verifier expects other bundle manifests')
GATES = replace_once(P.GATES, "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'", "RUNNER = PROJECT / 'scripts/run_llm_module_strength_v01.py'\nRESUME = __RESUME__")
GATES = replace_once(GATES, "'--session', session, '--list']", "'--session', session, *RESUME, '--list']")
GATES = replace_once(GATES, "'--session', session, '--job', job['id'], '--out', str(OUT)]", "'--session', session, *RESUME, '--job', job['id'], '--out', str(OUT)]")

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
SESSION = SESSIONS[0]
TIMEOUTS = dict(f_eval=1200, emu=2400, train=2400)
TODO = [j for j in JOBS[SESSION] if j['kind'] != 'gate']
t_start, done, NONFINITE = time.monotonic(), 0, []
for job in TODO:
    supervise(job['id'], [str(PY), str(RUNNER), '--session', SESSION, *RESUME, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['kind']], JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    allowed = ('passed', 'nonfinite') if job['kind'] in ('emu', 'train') else ('passed',)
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
    raise RuntimeError('作业还没有全部跑完，这一格不打包。上一格跑完之后再运行这一格；上一格报错或中断时，不要运行这一格。'
                       ' (The jobs of this session have not all ended; nothing is packed.)')
'''
EXPORT = EXPORT_GUARD + P.EXPORT
SETUP_REHEARSAL = replace_once(P.SETUP, "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))",
                               "    print('earlier rehearsal runs on Drive (a rehearsal may be run again):', ', '.join(previous))")


def read_design(require_frozen):
    raw = (ROOT / DESIGN).read_bytes()
    d = json.loads(raw)
    if require_frozen:
        require(X.DESIGN_SHA is not None and B.sha(raw) == X.DESIGN_SHA and d['status'].startswith('frozen'), 'The formal design is not frozen; nothing is built')
    require(B.sha((ROOT / PILOT_RUNNER).read_bytes()) == d['base']['pilot_runner_sha256'] and B.sha((ROOT / EMULATION).read_bytes()) == d['base']['emulation_sha256'],
            'The pilot runner or the emulation module differs from the pins of the formal design')
    return raw, d


def read_worlds(d, pin, require_frozen, worlds=None):
    """The manifest of the formal worlds, checked against the worlds pin and the design; `worlds` (tests only) is read instead of the project folder."""
    src = Path(worlds) if worlds is not None else ROOT / d['worlds']['folder']
    man = json.loads((src / 'manifest.json').read_text())
    require(B.sha((src / 'manifest.json').read_bytes()) == pin['worlds_manifest_sha256'], 'The worlds manifest differs from the worlds pin')
    if require_frozen:
        require(pin['worlds_design_sha256'] == d['base']['worlds_design_sha256'] and man['mode'] == 'formal' and man['status'] == 'built' and man['design_frozen'] is True,
                'The worlds are not built formal worlds of the frozen worlds design')
    require(man['master_seed'] == d['master_seed'] and set(man['families']) == set(d['families']) and man['policies'] == d['policies'], 'The worlds belong to another design')
    return src, man


def sessions_of(d, kind):
    return [s for s in X.sessions(d) if s.rsplit('_', 2)[1] == kind]


def hours(jobs):
    n = {k: sum(1 for j in jobs if j['kind'] == k) for k in ('gate', 'f_eval', 'emu', 'train')}
    minutes = MINUTES['setup'] + sum(MINUTES[k] * n[k] for k in n)
    return f'{0.9 * minutes / 60:.1f}–{1.15 * minutes / 60:.1f}'


def texts(number, session, part, d, man, jobs, resume=None, gpu=None):
    """Chinese introduction, cell headings and closing line of the notebook of a session or of its continuation."""
    family, kind, half = session.rsplit('_', 2)
    name, what, model = Y.run_name(session, part), KIND_NAMES[kind], P.FAMILY_NAMES[family]
    keys = X.parts(man)[half]
    first, last = man['world_keys'].index(keys[0]) + 1, man['world_keys'].index(keys[-1]) + 1
    todo = len(jobs) - 1
    work = sum(1 for j in jobs if j['kind'] == kind and not any(k in j for k in ('same_as', 'as_job', 'resumed_job')))
    stop = ('任何一步失败或中途断开，都停在那里并保留记录；请不要重跑、改种子或删除记录。'
            '中断的会话不重跑，用“续跑”Notebook 接着跑。')
    if part is None:
        if kind == 'emu':
            lead = (f'这个 Notebook 是 E4 的一个仿真会话。每个模型两个会话（a 段和 b 段各占一半的世界），三个模型共六个；这一个是 {model} 的第 {first}–{last} 个世界。'
                    '仿真不训练模型：每个作业在发布的权重上取梯度，把 96 步训练配方在梯度上重放，得到一个“预测的模型”，再在 64 个评价单位上算损失。'
                    '六个仿真会话要在任何 E4 训练会话之前做完、核验、存档并登记。')
        else:
            lead = (f'这个 Notebook 是 E4 的一个训练会话。每个模型两个会话（a 段和 b 段各占一半的世界），三个模型共六个；这一个是 {model} 的第 {first}–{last} 个世界。'
                    '每个作业从发布的权重出发，按 96 步配方把模型真的训练一遍，再在 64 个评价单位上算损失。'
                    '训练会话只在仿真预测已经存档并登记之后开始；这个源码包里带着预测存档的清单。')
        steps = (f'它先做工程自检，然后依次运行：发布权重在 {len(keys)} 个世界上的评价；{len(keys)} 个世界 × {len(d["policies"])} 种政策，共 {work} 个{what}作业；'
                 f'把第一个{what}作业重跑一遍（必须逐位相同）' + ('；把 a 段的第一个作业也跑一遍（用来比较两个会话）' if half == 'b' else '') + f'。自检之外共 {todo} 个作业。')
        intro = (f'# {number} 语言模型模块 E4（学习率乘 10）：{what}，{model}，{half} 段\n\n{lead}\n\n{steps}\n\n'
                 f'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。运行期间请保持这个页面开着。'
                 f'不保存模型权重，Drive 只需很少的空间。六个会话可以同时开，也可以依次跑。\n\n{stop}')
    else:
        again = '把这个会话的第一个作业重跑一遍（必须与中断前逐位相同），' if any('resumed_job' in j for j in jobs) else ''
        intro = (f'# {number} 语言模型模块 E4（学习率乘 10）：续跑（{what}，{model}，{half} 段，第 {part} 次续跑）\n\n'
                 f'这个 Notebook 接着跑中断的会话 `{session}`：中断前最后完成的作业是 `{resume}`。它不重跑已经完成的作业：先重做工程自检，{again}'
                 f'然后从中断处接着跑。自检之外共 {todo} 个作业。\n\n'
                 f'GPU 必须与中断前相同：**{gpu}**。分到别的型号时第 2 格会停下，这时断开重连，再点“全部运行”。授权 Drive。'
                 f'运行期间请保持这个页面开着。\n\n{stop}')
    headings = ['挂载 Drive，核验源码包，拒绝重复运行', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                f'运行全部 {todo} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
    closing = (f'只有出现 **LLM strength session {name} completed** 才表示这个会话完成。把 Drive 上 `runs/llm_strength_{name}_v01_…/export/` 里的文件取回本地核验。')
    return intro, headings, closing


def cells(d, family, session, run, done, zip_name, zip_sha, resume=(), gpus=None, extra_env=None, setup=P.SETUP):
    """The seven code cells of a notebook; `run` names the run folder and the export (llm_strength_<run>_v01_<time stamp>)."""
    tokens = {'__ZIP_NAME__': repr(zip_name), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS if gpus is None else tuple(gpus)),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES),
              '__RUN_PREFIX__': repr(f'llm_strength_{run}_v01_'), '__MODELS__': repr(P.models_of(d, [family])), '__EXTRA_ENV__': repr(dict(extra_env or {})), '__CONTINUE__': 'False',
              '__SESSIONS__': repr([session]), '__RESUME__': repr(list(resume)), '__EXPORT_NAME__': f'llm_strength_{run}_results', '__DONE__': repr(done)}
    return [B.subst(s, tokens) for s in (setup, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, JOBS_STAGE, EXPORT)]


def session_notebook(session, d, man, zip_name, zip_sha, part=None, resume=None, gpu=None):
    family, kind, _ = session.rsplit('_', 2)
    number = NOTEBOOK_START[kind] + sessions_of(d, kind).index(session)
    name = Y.run_name(session, part)
    jobs = X.job_list(session, d, man, resume, part)
    stages = cells(d, family, session, name, f'LLM strength session {name} completed:', zip_name, zip_sha, resume=[] if part is None else ['--resume-after', resume, '--part', str(part)],
                   gpus=None if gpu is None else (gpu,))
    file_name = f'{number}_colab_llm_strength_{name}_v01.ipynb'
    intro, headings, closing = texts(number, session, part, d, man, jobs, resume, gpu)
    return file_name, P.notebook(file_name, intro, headings, stages, closing), jobs


def check_archive(path, d_raw, pin, evidence=None):
    """The archive manifest of the predictions belongs to this design and these worlds, and nothing that it lists has changed."""
    path, evidence = Path(path), Path(evidence or Y.EVIDENCE)
    require(path.is_file(), 'The predictions are not archived; the training bundle is built after the archive')
    am = json.loads(path.read_text())
    require(am['design_sha256'] == B.sha(d_raw) and am['worlds_manifest_sha256'] == pin['worlds_manifest_sha256'] and am['no_training_result_exists'] is True,
            'The prediction archive belongs to another design or to other worlds')
    require(am['references_sha256'] == B.sha((path.parent / 'REFERENCES.json').read_bytes()), 'The references differ from the archive manifest')
    for rel, digest in am['files'].items():
        require((evidence / rel).is_file() and B.sha((evidence / rel).read_bytes()) == digest, 'An archived file changed: ' + rel)
    return am


def build(kind, require_frozen=True, worlds=None, files=None, evidence=None):
    """The bundle, the notebooks, the manifest and the instructions of the six sessions of one kind. The last four arguments are
    for the tests only (everything is built in memory; `files` maps a bundle path to the file read for it); main() uses none."""
    require(kind in NAMES, 'Unknown kind')
    d_raw, d = read_design(require_frozen)
    wdir, files = d['worlds']['folder'], dict(files or {})
    source = lambda rel: Path(files[rel]) if rel in files else ROOT / rel
    require(source(d['worlds']['pin']).is_file(), 'The worlds are not pinned; nothing is built')
    pin = json.loads(source(d['worlds']['pin']).read_text())
    src, man = read_worlds(d, pin, require_frozen, worlds)
    paths = {p: source(p) for p in (DESIGN, d['worlds']['pin'], RUNNER, PILOT_RUNNER, EMULATION)}
    paths[f'{wdir}/manifest.json'] = src / 'manifest.json'
    for w in man['world_keys']:
        for name in P.WORLD_FILES:
            paths[f'{wdir}/{w}/{name}'] = src / w / name
            require(paths[f'{wdir}/{w}/{name}'].is_file() and B.sha(paths[f'{wdir}/{w}/{name}'].read_bytes()) == man['files'][f'{w}/{name}'], f'World file missing or different from the worlds manifest: {w}/{name}')
    if kind == 'train':
        paths[ARCHIVE_FILE] = source(ARCHIVE_FILE)
        check_archive(paths[ARCHIVE_FILE], d_raw, pin, evidence)
    missing = [p for p, q in paths.items() if not q.is_file()]
    require(not missing, 'Missing bundle files: ' + ', '.join(missing))
    blobs = {p: q.read_bytes() for p, q in paths.items()}
    checks = {p: B.sha(b) for p, b in blobs.items()}
    contents = {PREFIX + p: b for p, b in blobs.items()}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha, names = B.sha(payload), NAMES[kind]
    notebooks, job_counts = {}, {}
    for session in sessions_of(d, kind):
        file_name, data, jobs = session_notebook(session, d, man, names['zip'], zip_sha)
        notebooks[file_name], job_counts[session] = data, len(jobs)
    manifest = dict(mode=kind, zip_name=names['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    sessions=job_counts, builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(d_raw), design_frozen=X.DESIGN_SHA is not None,
                    worlds_manifest_sha256=checks[f'{wdir}/manifest.json'], worlds=len(man['world_keys']), packages=P.PACKAGES, torch=B.TORCH_PIN,
                    base_builders={m: B.sha((ROOT / m).read_bytes()) for m in BASE_BUILDERS})
    if kind == 'train':
        manifest['prediction_archive_manifest_sha256'] = checks[ARCHIVE_FILE]
    listing = '\n'.join(f'   {n}' for n in notebooks)
    longest = hours(X.job_list(sessions_of(d, kind)[1], d, man))
    head = ('语言模型模块 E4（学习率乘 10）：梯度仿真（六个会话）\n' if kind == 'emu' else
            '语言模型模块 E4（学习率乘 10）：训练（六个会话）\n0. 只在仿真预测已经存档、清单已经在 OSF 登记之后开始。\n')
    tail = ('5. 六个仿真会话全部核验通过、预测存档并登记之后，才开始训练会话。\n' if kind == 'emu' else '')
    instructions = (head + f"1. 把 {names['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 打开下面六个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                    f'3. 运行期间保持页面开着；出现 "LLM strength session … completed" 才算完成。\n'
                    '4. 失败或中断时保留报错与目录，不要重跑或改设置；中断的会话用续跑 Notebook 接着跑。完成后从 Drive 取回 export/ 里的文件。\n' + tail)
    return payload, notebooks, manifest, instructions


def continuation(session, part, require_frozen=True, worlds=None, files=None, evidence=None, bundle=None):
    """The notebook that continues an interrupted session, and its record. The last five arguments are for the tests only."""
    d_raw, d = read_design(require_frozen)
    require(session in X.sessions(d) and isinstance(part, int) and part >= 1, 'A continuation names a session and its part number (1, 2, ...)')
    kind = session.rsplit('_', 2)[1]
    bundle = bundle if bundle is not None else json.loads(Y.MANIFESTS[kind].read_text())
    files = dict(files or {})
    pin = json.loads((Path(files[d['worlds']['pin']]) if d['worlds']['pin'] in files else ROOT / d['worlds']['pin']).read_text())
    _, man = read_worlds(d, pin, require_frozen, worlds)
    require(bundle['mode'] == kind and bundle['design_sha256'] == B.sha(d_raw) and bundle['worlds_manifest_sha256'] == pin['worlds_manifest_sha256'],
            'The bundle manifest is not the one of this design and these worlds')
    records = Y.part_records(session, evidence or Y.EVIDENCE, before=part)
    require(all(r['status'] == 'passed' and r['complete'] is False and r['bundle_zip_sha256'] == bundle['zip_sha256'] for r in records) and len({r['gpu'] for r in records}) == 1,
            'The parts before are not verified interrupted runs of this bundle on one GPU model')
    resume, gpu = records[-1]['resume_point'], records[-1]['gpu']
    file_name, data, jobs = session_notebook(session, d, man, bundle['zip_name'], bundle['zip_sha256'], part, resume, gpu)
    record = dict(record_id='llm_module_strength_continuation_v01', session=session, part=part, run=Y.run_name(session, part), resume_after=resume, gpu=gpu, jobs=len(jobs),
                  notebook=file_name, notebook_sha256=B.sha(data), bundle_zip_sha256=bundle['zip_sha256'], design_sha256=B.sha(d_raw),
                  parts_before=[r['run_id'] for r in records], builder_sha256=B.sha(Path(__file__).read_bytes()))
    return file_name, data, record


def build_rehearsal():
    """The bundle, the three notebooks, the manifest and the instructions of the engineering rehearsal (before the freeze only; not evidence)."""
    require(X.DESIGN_SHA is None and not X.REHEARSAL, 'The rehearsal is built before the formal design is frozen, and not from a rehearsal environment')
    d_raw, d = read_design(False)
    base = d['base']
    p_raw = (ROOT / base['pilot_design']).read_bytes()
    require(B.sha(p_raw) == base['pilot_design_sha256'], 'The pilot design is not the pinned one')
    p = json.loads(p_raw)
    wdir = p['worlds']['folder']
    man = json.loads((ROOT / wdir / 'manifest.json').read_text())
    require(B.sha((ROOT / wdir / 'manifest.json').read_bytes()) == p['input_pins']['worlds_manifest_sha256'] and man['policies'] == d['policies'], 'The pilot worlds are not the pinned ones')
    world = man['world_keys'][0]
    paths = [DESIGN, base['pilot_design'], RUNNER, PILOT_RUNNER, EMULATION, f'{wdir}/manifest.json'] + [f'{wdir}/{world}/{n}' for n in P.WORLD_FILES]
    blobs = {q: (ROOT / q).read_bytes() for q in paths}
    require(all(B.sha(blobs[f'{wdir}/{world}/{n}']) == man['files'][f'{world}/{n}'] for n in P.WORLD_FILES), 'A world file differs from the worlds manifest')
    checks = {q: B.sha(b) for q, b in blobs.items()}
    contents = {PREFIX + q: b for q, b in blobs.items()}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha, notebooks, job_counts = B.sha(payload), {}, {}
    for k, family in enumerate(d['families']):
        session = family + X.REHEARSAL_SUFFIX
        jobs = X.rehearsal_jobs(session, d, man)
        stages = cells(d, family, session, f'rehearsal_{family}', f'LLM strength rehearsal {family} completed:', REHEARSAL_NAMES['zip'], zip_sha,
                       extra_env=dict(LLM_FORMAL_REHEARSAL='1'), setup=SETUP_REHEARSAL)
        number, model = REHEARSAL_START + k, P.FAMILY_NAMES[family]
        file_name = f'{number}_colab_llm_strength_rehearsal_{family}_v01.ipynb'
        intro = (f'# {number} 语言模型模块 E4（学习率乘 10）：预演（{model}；不算证据）\n\n'
                 '这个 Notebook 是正式运行之前的工程预演，用的是试点（2025 年）的第 1 个世界，不涉及任何 2026 年的条目。它的步骤和正式会话的 Notebook 相同，只是作业少：'
                 '工程自检；发布权重的评价；对照政策的一次梯度仿真，再重跑一遍（必须逐位相同）；对照政策的一次训练。'
                 f'自检之外共 {len(jobs) - 1} 个作业。只跑对照政策，所以从这些结果算不出任何曝光效应。'
                 '目的是在冻结和登记之前，确认正式运行的脚本在 A100 上能跑通、显存够用。\n\n'
                 'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。预计 25–35 分钟（含安装与下载）。三个模型各有一个预演 Notebook，可以同时开。\n\n'
                 '失败时会停在那里并保留记录，请保存报错。预演可以重跑。')
        headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                    f'运行全部 {len(jobs) - 1} 个作业（每完成一个就回存 Drive）', '打包结果供本地查看']
        closing = (f'只有出现 **LLM strength rehearsal {family} completed** 才表示预演完成。完成后从 Drive 的 `runs/llm_strength_rehearsal_{family}_v01_…/export/` 取回记录。')
        notebooks[file_name], job_counts[session] = P.notebook(file_name, intro, headings, stages, closing), len(jobs)
    manifest = dict(mode='rehearsal', not_evidence=True, zip_name=REHEARSAL_NAMES['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    sessions=job_counts, builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(d_raw), design_frozen=False, world=world,
                    worlds_manifest_sha256=checks[f'{wdir}/manifest.json'], packages=P.PACKAGES, torch=B.TORCH_PIN, base_builders={m: B.sha((ROOT / m).read_bytes()) for m in BASE_BUILDERS})
    listing = '\n'.join(f'   {n}' for n in notebooks)
    instructions = ('语言模型模块 E4（学习率乘 10）：预演（不算证据）\n'
                    f"1. 把 {REHEARSAL_NAMES['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 打开下面三个 Notebook（可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                    '3. 每个预计 25–35 分钟；出现 "LLM strength rehearsal … completed" 才算完成。\n'
                    '4. 失败时保留报错；预演可以重跑。\n')
    return payload, notebooks, manifest, instructions


def write(outputs):
    for path, data in outputs:
        require(not path.exists() or path.read_bytes() == data, 'Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('emu', 'train', 'rehearsal', 'continuation'))
    ap.add_argument('--session')
    ap.add_argument('--part', type=int)
    a = ap.parse_args(argv)
    dist = ROOT / 'dist'
    if a.command == 'continuation':
        file_name, data, record = continuation(a.session, a.part)
        write([(ROOT / 'notebooks' / file_name, data), (dist / f"llm_strength_continuation_{record['run']}_v01.json", (json.dumps(record, indent=1) + '\n').encode())])
        print(json.dumps(record, indent=1))
        return
    require(a.session is None and a.part is None, '--session and --part belong to the continuation')
    payload, notebooks, manifest, instructions = build_rehearsal() if a.command == 'rehearsal' else build(a.command)
    names = REHEARSAL_NAMES if a.command == 'rehearsal' else NAMES[a.command]
    write([(dist / names['zip'], payload), (dist / names['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / names['instructions'], instructions.encode())]
          + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=names['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
