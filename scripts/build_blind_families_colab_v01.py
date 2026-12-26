"""Build the bundles (one ZIP each) and the Colab notebooks of the station blind test; runs no model.

pilot    dist/blind_families_pilot_v01.zip and one notebook: the learning-rate pilot of all candidate families.
formal   after the pilot analysis wrote the selection record: one bundle per station domain, holding that domain's worlds
         as their manifest lists them, and one notebook per selected family, domain and world group.

A notebook is the notebook of a station session of the calibration families (TEMPLATE, pinned by SHA-256), whose stages
are kept as they are (Drive mount, bundle check, refusal to rerun, GPU check, uv and Python bootstrap, torch wheel check,
download check, mirror to Drive after every job, export in parts, release of the runtime after the export or after a
failed cell), with these changes, each an exact one-time replacement:
  - the session name, the bundle name and hash, and the run prefix blind_families_<session>_;
  - the environments: one per package set of the session's families, from the design (environments), with the same
    pinned torch wheel; the lines pip check is expected to print for a package installed without its dependencies;
  - the model files: those of the session's families, from the design (model_files), downloaded in the family's own
    environment and checked by size and SHA-256;
  - the gate and job stages call scripts/run_blind_families_v01.py with the interpreter of the job's family; there is
    no Chronos-2 gate. In the pilot a gate or a job that does not pass ends the jobs of its family (recorded in
    stopped_families) and the session goes on with the next family; in a formal session it stops the session, as in the
    station sessions. A training recorded as nonfinite is kept and the session continues, in both.
The introduction of a notebook gives no time estimate.

Usage (project root): python3 -I -B scripts/build_blind_families_colab_v01.py pilot|formal [--draft --out DIR]
--draft builds from a design that is not frozen, into DIR only, for local tests; such a bundle is not for runs.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, ast, hashlib, io, json, sys, zipfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_blind_families_v01 as RB
import run_tpami_domain_v01 as D

TEMPLATE = 'notebooks/44_colab_tpami_domain_moirai2_usgs_a_v01.ipynb'
TEMPLATE_SHA = 'cee0e72147660dced7a64b2380bb502f184943a7e6e77a2895dc0c46cbda8930'
PREFIX = 'Pretraining_Exposure_Audit/'
SCRIPTS = ['scripts/run_blind_families_v01.py', 'scripts/blind_families_adapters_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py',
           'scripts/run_tpami_domain_v01.py', 'scripts/tpami_model_adapters_v01.py']
DESIGN_FILE = 'protocol/blind_families_design_v01.json'
SELECTION_FILE = 'protocol/blind_families_selection_v01.json'
DOMAIN_FILES = ['protocol/tpami_domain_runs_design_v01.json', 'protocol/tpami_domain_runs_freeze_record_v01.json']
PILOT_NUMBER, FORMAL_START = 100, 101
DOMAIN_NAMES = dict(usgs='USGS 日均流量', ghcn='GHCN 日最高气温')
COMPLETED = 'Blind families session completed'
HEADINGS = {1: '## 1. 挂载 Drive，核验源码包，拒绝重复运行', 3: '## 2. 核验 A100 与驱动', 5: '## 3. 建立两个隔离环境（Chronos-2 / 三个新模型）',
            7: '## 4. 下载并核验四个模型的固定版本', 13: '## 7. 打包结果（每份 ≤ 3.5 MB）供本地核验', 15: '## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'}
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def replace_once(text, old, new):
    require(text.count(old) == 1, 'Expected exactly one occurrence of: ' + old[:80])
    return text.replace(old, new)


def replace_line(text, prefix, new):
    lines = text.splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    require(len(hits) == 1, 'Expected exactly one line starting with: ' + prefix)
    lines[hits[0]] = new
    return ''.join(lines)


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def md(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True))


GATES = r'''RUNNER = PROJECT / 'scripts/run_blind_families_v01.py'
FAMILY_ENV = __FAMILY_ENV__
PILOT = SESSION == 'pilot'
def run_job(job, timeout):
    """One job in the interpreter of its family, logged like a supervised stage; returns (return code, job record or None)."""
    t0 = time.monotonic(); log = EVIDENCE / 'logs' / (job['id'] + '.log')
    cmd = [str(PY[FAMILY_ENV[job['family']]]), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)]
    with open(log, 'w') as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=JOB_ENV).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    STAGES.append(dict(stage=job['id'], returncode=rc, seconds=round(time.monotonic() - t0, 1)))
    write_json(EVIDENCE / 'stages.json', STAGES)
    p = OUT / 'jobs' / job['id'] / 'result.json'
    r = json.loads(p.read_text()) if p.exists() else None
    if rc != 0: print(job['id'], rc, 'log tail:\n' + log.read_text(errors='replace')[-1500:], flush=True)
    if r is not None and r.get('environment') and r['environment']['gpu'] != GPU_NAME:
        mirror(); raise RuntimeError('Job changed GPU: ' + job['id'])
    return rc, r
STOPPED = []
def stop_family(job, rc, r):
    """Pilot only: the family of a job that did not pass takes no further part; the session goes on."""
    if not PILOT:
        mirror(); raise RuntimeError('Job did not pass: ' + job['id'])
    STOPPED.append(dict(family=job['family'], job=job['id'], returncode=rc, status=None if r is None else r['status']))
    write_json(EVIDENCE / 'stopped_families.json', STOPPED)
    print('did not pass:', job['id'], '; this family takes no further part:', job['family'], flush=True)
JOBS = json.loads(subprocess.run([str(PY[ENVIRONMENTS[0][0]]), str(RUNNER), '--session', SESSION, '--list'], capture_output=True, text=True, check=True,
                                 timeout=120, env=JOB_ENV).stdout)
write_json(EVIDENCE / 'job_list.json', JOBS)
GATE_JOBS = [j for j in JOBS if j['kind'] == 'gate']
for job in GATE_JOBS:
    rc, r = run_job(job, 1800)
    if rc != 0 or r is None or r['status'] != 'passed' or r.get('gate_passed') is not True:
        stop_family(job, rc, r)
    else:
        print('gate passed:', job['id'], flush=True)
    mirror()
if len(STOPPED) == len(GATE_JOBS): raise RuntimeError('No engineering gate passed')
print('engineering gates passed on', GPU_NAME, ':', [j['family'] for j in GATE_JOBS if j['family'] not in {s['family'] for s in STOPPED}]); mirror()
'''

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
t_start = time.monotonic()
NONFINITE, count = [], 0
for job in [j for j in JOBS if j['kind'] != 'gate']:
    if job['family'] in {s['family'] for s in STOPPED}: continue
    rc, r = run_job(job, 1800)
    count += r is not None
    recorded_nonfinite = rc == 0 and r is not None and r['status'] == 'nonfinite' and job['kind'] == 'train'
    if not recorded_nonfinite and (rc != 0 or r is None or r['status'] != 'passed'):
        stop_family(job, rc, r); mirror(); continue
    if recorded_nonfinite: NONFINITE.append(dict(job=job['id'], **r['nonfinite']))
    mirror()
    print(f'[{count}] {job["id"]} {r["status"]}; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
write_json(EVIDENCE / 'jobs_completed.json', dict(count=count, session=SESSION, nonfinite_jobs=NONFINITE, stopped_families=STOPPED,
                                                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print('non-finite training jobs recorded:', len(NONFINITE), '; families stopped:', [s['family'] for s in STOPPED])
mirror()
'''


def template():
    path = ROOT / TEMPLATE
    require(sha(path.read_bytes()) == TEMPLATE_SHA, 'The template notebook is not the pinned one')
    nb = json.loads(path.read_text())
    cells = nb['cells']
    require(len(cells) == 18 and all(''.join(cells[i]['source']) == text for i, text in HEADINGS.items())
            and [c['cell_type'] for c in cells] == ['markdown', 'markdown', 'code', 'markdown', 'code', 'markdown', 'code', 'markdown', 'code', 'markdown',
                                                    'code', 'markdown', 'code', 'markdown', 'code', 'markdown', 'code', 'markdown'],
            'The template notebook has another structure than expected')
    return nb


def notebook(d, session, number, zip_name, zip_sha, jobs, families):
    nb = template()
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    envs = [(name, spec['packages'], spec['no_deps'], spec['pip_check_expected_prefixes'])
            for name, spec in d['environments'].items() if set(spec['families']) & set(families)]
    family_env = {f: name for name, spec in d['environments'].items() for f in spec['families'] if f in families}
    require(sorted(family_env) == sorted(families), 'A family of the session has no environment')
    models = {name: {d['pins'][f]['repo']: [d['pins'][f]['revision'], d['model_files'][f]] for f in spec['families'] if f in families}
              for name, spec in d['environments'].items() if set(spec['families']) & set(families)}
    # 1 set-up
    s = replace_once(src(2), "SESSION = 'moirai2_usgs_a'\n", f"SESSION = {session!r}\n")
    s = replace_line(s, 'ZIP_NAME, ZIP_SHA = ', f'ZIP_NAME, ZIP_SHA = {zip_name!r}, {zip_sha!r}\n')
    s = replace_once(s, "RUN_PREFIX = 'tpami_domain_' + SESSION + '_'\n", "RUN_PREFIX = 'blind_families_' + SESSION + '_'\n")
    cells[2] = code(s)
    # 3 environments
    s = src(6)
    require(f"TORCH_PIN, TORCH_SHA = '{d['torch']['pin']}', '{d['torch']['wheel_sha256']}'\n" in s and d['torch']['index'] in s
            and d['python'] in s, 'The template installs another torch wheel or Python than the design names')
    s = replace_line(s, 'for env_name, packages, no_deps in (', f'ENVIRONMENTS = {envs!r}\nfor env_name, packages, no_deps, expected in ENVIRONMENTS:\n')
    s = replace_once(s, "    unexpected = [l for l in lines if not l.startswith('uni2ts 2.0.0 ')]\n",
                     "    unexpected = [l for l in lines if not any(l.startswith(x) for x in expected)]\n")
    cells[6] = code(s)
    cells[5] = md('## 3. 建立隔离环境（每组软件包一个）')
    # 4 model files
    s = replace_line(src(8), 'MODELS = {', f'MODELS = {models!r}\n')
    s = replace_once(s, "supervise('04_download_models', [str(PY['newfam']), '-I', '-c', DOWNLOAD_CODE, json.dumps(MODELS), str(EVIDENCE / 'models.json')], 3600, ENV)\n",
                     "for _env, _models in MODELS.items():\n"
                     "    supervise('04_download_models_' + _env, [str(PY[_env]), '-I', '-c', DOWNLOAD_CODE, json.dumps(_models), "
                     "str(EVIDENCE / ('models_' + _env + '.json'))], 3600, ENV)\n")
    cells[8] = code(s)
    cells[7] = md('## 4. 下载并核验模型的固定版本')
    # 5 gates, 6 jobs
    n_gates, n_runs = sum(j['kind'] == 'gate' for j in jobs), sum(j['kind'] != 'gate' for j in jobs)
    cells[9] = md('## 5. 工程门（GPU 自检）')
    cells[10] = code(GATES.replace('__FAMILY_ENV__', repr(family_env)))
    cells[11] = md(f'## 6. 运行 {n_runs} 个作业（每完成一个就回存 Drive）')
    cells[12] = code(JOBS_STAGE)
    # 7 export
    s = replace_once(src(14), "archive = EXPORT / ('tpami_domain_' + SESSION + '_results.tar.xz')\n", "archive = EXPORT / ('blind_families_' + SESSION + '_results.tar.xz')\n")
    s = replace_once(s, "    part = EXPORT / f'tpami_domain_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                     "    part = EXPORT / f'blind_families_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    s = replace_once(s, "print('TPAMI domain session completed:', SESSION, RUN_ID)\n", f"print('{COMPLETED}:', SESSION, RUN_ID)\n")
    cells[14] = code(s)
    common = ('GPU 选 **A100**，点"全部运行"，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
              '某个作业显示 nonfinite 属于正常记录，会话会继续。')
    tail = ('记录回存到 Drive 并逐个读回核对后，运行时自动断开。如果回存没有成功，运行时会保持连接并显示提示，这时不要断开，按提示处理。'
            f'失败或中断后不重跑、不改种子、不改设置、不删除记录，保留报错信息。只有出现 **{COMPLETED}** 才算完成；完成并导出后运行时自动断开，不再消耗计算单元。'
            '如果输出里出现“运行时没有自动断开”，按它给出的菜单手动断开即可。')
    names = '、'.join(d['candidate_names'][f] for f in families)
    if session == RB.PILOT_SESSION:
        intro = (f'# {number} 盲测学习率试点：{len(families)} 个候选模型家族（{names}）\n\n'
                 f'本会话在两个维基百科储备页面世界上，为每个候选家族在三个学习率下各训练对照 C 和暴露 Z，共 {len(jobs)} 个作业（含 {n_gates} 个工程门、基础评测和每个家族一次重复）。'
                 + common + '某个家族的工程门或作业没有通过时，该家族到此为止，其余家族继续，最后一起导出。安装、下载或 Drive 出错时会停在那里：' + tail)
    else:
        family, domain, _ = RB.sessions(d)[session]
        worlds = sorted({j['world'] for j in jobs if 'world' in j})
        intro = (f'# {number} 盲测正式会话：{DOMAIN_NAMES[domain]}，{d["candidate_names"][family]}，世界 {worlds[0]}..{worlds[-1]}\n\n'
                 f'本会话训练并评价 {d["candidate_names"][family]} 在 {len(worlds)} 个世界上的八个策略，共 {len(jobs)} 个作业（含工程门、基础评测和一次重复）。'
                 + common + '其他任何失败都会停在那里：' + tail)
    cells[0] = md(intro)
    cells[17] = md(f'只有出现 **{COMPLETED}** 才表示全部完成。结果在 Drive 的 `runs/blind_families_{session}_…/export/`，文件留在 Drive 上。')
    name = f'{number}_colab_blind_families_{session}_v01.ipynb'
    for i, c in enumerate(cells):
        c['id'] = f'blind-families-{session}-{i:02d}'.replace('_', '-')
    nb['metadata']['colab']['name'] = name
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    for left in ('tpami_domain_', 'TPAMI domain session completed', 'moirai2', 'chronos', 'newfam', 'uni2ts', 'run_tpami_domain_v01.py'):
        require(left not in text.replace('scripts/run_tpami_domain_v01.py', ''), 'A name of the template session is left in the notebook: ' + left)
    return name, text.encode()


def bundle(files):
    """Deterministic ZIP of the given project files (path -> bytes) with SOURCE_CHECKSUMS.json, as the station bundles."""
    sums = {p: sha(b) for p, b in files.items()}
    members = dict(files)
    members['SOURCE_CHECKSUMS.json'] = (json.dumps(sums, sort_keys=True, indent=2) + '\n').encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(members):
            info = zipfile.ZipInfo(PREFIX + p, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, members[p])
    return buf.getvalue(), sums


def read_files(paths):
    out = {}
    for p in paths:
        require((ROOT / p).is_file(), 'Missing file for the bundle: ' + p)
        out[p] = (ROOT / p).read_bytes()
    return out


def world_files(domain):
    """The worlds of a station domain as their pinned manifest lists them; a missing, changed or unlisted file refuses."""
    dd = D.design()
    rel = dd['domains'][domain]['worlds']
    wdir, man = D.open_domain(domain, dd)
    listed = man['files']
    present = {p.relative_to(wdir).as_posix() for p in wdir.rglob('*') if p.is_file()} - {'manifest.json'}
    bad = sorted(set(listed) ^ present) + sorted(f for f in set(listed) & present if sha((wdir / f).read_bytes()) != listed[f])
    require(not bad, f'Worlds folder {rel} differs from its manifest: ' + ', '.join(bad[:5]))
    return [f'{rel}/manifest.json'] + [f'{rel}/{f}' for f in sorted(listed)]


def start_here(kind, zip_name, zip_sha, notebooks, d):
    lines = [f'盲测{"学习率试点" if kind == "pilot" else "正式会话（" + DOMAIN_NAMES[kind] + "）"}',
             f'1. 把 {zip_name} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/（文件名不要改）。SHA-256：{zip_sha}，Notebook 会自动核对。用哪个账号跑会话，就放到哪个账号的 Drive。',
             '2. 在 Colab 打开下面的 Notebook，GPU 选 A100（A100-SXM4-40GB 和 A100-SXM4-80GB 都可以），运行全部，授权 Drive。每个会话只跑一次，Notebook 会拒绝重复运行'
             + ('。' if kind == 'pilot' else '；各会话互不依赖，可以先后跑，也可以同时跑。')]
    lines += [f'   {n}：{len(j)} 个作业' for n, j in notebooks]
    lines += ['3. 某个作业显示 nonfinite 属于正常记录，会话会继续。' + ('某个家族的工程门或作业没有通过时，该家族到此为止，其余家族继续。' if kind == 'pilot' else '其他任何失败都会停下。')
              + '停下时记录回存 Drive 并读回核对后，运行时自动断开；回存不成功时运行时保持连接并显示提示，这时不要断开，按提示处理。失败或中断后不重跑、不改种子、不改设置、不删除记录。',
              f'4. 出现 "{COMPLETED}" 才算完成；完成并导出后运行时自动断开。',
              '5. 页面显示连接断开时，作业仍在原来的运行时里继续。不要在断开的页面上点“重新连接”后再运行格子。从“代码执行程序”→“管理会话”里找到该会话那一行，点打开图标，在新标签页里查看。不要点垃圾桶。',
              '6. 会话完成后，结果在 Drive 的 runs/blind_families_<会话>_…/export/，文件留在 Drive 上。']
    return ('\n'.join(lines) + '\n').encode()


def build(kind, draft=False):
    d = RB.design()
    require(draft or RB.DESIGN_SHA is not None, 'Freeze the design and pin its SHA-256 in the runner first (or build with --draft for a local test)')
    if kind == 'formal' and not draft:
        RB.check_frozen_files()      # the pilot bundle is built by the freeze itself, before its record is written
    outputs, built = [], {}
    if kind == 'pilot':
        targets = [('pilot', [RB.PILOT_SESSION], SCRIPTS + [DESIGN_FILE] + sorted(str(p.relative_to(ROOT).as_posix()) for p in (ROOT / d['pilot']['worlds_path']).rglob('*') if p.is_file()))]
    else:
        fams, _ = RB.selection(d)
        targets = []
        for dom in d['formal']['domains']:
            extra = [p for p in [D.INPUT_PINS.format(domain=dom)] if (ROOT / p).is_file()]
            sess = [f'{f}_{dom}_{g}' for f in fams for g in D.GROUPS if len(D.group_worlds(D.open_domain(dom, D.design())[1], g)) > 0]
            targets.append((dom, sess, SCRIPTS + [DESIGN_FILE, SELECTION_FILE] + DOMAIN_FILES + extra + world_files(dom)))
    number = PILOT_NUMBER if kind == 'pilot' else FORMAL_START
    for label, sess, paths in targets:
        zip_name = f'blind_families_{label}_v01.zip'
        payload, sums = bundle(read_files(paths))
        zip_sha = sha(payload)
        notebooks = {}
        listing = []
        for s in sess:
            jobs = RB.job_list(d, s)
            families = d['candidates'] if s == RB.PILOT_SESSION else [RB.sessions(d)[s][0]]
            name, data = notebook(d, s, number, zip_name, zip_sha, jobs, families)
            notebooks[name] = data; listing.append((name, jobs)); number += 1
        manifest = dict(zip_name=zip_name, zip_sha256=zip_sha, zip_bytes=len(payload), files=sums, design_sha256=RB.DESIGN_SHA,
                        design_file_sha256=sums[DESIGN_FILE], status='for_runs' if not draft else 'draft_test_build_not_for_runs',
                        sessions=sess, notebooks={n: sha(b) for n, b in notebooks.items()}, builder_sha256=sha(Path(__file__).read_bytes()),
                        template=dict(path=TEMPLATE, sha256=TEMPLATE_SHA), allowed_gpus=d['gpus'], created_utc=datetime.now(timezone.utc).isoformat())
        if kind == 'formal':
            manifest['selection_sha256'] = sums[SELECTION_FILE]
        outputs += [(f'dist/{zip_name}', payload), (f'dist/blind_families_{label}_bundle_manifest_v01.json', (json.dumps(manifest, indent=1) + '\n').encode()),
                    (f'dist/START_HERE_BLIND_FAMILIES_{label.upper()}_v01.txt', start_here(label, zip_name, zip_sha, listing, d))]
        outputs += [(f'notebooks/{n}', b) for n, b in notebooks.items()]
        built[label] = dict(zip=zip_name, zip_sha256=zip_sha, zip_bytes=len(payload), files=len(sums), notebooks=list(notebooks))
    return outputs, built


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['pilot', 'formal'])
    ap.add_argument('--draft', action='store_true')
    ap.add_argument('--out', type=Path, help='with --draft: the folder that receives dist/ and notebooks/')
    a = ap.parse_args(argv)
    require(a.draft == (a.out is not None), '--out goes with --draft')
    outputs, built = build(a.kind, a.draft)
    base = a.out if a.draft else ROOT
    for rel, data in outputs:
        path = base / rel
        if path.exists() and path.read_bytes() != data and not rel.endswith('_bundle_manifest_v01.json'):
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for rel, data in outputs:
        path = base / rel
        if path.exists() and rel.endswith('_bundle_manifest_v01.json'):
            old = json.loads(path.read_text()); new = json.loads(data)
            require({k: v for k, v in old.items() if k != 'created_utc'} == {k: v for k, v in new.items() if k != 'created_utc'}, 'Refusing to overwrite a different manifest: ' + str(path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(built, indent=1))


if __name__ == '__main__':
    main()
