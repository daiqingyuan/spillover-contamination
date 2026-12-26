# Public copy (2026-12-23); the original, SHA-256 65415a7d5914d5f4fc2cec8f043a189b3ae4f9d5d1647f885ae24655dc2b6a5d, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the formal bundle and notebooks of the station-domain gradient predictions (sessions 32 to 37); runs no model.

Design: protocol/gradpred_domain_prediction_design_v01.json (frozen 2026-11-11). Its freeze names this builder among the
later scripts: written after that freeze and frozen with its own record (BUNDLE_FREEZE) before it is used. The formal
build therefore refuses unless the prediction design, the domain-run design (scripts/run_tpami_domain_v01.DESIGN_SHA) and
this builder are frozen: the record is checked with scripts/freeze_gradpred_domain_later_v01.check (this builder, both
designs, every file of its import closure, every file of the bundle and the worlds manifests, every earlier freeze record;
every project module loaded in the process, checked again after the build), every file of the formal worlds folders must
be listed in its manifest with its SHA-256, and the test mode (any TPAMI_PILOT_ variable) is refused.

Starts from the rehearsal builder of the same predictions (scripts/build_gradpred_domain_colab_rehearsal_v01.py, frozen
with the design: the reviewed pilot notebook with the patches of the Wikipedia emulation builder) and changes only what the
formal sessions need, each an exact one-time replacement: sessions fast3_<domain>, tirex_<domain>_a and, when the domain
has more than eight worlds, tirex_<domain>_b of both station domains, on the formal worlds pinned by the frozen
domain-run design; the runner (scripts/run_gradpred_domain_v01.py) runs outside its test mode and without --worlds; run
and export names start with gradpred_domain_; the bundle holds the freeze records of both designs and of the GPU
amendment; a session that already started its jobs in an earlier run is repeated only when REPEAT is set to True in
the first cell (design: completeness, a session may be repeated in a new run; every attempt is kept); before its first
GPU job the notebook runs the runner's input checks on every world of the session and keeps them
(evidence/input_checks.json; completeness.input_checks); the runtime and its subprocesses run without any TPAMI_PILOT_
variable. The notebook releases the runtime after the export, or after a failed cell (RELEASE, at the start of the first
cell, so that a failure of the first cell is covered too): only when the records of the run are mirrored to Drive and
read back and Drive is flushed; when that fails the runtime stays connected and the notebook says so (completeness: every
attempt is kept). Before the run folder exists there are no records, and the runtime is released. Every session has a
fixed notebook number: 32 to 34 for USGS, 35 to 37 for GHCN; a session without worlds is not built and its number stays
unused.

Station domains (single-domain amendment, protocol/single_domain_amendment_v01.json): the formal build takes them from
scripts/station_domains_v02.among, which answers by the first attempt's rules (scripts/station_domain_set_v01.py) until the
second attempt has started. When the amendment is not in force these are both station domains and
everything above holds as written; in force, the gate record decides (both domains in cases A and not_applicable; the build
refuses in cases C and both_stopped). In case B only the continuing domain is built: its sessions keep their numbers, the
stopped domain's sessions are listed in sessions_not_built, and only its worlds are checked and bundled. In force, the
manifest carries the amendment section (station_domain_amendment, with the gate's case). The dry run always uses both
rehearsal domains.

Second attempt of the station domains (protocol/station_second_attempt_v01.json; started when its start record exists):
each station domain goes through the later steps on its own, so the formal build is run per domain (--domain, which must
be admitted): the bundle, its manifest, the instructions and the freeze record of this builder carry the domain in their
names (station_domains_v02.name: ..._<domain>_v01...), the bundle holds the worlds of that domain only and, for a domain
admitted after the freeze of the domain-run design, its record of input pins, which the runner reads; the sessions keep
their numbers (32 to 34 USGS, 35 to 37 GHCN); the manifest carries the section station_second_attempt.

A dry run (--dry-run DIR) builds the same notebooks from the rehearsal worlds with the runner's job lists in its test mode
and writes them to DIR only. Its notebooks name formal paths that hold no worlds yet; they check this builder and are not
run.
Usage (project root): python3 scripts/build_gradpred_domain_colab_v01.py [--domain {usgs,ghcn}]
                      python3 scripts/build_gradpred_domain_colab_v01.py --dry-run DIR
"""
from pathlib import Path
import argparse, ast, hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_gradpred_domain_colab_rehearsal_v01 as RB
import freeze_gradpred_domain_later_v01 as FZ
import station_domains_v02 as AM

sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_domain_v01.zip'
MANIFEST_NAME = 'gradpred_domain_bundle_manifest_v01.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_DOMAIN_v01.txt'
RUN_PREFIX = 'gradpred_domain_'
COMPLETED = 'Gradient predictor domain session completed'
BUNDLE_FREEZE = 'protocol/gradpred_domain_bundle_freeze_record_v01.json'
NUMBERS = dict(fast3_usgs=32, tirex_usgs_a=33, tirex_usgs_b=34, fast3_ghcn=35, tirex_ghcn_a=36, tirex_ghcn_b=37)
DOMAIN_NAMES = RB.DOMAIN_NAMES
REHEARSAL_WORLDS = {dom: f'data/domains_rehearsal_v01/{dom}_2020_worlds' for dom in ('usgs', 'ghcn')}
FILES = RB.FILES + ['protocol/gradpred_domain_prediction_freeze_record_v01.json', 'protocol/tpami_domains_gpu_amendment_v01.json',
                    'protocol/tpami_domain_runs_freeze_record_v01.json', BUNDLE_FREEZE]
# Seconds per world on the A100-SXM4-40GB, measured in the rehearsal (design: emulation_sessions.estimate); the fixed part
# (installation, model download, gates, export) as in the rehearsal builder.
WORLD_SECONDS = dict(moirai2=42, timesfm25=124, chronos2=81, tirex=1137)
FIXED_SECONDS = RB.FIXED_SECONDS
# Release of the runtime, at the start of the first cell (the same text in scripts/build_tpami_domain_colab_v01.py).
# Changed from the exposure-intensity notebooks (2026-11-16, review of the later scripts): registered before the first
# cell's own code; the runtime is released only after the records of the run are mirrored and read back and Drive is
# flushed, and stays connected when that fails; no TPAMI_PILOT_ variable may be set in the runtime.
RELEASE = r'''import os as _os, time as _time
def release_runtime(reason):
    """Release the runtime (ends the use of compute units) once the records of the run are on Drive: mirrored and read
    back (three attempts), then Drive flushed. Before the run folder exists there are no records. If the mirror fails, or
    the flush fails while there are records, the runtime stays connected and nothing is lost. The log says which of these
    happened; if runtime.unassign fails twice, the notebook asks for a manual disconnect. True once the release is
    requested without an error."""
    from google.colab import drive, runtime
    g = globals()
    records = 'DRIVE_RUN' in g and 'mirror' in g
    if records:
        for attempt in (1, 2, 3):
            try:
                g['mirror']()
                break
            except Exception as exc:
                print('mirror before the release failed (attempt', attempt, 'of 3):', repr(exc), flush=True)
                if attempt < 3:
                    _time.sleep(30)
        else:
            print('记录没有完整回存到 Drive：运行时保持连接，没有自动断开。请不要断开或删除运行时，并保存这段输出。', flush=True)
            return False
        print('records mirrored to Drive and read back', flush=True)
    else:
        print('no records of this run yet (the run folder does not exist)', flush=True)
    try:
        drive.flush_and_unmount()
        print('Drive flushed', flush=True)
    except Exception as exc:
        print('Drive flush failed:', repr(exc), flush=True)
        if records:
            print('Drive 没有确认写完：运行时保持连接，没有自动断开。请不要断开或删除运行时，并保存这段输出。', flush=True)
            return False
    print('releasing the runtime:', reason, flush=True)
    for attempt in (1, 2):
        try:
            runtime.unassign()
            return True
        except Exception as exc:
            print('runtime.unassign failed (attempt', attempt, 'of 2):', repr(exc), flush=True)
            if attempt < 2:
                _time.sleep(10)
    print('运行时没有自动断开。请手动断开：菜单“运行时”（有的界面叫“代码执行程序”）→“断开连接并删除运行时”（英文界面：Runtime → Disconnect and delete runtime），并保存这段输出。', flush=True)
    return False
def _release_after_failure(result):
    if result.error_in_exec is not None or result.error_before_exec is not None:
        release_runtime('a cell failed')
_events = get_ipython().events
for _cb in [c for c in _events.callbacks['post_run_cell'] if getattr(c, '__name__', '') == '_release_after_failure']:
    _events.unregister('post_run_cell', _cb)
_events.register('post_run_cell', _release_after_failure)
_flags = sorted(k for k in _os.environ if k.startswith('TPAMI_PILOT_'))
if _flags:
    raise RuntimeError('Test-mode variables are set in this runtime: ' + ', '.join(_flags))
'''
FINAL = "release_runtime('session completed and exported')\n"
# Input checks of the runner on every world of the session, before the first GPU job (design: completeness.input_checks).
INPUT_CHECKS = r'''chk = subprocess.run([str(PY['newfam']), str(RUNNER), '--session', SESSION, '--check-inputs'], capture_output=True, text=True,
                     timeout=1800, env=JOB_ENV)
(EVIDENCE / 'logs' / 'input_checks.stderr.log').write_text(chk.stderr)
if chk.returncode != 0:
    mirror(); raise RuntimeError('Input checks failed (no GPU job has run); log tail:\n' + chk.stderr[-1500:])
write_json(EVIDENCE / 'input_checks.json', json.loads(chk.stdout))
print('input checks passed on', len(json.loads(chk.stdout)), 'worlds before the first GPU job'); mirror()
'''


def bundle_files():
    """The files of the bundle: FILES, with the freeze record of this builder under the name of the selected station
    domain and, for a domain admitted after the freeze of the domain-run design, its record of input pins (second
    attempt; station_domains_v02). Without a selected domain: FILES."""
    files = [AM.name(f) if f == BUNDLE_FREEZE else f for f in FILES]
    domain = AM.selected()
    if domain is not None and (ROOT / AM.INPUT_PINS.format(domain=domain)).is_file():
        files.append(AM.INPUT_PINS.format(domain=domain))
    return files


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def md(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True))


def patch(B1, GD, data_dirs, files):
    """The patches of the Wikipedia emulation builder, then the formal domain changes; every replacement exact and once."""
    B, r = B1.B, B1.replace_once
    B1.patch_common()
    B.ZIP_NAME = AM.name(ZIP_NAME)
    B.FILES = list(files)
    B.DATA_DIRS = list(data_dirs)
    B.ALLOWED_GPUS = tuple(GD.ALLOWED_GPUS)
    B.SETUP = r(B.SETUP, "RUN_PREFIX = 'gradpred_wiki_' + SESSION + '_'\n", f"RUN_PREFIX = '{RUN_PREFIX}' + SESSION + '_'\n")
    B.SETUP = r(B.SETUP, "if previous:\n    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))\n",
                "if previous and not REPEAT:\n"
                "    raise RuntimeError('A previous run of this session already started its jobs: ' + ', '.join(previous)\n"
                "                       + '. Set REPEAT = True in the first cell only to repeat the whole session in a new run.')\n"
                "if previous:\n"
                "    print('Repeating the session in a new run; the earlier runs stay on Drive:', ', '.join(previous), flush=True)\n")
    B.GPU = r(B.GPU, "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '",
              "raise RuntimeError('An A100-SXM4-40GB or A100-SXM4-80GB is required. Disconnect and delete this runtime, '")
    B.GATES = r(B.GATES, "RUNNER = PROJECT / 'scripts/run_gradpred_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_domain_v01.py'\n")
    B.GATES = r(B.GATES, "write_json(EVIDENCE / 'job_list.json', JOBS)\n", "write_json(EVIDENCE / 'job_list.json', JOBS)\n" + INPUT_CHECKS)
    B.INSTALL = r(B.INSTALL, "    if name.startswith('UV_'): ENV.pop(name)\n", "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n")
    B.GATES = r(B.GATES, "('gradpred_chronos2_gate_' + RUN_ID)", "('gradpred_domain_chronos2_gate_' + RUN_ID)")
    B.EXPORT = r(B.EXPORT, "archive = EXPORT / ('gradpred_wiki_' + SESSION + '_results.tar.xz')\n",
                 "archive = EXPORT / ('gradpred_domain_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = r(B.EXPORT, "    part = EXPORT / f'gradpred_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                 "    part = EXPORT / f'gradpred_domain_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = r(B.EXPORT, "print('Gradient predictor session completed:', SESSION, RUN_ID)\n", f"print('{COMPLETED}:', SESSION, RUN_ID)\n")
    for name in ('SETUP', 'GPU', 'INSTALL', 'DOWNLOAD', 'GATES', 'JOBS_STAGE', 'EXPORT'):
        text = getattr(B, name)
        if 'gradpred_wiki_' in text or 'run_gradpred_wiki_v01.py' in text or 'Gradient predictor session completed' in text or 'TPAMI_PILOT_TEST' in text:
            raise RuntimeError('A Wikipedia or test-mode name is left in stage ' + name)


def hours(jobs):
    seconds = FIXED_SECONDS + sum(WORLD_SECONDS[j['family']] for j in jobs if j['kind'] == 'emulate')
    return max(0.5, round(seconds / 3600 * 4) / 4)


def notebook_for(session, base_nb, jobs, dry_run=False):
    index = NUMBERS[session]
    domain = session.split('_')[1]
    families = sorted({j['family'] for j in jobs if j['kind'] == 'emulate'}, key=['moirai2', 'timesfm25', 'chronos2', 'tirex'].index)
    worlds = sorted({j['world'] for j in jobs if j['kind'] == 'emulate'})
    n_runs = sum(j['kind'] == 'emulate' for j in jobs)
    name = f'{index}_colab_gradpred_domain_{session}_v01.ipynb'
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\nREPEAT = False   # True only to repeat the whole session after a failed run; every run is kept\n"
                             + RELEASE + ''.join(cells[first_code]['source']))
    intro = (('**检验用的空跑（dry run），不要在 Colab 运行。**\n\n' if dry_run else '')
             + f'# {index} 站点域梯度预测（正式）：{DOMAIN_NAMES[domain]}，{"、".join(families)}，世界 {worlds[0]}..{worlds[-1]}\n\n'
             '本会话不训练任何模型：只在发布的模型上取梯度，把冻结的训练配方在这些梯度上重放，保存仿真模型的预测。'
             '预测在本地评分、存档，存档在 OSF 登记之后才开始任何训练。'
             f'共 {len(jobs)} 个作业（{len(jobs) - n_runs} 个工程门槛，{n_runs} 个世界仿真），预计约 {hours(jobs):g} 小时（按演练实测估算）。'
             '第一个 GPU 作业之前，Notebook 会先核对本会话全部世界的输入（不加载模型）。'
             'GPU 选 **A100**，点“全部运行”，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；'
             '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '任何一步失败都会停在那里：记录回存到 Drive 并逐个读回核对后，运行时自动断开。如果回存没有成功，运行时会保持连接并显示提示，'
             '这时请不要断开，并保存提示。请不要重跑、改设置或删除记录，并保存报错；需要重跑时另行写明做法。'
             f'只有出现 **{COMPLETED}** 才算完成；完成并导出后运行时自动断开，不再消耗计算单元。'
             '如果输出里出现“运行时没有自动断开”，按它给出的菜单手动断开即可。')
    cells[0] = md(intro)
    gate_names = [f for f in families if f != 'chronos2']
    gate_heading = '## 5. 工程门槛：' + ('、'.join(gate_names) + ' GPU 自检 + ' if gate_names else '') + 'Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个世界仿真（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    if 'TPAMI LR pilot completed' not in ''.join(last['source']):
        raise RuntimeError('Unexpected closing cell')
    closing = (f'只有出现 **{COMPLETED}** 才表示本会话完成。结果在 Drive 的 `runs/{RUN_PREFIX}{session}_…/export/` 里；'
               '导出文件随后从 Drive 取回，在本地核验、评分并存档。存档的三个文件在 OSF 登记之后，才开始任何训练会话。')
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(FINAL), md(closing)]
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-domain-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = name
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    if 'gradpred_wiki_' in text or 'Gradient predictor session completed' in text or 'TPAMI LR pilot' in text or 'TPAMI_PILOT_TEST' in text:
        raise RuntimeError('Another session name or the test mode is left in the notebook')
    return name, text.encode()


def check_worlds(dirs):
    """Every file of the worlds folders is listed in the folder's manifest with its SHA-256, and every listed file exists."""
    for d in dirs:
        man = json.loads((ROOT / d / 'manifest.json').read_text())
        listed = man['files']
        present = {p.relative_to(ROOT / d).as_posix() for p in (ROOT / d).rglob('*') if p.is_file() and p.name != 'manifest.json'}
        bad = sorted(set(listed) ^ present) + sorted(f for f in set(listed) & present if FZ.sha_file(ROOT / d / f) != listed[f])
        if bad:
            raise RuntimeError(f'Worlds folder {d} differs from its manifest: ' + ', '.join(bad[:5]))


def require_frozen(GD):
    """The prediction design, the domain-run design and this builder must be frozen before a formal build; returns the
    freeze record of this builder."""
    GD.design()                                                         # checks the prediction design against the runner's pin
    if GD.DESIGN_SHA is None or GD.D.DESIGN_SHA is None or not GD.D.design()['status'].startswith('frozen'):
        raise RuntimeError('The prediction design and the domain-run design must both be frozen')
    flags = sorted(k for k in os.environ if k.startswith('TPAMI_PILOT_'))
    if GD.P.TEST_MODE or flags:
        raise RuntimeError('A formal build runs outside the test mode; set: ' + (', '.join(flags) or 'TEST_MODE'))
    own = AM.name(BUNDLE_FREEZE)
    if not (ROOT / own).is_file():
        raise RuntimeError('Freeze this builder first: ' + own + ' is missing')
    fr = FZ.check('bundle')
    unpinned = [f for f in bundle_files() if f not in fr['files'] and f != own]   # the record cannot pin itself
    if unpinned:
        raise RuntimeError('Files of the bundle not pinned by the freeze record: ' + ', '.join(unpinned[:5]))
    dd = GD.D.design()
    check_worlds([dd['domains'][dom]['worlds'] for dom in AM.among(GD.D.DOMAINS, ROOT)])
    return fr


def session_jobs(GD, domains, worlds=None):
    """Job lists of the sessions of the given domains in the order of NUMBERS; worlds (the dry run's rehearsal folders) or
    the formal worlds pinned by the domain-run design; a session without worlds (tirex_<domain>_b when W <= 8) is left out."""
    jobs = {}
    for s in NUMBERS:
        if s.split('_')[1] not in domains:
            continue
        try:
            jobs[s] = GD.job_list(s, ROOT / worlds[s.split('_')[1]] if worlds is not None else None)
        except RuntimeError as e:
            if 'has no worlds' not in str(e):
                raise
    return jobs


def build(dry_run=False):
    B1 = RB.fresh_builder()
    import run_gradpred_domain_v01 as GD
    D = GD.D
    saved = GD.P.TEST_MODE
    record = None
    if dry_run:
        GD.P.TEST_MODE = True                                           # job lists of the rehearsal worlds, as the runner's test mode lists them
    try:
        if not dry_run:
            record = require_frozen(GD)
        dd = D.design()
        domains = D.DOMAINS if dry_run else AM.among(D.DOMAINS, ROOT)
        worlds = REHEARSAL_WORLDS if dry_run else {dom: dd['domains'][dom]['worlds'] for dom in domains}
        jobs = session_jobs(GD, domains, worlds if dry_run else None)
        files = [f for f in FILES if (ROOT / f).is_file()] if dry_run else bundle_files()
        missing = [f for f in files if not (ROOT / f).is_file()]
        if missing:
            raise RuntimeError('Missing files: ' + ', '.join(missing))
        patch(B1, GD, [worlds[dom] for dom in domains], files)
        B1.B.NOTEBOOK_NAME = 'gradpred_domain_template.ipynb'
        payload, nb_bytes, manifest, _ = B1.B.build()
        if record is not None:
            FZ.check_loaded(record)                                     # the modules the template builder imports inside its functions
    finally:
        GD.P.TEST_MODE = saved
    notebooks = dict(notebook_for(s, nb_bytes, jobs[s], dry_run) for s in jobs)
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    wiki_builder=dict(module='scripts/build_gradpred_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_gradpred_wiki_colab_v01.py').read_bytes())),
                    rehearsal_builder=dict(module='scripts/build_gradpred_domain_colab_rehearsal_v01.py', sha256=sha(Path(RB.__file__).read_bytes())),
                    builder_sha256=sha(Path(__file__).read_bytes()), notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=list(jobs), sessions_not_built=not_built(jobs, domains, dry_run),
                    jobs={s: [j['id'] for j in js] for s, js in jobs.items()}, estimated_hours={s: hours(js) for s, js in jobs.items()},
                    prediction_design_sha256=GD.DESIGN_SHA, domain_run_design_sha256=D.DESIGN_SHA, allowed_gpus=list(GD.ALLOWED_GPUS),
                    worlds={dom: worlds[dom] for dom in domains},
                    worlds_manifest_sha256={dom: sha((ROOT / worlds[dom] / 'manifest.json').read_bytes()) for dom in domains},
                    status='dry_run_not_for_colab' if dry_run else 'formal')
    amendment = None if dry_run else AM.section(ROOT)
    if amendment is not None:
        manifest[AM.section_key(ROOT)] = amendment
    return payload, manifest, notebooks


def not_built(jobs, domains, dry_run):
    """Sessions without a notebook: those without worlds and, under the single-domain amendment, those of the stopped
    domain; under the second attempt only the sessions of the domain built."""
    out = set(NUMBERS) - set(jobs)
    if not dry_run and AM.started(ROOT):
        out = {s for s in out if s.split('_')[1] in domains}
    return sorted(out)


def instructions(manifest):
    if manifest['status'] != 'formal':
        return ('站点域梯度预测：检验用的空跑（dry run），不在 Colab 运行\n'
                '这些文件用排练世界生成，只用来核对打包脚本；Notebook 里写的正式路径下还没有世界。不要上传，也不要运行。\n'
                f'Notebook：{", ".join(sorted(manifest["notebooks"]))}\n')
    amendment = manifest.get('station_domain_amendment')
    single = amendment if amendment is not None and amendment['case'] == 'B' else None
    head = '站点域梯度预测（正式，32–37 号）' if single is None else (
        f"站点域梯度预测（正式；按单域修订只做 {DOMAIN_NAMES.get(single['continuing_domain'], single['continuing_domain'])}，"
        f"{DOMAIN_NAMES.get(single['stopped_domain'], single['stopped_domain'])} 已按预定规则停止，不建会话）")
    second = manifest.get('station_second_attempt')
    if second is not None:
        head = f"站点域梯度预测（正式；第二轮，本包只含 {'、'.join(DOMAIN_NAMES.get(d, d) for d in second['domains'])}，两个域各自打包、各自登记）"
    lines = [head,
             f'1. 把 {manifest["zip_name"]} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/（文件名不要改）。SHA-256：{manifest["zip_sha256"]}，Notebook 会自动核对。',
             '2. 在 Colab 打开 notebooks/ 下的会话 Notebook，GPU 选 A100（A100-SXM4-40GB 和 A100-SXM4-80GB 都可以），运行全部，授权 Drive。'
             '会话之间互不依赖，可以先后跑，也可以同时跑。时间按演练实测估算：']
    lines += [f'   {n}：约 {manifest["estimated_hours"][n.split("_colab_gradpred_domain_")[1].rsplit("_v01", 1)[0]]:g} 小时' for n in sorted(manifest['notebooks'])]
    lines += ['3. 每个 Notebook 在第一个 GPU 作业之前，先核对本会话全部世界的输入（不加载模型），结果存进 evidence/input_checks.json；'
              '核对不通过就停下。本地在打包之前也已按运行手册核对过一次。',
              f'4. 出现 "{COMPLETED}" 才算完成；完成并导出后运行时自动断开。失败时，记录回存 Drive 并读回核对后运行时自动断开；'
              '回存不成功时运行时保持连接并显示提示，这时不要断开，并保存提示。不要重跑或改设置，并保存报错。',
              '5. 完成后，从 Drive 取回 export/ 里的文件，在本地核验、评分（评分脚本此前已冻结）并存档；'
              '再在 OSF 登记存档的三个文件（ARCHIVE_MANIFEST.json、PREDICTIONS.json、REFERENCES.json）。登记之后才开始任何训练会话。']
    return '\n'.join(lines) + '\n'


def write_outputs(outputs):
    """Every output is checked before anything is written: an existing file with other content is refused; an identical
    existing file is left as it is; the others are created new."""
    different = [str(path) for path, data in outputs if path.exists() and path.read_bytes() != data]
    if different:
        raise RuntimeError('Refusing to overwrite different existing files: ' + ', '.join(different))
    for path, data in outputs:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'xb') as f:
                f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, help='rehearsal worlds; writes only to this new folder')
    ap.add_argument('--domain', choices=AM.DOMAINS, help='second attempt of the station domains: the domain of this bundle')
    a = ap.parse_args(argv)
    if a.domain is not None:
        if a.dry_run is not None:
            raise RuntimeError('A dry run uses both rehearsal domains; --domain names the domain of a formal build')
        AM.select(a.domain, ROOT)
    payload, manifest, notebooks = build(dry_run=a.dry_run is not None)
    if a.dry_run is not None:
        out = a.dry_run.resolve()
        if out.exists() and any(out.iterdir()):
            raise RuntimeError('The dry-run folder must be new or empty')
        if ROOT in out.parents and out.relative_to(ROOT).parts[0] in ('dist', 'notebooks', 'evidence', 'protocol', 'data', 'scripts'):
            raise RuntimeError('A dry run is not written into the project folders')
        dist = nbdir = out
    else:
        dist, nbdir = ROOT / 'dist', ROOT / 'notebooks'
    write_outputs([(dist / AM.name(ZIP_NAME), payload), (dist / AM.name(MANIFEST_NAME), (json.dumps(manifest, indent=1, ensure_ascii=False) + '\n').encode()),
                   (dist / AM.name(INSTRUCTIONS_NAME), instructions(manifest).encode())] + [(nbdir / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(status=manifest['status'], zip=AM.name(ZIP_NAME), zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebooks=sorted(manifest['notebooks']), estimated_hours=manifest['estimated_hours']),
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
