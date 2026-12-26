# Public copy (2026-12-23); the original, SHA-256 b28956387ae30a0d3a486d4ea9afa9fd7ea9c53abadff6f8e96f9c9b75325077, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the TPAMI station-domain bundle (one ZIP) and one Colab notebook per session; runs no model.

Starts from the main-grid builder (scripts/build_tpami_main_wiki_colab_v01.py, itself the reviewed pilot builder with
exact one-time text replacements: A100-SXM4-40GB only, non-finite new-family training jobs recorded and the session
continued, a session refuses to start when an earlier run of it started its jobs, --session passed to the runner) and
changes only what the domains need, again as exact one-time replacements: the runner is run_tpami_domain_v01.py, run
and export names start with tpami_domain_, the bundle holds the domain run design, the frozen station designs with their
freeze records, and the formal worlds of both domains; the GPU may be an A100-SXM4-40GB or an A100-SXM4-80GB
(protocol/tpami_domains_gpu_amendment_v01.json). The formal bundle also holds the prediction archive manifest of each
station domain (protocol/gradpred_domain_prediction_design_v01.json, order): it is built after the emulation sessions and
after the registration of the manifests on OSF, and the build refuses without these files. The notebook releases the
runtime after the export, or after a failed cell (added 2026-11-16 while this builder is a draft; RELEASE, the same text
as in scripts/build_gradpred_domain_colab_v01.py, at the start of the first cell so that a failure of the first cell is
covered too): only when the records of the run are mirrored to Drive and read back and Drive is flushed; when that fails
the runtime stays connected and the notebook says so. The runtime and its subprocesses run without any TPAMI_PILOT_
variable. Requires the frozen domain-run design.

Station domains (single-domain amendment, protocol/single_domain_amendment_v01.json): the formal build takes them from
scripts/station_domains_v02.among, which answers by the first attempt's rules (scripts/station_domain_set_v01.py) until the
second attempt has started. When the amendment is not in force these are both domains and
everything above holds as written; in force, the gate record decides (both domains in cases A and not_applicable, as
written; the build refuses in cases C and both_stopped). In case B the bundle and notebooks hold the continuing domain
only, the build needs only its prediction archive manifest, and before building it checks the registration record of that
archive (PREDICTION_REGISTRATION, prediction_files): the OSF URL, that domain alone, the three registered files with the
SHA-256 of the archive's files as they are, a registration later than the archive manifest, and the gate record with its
SHA-256, so that the predictions and the stop of the other domain are registered before any training. In force, the
manifest written to dist carries the amendment section (station_domain_amendment, with the gate's case).

Second attempt of the station domains (protocol/station_second_attempt_v01.json; started when its start record exists):
each station domain goes through the later steps on its own, so the build is run per domain (--domain, which must be
admitted). The bundle and its manifest carry the domain in their names (station_domains_v02.name); the bundle holds the
worlds and the prediction archive manifest of that domain and, for a domain admitted after the freeze of the domain-run
design, its record of input pins, which the runner reads; the notebooks keep the numbers they have in a build of both
domains (40 to 47 USGS, 48 to 55 GHCN). Before building, the registration record of the domain's archive
(protocol/gradpred_osf_registration_<domain>_v01.json) is checked as in case B, with the admission record of the domain
in place of the gate record: the predictions of a domain are registered, bound to its admission, before any training of
that domain. The manifest carries the section station_second_attempt.
Added after the independent review of 2026-11-20 (protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_RESPONSE_v01.md),
for the formal build of a domain under the second attempt:
  - the registration record must be dated before the build (not in the future), the archive it registers must be the
    archive of this domain written under its admission record (the archive manifest names the domain and that record),
    and the archive must follow the admission (single_domain_registration); the bundle holds the registration record,
    and the manifest names it (prediction_registration), so that the SHA-256 of the bundle, which every training
    session records, commits to the record the bundle was built with;
  - the worlds enter the bundle as their manifest lists them (world_files): the worlds folder must hold exactly the
    listed files with the listed SHA-256, and the bundle is read back after it is written (check_payload): its members
    are the listed files and nothing else;
  - before anything is built, every file the freeze record of the domain runs pins is as it was frozen, this builder
    and the builders whose templates it runs among them (check_frozen_files).
Usage (project root): python3 scripts/build_tpami_domain_colab_v01.py [--domain {usgs,ghcn}]
"""
from datetime import datetime, timezone
from pathlib import Path
import ast, hashlib, io, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_main_wiki_colab_v01 as MB
import run_tpami_domain_v01 as M
import station_domains_v02 as AM

B = MB.B
sha = lambda b: hashlib.sha256(b).hexdigest()
replace_once = MB.replace_once
ZIP_NAME = 'pretraining_exposure_tpami_domain_v01.zip'
MANIFEST_NAME = 'tpami_domain_bundle_manifest_v01.json'
NOTEBOOK_START = 40   # 28-31: Wikipedia emulation sessions; 32-37 kept for the emulation sessions of the station domains
DOMAIN_NAMES = dict(usgs='USGS 日均流量', ghcn='GHCN 日最高气温')
FAMILY_ORDER = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
FILES = ['protocol/tpami_domain_runs_design_v01.json', 'protocol/tpami_domain_runs_freeze_record_v01.json',
         'protocol/usgs_design_v01.json', 'protocol/usgs_freeze_record_v01.json',
         'protocol/ghcn_design_v01.json', 'protocol/ghcn_freeze_record_v01.json',
         'scripts/run_tpami_domain_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py',
         'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py']
# Files that exist only after the emulation sessions; added to FILES by the formal build (prediction_files).
PREDICTION_MANIFESTS = ['evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json', 'evidence/gradpred_domain_v01/ghcn/ARCHIVE_MANIFEST.json']
PREDICTION_REGISTRATION = 'protocol/gradpred_osf_registration_v01.json'   # written after the OSF registration of the archives (runbook 3a)
PREDICTION_ARCHIVE = 'evidence/gradpred_domain_v01'                         # archive of each station domain (score_gradpred_domain_v01.OUT_ROOT)
REGISTERED = ('ARCHIVE_MANIFEST.json', 'PREDICTIONS.json', 'REFERENCES.json')   # registered per domain (analyze_gradpred_domain_v01.REGISTERED)
FREEZE_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
# Builders this build runs (itself, the main-grid and pilot builders it patches, the two whose templates the pilot builder
# takes): each must be pinned by the freeze record of the domain runs (check_frozen_files).
BUILDERS = ('scripts/build_tpami_domain_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
            'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py')
# Release of the runtime, at the start of the first cell: the text of scripts/build_gradpred_domain_colab_v01.RELEASE.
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


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def md(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(keepends=True))


def bundle_files():
    """FILES and, for a selected station domain admitted after the freeze of the domain-run design, its record of input
    pins, which the runner reads (second attempt; station_domains_v02). Without a selected domain: FILES."""
    domain = AM.selected()
    extra = [AM.INPUT_PINS.format(domain=domain)] if domain is not None and (ROOT / AM.INPUT_PINS.format(domain=domain)).is_file() else []
    return FILES + extra


def first_number():
    """The number of the first notebook of a build: NOTEBOOK_START; a build of one selected station domain (second
    attempt) keeps the numbers the domain has in a build of both, eight sessions per domain: 40 for USGS, 48 for GHCN."""
    domain = AM.selected()
    return NOTEBOOK_START if domain is None else NOTEBOOK_START + len(M.sessions()) // len(M.DOMAINS) * M.DOMAINS.index(domain)


def prediction_files(root=ROOT):
    """The prediction archive manifest of each station domain that continues (protocol/gradpred_domain_prediction_design_v01.json,
    order: the manifests are registered on OSF before the training bundle is built, and the bundle holds them). Refuses
    when a manifest is missing, and, with one continuing domain, unless its registration record passes
    single_domain_registration."""
    root = Path(root)
    domains = AM.among(M.DOMAINS, root)
    manifests = [p for p in PREDICTION_MANIFESTS if p.split('/')[2] in domains]
    missing = [p for p in manifests if not (root / p).is_file()]
    if missing:
        raise RuntimeError('The training bundle is built after the emulation sessions and after the registration of the '
                           'prediction archive manifests on OSF; missing: ' + ', '.join(missing))
    if len(domains) == 1:
        single_domain_registration(root, domains[0])
    return manifests


def current_time():
    """The time of a build: a registration must not be dated after it (a function, so that a test can set the clock)."""
    return datetime.now(timezone.utc)


def single_domain_registration(root, q, now=None):
    """The registration record of the prediction archive of the one continuing domain q (case B of the single-domain
    amendment), checked before the training bundle exists with the rules the domain comparison applies afterwards
    (analyze_gradpred_domain_v01.order): the URL of an OSF registration; the domain q alone; exactly the files
    ARCHIVE_MANIFEST.json, PREDICTIONS.json and REFERENCES.json, each with the SHA-256 of that file of the archive as it
    is; registered after the archive manifest was written; and the gate record of the amendment with its current SHA-256.
    Under the second attempt of the station domains the record is the one of the selected domain q
    (protocol/gradpred_osf_registration_<q>_v01.json) and names, in place of the gate record, the admission record of q
    with its current SHA-256 (key second_attempt_admission_record); the archive manifest must name the domain q and that
    admission record (the section station_second_attempt the scoring wrote), the archive must follow the admission, and
    the registration must not be dated after now (the time of this check). Raises at the first check that fails. Under
    the second attempt it returns what the bundle manifest writes about the record (prediction_registration)."""
    root = Path(root)
    second = AM.started(root)
    record = AM.name(PREDICTION_REGISTRATION)      # second attempt: the record of the selected domain
    path = root / record
    AM.require(path.is_file(), 'One station domain continues: the registration record of its prediction archive '
                               f'({record}) is required before the training bundle')
    reg = json.loads(path.read_text())
    AM.require(isinstance(reg.get('url'), str) and AM.OSF_URL.match(reg['url']) is not None,
               'The registration record of the prediction archive needs the URL of the OSF registration (https://osf.io/<id>)')
    domains = reg.get('domains')
    AM.require(isinstance(domains, dict) and list(domains) == [q],
               f'One station domain continues: the registration record of its prediction archive ({record}) '
               f'must list that domain ({q}) alone')
    files = domains[q].get('files') if isinstance(domains[q], dict) else None
    archive = root / PREDICTION_ARCHIVE / q
    AM.require(isinstance(files, dict) and sorted(files) == sorted(REGISTERED)
               and all((archive / n).is_file() and files[n] == AM.file_sha(archive / n) for n in REGISTERED),
               f'The registered files must be {", ".join(REGISTERED)} with the SHA-256 of these files in {PREDICTION_ARCHIVE}/{q}')
    man = json.loads((archive / 'ARCHIVE_MANIFEST.json').read_text())
    made = AM.utc(man.get('created_utc'))
    AM.require(made < AM.utc(reg.get('registered_utc')), 'The registration of the prediction archive must follow its archive manifest')
    key, named = ('second_attempt_admission_record', AM.admission_record(q)) if second else ('single_domain_gate_record', AM.GATE_RECORD)
    gate = reg.get(key) or {}
    AM.require(gate.get('path') == named and gate.get('sha256') == AM.file_sha(root / named),
               f'The registration record of the prediction archive must name {named} with its current SHA-256')
    if not second:
        return None
    section = man.get(AM.section_key(root)) or {}
    held = (section.get('admissions') or {}).get(q) or {}
    AM.require(man.get('domain') == q and section.get('domains') == [q] and held.get('path') == named and held.get('sha256') == gate['sha256'],
               f'The prediction archive in {PREDICTION_ARCHIVE}/{q} is not the archive of {q} written under its admission record')
    AM.require(AM.utc(json.loads((root / named).read_text())['created_utc']) < made, 'The prediction archive must follow the admission of its domain')
    AM.require(AM.utc(reg['registered_utc']) <= (now or current_time()),
               'The registration of the prediction archive is dated after this build')
    return dict(path=record, sha256=AM.file_sha(path), url=reg['url'], registered_utc=reg['registered_utc'])


def world_files(d, domains):
    """Second attempt, formal build: {path: SHA-256} of the worlds of the given domains as their manifests list them, each
    manifest first (with the SHA-256 the design or the domain's record of input pins gives it). The manifest must be the
    pinned one and list files of its own worlds only; the folder must hold exactly the listed files with the listed
    SHA-256. A file the manifest does not list, a missing file and a changed file each refuse the build: the bundle
    delivers the admitted worlds and nothing else."""
    out = {}
    for dom in domains:
        rel = d['domains'][dom]['worlds']
        wdir, man = M.open_domain(dom, d)
        listed, worlds = man['files'], set(M.world_names(man))
        present = {p.relative_to(wdir).as_posix() for p in wdir.rglob('*') if p.is_file()} - {'manifest.json'}
        bad = sorted(set(listed) ^ present) + sorted(f for f in set(listed) & present if AM.file_sha(wdir / f) != listed[f])
        bad += sorted(f for f in listed if f.split('/')[0] not in worlds)
        if bad:
            raise RuntimeError(f'Worlds folder {rel} differs from its manifest: ' + ', '.join(bad[:5]))
        out[f'{rel}/manifest.json'] = d['input_pins'][dom]['manifest_sha256']
        out.update({f'{rel}/{f}': listed[f] for f in sorted(listed)})
    return out


def check_frozen_files(root=ROOT):
    """Second attempt, formal build: the design, the runner and every file the freeze record of the domain runs pins are
    as they were frozen, and the record pins every builder this build runs (BUILDERS)."""
    root = Path(root)
    fr = json.loads((root / FREEZE_RECORD).read_text())
    unpinned = [p for p in BUILDERS if p not in fr['files']]
    AM.require(not unpinned, 'The freeze record of the domain runs does not pin: ' + ', '.join(unpinned))
    held = dict(fr['files'], **{FILES[0]: fr['design']['sha256'], 'scripts/run_tpami_domain_v01.py': fr['runner_sha256']})
    bad = sorted(p for p, digest in held.items() if not (root / p).is_file() or AM.file_sha(root / p) != digest)
    AM.require(not bad, 'Files differ from the freeze record of the domain runs: ' + ', '.join(bad[:5]))


def check_payload(payload, manifest, files, worlds):
    """Second attempt, formal build: the bundle as it was written. Its members are the given files and
    SOURCE_CHECKSUMS.json and nothing else, every member has the SHA-256 the bundle manifest gives it,
    SOURCE_CHECKSUMS.json is that list, and every world file has the SHA-256 its worlds manifest lists."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        held = {n: sha(z.read(n)) for n in names}
    sums = B.PREFIX + 'SOURCE_CHECKSUMS.json'
    ok = (len(names) == len(set(names)) and set(manifest['files']) == set(files) | set(worlds) and len(files) == len(set(files))
          and set(held) == {B.PREFIX + p for p in manifest['files']} | {sums}
          and all(held[B.PREFIX + p] == digest for p, digest in manifest['files'].items())
          and held[sums] == sha((json.dumps(manifest['files'], sort_keys=True, indent=2) + '\n').encode())
          and all(manifest['files'][p] == digest for p, digest in worlds.items()))
    if not ok:
        raise RuntimeError('The bundle written differs from the files it was to hold')


def patch_domain(data_dirs, files=FILES):
    """The main-grid patches, then the domain changes; every replacement must match exactly once."""
    MB.patch_common()
    B.ZIP_NAME = ZIP_NAME
    B.FILES = list(files)
    B.DATA_DIRS = list(data_dirs)
    B.ALLOWED_GPUS = tuple(M.ALLOWED_GPUS)             # GPU amendment: both A100 models (the main grid allowed the 40 GB model only)
    B.GPU = replace_once(B.GPU, "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '",
                         "raise RuntimeError('An A100-SXM4-40GB or A100-SXM4-80GB is required. Disconnect and delete this runtime, '")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'tpami_domain_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_tpami_domain_v01.py'\n")
    B.INSTALL = replace_once(B.INSTALL, "    if name.startswith('UV_'): ENV.pop(name)\n",
                             "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_main_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_domain_chronos2_gate_' + RUN_ID)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('tpami_domain_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'tpami_domain_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n",
                            "print('TPAMI domain session completed:', SESSION, RUN_ID)\n")
    for name in ('SETUP', 'GPU', 'INSTALL', 'DOWNLOAD', 'GATES', 'JOBS_STAGE', 'EXPORT'):
        text = getattr(B, name)
        if 'main_wiki' in text or 'tpami_main' in text or 'run_tpami_lr_pilot_v01.py' in text:
            raise RuntimeError('A main-grid or pilot name is left in stage ' + name)


def notebook_for(session, index, base_nb, d=None):
    family, domain, group = M.sessions()[session]
    jobs = M.job_list(session, d)
    worlds = sorted({j['world'] for j in jobs if 'world' in j})
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    src = ''.join(cells[first_code]['source'])
    cells[first_code] = code(f"SESSION = {session!r}\n" + RELEASE + src)
    n_train = sum(j['kind'] == 'train' for j in jobs)
    hours = (n_train * MB.TRAIN_SECONDS[family] + len(worlds) * 20 + 420) / 3600
    estimate = f'预计约 {max(0.5, round(hours * 2) / 2):g} 小时（按每次训练约 {MB.TRAIN_SECONDS[family]} 秒估算，含安装下载约 7 分钟）。'
    intro = (f'# {index} TPAMI 新领域：{DOMAIN_NAMES[domain]}，{family}，世界 {worlds[0]}..{worlds[-1]}\n\n'
             f'本会话训练并评价 {family} 在 {len(worlds)} 个世界上的全部政策，共 {len(jobs)} 个作业（含底座评价与一次重复）。{estimate}'
             'GPU 选 **A100**，点"全部运行"，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；'
             '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里：记录回存到 Drive 并逐个读回核对后，运行时自动断开。'
             '如果回存没有成功，运行时会保持连接并显示提示，这时请不要断开，并保存提示。请不要重跑、改种子或删除记录，并保存报错。'
             '只有出现 **TPAMI domain session completed** 才算完成；完成并导出后运行时自动断开，不再消耗计算单元。'
             '如果输出里出现“运行时没有自动断开”，按它给出的菜单手动断开即可。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/',
                        f'runs/tpami_domain_{session}_…/export/').replace('TPAMI LR pilot completed', 'TPAMI domain session completed')
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'tpami-domain-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = f'{index}_colab_tpami_domain_{session}_v01.ipynb'
    return (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def session_order(d=None, domains=M.DOMAINS):
    """Sessions that have worlds, ordered by domain, family and group."""
    out = []
    for domain in domains:
        for family in FAMILY_ORDER:
            for g in M.GROUPS:
                s = f'{family}_{domain}_{g}'
                try:
                    M.job_list(s, d)
                except RuntimeError as e:
                    if 'has no worlds' in str(e):
                        continue
                    raise
                out.append(s)
    return out


def build(d=None, domains=M.DOMAINS, files=None):
    """The bundle and notebooks of the given domains. Without files this is the formal build: both station domains,
    their formal worlds, FILES and the prediction files (refused while those do not exist). A dry run passes its files."""
    d = d or M.design()
    worlds = registration = None
    if files is None:
        files = bundle_files() + prediction_files()
        if AM.selected() is not None:                   # second attempt: the formal build of one admitted domain
            check_frozen_files(ROOT)
            registration = single_domain_registration(ROOT, AM.selected())
            files = files + [registration['path']]      # the bundle holds the registration record it was built with
            worlds = world_files(d, domains)
    if worlds is None:
        patch_domain([d['domains'][dom]['worlds'] for dom in domains], files)
    else:
        patch_domain([], files + list(worlds))          # the files the worlds manifests list, not the content of the folders
    B.ZIP_NAME = AM.name(ZIP_NAME)                      # a build of one selected station domain: the bundle of that domain
    B.NOTEBOOK_NAME = 'tpami_domain_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    if worlds is not None:
        check_payload(payload, manifest, files, worlds)
        AM.require(manifest['files'][registration['path']] == registration['sha256'], 'The registration record changed during the build')
        manifest['prediction_registration'] = registration
    sessions = session_order(d, domains)
    notebooks = {}
    start = first_number()
    for k, s in enumerate(sessions):
        name = f'{start + k}_colab_tpami_domain_{s}_v01.ipynb'
        notebooks[name] = notebook_for(s, start + k, nb_bytes, d)
    without = set(M.sessions()) - set(sessions)
    if AM.selected() is not None:                       # a build of one selected domain lists that domain's sessions only
        without = {s for s in without if M.sessions()[s][1] in domains}
    manifest.update(template_builder=dict(module='scripts/build_tpami_main_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                                          pilot_builder_sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=M.DESIGN_SHA, notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=sessions,
                    sessions_not_built=sorted(without), allowed_gpus=list(M.ALLOWED_GPUS),
                    prediction_files=sorted(p for p in files if p in PREDICTION_MANIFESTS))
    return payload, manifest, notebooks


def main(argv=()):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', choices=AM.DOMAINS, help='second attempt of the station domains: the domain of this bundle')
    a = ap.parse_args(list(argv))
    if a.domain is not None:
        AM.select(a.domain, ROOT)
    d = M.design()
    if M.DESIGN_SHA is None or not d['status'].startswith('frozen'):
        raise RuntimeError('Freeze protocol/tpami_domain_runs_design_v01.json and pin its SHA-256 in the runner first')
    payload, manifest, notebooks = build(d, domains=AM.among(M.DOMAINS, ROOT))
    amendment = AM.section(ROOT)
    if amendment is not None:
        manifest[AM.section_key(ROOT)] = amendment
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    outputs = [(dist / AM.name(ZIP_NAME), payload), (dist / AM.name(MANIFEST_NAME), (json.dumps(manifest, indent=1) + '\n').encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=AM.name(ZIP_NAME), zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks']), indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
