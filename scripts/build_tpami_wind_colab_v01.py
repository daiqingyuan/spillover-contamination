# Public copy (2026-12-23); the original, SHA-256 653ad3d9753b1cd977fa4fe292523fdcf0764fc9ea58c4bfcbdc78f6a4917054, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the TPAMI wind-domain bundle (one ZIP) and one Colab notebook per session; runs no model.

The station builder (scripts/build_tpami_domain_colab_v01.py) with the wind names: it starts from the main-grid builder
(scripts/build_tpami_main_wiki_colab_v01.py, itself the reviewed pilot builder with exact one-time text replacements)
and changes only what the wind domain needs, again as exact one-time replacements: the runner is run_tpami_wind_v01.py,
run and export names start with tpami_wind_, the bundle holds the wind run design, the frozen wind design with its
freeze record, and the eight formal wind worlds; the GPU may be an A100-SXM4-40GB or an A100-SXM4-80GB
(protocol/tpami_domains_gpu_amendment_v01.json). The formal bundle also holds the prediction archive manifest of the
wind domain (protocol/wind_runs_design_v01.json predictions_before_training): it is built after the wind emulation
sessions and after the registration of the manifest on OSF, and the build refuses without this file. The notebooks are
numbered from 62 (60 and 61 are the wind emulation sessions) and carry the label of the domain. The notebook releases the
runtime after the export, or after a failed cell (added 2026-11-16 while this builder is a draft; RELEASE and FINAL, the
same text as in scripts/build_tpami_domain_colab_v01.py and scripts/build_gradpred_domain_colab_v01.py, RELEASE at the
start of the first cell so that a failure of the first cell is covered too): only when the records of the run are
mirrored to Drive and read back and Drive is flushed; when that fails the runtime stays connected and the notebook says
so. The runtime and its subprocesses run without any TPAMI_PILOT_ variable. Requires the frozen wind-run design.
Usage (project root): python3 scripts/build_tpami_wind_colab_v01.py
"""
from pathlib import Path
import ast, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_main_wiki_colab_v01 as MB
import run_tpami_wind_v01 as M

B = MB.B
sha = lambda b: hashlib.sha256(b).hexdigest()
replace_once = MB.replace_once
ZIP_NAME = 'pretraining_exposure_tpami_wind_v01.zip'
MANIFEST_NAME = 'tpami_wind_bundle_manifest_v01.json'
NOTEBOOK_START = 62   # 40-55: training sessions of the two station domains; 60-61 kept for the wind emulation sessions
DOMAIN_NAMES = dict(wind='AEMO 风电日均出力')
FAMILY_ORDER = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
FILES = ['protocol/wind_runs_design_v01.json', 'protocol/wind_runs_freeze_record_v01.json',
         'protocol/wind_design_v01.json', 'protocol/wind_freeze_record_v01.json',
         'scripts/run_tpami_wind_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py',
         'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py']
# Files that exist only after the emulation sessions; added to FILES by the formal build (prediction_files).
PREDICTION_MANIFESTS = ['evidence/gradpred_domain_v01/wind/ARCHIVE_MANIFEST.json']
# Release of the runtime, at the start of the first cell: the text of scripts/build_tpami_domain_colab_v01.RELEASE.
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


def prediction_files(root=ROOT):
    """The prediction archive manifest of the wind domain (protocol/wind_runs_design_v01.json predictions_before_training:
    the manifest is registered on OSF before the training bundle is built, and the bundle holds it). Refuses when the
    manifest is missing."""
    root = Path(root)
    missing = [p for p in PREDICTION_MANIFESTS if not (root / p).is_file()]
    if missing:
        raise RuntimeError('The training bundle is built after the emulation sessions and after the registration of the '
                           'wind prediction archive manifest on OSF; missing: ' + ', '.join(missing))
    return list(PREDICTION_MANIFESTS)


def patch_domain(data_dirs, files=FILES):
    """The main-grid patches, then the wind changes; every replacement must match exactly once."""
    MB.patch_common()
    B.ZIP_NAME = ZIP_NAME
    B.FILES = list(files)
    B.DATA_DIRS = list(data_dirs)
    B.ALLOWED_GPUS = tuple(M.ALLOWED_GPUS)             # GPU amendment: both A100 models (the main grid allowed the 40 GB model only)
    B.GPU = replace_once(B.GPU, "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '",
                         "raise RuntimeError('An A100-SXM4-40GB or A100-SXM4-80GB is required. Disconnect and delete this runtime, '")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'tpami_wind_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_tpami_wind_v01.py'\n")
    B.INSTALL = replace_once(B.INSTALL, "    if name.startswith('UV_'): ENV.pop(name)\n",
                             "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_main_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_wind_chronos2_gate_' + RUN_ID)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('tpami_wind_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'tpami_wind_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n",
                            "print('TPAMI wind session completed:', SESSION, RUN_ID)\n")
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
    intro = (f'# {index} TPAMI 风电领域（非盲补充领域）：{DOMAIN_NAMES[domain]}，{family}，世界 {worlds[0]}..{worlds[-1]}\n\n'
             f'本会话训练并评价 {family} 在 {len(worlds)} 个世界上的全部政策，共 {len(jobs)} 个作业（含底座评价与一次重复）。{estimate}'
             'GPU 选 **A100**，点"全部运行"，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；'
             '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里：记录回存到 Drive 并逐个读回核对后，运行时自动断开。'
             '如果回存没有成功，运行时会保持连接并显示提示，这时请不要断开，并保存提示。请不要重跑、改种子或删除记录，并保存报错。'
             '只有出现 **TPAMI wind session completed** 才算完成；完成并导出后运行时自动断开，不再消耗计算单元。'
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
                        f'runs/tpami_wind_{session}_…/export/').replace('TPAMI LR pilot completed', 'TPAMI wind session completed')
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'tpami-wind-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = f'{index}_colab_tpami_wind_{session}_v01.ipynb'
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
    """The bundle and notebooks of the wind domain. Without files this is the formal build: the formal wind worlds,
    FILES and the prediction file (refused while it does not exist). A dry run passes its files."""
    d = d or M.design()
    if files is None:
        files = FILES + prediction_files()
    patch_domain([d['domains'][dom]['worlds'] for dom in domains], files)
    B.NOTEBOOK_NAME = 'tpami_wind_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    sessions = session_order(d, domains)
    notebooks = {}
    for k, s in enumerate(sessions):
        name = f'{NOTEBOOK_START + k}_colab_tpami_wind_{s}_v01.ipynb'
        notebooks[name] = notebook_for(s, NOTEBOOK_START + k, nb_bytes, d)
    manifest.update(template_builder=dict(module='scripts/build_tpami_main_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                                          pilot_builder_sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=M.DESIGN_SHA, notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=sessions,
                    sessions_not_built=sorted(set(M.sessions()) - set(sessions)), allowed_gpus=list(M.ALLOWED_GPUS),
                    prediction_files=sorted(p for p in files if p in PREDICTION_MANIFESTS), label=M.LABEL)
    return payload, manifest, notebooks


def main():
    d = M.design()
    if M.DESIGN_SHA is None or not d['status'].startswith('frozen'):
        raise RuntimeError('Freeze protocol/wind_runs_design_v01.json and pin its SHA-256 in the runner first')
    payload, manifest, notebooks = build(d)
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks']), indent=1))


if __name__ == '__main__':
    main()
