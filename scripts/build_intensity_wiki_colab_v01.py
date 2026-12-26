# Public copy (2026-12-23); the original, SHA-256 e7dfe38d537dc00e827575082ba278308521e447b520327db1aae0773b4dddfb, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Bundle and Colab notebooks of the exposure-intensity study (or of its rehearsal); runs no model.

Starts from the builder of the Wikipedia main grid (scripts/build_tpami_main_wiki_colab_v01.py, itself the reviewed pilot
builder with one-time text replacements) and changes only what this study needs, each change an exact one-time
replacement: the runner is run_intensity_wiki_v01.py; the bundle holds the inputs of the study and, from the main-grid
folders, only the manifests, world metadata and evaluation arrays that the frozen loaders read; the GPU is one of the
two A100 models; a job recorded as nonfinite does not stop the session for either family; the notebook releases the
runtime after the export, or after a failed cell once the records are mirrored to Drive.
Usage (project root): python3 scripts/build_intensity_wiki_colab_v01.py formal      (requires the frozen design and inputs)
                      python3 scripts/build_intensity_wiki_colab_v01.py rehearsal   (not evidence)
"""
from pathlib import Path
import ast, hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B
import build_tpami_main_wiki_colab_v01 as MB
import run_intensity_wiki_v01 as R

sha = lambda b: hashlib.sha256(b).hexdigest()
KINDS = dict(formal=dict(zip='pretraining_exposure_intensity_wiki_v01.zip', manifest='intensity_wiki_bundle_manifest_v01.json', first=93,
                         instructions='START_HERE_INTENSITY_WIKI_v01.txt'),
             rehearsal=dict(zip='pretraining_exposure_intensity_wiki_rehearsal_v01.zip', manifest='intensity_wiki_rehearsal_bundle_manifest_v01.json', first=99,
                            instructions='START_HERE_INTENSITY_WIKI_REHEARSAL_v01.txt'))
SECONDS = dict(chronos2=(18.0, 2.34), timesfm25=(16.2, 0.141))   # per training job: fixed part, seconds per step (job records of the main grid, A100)
RELEASE = r'''
def release_runtime(reason):
    """Mirror the records, wait until Drive has written them, then release the runtime (ends the use of compute units)."""
    from google.colab import drive, runtime
    try:
        mirror()
    except Exception as exc:
        print('mirror before the release failed:', repr(exc), flush=True)
    drive.flush_and_unmount()
    print('Drive flushed; releasing the runtime:', reason, flush=True)
    runtime.unassign()
def _release_after_failure(result):
    if result.error_in_exec is not None or result.error_before_exec is not None:
        release_runtime('a cell failed; the records up to the failure are on Drive')
get_ipython().events.register('post_run_cell', _release_after_failure)
'''
FINAL = "release_runtime('session completed and exported')\n"
DELIBERATE = ("raise RuntimeError('Deliberate failure of the rehearsal: it tests the release of the runtime after a failed cell. '\n"
              "                   'Nothing is wrong; the export above is complete.')\n")
replace_once = MB.replace_once


def main_grid_files():
    """What the frozen main-grid loaders read (run_tpami_main_wiki_v01.resolve and load_world): manifests, world metadata, evaluation arrays."""
    files = []
    for d in ('data/controlled/real_exposure_v01', 'data/controlled/wiki_block1_extension_v01', 'data/controlled/wiki_batch2_v01'):
        files.append(d + '/manifest.json')
    for i in range(1, 17):
        w = f'world_{i:02d}'
        if i <= 8:
            files += [f'data/controlled/real_exposure_v01/{w}/world_metadata.json', f'data/controlled/real_exposure_v01/{w}/evaluation.npz',
                      f'data/controlled/wiki_block1_extension_v01/{w}/world_metadata.json']
        else:
            files += [f'data/controlled/wiki_batch2_v01/{w}/world_metadata.json', f'data/controlled/wiki_batch2_v01/{w}/evaluation.npz']
    return files


def patch(kind):
    importlib.reload(B)
    rehearsal = kind == 'rehearsal'
    MB.patch_common()
    B.ZIP_NAME = KINDS[kind]['zip']
    B.FILES = B.FILES + ['protocol/intensity_wiki_design_v01.json', 'scripts/run_intensity_wiki_v01.py'] + ([] if rehearsal else main_grid_files())
    B.DATA_DIRS = ['data/controlled/tpami_lr_pilot_v01', 'data/controlled/intensity_wiki_rehearsal_v01'] if rehearsal else ['data/controlled/intensity_wiki_v01']
    B.ALLOWED_GPUS = R.ALLOWED_GPUS
    B.GPU = replace_once(B.GPU, "'An A100-SXM4-40GB is required. ", "'An A100-SXM4-40GB or A100-SXM4-80GB is required. ")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'intensity_wiki_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_intensity_wiki_v01.py'\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "    recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train' and job['family'] != 'chronos2'\n",
                                "    recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train'\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "TIMEOUTS = dict(chronos2=1800, timesfm25=1500, moirai2=1500, tirex=2400)\n",
                                "TIMEOUTS = dict(chronos2=2700, timesfm25=1500)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('intensity_wiki_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'intensity_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n", "print('Intensity session completed:', SESSION, RUN_ID)\n")
    if rehearsal:
        B.DOWNLOAD = replace_once(B.DOWNLOAD, "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')\n",
                                  "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', INTENSITY_REHEARSAL='1')\n")


def hours(jobs, family):
    fixed, per_step = SECONDS[family]
    seconds = 420 + sum(fixed + per_step * j['steps'] if j['kind'] == 'train' else 25 for j in jobs)
    return seconds / 3600


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def notebook_for(session, index, base_nb, kind):
    family, worlds = R.sessions()[session]
    rehearsal = kind == 'rehearsal'
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + RELEASE)
    jobs = R.job_list(session)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    h = hours(jobs, family)
    if rehearsal:
        intro = (f'# {index} 曝光强度研究：工程预演（{family}，不算证据）\n\n'
                 '只用学习率试跑的储备条目世界 pilot_01，只训练对照模型：96 步、144 步、384 步各一个，外加一次重复。目的是确认长作业能跑通并量出用时。'
                 f'共 {len(jobs)} 个作业，预计约 {max(5, round(h * 60 / 5) * 5):g} 分钟。GPU 选 **A100**，点“全部运行”，授权 Drive。\n\n'
                 + ('**这个 Notebook 最后会故意报一次错**，用来测试“出错后自动释放运行时”：看到 Deliberate failure 属于正常，之后运行时会自动断开。'
                    if family == 'timesfm25' else '跑完并导出后，运行时会自动断开。'))
    else:
        intro = (f'# {index} 曝光强度与稀释研究：{family}，{worlds[0]}–{worlds[-1]}\n\n'
                 f'本会话训练并评价 {family} 在 {len(worlds)} 个世界上的全部七个条件，共 {len(jobs)} 个作业（含底座评价与一次重复）。预计约 {max(0.5, round(h * 2) / 2):g} 小时。'
                 'GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
                 '某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里，记录回存到 Drive 后运行时自动断开；请不要重跑、改种子或删除记录。'
                 '出现 **Intensity session completed** 才算完成；完成并导出后运行时自动断开。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/intensity_wiki_{session}_…/export/').replace('TPAMI LR pilot completed', 'Intensity session completed')
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    if rehearsal and family == 'timesfm25':
        cells += [md('## 8. 故意报错一次（只在预演里），测试出错后自动释放运行时'), code(DELIBERATE)]
    cells += [md(f'## {9 if rehearsal and family == "timesfm25" else 8}. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'intensity-{session}-{i:02d}'
    name = f'{index}_colab_intensity_wiki_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode(), h


def build(kind):
    """(outputs, manifest): the files to write, as (path, bytes), and the bundle manifest."""
    require = R.require
    require(kind in KINDS, 'formal or rehearsal')
    rehearsal = kind == 'rehearsal'
    R.REHEARSAL = rehearsal
    d = R.design()
    if not rehearsal:
        require(R.DESIGN_SHA is not None and R.INPUTS_SHA is not None and d['status'].startswith('frozen'), 'Freeze the design and pin the inputs first')
    man, man_sha = R.inputs_manifest()
    patch(kind)
    B.NOTEBOOK_NAME = 'intensity_wiki_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    sessions = sorted(R.sessions(), key=lambda s: (R.FAMILIES.index(R.sessions()[s][0]), s))
    notebooks, estimate = {}, {}
    for k, s in enumerate(sessions):
        name, data, h = notebook_for(s, KINDS[kind]['first'] + k, nb_bytes, kind)
        notebooks[name], estimate[s] = data, round(h, 2)
    manifest.update(kind=kind, template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    main_grid_builder_sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=sha(R.DESIGN.read_bytes()), design_frozen=R.DESIGN_SHA is not None,
                    inputs_manifest_sha256=man_sha, notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: len(R.job_list(s)) for s in sessions}, estimated_hours=estimate)
    lines = ['曝光强度与稀释研究：' + ('工程预演（不算证据）' if rehearsal else '训练（六个会话）'),
             '0. 只在设计已冻结、OSF 第五次补登生效之后开始。' if not rehearsal else '0. 预演只用储备条目世界，只训练对照模型，不产生任何可用于结论的结果。',
             f"1. 把 {KINDS[kind]['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/（两个账号都用的话各放一份）。",
             '2. 打开下面的 Notebook（可以同时开），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：']
    lines += [f'   {n}（约 {estimate[s] * 60:.0f} 分钟）' if rehearsal else f'   {n}（约 {estimate[s]:.1f} 小时）' for n, s in zip(notebooks, sessions)]
    lines += ['3. 跑完并导出后运行时会自动断开；出错时记录回存到 Drive 后也会自动断开。' + ('TimesFM 那个预演最后会故意报一次错，属于正常。' if rehearsal else ''),
              '4. 失败或中断时不要重跑或改设置，保留记录。完成后从 Drive 取回 export/ 里的文件。', '']
    dist = ROOT / 'dist'
    outputs = [(dist / KINDS[kind]['zip'], payload), (dist / KINDS[kind]['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / KINDS[kind]['instructions'], '\n'.join(lines).encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def main(argv=None):
    kind = (argv if argv is not None else sys.argv[1:] or ['formal'])[0]
    outputs, manifest = build(kind)
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(kind=kind, zip=manifest['zip_name'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(manifest['notebooks']), estimated_hours=manifest['estimated_hours']), indent=1))


if __name__ == '__main__':
    main()
