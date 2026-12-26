# Public copy (2026-12-23); the original, SHA-256 5e25d905de68581fdf6578519e7d82fb797b485f632d9b1e58b426b3e994dc50, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Bundle and Colab notebooks of the persistence study (or of its rehearsal); runs no model.

The builder of the exposure-strength study (scripts/build_intensity_wiki_colab_v01.py) with the runner, inputs, sessions and
names of this study; its patch of the reviewed main-grid builder is reused and changed only where this study differs, each
change an exact one-time replacement: the runner is run_persistence_wiki_v01.py; the bundle holds the inputs of this study and,
from the main-grid folders, only the manifests, world metadata and evaluation arrays that the frozen loaders read; a training
job of either family may end as nonfinite without stopping the session; a Chronos-2 job may take up to an hour; the notebook
releases the runtime after the export, or after a failed cell once the records are mirrored to Drive.
Usage (project root): python3 scripts/build_persistence_wiki_colab_v01.py formal      (requires the frozen design and inputs)
                      python3 scripts/build_persistence_wiki_colab_v01.py rehearsal   (not evidence)
"""
from pathlib import Path
import hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_intensity_wiki_colab_v01 as IB
import build_tpami_lr_pilot_colab_v01 as B
import build_tpami_main_wiki_colab_v01 as MB
import run_persistence_wiki_v01 as R

sha = lambda b: hashlib.sha256(b).hexdigest()
KINDS = dict(formal=dict(zip='pretraining_exposure_persistence_wiki_v01.zip', manifest='persistence_wiki_bundle_manifest_v01.json', first=138,
                         instructions='START_HERE_PERSISTENCE_WIKI_v01.txt', version='v01'),
             rehearsal=dict(zip='pretraining_exposure_persistence_wiki_rehearsal_v02.zip', manifest='persistence_wiki_rehearsal_bundle_manifest_v03.json',
                            first=136, instructions='START_HERE_PERSISTENCE_WIKI_REHEARSAL_v03.txt', version='v03'))
# Rehearsal bundles. v01: the first (attempt 1, evidence/persistence_wiki_v01/rehearsal/attempt1_v01.json). v02: the zip built after the
# runner's Chronos-2 ledger metadata was corrected; its notebooks used the run names of v01, so the guard against rerunning a session
# stopped them before any job (attempt2_v02.json). v03: the same zip, notebooks whose run names carry the version (RUN_PREFIX below).
# The files of v01 and v02 are kept under their names.
replace_once = MB.replace_once
code = IB.code


def patch(kind):
    importlib.reload(B)
    rehearsal = kind == 'rehearsal'
    MB.patch_common()
    B.ZIP_NAME = KINDS[kind]['zip']
    B.FILES = B.FILES + ['protocol/persistence_wiki_design_v01.json', 'scripts/run_persistence_wiki_v01.py'] + ([] if rehearsal else IB.main_grid_files())
    B.DATA_DIRS = ['data/controlled/tpami_lr_pilot_v01', 'data/controlled/persistence_wiki_rehearsal_v01'] if rehearsal else ['data/controlled/persistence_wiki_v01']
    B.ALLOWED_GPUS = R.ALLOWED_GPUS
    B.GPU = replace_once(B.GPU, "'An A100-SXM4-40GB is required. ", "'An A100-SXM4-40GB or A100-SXM4-80GB is required. ")
    prefix = "RUN_PREFIX = 'persistence_wiki_' + SESSION + '_" + (KINDS[kind]['version'] + '_' if rehearsal else '') + "'\n"
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", prefix)
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_persistence_wiki_v01.py'\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "    recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train' and job['family'] != 'chronos2'\n",
                                "    recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train'\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "TIMEOUTS = dict(chronos2=1800, timesfm25=1500, moirai2=1500, tirex=2400)\n",
                                "TIMEOUTS = dict(chronos2=3600, timesfm25=1500)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('persistence_wiki_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'persistence_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n", "print('Persistence session completed:', SESSION, RUN_ID)\n")
    if rehearsal:
        B.DOWNLOAD = replace_once(B.DOWNLOAD, "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')\n",
                                  "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PERSISTENCE_REHEARSAL='1')\n")


def notebook_for(session, index, base_nb, kind):
    family, worlds = R.sessions()[session]
    rehearsal = kind == 'rehearsal'
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + IB.RELEASE)
    jobs = R.job_list(session)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    if rehearsal:
        intro = (f'# {index} 持久性实验：工程预演（{family}，不算证据）\n\n'
                 '只用学习率试跑的储备条目世界 pilot_01，只训练对照模型：先曝光段 96 步，再背景段 384 步，四个评测点，外加一次重复。'
                 '目的是确认两段训练和四次评测能跑通。'
                 f'共 {len(jobs)} 个作业。GPU 选 **A100**，点“全部运行”，授权 Drive。\n\n'
                 + ('**这个 Notebook 最后会故意报一次错**，用来测试“出错后自动释放运行时”：看到 Deliberate failure 属于正常，之后运行时会自动断开。'
                    if family == 'timesfm25' else '跑完并导出后，运行时会自动断开。'))
    else:
        intro = (f'# {index} 持久性实验：{family}，{worlds[0]}–{worlds[-1]}\n\n'
                 f'本会话训练并评价 {family} 在 {len(worlds)} 个世界上的 C、Z、Z_complement：每个先曝光 96 步，再只用背景数据训练 384 步，'
                 f'共四个评测点。共 {len(jobs)} 个作业（含底座评价与一次重复）。'
                 'GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
                 '某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里，记录回存到 Drive 后运行时自动断开；请不要重跑、改种子或删除记录。'
                 '出现 **Persistence session completed** 才算完成；完成并导出后运行时自动断开。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/persistence_wiki_{session}_…/export/').replace(
        'TPAMI LR pilot completed', 'Persistence session completed')
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    if rehearsal and family == 'timesfm25':
        cells += [md('## 8. 故意报错一次（只在预演里），测试出错后自动释放运行时'), code(IB.DELIBERATE)]
    cells += [md(f'## {9 if rehearsal and family == "timesfm25" else 8}. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(IB.FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'persistence-{session}-{i:02d}'
    name = f"{index}_colab_persistence_wiki_{session}_{KINDS[kind]['version']}.ipynb"
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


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
    B.NOTEBOOK_NAME = 'persistence_wiki_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    sessions = sorted(R.sessions(), key=lambda s: (R.FAMILIES.index(R.sessions()[s][0]), s))
    notebooks = {}
    for k, s in enumerate(sessions):
        name, data = notebook_for(s, KINDS[kind]['first'] + k, nb_bytes, kind)
        notebooks[name] = data
    manifest.update(kind=kind, template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    main_grid_builder_sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                    intensity_builder_sha256=sha((ROOT / 'scripts/build_intensity_wiki_colab_v01.py').read_bytes()),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=sha(R.DESIGN.read_bytes()), design_frozen=R.DESIGN_SHA is not None,
                    inputs_manifest_sha256=man_sha, notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: len(R.job_list(s)) for s in sessions})
    lines = ['持久性实验：' + ('工程预演（不算证据）' if rehearsal else '训练（三个会话）'),
             '0. 只在设计已冻结、OSF 补登生效之后开始。' if not rehearsal else '0. 预演只用储备条目世界，只训练对照模型，不产生任何可用于结论的结果。',
             f"1. 把 {KINDS[kind]['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。",
             '2. 打开下面的 Notebook（可以同时开），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：']
    lines += [f'   {n}' for n in notebooks]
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
                          notebooks=list(manifest['notebooks'])), indent=1))


if __name__ == '__main__':
    main()
