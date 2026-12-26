"""Bundles and Colab notebooks of the control pretrained from scratch in the streamflow domain (E8); runs no model.

The cells are those of the builder of the registered control on Wikipedia page views (scripts/build_pretrain_scratch_colab_v01.py:
the download of the corpus files and their check against the corpus plan, the gates, the rounds with jobs side by side, the
copy of the records and of the per-step arrays to the drive after every round; on the reviewed notebook template with the common
replacements of the main-grid builder and the cells that release the runtime after the export or after a failed cell), with the
runner, the design, the records and the world pack of this study. Changes of content: the setup cell lists the earlier runs of
the session on the drive and starts a new run instead of refusing (design, failures: a session that did not complete is run
again from the start; the verifier accepts only a run with every job); the texts of the notebooks and of the operating notes.
Stages: pilot (one session) and confirmatory (five sessions; needs the decision of the pilot saying `passed`). Both need the
frozen files to equal the freeze record, and the record of the registration of the freeze.
Usage (project root): python3 scripts/build_pretrain_scratch_usgs_colab_v01.py pilot | confirmatory
"""
from pathlib import Path
import hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_intensity_wiki_colab_v01 as IB
import build_pretrain_scratch_colab_v01 as B0
import build_tpami_lr_pilot_colab_v01 as B
import build_tpami_main_wiki_colab_v01 as MB
import run_pretrain_scratch_usgs_v01 as R

sha = lambda b: hashlib.sha256(b).hexdigest()
replace_once = MB.replace_once
STAGES = dict(pilot=dict(first=154, sessions=('usgs_pilot',)),
              confirmatory=dict(first=155, sessions=('usgs_confirm_a', 'usgs_confirm_b', 'usgs_confirm_c', 'usgs_confirm_d', 'usgs_confirm_e')))
SCRIPTS = ['scripts/' + n for n in R.SOURCES]
DONE = 'Pretraining session completed'
HEADINGS = ['挂载 Drive，核验源码包，列出本会话此前的运行', '核验 A100 与驱动', '建立训练环境', '下载并核验底座语料（34 个文件）',
            '门槛：读入语料并核对摘要；训练自检', '运行本会话的全部作业（同一轮的作业并排运行；每完成一轮就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']


def patch(stage, d):
    importlib.reload(B)
    MB.patch_common()
    B.ZIP_NAME = f'pretraining_exposure_pretrain_scratch_usgs_{stage}_v01.zip'
    records = [R.FREEZE_RECORD, R.REGISTRATION] + ([R.PILOT_DECISION] if stage == 'confirmatory' else [])
    R.require(all(p.is_file() for p in records), 'A record that this stage needs is missing')
    B.FILES = [str(R.DESIGN.relative_to(ROOT)), d['corpus']['plan']] + [str(p.relative_to(ROOT)) for p in records] + SCRIPTS
    B.DATA_DIRS = [d['worlds']['pack']]
    B.ALLOWED_GPUS = tuple(d['gpus'])
    B.GPU = replace_once(B.GPU, "'An A100-SXM4-40GB is required. ", "'An A100-SXM4-40GB or A100-SXM4-80GB is required. ")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'pretrain_scratch_' + SESSION + '_'\n")
    B.SETUP = replace_once(B.SETUP, "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))",
                           "    print('earlier runs of this session on the drive (kept; the session starts again as a new run):', ', '.join(previous))")
    B.SETUP = replace_once(B.SETUP, 'host_python=sys.version,', "host_python=sys.version, earlier_runs=sorted(p.name for p in RUNS.glob(RUN_PREFIX + '*') if p.name != RUN_ID) if RUNS.exists() else [],")
    B.INSTALL = replace_once(B.INSTALL, "(('chronos', __CHRONOS_PACKAGES__, []), ('newfam', __NEW_PACKAGES__, __NO_DEPS__)):", "(('chronos', __CHRONOS_PACKAGES__, []),):")
    B.DOWNLOAD = B0.DOWNLOAD.replace('__CORPUS__', repr(B0.corpus_spec(d))).replace('__MODE__', '')
    B.GATES = replace_once(B0.GATES, "RUNNER = PROJECT / 'scripts/run_pretrain_scratch_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_pretrain_scratch_usgs_v01.py'\n")
    B.JOBS_STAGE = B0.JOBS_STAGE.replace('__JOB_TIMEOUT__', str(int(d['execution']['job_timeout_seconds'])))
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n", "archive = EXPORT / ('pretrain_scratch_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'pretrain_scratch_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n", f"print('{DONE}:', SESSION, RUN_ID)\n")
    B.HEADINGS = HEADINGS


def intro(session, index, jobs, d):
    s = d['sessions'][session]
    runs = [j for j in jobs if j['kind'] != 'gate']
    repeats = d['exposure']['repeats']
    what = dict(pilot=f"试点：曝光重复 {repeats} 次，两个试点世界各训练 C、Q、C′ 三个模型，外加一次重复的对照",
                confirmatory=f"确认性训练：{'、'.join(s['worlds'])} 各训练 C、Q、C′ 三个模型（曝光重复 {repeats} 次），外加一次重复的对照")[s['kind']]
    return (f'# {index} 从头预训练对照（径流域）：{session}\n\n{what}。共 {len(runs)} 个训练作业。GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。'
            '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
            '任何失败都会停在那里，记录回存到 Drive 后运行时自动断开。中断或失败的会话从头重新运行同一个 Notebook；每次运行的记录都留在 Drive 上，不删、不改。'
            f'出现 **{DONE}** 才算完成；完成并导出后运行时自动断开。')


def notebook_for(session, index, base_nb, jobs, d):
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = B0.code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + IB.RELEASE)
    cells[0]['source'] = intro(session, index, jobs, d).splitlines(keepends=True)
    cells.pop()
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), B0.code(IB.FINAL),
              md(f'只有出现 **{DONE}** 才表示全部完成。本地核验用的文件在 Drive 的 `runs/pretrain_scratch_{session}_…/export/` 里。')]
    for i, c in enumerate(cells):
        c['id'] = f'scratch-{session}-{i:02d}'
    name = f'{index}_colab_pretrain_scratch_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def build(stage):
    """(outputs, manifest): the files to write, as (path, bytes), and the bundle manifest."""
    R.require(stage in STAGES, 'pilot or confirmatory')
    d = R.design()                                                             # refuses a design that differs from the frozen one
    R.require(R.frozen(d) and not R.TEST, 'Freeze the design first')
    R.require_frozen_files()
    R.require_registration()
    R.require(all(d['sessions'][s]['kind'] == stage for s in STAGES[stage]['sessions'])
              and sorted(s for s, v in d['sessions'].items() if v['kind'] == stage) == sorted(STAGES[stage]['sessions']), 'The sessions of the stage differ from the design')
    job_lists = {s: R.job_list(s, d) for s in STAGES[stage]['sessions']}      # the confirmatory stage needs the decision of the pilot
    patch(stage, d)
    B.NOTEBOOK_NAME = 'pretrain_scratch_usgs_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = {}
    for k, s in enumerate(STAGES[stage]['sessions']):
        name, data = notebook_for(s, STAGES[stage]['first'] + k, nb_bytes, job_lists[s], d)
        notebooks[name] = data
    manifest.update(stage=stage, template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), registered_builder_sha256=sha(Path(B0.__file__).read_bytes()),
                    design_sha256=sha(R.DESIGN.read_bytes()), design_frozen=R.frozen(d), notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions={s: [j['id'] for j in jobs] for s, jobs in job_lists.items()})
    label = dict(pilot='试点会话（一个）', confirmatory='确认性会话（五个）')[stage]
    lines = ['从头预训练对照，径流域（E8）：' + label,
             f"1. 把 {B.ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。",
             '2. 打开下面的 Notebook' + ('（可以同时开，也可以依次跑）' if len(notebooks) > 1 else '') + '，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：'] + [f'   {n}' for n in notebooks]
    lines += [f'3. 运行期间保持页面开着；出现 "{DONE}" 才算完成。',
              '4. 失败或中断时保留报错与目录。中断的会话从头重新运行同一个 Notebook；每次运行的记录都留着。',
              '5. 会话完成后，取回 Drive 上 runs/…/export/ 里的文件做本地核验' + ('；核验通过后按冻结的规则判定，判为满足才生成确认性会话的包。' if stage == 'pilot' else '；五个会话都核验通过后，分析运行一次。'),
              '6. 每个会话跑完并导出后，运行时会自动断开；任何一格出错时，记录存回 Drive 之后也会自动断开。', '']
    dist = ROOT / 'dist'
    outputs = [(dist / B.ZIP_NAME, payload), (dist / f'pretrain_scratch_usgs_{stage}_bundle_manifest_v01.json', (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / f'START_HERE_PRETRAIN_SCRATCH_USGS_{stage.upper()}_v01.txt', '\n'.join(lines).encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    R.require(len(argv) == 1, 'Usage: build_pretrain_scratch_usgs_colab_v01.py pilot | confirmatory')
    outputs, manifest = build(argv[0])
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(stage=argv[0], zip=manifest['zip_name'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(manifest['notebooks'])), indent=1))


if __name__ == '__main__':
    main()
