# Public copy (2026-12-23); the original, SHA-256 83d94c9e522e982d0137198f432250a69111c47859c193b63b50461ca52221b4, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the bundle and notebooks of the wind-domain gradient predictions (sessions 60 and 61); runs no model.

Design: protocol/gradpred_domain_prediction_design_v01.json (item wind) and protocol/wind_runs_design_v01.json
(predictions_before_training: emulation, later_scripts; sessions.notebooks: 60 and 61 are the wind emulation sessions).
The wind variant of the station builder scripts/build_gradpred_domain_colab_v01.py, whose functions and texts are called
unchanged (patch, RELEASE, FINAL, INPUT_CHECKS, check_worlds, write_outputs, hours, code, md): the same notebook (the
reviewed pilot notebook with the patches of the Wikipedia emulation builder and the station changes: run and export names
starting with gradpred_domain_, the release code at the start of the first cell, the input checks before the first GPU
job, no TPAMI_PILOT_ variable, REPEAT for a whole session) with the wind changes, each an exact one-time replacement: the
runner is the wind emulation runner scripts/run_gradpred_wind_v01.py (the frozen emulation code with the wind loaders),
the bundle holds that runner, the wind runner, the wind-run design and its freeze record and the formal wind worlds; the
sessions are fast3_wind (notebook 60) and tirex_wind_a (61); the notebooks say that the domain is a non-blind
supplementary domain. Job lists, input checks and the emulation read the wind worlds through
scripts/run_gradpred_wind_v01.wind_loaders.
Frozen with its own record (the wind chain of scripts/freeze_gradpred_domain_later_v01.py) before it is used: the formal
build refuses unless the prediction design, the wind-run design and this builder are frozen, and checks the record, the
formal wind worlds and the test mode as the station builder does.
A dry run (--dry-run DIR) builds the same notebooks from the 2025 wind rehearsal worlds with the runner's job lists in its
test mode and writes them to DIR only; they check this builder and are not run.
Usage (project root): python3 scripts/build_gradpred_wind_colab_v01.py
                      python3 scripts/build_gradpred_wind_colab_v01.py --dry-run DIR
"""
from pathlib import Path
import argparse, hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_gradpred_domain_colab_v01 as G        # the station builder; its functions are called unchanged
import build_gradpred_domain_colab_rehearsal_v01 as RB
import freeze_gradpred_domain_later_v01 as FZ
import run_gradpred_wind_v01 as RW
import run_tpami_wind_v01 as W

sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_wind_v01.zip'
MANIFEST_NAME = 'gradpred_wind_bundle_manifest_v01.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_WIND_v01.txt'
BUNDLE_FREEZE = FZ.WIND['records']['bundle']
NUMBERS = dict(fast3_wind=60, tirex_wind_a=61)
REHEARSAL_WORLDS = 'data/domains_rehearsal_v01/wind_2025/worlds'
RUNNER = 'scripts/run_gradpred_wind_v01.py'
FILES = RB.FILES + ['protocol/gradpred_domain_prediction_freeze_record_v01.json', 'protocol/tpami_domains_gpu_amendment_v01.json',
                    'protocol/tpami_domain_runs_freeze_record_v01.json', RUNNER, 'scripts/run_tpami_wind_v01.py',
                    'protocol/wind_runs_design_v01.json', 'protocol/wind_runs_freeze_record_v01.json', BUNDLE_FREEZE]
TITLE = '风电梯度预测（补充，非盲）'
ROLE = '风电是非盲的补充领域：结果单独报告，标注“non-blind supplementary domain”，不进入任何确认性结论。'


def require_frozen(GD):
    """The prediction design, the wind-run design and this builder must be frozen before a formal build; returns the
    freeze record of this builder."""
    GD.design()                                                         # checks the prediction design against the runner's pin
    if GD.DESIGN_SHA is None or W.DESIGN_SHA is None or not W.design()['status'].startswith('frozen'):
        raise RuntimeError('The prediction design and the wind-run design must both be frozen')
    flags = sorted(k for k in os.environ if k.startswith('TPAMI_PILOT_'))
    if GD.P.TEST_MODE or flags:
        raise RuntimeError('A formal build runs outside the test mode; set: ' + (', '.join(flags) or 'TEST_MODE'))
    if not (ROOT / BUNDLE_FREEZE).is_file():
        raise RuntimeError('Freeze this builder first: ' + BUNDLE_FREEZE + ' is missing')
    fr = FZ.check('bundle', FZ.WIND)
    unpinned = [f for f in FILES if f not in fr['files'] and f != BUNDLE_FREEZE]
    if unpinned:
        raise RuntimeError('Files of the bundle not pinned by the freeze record: ' + ', '.join(unpinned[:5]))
    G.check_worlds([W.design()['domains']['wind']['worlds']])
    return fr


def notebook_for(session, base_nb, jobs, dry_run=False):
    index = NUMBERS[session]
    families = sorted({j['family'] for j in jobs if j['kind'] == 'emulate'}, key=['moirai2', 'timesfm25', 'chronos2', 'tirex'].index)
    worlds = sorted({j['world'] for j in jobs if j['kind'] == 'emulate'})
    n_runs = sum(j['kind'] == 'emulate' for j in jobs)
    name = f'{index}_colab_gradpred_wind_{session}_v01.ipynb'
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = G.code(f"SESSION = {session!r}\nREPEAT = False   # True only to repeat the whole session after a failed run; every run is kept\n"
                               + G.RELEASE + ''.join(cells[first_code]['source']))
    intro = (('**检验用的空跑（dry run），不要在 Colab 运行。**\n\n' if dry_run else '')
             + f'# {index} {TITLE}：{"、".join(families)}，世界 {worlds[0]}..{worlds[-1]}\n\n' + ROLE +
             '本会话不训练任何模型：只在发布的模型上取梯度，把冻结的训练配方在这些梯度上重放，保存仿真模型的预测。'
             '预测在本地评分、存档，存档在 OSF 登记之后才开始任何风电训练。'
             f'共 {len(jobs)} 个作业（{len(jobs) - n_runs} 个工程门槛，{n_runs} 个世界仿真），预计约 {G.hours(jobs):g} 小时（按演练实测估算）。'
             '第一个 GPU 作业之前，Notebook 会先核对本会话全部世界的输入（不加载模型）。'
             'GPU 选 **A100**，点“全部运行”，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；'
             '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '任何一步失败都会停在那里：记录回存到 Drive 并逐个读回核对后，运行时自动断开。如果回存没有成功，运行时会保持连接并显示提示，'
             '这时请不要断开，并保存提示。请不要重跑、改设置或删除记录，并保存报错；需要重跑时另行写明做法。'
             f'只有出现 **{G.COMPLETED}** 才算完成；完成并导出后运行时自动断开，不再消耗计算单元。'
             '如果输出里出现“运行时没有自动断开”，按它给出的菜单手动断开即可。')
    cells[0] = G.md(intro)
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
    closing = (f'只有出现 **{G.COMPLETED}** 才表示本会话完成。结果在 Drive 的 `runs/{G.RUN_PREFIX}{session}_…/export/` 里；'
               '导出文件随后从 Drive 取回，在本地核验、评分并存档。存档的三个文件在 OSF 登记之后，才开始任何风电训练会话。')
    cells += [G.md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), G.code(G.FINAL), G.md(closing)]
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-wind-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = name
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    for bad in ('gradpred_wiki_', 'Gradient predictor session completed', 'TPAMI LR pilot', 'TPAMI_PILOT_TEST', "'scripts/run_gradpred_domain_v01.py'"):
        if bad in text:
            raise RuntimeError('Another session name, the station runner or the test mode is left in the notebook: ' + bad)
    return name, text.encode()


def build(dry_run=False):
    B1 = RB.fresh_builder()
    import run_gradpred_domain_v01 as GD
    saved = GD.P.TEST_MODE
    record = None
    if dry_run:
        GD.P.TEST_MODE = True                                           # job lists of the rehearsal worlds, as the runner's test mode lists them
    try:
        with RW.wind_loaders():                                         # the frozen emulation runner reads the wind worlds
            if not dry_run:
                record = require_frozen(GD)
            worlds = REHEARSAL_WORLDS if dry_run else W.design()['domains']['wind']['worlds']
            jobs = {s: GD.job_list(s, ROOT / worlds if dry_run else None) for s in NUMBERS}
        files = [f for f in FILES if (ROOT / f).is_file()] if dry_run else list(FILES)
        missing = [f for f in files if not (ROOT / f).is_file()]
        if missing:
            raise RuntimeError('Missing files: ' + ', '.join(missing))
        G.patch(B1, GD, [worlds], files)                                # the station patches, then the wind runner
        B1.B.ZIP_NAME = ZIP_NAME
        B1.B.GATES = B1.replace_once(B1.B.GATES, "RUNNER = PROJECT / 'scripts/run_gradpred_domain_v01.py'\n", f"RUNNER = PROJECT / '{RUNNER}'\n")
        B1.B.NOTEBOOK_NAME = 'gradpred_wind_template.ipynb'
        payload, nb_bytes, manifest, _ = B1.B.build()
        if record is not None:
            FZ.check_loaded(record)                                     # the modules the template builder imports inside its functions
    finally:
        GD.P.TEST_MODE = saved
    notebooks = dict(notebook_for(s, nb_bytes, jobs[s], dry_run) for s in jobs)
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    wiki_builder=dict(module='scripts/build_gradpred_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_gradpred_wiki_colab_v01.py').read_bytes())),
                    rehearsal_builder=dict(module='scripts/build_gradpred_domain_colab_rehearsal_v01.py', sha256=sha(Path(RB.__file__).read_bytes())),
                    station_builder=dict(module='scripts/build_gradpred_domain_colab_v01.py', sha256=sha(Path(G.__file__).read_bytes())),
                    builder_sha256=sha(Path(__file__).read_bytes()), notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=list(jobs), sessions_not_built=[],
                    jobs={s: [j['id'] for j in js] for s, js in jobs.items()}, estimated_hours={s: G.hours(js) for s, js in jobs.items()},
                    prediction_design_sha256=GD.DESIGN_SHA, domain_run_design_sha256=W.DESIGN_SHA, allowed_gpus=list(GD.ALLOWED_GPUS),
                    worlds=dict(wind=worlds), worlds_manifest_sha256=dict(wind=sha((ROOT / worlds / 'manifest.json').read_bytes())),
                    runner=RUNNER, label=W.LABEL, status='dry_run_not_for_colab' if dry_run else 'formal')
    return payload, manifest, notebooks


def instructions(manifest):
    if manifest['status'] != 'formal':
        return ('风电梯度预测：检验用的空跑（dry run），不在 Colab 运行\n'
                '这些文件用 2025 年排练世界生成，只用来核对打包脚本；Notebook 里写的正式路径下还没有世界。不要上传，也不要运行。\n'
                f'Notebook：{", ".join(sorted(manifest["notebooks"]))}\n')
    lines = [f'{TITLE}（60–61 号）', ROLE,
             f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/（文件名不要改）。SHA-256：{manifest["zip_sha256"]}，Notebook 会自动核对。',
             '2. 在 Colab 打开 notebooks/ 下的会话 Notebook，GPU 选 A100（A100-SXM4-40GB 和 A100-SXM4-80GB 都可以），运行全部，授权 Drive。'
             '两个会话互不依赖，可以先后跑，也可以同时跑。时间按站点域演练实测估算：']
    lines += [f'   {n}：约 {manifest["estimated_hours"][n.split("_colab_gradpred_wind_")[1].rsplit("_v01", 1)[0]]:g} 小时' for n in sorted(manifest['notebooks'])]
    lines += ['3. 每个 Notebook 在第一个 GPU 作业之前，先核对本会话全部世界的输入（不加载模型），结果存进 evidence/input_checks.json；'
              '核对不通过就停下。本地在打包之前也已按运行手册核对过一次。',
              f'4. 出现 "{G.COMPLETED}" 才算完成；完成并导出后运行时自动断开。失败时，记录回存 Drive 并读回核对后运行时自动断开；'
              '回存不成功时运行时保持连接并显示提示，这时不要断开，并保存提示。不要重跑或改设置，并保存报错。',
              '5. 完成后，从 Drive 取回 export/ 里的文件，在本地核验、评分（评分脚本此前已冻结）并存档；'
              '再在 OSF 登记存档的三个文件（ARCHIVE_MANIFEST.json、PREDICTIONS.json、REFERENCES.json）。登记之后才开始任何风电训练会话。']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=Path, help='rehearsal worlds; writes only to this new folder')
    a = ap.parse_args(argv)
    if a.dry_run is not None:
        out = a.dry_run.resolve()
        if out.exists() and any(out.iterdir()):
            raise RuntimeError('The dry-run folder must be new or empty')
        if ROOT in out.parents and out.relative_to(ROOT).parts[0] in ('dist', 'notebooks', 'evidence', 'protocol', 'data', 'scripts'):
            raise RuntimeError('A dry run is not written into the project folders')
        dist = nbdir = out
    else:
        dist, nbdir = ROOT / 'dist', ROOT / 'notebooks'
    payload, manifest, notebooks = build(dry_run=a.dry_run is not None)
    G.write_outputs([(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1, ensure_ascii=False) + '\n').encode()),
                     (dist / INSTRUCTIONS_NAME, instructions(manifest).encode())] + [(nbdir / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(status=manifest['status'], zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebooks=sorted(manifest['notebooks']), estimated_hours=manifest['estimated_hours']),
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
