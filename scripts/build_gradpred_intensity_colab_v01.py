# Public copy (2026-12-23); the original, SHA-256 3702b8c425e744c29aa04364c46458541c18085459d97679c1b93a0d32eac9e5, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Bundle and Colab notebooks of the emulation under the conditions of the exposure-intensity study (E1); runs no model.

Starts from the builder of the Wikipedia main grid (scripts/build_tpami_main_wiki_colab_v01.patch_common: the reviewed pilot
builder with one-time text replacements), as the builder of the intensity study does, and changes only what this study needs,
each change an exact one-time replacement: the runner is run_gradpred_intensity_v01.py; the bundle holds the frozen design,
its freeze record, the step-0 reference, the emulation code, the frozen inputs of the main grid and of the intensity study;
the GPU is one of the two A100 models; before its first job the notebook runs the runner's input checks for every job of the
session and keeps them (evidence/input_checks.json); the notebook releases the runtime after the export, or after a failed
cell once the records are mirrored to Drive (the release code of scripts/build_intensity_wiki_colab_v01.py). The notebooks
give no duration. Sessions 120 to 123.
Usage (project root): python3 scripts/build_gradpred_intensity_colab_v01.py      (requires the frozen design and its freeze record)
"""
from pathlib import Path
import ast, hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B
import build_tpami_main_wiki_colab_v01 as MB
import build_intensity_wiki_colab_v01 as IB
import run_gradpred_intensity_v01 as RI

sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_intensity_v01.zip'
MANIFEST_NAME = 'gradpred_intensity_bundle_manifest_v01.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_INTENSITY_v01.txt'
FREEZE = 'protocol/gradpred_intensity_freeze_record_v01.json'
FIRST = 120
FILES = ['protocol/gradpred_intensity_design_v01.json', FREEZE, 'protocol/gradpred_intensity_step0_reference_v01.json',
         'protocol/gradpred_wiki_design_v01.json', 'protocol/intensity_wiki_design_v01.json',
         'scripts/run_gradpred_intensity_v01.py', 'scripts/gradpred_intensity_inputs_v01.py', 'scripts/gradpred_core_v01.py',
         'scripts/gradpred_core_v01a.py', 'scripts/run_gradpred_wiki_v01.py', 'scripts/run_intensity_wiki_v01.py']
DATA_DIRS = ['data/controlled/intensity_wiki_v01']
CHECKS = r'''
# input checks of every job of the session, before the first GPU job (no model is loaded)
checks = subprocess.run([str(PY['newfam']), str(RUNNER), '--session', SESSION, '--check-inputs'], cwd=PROJECT, env=JOB_ENV,
                        capture_output=True, text=True)
if checks.returncode != 0:
    print(checks.stdout[-4000:], checks.stderr[-4000:], flush=True)
    mirror(); raise RuntimeError('Input checks failed; nothing was emulated')
write_json(EVIDENCE / 'input_checks.json', json.loads(checks.stdout))
print('input checks passed for', len(json.loads(checks.stdout)), 'jobs', flush=True)
'''
replace_once = MB.replace_once


def patch():
    importlib.reload(B)
    MB.patch_common()
    B.ZIP_NAME = ZIP_NAME
    B.FILES = B.FILES + FILES
    B.DATA_DIRS = B.DATA_DIRS + DATA_DIRS          # the main-grid worlds (world_inputs reads every policy) and the intensity inputs
    B.ALLOWED_GPUS = RI.ALLOWED_GPUS
    B.GPU = replace_once(B.GPU, "'An A100-SXM4-40GB is required. ", "'An A100-SXM4-40GB or A100-SXM4-80GB is required. ")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'gradpred_intensity_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_intensity_v01.py'\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_main_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('gradpred_intensity_chronos2_gate_' + RUN_ID)\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "TIMEOUTS = dict(chronos2=1800, timesfm25=1500, moirai2=1500, tirex=2400)\n",
                                "TIMEOUTS = dict(chronos2=3600, timesfm25=3600)\n" + CHECKS)
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('gradpred_intensity_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'gradpred_intensity_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n",
                            "print('Emulation session completed:', SESSION, RUN_ID)\n")


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def notebook_for(session, index, base_nb):
    family, worlds = RI.SESSIONS[session]
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + IB.RELEASE)
    jobs = RI.job_list(session)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    intro = (f'# {index} 仿真在不同曝光强度下的准确度（E1）：{family}，{worlds[0]}–{worlds[-1]}\n\n'
             f'本会话不训练任何模型：在底座模型上取梯度，按曝光强度研究七个条件的批次、步数和学习率重放训练配方，保存仿真模型的预测。'
             f'共 {len(jobs)} 个作业（{len(jobs) - n_runs} 个工程门槛，{n_runs} 个仿真）。'
             'GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '任何一步失败都会停在那里，记录回存到 Drive 后运行时自动断开；请不要重跑、改设置或删除记录。'
             '出现 **Emulation session completed** 才算完成；完成并导出后运行时自动断开。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 输入核对，然后运行全部 {n_runs} 个仿真（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/gradpred_intensity_{session}_…/export/')
    text = text.replace('TPAMI LR pilot completed', 'Emulation session completed')
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(IB.FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-intensity-{session}-{i:02d}'
    name = f'{index}_colab_gradpred_intensity_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def build():
    d = RI.design()
    freeze = ROOT / FREEZE
    RI.require(RI.DESIGN_SHA is not None and d['status'].startswith('frozen') and freeze.is_file(), 'Freeze the design and write its freeze record first')
    fr = json.loads(freeze.read_text())
    RI.require(fr['design_sha256'] == RI.DESIGN_SHA, 'Freeze record belongs to another design')
    changed = [p for p, h in fr['files'].items() if sha((ROOT / p).read_bytes()) != h]
    RI.require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    RI.require(fr['files'].get('scripts/build_gradpred_intensity_colab_v01.py') == sha(Path(__file__).read_bytes()), 'This builder is not the frozen one')
    patch()
    B.NOTEBOOK_NAME = 'gradpred_intensity_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = dict(notebook_for(s, FIRST + k, nb_bytes) for k, s in enumerate(RI.SESSIONS))
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    main_grid_builder_sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                    intensity_builder_sha256=sha((ROOT / 'scripts/build_intensity_wiki_colab_v01.py').read_bytes()),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=RI.DESIGN_SHA, freeze_record_sha256=sha(freeze.read_bytes()),
                    notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: len(RI.job_list(s)) for s in RI.SESSIONS})
    lines = ['仿真在不同曝光强度下的准确度（E1，120–123 号）',
             '0. 只在设计已冻结、OSF 补登生效之后开始。',
             f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。',
             '2. 打开下面四个 Notebook（可以同时开），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：']
    lines += [f'   {n}' for n in notebooks]
    lines += ['3. 跑完并导出后运行时会自动断开；出错时记录回存到 Drive 后也会自动断开。',
              '4. 失败或中断时不要重跑或改设置，保留记录。完成后从 Drive 取回 export/ 里的文件。', '']
    dist = ROOT / 'dist'
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / INSTRUCTIONS_NAME, '\n'.join(lines).encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def main():
    outputs, manifest = build()
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(zip=manifest['zip_name'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(manifest['notebooks'])), indent=1))


if __name__ == '__main__':
    main()
