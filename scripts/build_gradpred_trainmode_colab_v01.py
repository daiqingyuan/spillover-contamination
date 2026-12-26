# Public copy (2026-12-23); the original, SHA-256 b27b311c3f86febeae9ac52e9adf5aa408306a412aafaf12f73f18ba47a1a075, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Bundle and Colab notebooks of the training-mode emulation of Chronos-2 (diagnostic E1b); runs no model.

The builder of E1 (scripts/build_gradpred_intensity_colab_v01.patch, applied unchanged: the reviewed template with the one-time
replacements of the main grid and of E1) with the runner, design, sessions and names of this diagnostic, each change an exact
one-time replacement: the runner is run_gradpred_trainmode_v01.py; the run, gate and export names say gradpred_trainmode; the
bundle adds the design of the diagnostic, its freeze record, the training-mode core and every file the design pins (the
runner checks them). The notebooks keep E1's input checks before the first job, the Chronos-2 two-update gate, the mirror to
Drive after every job and the release of the runtime after the export or after a failed cell. The notebooks give no duration.
Sessions 141 and 142.
Usage (project root): python3 scripts/build_gradpred_trainmode_colab_v01.py      (requires the frozen design and its freeze record)
"""
from pathlib import Path
import ast, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_gradpred_intensity_colab_v01 as EB    # the builder of E1, frozen with E1
import run_gradpred_trainmode_v01 as RT

B, MB, IB = EB.B, EB.MB, EB.IB
sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_trainmode_v01.zip'
MANIFEST_NAME = 'gradpred_trainmode_bundle_manifest_v01.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_TRAINMODE_v01.txt'
FREEZE = 'protocol/gradpred_trainmode_freeze_record_v01.json'
FIRST = 141
FILES = ['protocol/gradpred_trainmode_design_v01.json', FREEZE, 'scripts/run_gradpred_trainmode_v01.py', 'scripts/gradpred_core_v01b.py']
DONE = 'Training-mode emulation session completed'
replace_once = MB.replace_once


def pinned(d):
    """Every file the design pins (the runner checks each of them before a job)."""
    out = [v['path'] for v in d['base'].values() if 'path' in v]
    return out + [v['path'] for v in d['base']['e1_exports'].values()]


def patch(d):
    EB.patch()                                     # reloads the template; main-grid and E1 replacements
    B.ZIP_NAME = ZIP_NAME
    files = [p for p in FILES if p != FREEZE or (ROOT / FREEZE).is_file()]   # the record exists once frozen (build() requires it)
    B.FILES = B.FILES + [p for p in files + pinned(d) if p not in B.FILES]
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'gradpred_intensity_' + SESSION + '_'\n", "RUN_PREFIX = 'gradpred_trainmode_' + SESSION + '_'\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_gradpred_intensity_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_trainmode_v01.py'\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('gradpred_intensity_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('gradpred_trainmode_chronos2_gate_' + RUN_ID)\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('gradpred_intensity_' + SESSION + '_results.tar.xz')\n",
                            "archive = EXPORT / ('gradpred_trainmode_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'gradpred_intensity_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'gradpred_trainmode_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('Emulation session completed:', SESSION, RUN_ID)\n", f"print('{DONE}:', SESSION, RUN_ID)\n")


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def notebook_for(session, index, base_nb, d):
    worlds = RT.SESSIONS[session]
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + IB.RELEASE)
    jobs = RT.job_list(session, d)
    intro = (f'# {index} Chronos-2 训练模式仿真诊断（E1b）：{worlds[0]}–{worlds[-1]}\n\n'
             '本会话不训练任何模型：在 Chronos-2 底座模型上以训练模式（dropout 开启，掩码由各世界的训练种子生成）取梯度，'
             '按曝光强度研究 B、LM 两个条件的批次、步数和学习率重放训练配方，保存仿真模型的预测。'
             f'共 {len(jobs)} 个作业：1 个复现作业（{worlds[0]} 的 B 条件，按 E1 的方式在评估模式下再算一次），'
             f'{len(jobs) - 1} 个训练模式仿真。'
             'GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
             '任何一步失败都会停在那里，记录回存到 Drive 后运行时自动断开；请不要重跑、改设置或删除记录。'
             f'出现 **{DONE}** 才算完成；完成并导出后运行时自动断开。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', '## 5. 工程门槛：Chronos-2 两步门槛'),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 输入核对，然后运行全部 {len(jobs)} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells.pop()
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/gradpred_trainmode_{session}_…/export/')
    text = replace_once(text, 'TPAMI LR pilot completed', DONE)
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(IB.FINAL), md(text)]
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-trainmode-{session}-{i:02d}'
    name = f'{index}_colab_gradpred_trainmode_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def assemble(d):
    """Bundle, notebooks, manifest and instructions in memory (no freeze check; build() adds it)."""
    patch(d)
    B.NOTEBOOK_NAME = 'gradpred_trainmode_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = dict(notebook_for(s, FIRST + k, nb_bytes, d) for k, s in enumerate(RT.SESSIONS))
    freeze = ROOT / FREEZE
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    main_grid_builder_sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                    intensity_builder_sha256=sha((ROOT / 'scripts/build_intensity_wiki_colab_v01.py').read_bytes()),
                    e1_builder_sha256=sha((ROOT / 'scripts/build_gradpred_intensity_colab_v01.py').read_bytes()),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=RT.DESIGN_SHA,
                    freeze_record_sha256=sha(freeze.read_bytes()) if freeze.is_file() else None,
                    notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: len(RT.job_list(s, d)) for s in RT.SESSIONS})
    lines = [f'Chronos-2 训练模式仿真诊断（E1b，{FIRST}–{FIRST + len(notebooks) - 1} 号）',
             '0. 只在设计已冻结、OSF 补登生效之后开始。',
             f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。',
             f'2. 打开下面 {len(notebooks)} 个 Notebook（可以同时开），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：']
    lines += [f'   {n}' for n in notebooks]
    lines += ['3. 跑完并导出后运行时会自动断开；出错时记录回存到 Drive 后也会自动断开。',
              '4. 失败或中断时不要重跑或改设置，保留记录。完成后从 Drive 取回 export/ 里的文件。', '']
    dist = ROOT / 'dist'
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / INSTRUCTIONS_NAME, '\n'.join(lines).encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def build():
    d = RT.design()
    freeze = ROOT / FREEZE
    RT.require(RT.DESIGN_SHA is not None and d['status'].startswith('frozen') and freeze.is_file(), 'Freeze the design and write its freeze record first')
    fr = json.loads(freeze.read_text())
    RT.require(fr['design_sha256'] == RT.DESIGN_SHA, 'Freeze record belongs to another design')
    changed = [p for p, h in fr['files'].items() if sha((ROOT / p).read_bytes()) != h]
    RT.require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    RT.require(fr['files'].get('scripts/build_gradpred_trainmode_colab_v01.py') == sha(Path(__file__).read_bytes()), 'This builder is not the frozen one')
    return assemble(d)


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
