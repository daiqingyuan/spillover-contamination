# Public copy (2026-12-23); the original, SHA-256 82e091ef529fb55e59b669480add89d753c28aa661034f21918871fc2a2ab504, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the bundle and the Colab notebook of the GPU rehearsal of the gradient emulation (language-model module); runs no model.

One notebook: the three families one after the other, one job each (scripts/run_llm_module_emulation_rehearsal_v01.py).
The cells are those of the rehearsal notebook of the pilot (scripts/build_llm_module_pilot_colab_v01.py); only the runner of
the gate cell is replaced. The bundle holds the pilot design, the worlds design, the pilot runner, the emulation module,
the rehearsal runner, the selection of the learning rates, the worlds manifest and the world pilot_01 without its text file.
Not evidence; the rehearsal may be run again.
Usage (project root): python3 scripts/build_llm_module_emulation_rehearsal_colab_v01.py
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import run_llm_module_emulation_rehearsal_v01 as H

B, R = P.B, P.R
PREFIX = P.PREFIX
PILOT_DESIGN, RUNNER = 'protocol/llm_module_pilot_design_v01.json', 'scripts/run_llm_module_emulation_rehearsal_v01.py'
FILES = [PILOT_DESIGN, 'protocol/llm_module_pilot_worlds_design_v01.json', 'scripts/run_llm_module_pilot_v01.py', 'scripts/llm_module_emulation_v01.py', RUNNER,
         'evidence/llm_module_v01/lr_extension/SELECTION.json']
NOTEBOOK = '77_colab_llm_emulation_rehearsal_v01.ipynb'
NAMES = dict(zip='pretraining_exposure_llm_emulation_rehearsal_v01.zip', manifest='llm_emulation_rehearsal_bundle_manifest_v01.json',
             instructions='START_HERE_LLM_EMULATION_REHEARSAL_v01.txt')
PILOT_RUNNER_LINE = "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'"
if P.GATES.count(PILOT_RUNNER_LINE) != 1:
    raise RuntimeError('The gate cell of the pilot builder does not name its runner once')
GATES = P.GATES.replace(PILOT_RUNNER_LINE, f"RUNNER = PROJECT / '{RUNNER}'")


def build():
    d_raw = (ROOT / PILOT_DESIGN).read_bytes()
    d = json.loads(d_raw)
    if B.sha(d_raw) != R.DESIGN_SHA:
        raise RuntimeError('The pilot design is not the frozen one')
    wdir = d['worlds']['folder']
    man = json.loads((ROOT / wdir / 'manifest.json').read_text())
    worlds = [f'{wdir}/{H.WORLD}/{name}' for name in P.WORLD_FILES]
    paths = list(FILES) + [f'{wdir}/manifest.json'] + worlds
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError('Missing bundle files: ' + ', '.join(missing))
    if B.sha((ROOT / wdir / 'manifest.json').read_bytes()) != d['input_pins']['worlds_manifest_sha256'] or any(
            B.sha((ROOT / rel).read_bytes()) != man['files'][rel[len(wdir) + 1:]] for rel in worlds):
        raise RuntimeError('The worlds differ from the pinned pilot worlds')
    checks = {p: B.sha((ROOT / p).read_bytes()) for p in paths}
    contents = {PREFIX + p: (ROOT / p).read_bytes() for p in paths}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha = B.sha(payload)
    families = list(d['families'])
    tokens = {'__ZIP_NAME__': repr(NAMES['zip']), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES),
              '__RUN_PREFIX__': repr('llm_emu_rehearsal_v01_'), '__MODELS__': repr(P.models_of(d, families)), '__EXTRA_ENV__': repr({}),
              '__SESSIONS__': repr([f + H.SUFFIX for f in families]), '__CONTINUE__': 'True', '__EXPORT_NAME__': 'llm_emu_rehearsal_results',
              '__DONE__': repr('LLM emulation rehearsal completed:')}
    stages = [B.subst(s, tokens) for s in (P.SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, P.EXPORT)]
    intro = ('# 77 语言模型模块：梯度仿真的显存预演（不算证据）\n\n'
             '这个 Notebook 不做任何正式运行，也不读任何评价单位或 2026 年条目的文字。它依次下载三个语言模型（' + '、'.join(P.FAMILY_NAMES[f] for f in families)
             + '），每个模型做一个作业：先做一次“梯度仿真”（只取梯度、不更新模型，把 96 步训练配方在梯度上重放），记下显存峰值和用时；'
             '再把同样的 96 步真的训练一遍，比较仿真出来的模型和训练出来的模型差多少。用到的文字只有试点第 1 个世界的背景条目和储备条目。'
             '目的是确认 40GB 的 A100 放得下仿真作业，并提前看一眼仿真的准确程度。\n\n'
             'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。要下载约 10 GB 的模型，预计 25–35 分钟。Drive 只需很少的空间。\n\n'
             '某个模型的作业失败（例如显存不够）时会记下来、接着做下一个模型，最后一并列出；其他步骤失败会停在那里。请保存输出。预演可以重跑。')
    headings = ['挂载 Drive，核验源码包', '核验 A100 与驱动', '建立隔离环境', '下载并核验三个模型的固定版本', '三个模型各一个仿真预演作业', '打包结果供本地查看']
    closing = '只有出现 **LLM emulation rehearsal completed** 才表示预演完成。完成后从 Drive 的 `runs/llm_emu_rehearsal_v01_…/export/` 取回记录。'
    notebooks = {NOTEBOOK: P.notebook(NOTEBOOK, intro, headings, stages, closing)}
    manifest = dict(mode='emulation_rehearsal', zip_name=NAMES['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    builder_sha256=B.sha(Path(__file__).read_bytes()), pilot_design_sha256=B.sha(d_raw), worlds_manifest_sha256=checks[f'{wdir}/manifest.json'],
                    packages=P.PACKAGES, torch=B.TORCH_PIN, not_evidence=True)
    instructions = ('语言模型模块：梯度仿真的显存预演（不算证据）\n'
                    f"1. 把 {NAMES['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 在 Colab 打开 {NOTEBOOK}，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。\n'
                    '3. 预计 25–35 分钟；出现 "LLM emulation rehearsal completed" 才算完成。\n'
                    '4. 失败时保留报错；预演可以重跑。\n')
    return payload, notebooks, manifest, instructions


def main():
    payload, notebooks, manifest, instructions = build()
    dist = ROOT / 'dist'
    outputs = [(dist / NAMES['zip'], payload), (dist / NAMES['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / NAMES['instructions'], instructions.encode())] + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.write_bytes(data)
    print(json.dumps(dict(mode=manifest['mode'], zip=NAMES['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
