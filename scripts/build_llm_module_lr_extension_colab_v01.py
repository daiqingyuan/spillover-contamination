# Public copy (2026-12-23); the original, SHA-256 f7767997cc1b23055c02109b724c294d39b36786e41e84ac7fa3f707fc6a0a83, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the bundle and the three Colab notebooks of the learning-rate extension of the language-model pilot; runs no model.

One notebook per session <family>_lrx. The cells are those of the pilot notebooks (scripts/build_llm_module_pilot_colab_v01.py:
the reviewed bootstrap, the pinned torch wheel and packages, the download of the pinned model revision, the gate cell, the
job cell, the export in parts); only the runner of the gate and job cells is scripts/run_llm_module_lr_extension_v01.py.
The bundle holds the extension design, the pilot design, the worlds design, the two runners, the worlds manifest and the
two stage-A worlds without their text files. Requires the frozen extension design.
Usage (project root): python3 scripts/build_llm_module_lr_extension_colab_v01.py
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_llm_module_pilot_colab_v01 as P
import run_llm_module_lr_extension_v01 as X

B, R = P.B, P.R
PREFIX = P.PREFIX
EXT_DESIGN, PILOT_DESIGN, WORLDS_DESIGN = 'protocol/llm_module_lr_extension_design_v01.json', 'protocol/llm_module_pilot_design_v01.json', 'protocol/llm_module_pilot_worlds_design_v01.json'
EXT_RUNNER, PILOT_RUNNER = 'scripts/run_llm_module_lr_extension_v01.py', 'scripts/run_llm_module_pilot_v01.py'
FILES = [EXT_DESIGN, PILOT_DESIGN, WORLDS_DESIGN, EXT_RUNNER, PILOT_RUNNER]
NOTEBOOK_START = 73          # 74-76: the three sessions of the extension
NAMES = dict(zip='pretraining_exposure_llm_lr_extension_v01.zip', manifest='llm_lr_extension_bundle_manifest_v01.json', instructions='START_HERE_LLM_LR_EXTENSION_v01.txt')
PILOT_RUNNER_LINE = "RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'"
if P.GATES.count(PILOT_RUNNER_LINE) != 1:
    raise RuntimeError('The gate cell of the pilot builder does not name its runner once')
GATES = P.GATES.replace(PILOT_RUNNER_LINE, "RUNNER = PROJECT / 'scripts/run_llm_module_lr_extension_v01.py'")


def source_paths(x, d):
    wdir = d['worlds']['folder']
    man = json.loads((ROOT / wdir / 'manifest.json').read_text())
    worlds = [f'{wdir}/{w}/{name}' for w in x['worlds'] for name in P.WORLD_FILES]
    paths = list(FILES) + [f'{wdir}/manifest.json'] + worlds
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise RuntimeError('Missing bundle files: ' + ', '.join(missing))
    for rel in worlds:
        if B.sha((ROOT / rel).read_bytes()) != man['files'][rel[len(wdir) + 1:]]:
            raise RuntimeError('World file differs from the worlds manifest: ' + rel)
    return paths


def build(require_frozen=True):
    """require_frozen=False is for the tests only (everything is built in memory); main() always requires the freeze."""
    x_raw, d_raw = (ROOT / EXT_DESIGN).read_bytes(), (ROOT / PILOT_DESIGN).read_bytes()
    x, d = json.loads(x_raw), json.loads(d_raw)
    if require_frozen and (X.DESIGN_SHA is None or B.sha(x_raw) != X.DESIGN_SHA or not x['status'].startswith('frozen')):
        raise RuntimeError('The extension design is not frozen; no bundle is built')
    b = x['base']
    if not (B.sha(d_raw) == R.DESIGN_SHA == b['pilot_design_sha256'] and B.sha((ROOT / PILOT_RUNNER).read_bytes()) == b['pilot_runner_sha256']):
        raise RuntimeError('The pilot design or runner differs from the pins of the extension design')
    paths = source_paths(x, d)
    manifest_rel = d['worlds']['folder'] + '/manifest.json'
    if not (B.sha((ROOT / manifest_rel).read_bytes()) == d['input_pins']['worlds_manifest_sha256'] == b['worlds_manifest_sha256']):
        raise RuntimeError('The worlds manifest differs from the pin of the designs')
    checks = {p: B.sha((ROOT / p).read_bytes()) for p in paths}
    contents = {PREFIX + p: (ROOT / p).read_bytes() for p in paths}
    contents[PREFIX + 'SOURCE_CHECKSUMS.json'] = (json.dumps(checks, sort_keys=True, indent=2) + '\n').encode()
    payload = B.zip_bytes(contents)
    zip_sha = B.sha(payload)
    families = list(d['families'])
    common = {'__ZIP_NAME__': repr(NAMES['zip']), '__ZIP_SHA__': repr(zip_sha), '__ALLOWED_GPUS__': repr(R.ALLOWED_GPUS),
              '__UV_BOOTSTRAP_CODE__': repr(B.reviewed.UV_BOOTSTRAP_CODE), '__CREATE_TRAINING_ENV_CODE__': repr(B.reviewed.CREATE_TRAINING_ENV_CODE),
              '__TORCH_PIN__': repr(B.TORCH_PIN), '__TORCH_SHA__': repr(B.TORCH_SHA), '__PACKAGES__': repr(P.PACKAGES)}
    jobs = x['sessions']['jobs_per_session'] - 1
    lrs = '、'.join(f'{lr:g}' for lr in x['grid_extension'])
    notebooks = {}
    for k, f in enumerate(families, 1):
        session = f + X.SUFFIX
        tokens = dict(common, **{'__RUN_PREFIX__': repr(f'llm_lrx_{session}_v01_'), '__MODELS__': repr(P.models_of(d, [f])), '__EXTRA_ENV__': repr({}), '__CONTINUE__': 'False',
                                 '__SESSIONS__': repr([session]), '__EXPORT_NAME__': f'llm_lrx_{session}_results',
                                 '__DONE__': repr(f'LLM learning-rate extension session {session} completed:')})
        stages = [B.subst(s, tokens) for s in (P.SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, P.JOBS_STAGE, P.EXPORT)]
        name = f'{NOTEBOOK_START + k}_colab_llm_lr_extension_{session}_v01.ipynb'
        intro = (f'# {NOTEBOOK_START + k} 语言模型模块：学习率补充（{P.FAMILY_NAMES[f]}）\n\n'
                 f'这个 Notebook 是学习率补充的一个会话（共三个，每个模型一个）。试点里三个模型都选了网格里最小的一档学习率，这里在试点的两个世界上再试两档更小的（{lrs}），'
                 '用来给正式运行定学习率。它先做工程自检，然后依次运行：发布权重在 2 个世界上的评价；2 个世界 × 2 档学习率 × 对照和半饱和政策，共 8 次训练；'
                 f'把第一次训练重跑一遍（必须逐位相同）；把试点会话里的一次训练重跑一遍（用来比较两个会话是否逐位相同）。自检之外共 {jobs} 个作业。'
                 '只用试点（2025 年）的条目，不涉及任何 2026 年的条目。\n\n'
                 'GPU 选 **A100（SXM4 40GB 或 80GB）**，点“全部运行”，授权 Drive。预计 35–45 分钟（含安装与下载）。不保存模型权重，Drive 只需很少的空间。\n\n'
                 '任何一步失败都会停在那里并保留记录；请不要重跑、改种子或删除记录，并保存报错。')
        headings = ['挂载 Drive，核验源码包，拒绝重复运行', '核验 A100 与驱动', '建立隔离环境', '下载并核验模型的固定版本', '工程自检',
                    f'运行全部 {jobs} 个作业（每完成一个就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']
        closing = (f'只有出现 **LLM learning-rate extension session {session} completed** 才表示这个会话完成。'
                   f'把 Drive 上 `runs/llm_lrx_{session}_v01_…/export/` 里的文件取回本地核验。')
        notebooks[name] = P.notebook(name, intro, headings, stages, closing)
    manifest = dict(mode='lr_extension', zip_name=NAMES['zip'], zip_sha256=zip_sha, zip_bytes=len(payload), files=checks, notebooks={n: B.sha(b) for n, b in notebooks.items()},
                    builder_sha256=B.sha(Path(__file__).read_bytes()), design_sha256=B.sha(x_raw), design_frozen=X.DESIGN_SHA is not None,
                    pilot_design_sha256=B.sha(d_raw), worlds_manifest_sha256=checks[manifest_rel], packages=P.PACKAGES, torch=B.TORCH_PIN,
                    base_builders={m: B.sha((ROOT / m).read_bytes()) for m in ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py')})
    listing = '\n'.join(f'   {n}' for n in notebooks)
    instructions = ('语言模型模块：学习率补充（三个短会话）\n'
                    f"1. 把 {NAMES['zip']} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n"
                    f'2. 同时在三个 Colab 会话里（或依次）打开下面三个 Notebook，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：\n{listing}\n'
                    '3. 每个预计 35–45 分钟；出现 "LLM learning-rate extension session … completed" 才算完成。\n'
                    '4. 失败时保留报错与目录，不要重跑或改设置。完成后从 Drive 取回 export/ 里的文件。\n')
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
    print(json.dumps(dict(mode=manifest['mode'], zip=NAMES['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
