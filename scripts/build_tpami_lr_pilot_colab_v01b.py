# Public copy (2026-12-23); the original, SHA-256 68b291c3932cdd8b1c3e19e7cb2cf200ed84a7362948dd84f01eac1c34092465, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and internal remarks are reworded; only such text is changed.
"""Build the TPAMI learning-rate pilot bundle with amendments A and B, and notebook 18; runs no model.

Starts from the amendment-A builder (scripts/build_tpami_lr_pilot_colab_v01a.py, itself a set of exact one-time
replacements on the reviewed v01 builder) and changes only what amendment B
(protocol/tpami_lr_pilot_design_v01_amendment_b.json) requires: the runner is run_tpami_lr_pilot_v01b.py, amendment B
is in the bundle, run IDs start with tpami_lr_pilot_v01b_, and the start guard accepts exactly one earlier run that
started its jobs -- the v01a run that stopped at the first job's model-path check with no scientific output -- after
checking that it holds no predictions. Any other earlier started run (v01, v01a or v01b) still blocks.
Usage (project root): python3 scripts/build_tpami_lr_pilot_colab_v01b.py
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01a as A

B = A.B
replace_once = A.replace_once
sha = lambda b: hashlib.sha256(b).hexdigest()
ACCEPTED_FAILED_RUN = 'tpami_lr_pilot_v01a_20261107T014412_250707Z'


def patch():
    A.patch()  # amendment A changes on top of the reviewed v01 builder
    B.ZIP_NAME = 'pretraining_exposure_tpami_lr_pilot_v01b.zip'
    B.MANIFEST_NAME = 'tpami_lr_pilot_bundle_manifest_v01b.json'
    B.NOTEBOOK_NAME = '18_colab_tpami_lr_pilot_v01b.ipynb'
    B.INSTRUCTIONS_NAME = 'START_HERE_TPAMI_LR_PILOT_v01b.txt'
    files = list(B.FILES)
    files[files.index('scripts/run_tpami_lr_pilot_v01a.py')] = 'scripts/run_tpami_lr_pilot_v01b.py'
    files.insert(files.index('protocol/tpami_lr_pilot_design_v01_amendment_a.json') + 1, 'protocol/tpami_lr_pilot_design_v01_amendment_b.json')
    B.FILES = files
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_lr_pilot_v01a_'\n", "RUN_PREFIX = 'tpami_lr_pilot_v01b_'\n")
    B.SETUP = replace_once(
        B.SETUP,
        "previous = sorted(p.parent.name for prefix in ('tpami_lr_pilot_v01_', RUN_PREFIX)\n"
        "                  for p in RUNS.glob(prefix + '*/SCIENCE_STARTED')) if RUNS.exists() else []\n",
        f"ACCEPTED_FAILED_RUNS = ({ACCEPTED_FAILED_RUN!r},)  # amendment B: stopped before any training, no output\n"
        "for name in ACCEPTED_FAILED_RUNS:\n"
        "    if RUNS.exists() and (RUNS / name).exists() and any((RUNS / name).rglob('predictions.npz')):\n"
        "        raise RuntimeError('The accepted failed run unexpectedly holds predictions: ' + name)\n"
        "previous = sorted(p.parent.name for prefix in ('tpami_lr_pilot_v01_', 'tpami_lr_pilot_v01a_', RUN_PREFIX)\n"
        "                  for p in RUNS.glob(prefix + '*/SCIENCE_STARTED')\n"
        "                  if p.parent.name not in ACCEPTED_FAILED_RUNS) if RUNS.exists() else []\n")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01a.py'\n",
                           "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01b.py'\n")
    B.INTRO = ('# 18 TPAMI 学习率试跑（修订 A、B；四个模型族，只用储备页面）\n\n'
               '这是 17 号的修订版：17 号在第一个作业加载 Chronos-2 时，因代码里的模型路径检查写错而停下，没有开始任何训练（修订 B）。'
               '16、17 号都不要再运行。修订 A 的两点不变：某个学习率训练出现非有限值（NaN/Inf）时只把这个作业记为 nonfinite、接着跑后面的作业；'
               'GPU 必须是 **A100-SXM4-40GB**（第1块用的型号）。\n\n'
               '这个 Notebook 不碰任何评测单位，只用第1块的储备页面组成两个试跑世界。它做四件事：'
               '三个新模型（TimesFM 2.5、Moirai-2、TiRex）在 GPU 上的自检；按冻结规则为每个新模型选学习率所需的训练与评价；'
               '重跑第1块 world_01 的 C 模型，检查可复现性；比较 TimesFM 两种推理配置。\n\n'
               'GPU 选 **A100**，点"全部运行"，授权 Drive。如果第 2 步提示分到的不是 40GB 型号：'
               '菜单"运行时 → 断开连接并删除运行时"，再重新连接、重新运行全部。'
               '共 45 次训练（每次训练后评价一次）和 8 次底座评价，预计 1.5–2.5 小时（安装与下载另计）。'
               '不保存模型权重，Drive 只需约 1 GB 余量。\n\n'
               '除了 nonfinite 记录，任何一步失败都会停在那里并保留记录；请不要重跑、改种子或删除记录，并保存报错。')


def main():
    patch()
    payload, nb_bytes, manifest, _ = B.build()
    nb = json.loads(nb_bytes)
    last = nb['cells'][-1]
    last['source'] = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/',
                                  'runs/tpami_lr_pilot_v01b_…/export/').splitlines(keepends=True)
    nb_bytes = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()
    rel = lambda p: dict(path=p, sha256=sha((ROOT / p).read_bytes()))
    manifest.update(notebook_sha256=sha(nb_bytes),
                    template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    amendment_a_builder=rel('scripts/build_tpami_lr_pilot_colab_v01a.py'),
                    builder_sha256=sha(Path(__file__).read_bytes()),
                    amendment=rel('protocol/tpami_lr_pilot_design_v01_amendment_a.json'),
                    amendment_b=rel('protocol/tpami_lr_pilot_design_v01_amendment_b.json'),
                    accepted_failed_run=ACCEPTED_FAILED_RUN,
                    withdrawn=dict(v01=dict(zip='pretraining_exposure_tpami_lr_pilot_v01.zip', notebook='16_colab_tpami_lr_pilot_v01.ipynb',
                                            status='stopped during environment installation; no job started'),
                                   v01a=dict(zip='pretraining_exposure_tpami_lr_pilot_v01a.zip', notebook='17_colab_tpami_lr_pilot_v01a.ipynb',
                                             status='failed at the first job before any training (amendment B)')))
    instructions = ('TPAMI 学习率试跑（18 号，修订 A、B；16、17 号作废）\n'
                    f'1. 把 {B.ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n'
                    f'2. 在 Colab 打开 {B.NOTEBOOK_NAME}，GPU 选 A100，运行全部，授权 Drive。\n'
                    '   第 2 步若提示不是 A100-SXM4-40GB：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n'
                    '3. 预计 1.5–2.5 小时；出现 "TPAMI LR pilot completed" 才算完成。某个作业显示 nonfinite 属于正常记录，不是失败。\n'
                    '4. 其他失败时保留报错与目录，不要重跑或改设置。完成后从 Drive 取回 export/ 里的文件。\n')
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    for path, data in ((dist / B.ZIP_NAME, payload), (ROOT / 'notebooks' / B.NOTEBOOK_NAME, nb_bytes),
                       (dist / B.MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()), (dist / B.INSTRUCTIONS_NAME, instructions.encode())):
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=B.ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'],
                          files=len(manifest['files']), notebook=B.NOTEBOOK_NAME, notebook_sha256=manifest['notebook_sha256']), indent=1))


if __name__ == '__main__':
    main()
