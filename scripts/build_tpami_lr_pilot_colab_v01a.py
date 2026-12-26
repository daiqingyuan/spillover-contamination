# Public copy (2026-12-23); the original, SHA-256 c9f531a9740f6e9fc89ed1812f6bfc931ef26a67ac01f5b6a92c91aba5f3db03, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the amended TPAMI learning-rate pilot bundle (amendment A) and notebook 17; runs no model.

Starts from the reviewed v01 builder (scripts/build_tpami_lr_pilot_colab_v01.py) and changes only what amendment A
(protocol/tpami_lr_pilot_design_v01_amendment_a.json) requires, each change an exact one-time text replacement:
the runner is run_tpami_lr_pilot_v01a.py, the amendment is in the bundle, the GPU must be an A100-SXM4-40GB, a
new-family training job may finish with status 'nonfinite' and the run continues, and any earlier pilot run (v01 or
v01a) that started its jobs blocks a new one. Notebook 16 and the v01 bundle are withdrawn unrun.
Usage (project root): python3 scripts/build_tpami_lr_pilot_colab_v01a.py
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B

sha = lambda b: hashlib.sha256(b).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one occurrence of: {old[:70]!r}')
    return text.replace(old, new)


def patch():
    B.ZIP_NAME = 'pretraining_exposure_tpami_lr_pilot_v01a.zip'
    B.MANIFEST_NAME = 'tpami_lr_pilot_bundle_manifest_v01a.json'
    B.NOTEBOOK_NAME = '17_colab_tpami_lr_pilot_v01a.ipynb'
    B.INSTRUCTIONS_NAME = 'START_HERE_TPAMI_LR_PILOT_v01a.txt'
    files = list(B.FILES)
    files[files.index('scripts/run_tpami_lr_pilot_v01.py')] = 'scripts/run_tpami_lr_pilot_v01a.py'
    files.insert(1, 'protocol/tpami_lr_pilot_design_v01_amendment_a.json')
    B.FILES = files
    B.ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB',)
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_lr_pilot_v01_'\n", "RUN_PREFIX = 'tpami_lr_pilot_v01a_'\n")
    B.SETUP = replace_once(
        B.SETUP,
        "previous = sorted(p.parent.name for p in RUNS.glob(RUN_PREFIX + '*/SCIENCE_STARTED')) if RUNS.exists() else []\n",
        "previous = sorted(p.parent.name for prefix in ('tpami_lr_pilot_v01_', RUN_PREFIX)\n"
        "                  for p in RUNS.glob(prefix + '*/SCIENCE_STARTED')) if RUNS.exists() else []\n")
    B.GPU = replace_once(B.GPU, "raise RuntimeError('Allocate an A100 (SXM4 40GB or 80GB); got ' + GPU_NAME)",
                         "raise RuntimeError('Amendment A requires an A100-SXM4-40GB. Disconnect and delete this runtime, '\n"
                         "                                              'reconnect and run again. Got ' + GPU_NAME)")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01.py'\n",
                           "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01a.py'\n")
    B.JOBS_STAGE = replace_once(
        B.JOBS_STAGE,
        "    if r['status'] != 'passed' or r['environment']['gpu'] != GPU_NAME:\n"
        "        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])\n"
        "    mirror()\n"
        "    print(f'[{i}] {job[\"id\"]} passed; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)\n",
        "    recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train' and job['family'] != 'chronos2'\n"
        "    if (r['status'] != 'passed' and not recorded_nonfinite) or r['environment']['gpu'] != GPU_NAME:\n"
        "        mirror(); raise RuntimeError('Job did not pass or changed GPU: ' + job['id'])\n"
        "    if recorded_nonfinite: NONFINITE.append(dict(job=job['id'], **r['nonfinite']))\n"
        "    mirror()\n"
        "    print(f'[{i}] {job[\"id\"]} {r[\"status\"]}; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "t_start = time.monotonic()\n", "t_start = time.monotonic()\nNONFINITE = []\n")
    B.JOBS_STAGE = replace_once(
        B.JOBS_STAGE,
        "write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n",
        "write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, nonfinite_jobs=NONFINITE,\n"
        "                                                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n"
        "print('non-finite training jobs recorded (amendment A):', len(NONFINITE))\n")
    B.INTRO = ('# 17 TPAMI 学习率试跑（修订 A；四个模型族，只用储备页面）\n\n'
               '这是 16 号的修订版，16 号作废、不要运行。修订 A 改了两点：某个学习率训练出现非有限值（NaN/Inf）时，'
               '只把这个作业记为 nonfinite，然后接着跑后面的作业；GPU 必须是 **A100-SXM4-40GB**（第1块用的型号）。\n\n'
               '这个 Notebook 不碰任何评测单位，只用第1块的储备页面组成两个试跑世界。它做四件事：'
               '三个新模型（TimesFM 2.5、Moirai-2、TiRex）在 GPU 上的自检；按冻结规则为每个新模型选学习率所需的训练与评价；'
               '重跑第1块 world_01 的 C 模型，检查可复现性；比较 TimesFM 两种推理配置。\n\n'
               'GPU 选 **A100**，点"全部运行"，授权 Drive。如果第 2 步提示分到的不是 40GB 型号：'
               '菜单"运行时 → 断开连接并删除运行时"，再重新连接、重新运行全部。'
               '共 45 次训练（每次训练后评价一次）和 8 次底座评价，预计 1.5–2.5 小时（安装与下载另计）。'
               '不保存模型权重，Drive 只需约 1 GB 余量。\n\n'
               '除了上面说的 nonfinite 记录，任何一步失败都会停在那里并保留记录；请不要重跑、改种子或删除记录，并保存报错。')


def main():
    patch()
    payload, nb_bytes, manifest, _ = B.build()
    nb = json.loads(nb_bytes)
    last = nb['cells'][-1]
    text = ''.join(last['source'])
    last['source'] = replace_once(text, 'runs/tpami_lr_pilot_v01_…/export/', 'runs/tpami_lr_pilot_v01a_…/export/').splitlines(keepends=True)
    nb_bytes = (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()
    manifest.update(notebook_sha256=sha(nb_bytes), template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py',
                                                                          sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()),
                    amendment=dict(path='protocol/tpami_lr_pilot_design_v01_amendment_a.json',
                                   sha256=sha((ROOT / 'protocol/tpami_lr_pilot_design_v01_amendment_a.json').read_bytes())),
                    withdrawn_unrun=dict(zip='pretraining_exposure_tpami_lr_pilot_v01.zip', notebook='16_colab_tpami_lr_pilot_v01.ipynb'))
    instructions = ('TPAMI 学习率试跑（17 号，修订 A；16 号作废）\n'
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
