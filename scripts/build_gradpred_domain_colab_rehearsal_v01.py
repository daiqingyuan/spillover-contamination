# Public copy (2026-12-23); the original, SHA-256 0c627e07f00aad4fc3990a111ee10f0d570973189d21647a882c9ed5df22508a, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the rehearsal bundle and notebooks of the station-domain gradient predictions; runs no model.

An engineering check before the formal prediction sessions (protocol/gradpred_domain_prediction_design_v01.json,
emulation_sessions.rehearsal): for each station domain one session, check_<domain>, emulates the first 2020 rehearsal
world for all four model families with scripts/run_gradpred_domain_v01.py in the runner's test mode on the GPU. The
emulation itself is the full one (every gradient, the whole replay); only the worlds are rehearsal worlds and the
designs are not yet frozen. Its forecasts are not scored and enter no analysis; every run and export name carries
"rehearsal".
The notebook is the reviewed pilot notebook with the patches of the Wikipedia emulation builder
(scripts/build_gradpred_wiki_colab_v01.patch_common) and the changes below, each an exact one-time replacement.
Usage (project root): python3 scripts/build_gradpred_domain_colab_rehearsal_v01.py
"""
from pathlib import Path
import hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

DOMAINS = ('ghcn', 'usgs')
WORLDS = {f'check_{dom}': f'data/domains_rehearsal_v01/{dom}_2020_worlds' for dom in DOMAINS}
DIST = 'dist_rehearsal'
ZIP_NAME = 'pretraining_exposure_gradpred_domain_rehearsal_v01.zip'
MANIFEST_NAME = 'gradpred_domain_rehearsal_bundle_manifest_v01.json'
NOTE_NAME = 'GRADPRED_DOMAIN_REHEARSAL_NOTE_v01.md'
NOTEBOOK_DIR = 'notebooks/rehearsal'
RUN_PREFIX = 'gradpred_domain_rehearsal_'
STATUS = 'test_mode_rehearsal_not_a_result'
COMPLETED = 'Gradient predictor rehearsal completed'
DOMAIN_NAMES = dict(usgs='USGS 日均流量', ghcn='GHCN 日最高气温')
FILES = ['protocol/gradpred_domain_prediction_design_v01.json', 'protocol/tpami_domain_runs_design_v01.json',
         'protocol/gradpred_wiki_design_v01.json', 'protocol/gradpred_wiki_freeze_record_v01.json',
         'protocol/gradpred_wiki_design_v01_amendment_a.json', 'protocol/gradpred_wiki_amendment_a_freeze_record_v01.json',
         'protocol/tpami_main_wiki_design_v01.json',
         'scripts/run_gradpred_domain_v01.py', 'scripts/run_gradpred_wiki_v01.py', 'scripts/gradpred_core_v01.py', 'scripts/gradpred_core_v01a.py',
         'scripts/run_tpami_domain_v01.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py',
         'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py']
# Seconds on the A100: TiRex as measured in the Wikipedia sessions of amendment A; the other families estimated from
# their composed-mode Wikipedia jobs (about 425 gradients in direct mode, 670 for TimesFM 2.5 with two replay passes).
JOB_SECONDS = dict(moirai2=90, timesfm25=330, chronos2=240, tirex=1140)
FIXED_SECONDS = 780   # installation and model download, three adapter gates, the Chronos-2 gate, export
sha = lambda b: hashlib.sha256(b).hexdigest()


def fresh_builder():
    """The pilot builder and the Wikipedia emulation builder freshly loaded: their stage texts are patched in place."""
    import build_tpami_lr_pilot_colab_v01, build_gradpred_wiki_colab_v01
    importlib.reload(build_tpami_lr_pilot_colab_v01)
    return importlib.reload(build_gradpred_wiki_colab_v01)


def patch(B1, GD):
    B, r = B1.B, B1.replace_once
    B1.patch_common()
    B.ZIP_NAME = ZIP_NAME
    B.FILES = list(FILES)
    B.DATA_DIRS = [WORLDS[s] for s in sorted(WORLDS)]
    B.ALLOWED_GPUS = tuple(GD.ALLOWED_GPUS)
    B.SETUP = r(B.SETUP, "RUN_PREFIX = 'gradpred_wiki_' + SESSION + '_'\n", f"RUN_PREFIX = '{RUN_PREFIX}' + SESSION + '_'\n")
    B.GPU = r(B.GPU, "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '",
              "raise RuntimeError('An A100-SXM4-40GB or A100-SXM4-80GB is required. Disconnect and delete this runtime, '")
    B.DOWNLOAD = r(B.DOWNLOAD, "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')\n",
                   "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TPAMI_PILOT_TEST='1')  # rehearsal: the runner's test mode\n")
    B.GATES = r(B.GATES, "RUNNER = PROJECT / 'scripts/run_gradpred_wiki_v01.py'\n",
                "RUNNER = PROJECT / 'scripts/run_gradpred_domain_v01.py'\n"
                f"WORLDS_ARG = ['--worlds', str(PROJECT / {WORLDS!r}[SESSION])]  # rehearsal worlds: accepted in the runner's test mode only\n")
    B.GATES = r(B.GATES, "'--session', SESSION, '--list'],", "'--session', SESSION, '--list'] + WORLDS_ARG,")
    B.GATES = r(B.GATES, "'--out', str(OUT)], 1800, JOB_ENV)\n", "'--out', str(OUT)] + WORLDS_ARG, 1800, JOB_ENV)\n")
    B.GATES = r(B.GATES, "('gradpred_chronos2_gate_' + RUN_ID)", "('gradpred_domain_rehearsal_chronos2_gate_' + RUN_ID)")
    B.JOBS_STAGE = r(B.JOBS_STAGE, "'--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n",
                     "'--out', str(OUT)] + WORLDS_ARG, TIMEOUTS[job['family']], JOB_ENV)\n")
    B.EXPORT = r(B.EXPORT, "archive = EXPORT / ('gradpred_wiki_' + SESSION + '_results.tar.xz')\n",
                 "archive = EXPORT / ('gradpred_domain_rehearsal_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = r(B.EXPORT, "    part = EXPORT / f'gradpred_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                 "    part = EXPORT / f'gradpred_domain_rehearsal_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = r(B.EXPORT, "print('Gradient predictor session completed:', SESSION, RUN_ID)\n",
                 f"print('{COMPLETED} (test mode, not a result):', SESSION, RUN_ID)\n")
    for name in ('SETUP', 'GPU', 'INSTALL', 'DOWNLOAD', 'GATES', 'JOBS_STAGE', 'EXPORT'):
        text = getattr(B, name)
        if 'gradpred_wiki_' in text or 'run_gradpred_wiki_v01.py' in text or 'Gradient predictor session completed' in text:
            raise RuntimeError('A Wikipedia session name is left in stage ' + name)


def minutes_for(jobs):
    return round((sum(JOB_SECONDS[j['family']] for j in jobs if j['kind'] == 'emulate') + FIXED_SECONDS) / 60 / 5) * 5


def notebook_for(session, base_nb, jobs):
    domain = session.split('_', 1)[1]
    name = f'colab_gradpred_domain_rehearsal_{session}_v01.ipynb'
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code]['source'] = (f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source'])).splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    minutes = minutes_for(jobs)
    cells[0]['source'] = (
        f'# 站点域梯度预测演练（测试模式，不是正式结果）：{DOMAIN_NAMES[domain]}，2020 年演练世界 world_01，四个模型\n\n'
        '这是正式算预测之前的一次**演练**：用 2020 年的演练世界，把四个模型各完整仿真一个世界，'
        '只检验代码、显存和耗时。不训练任何模型。**产生的预测不评分，不进入任何分析**；运行名和导出名都带 rehearsal。\n\n'
        f'共 {len(jobs)} 个作业（3 个工程门槛，{n_runs} 个世界仿真）。预计约 {minutes} 分钟（估算；TiRex 一个世界约 19 分钟）。'
        'GPU 选 **A100**，点"全部运行"，授权 Drive。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；'
        '第 2 步若提示不是这两种：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n\n'
        '任何一步失败都会停在那里并保留记录；请不要重跑、改设置或删除记录，并保存报错。'
        f'只有出现 **{COMPLETED}** 才算完成。文件留在 Drive 上，不用下载。'
    ).splitlines(keepends=True)
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', '## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛'),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个世界仿真（演练；每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    if 'TPAMI LR pilot completed' not in ''.join(cells[-1]['source']):
        raise RuntimeError('Unexpected closing cell')
    cells[-1]['source'] = (f'只有出现 **{COMPLETED}** 才表示演练完成。结果留在 Drive 的 `runs/{RUN_PREFIX}{session}_…/` 里即可；'
                           '演练的预测不评分，不进入任何分析。').splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-domain-rehearsal-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = name
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    if 'gradpred_wiki_' in text or 'Gradient predictor session completed' in text or 'TPAMI LR pilot' in text:
        raise RuntimeError('Another session name is left in the notebook')
    return name, text.encode()


def note_text(manifest, minutes):
    names = sorted(manifest['notebooks'])
    return (
        '# 站点域梯度预测演练说明（v01）\n\n'
        '正式算预测之前的一次演练，只检验代码、显存和耗时。演练的预测不评分，不进入任何分析。\n\n'
        '## 准备\n\n'
        f'1. 把 `{DIST}/{ZIP_NAME}` 放到 Google Drive 的 `MyDrive/Pretraining_Exposure_Audit/`（文件名不要改）。'
        f'它的 SHA-256 是 `{manifest["zip_sha256"]}`，Notebook 会自动核对。\n'
        f'2. 在 Colab 打开 `{NOTEBOOK_DIR}/` 下的两个 Notebook：`{names[0]}` 和 `{names[1]}`。两个互不依赖，可以同时跑。\n\n'
        '## 运行\n\n'
        '1. 运行时类型选 GPU：**A100**。A100-SXM4-40GB 和 A100-SXM4-80GB 都可以。\n'
        '2. 点"全部运行"，按提示授权 Drive。\n'
        f'3. 每个约 {minutes} 分钟（估算）：安装与下载约 7 分钟，工程门槛约 3 分钟，然后四个模型各仿真一个世界，TiRex 约 19 分钟。\n\n'
        '## 完成的样子\n\n'
        f'最后一个代码单元打印出 `{COMPLETED} (test mode, not a result): check_… {RUN_PREFIX}check_…`。\n\n'
        '## 完成后\n\n'
        '文件留在 Drive 上，不用下载；之后只读每个作业的工程记录（是否通过、耗时、显存），不读预测。\n\n'
        '## 出错时\n\n'
        'Notebook 会停在出错的地方并保留记录。请不要重跑、改设置或删除 Drive 上的记录，并保存最后一段报错输出。'
        '同一个演练会话一旦开始跑作业，再次运行会被拒绝，这是有意的。\n')


def build():
    B1 = fresh_builder()
    import run_gradpred_domain_v01 as GD
    saved = GD.P.TEST_MODE
    GD.P.TEST_MODE = True                              # the job lists of the rehearsal worlds, as the runner's test mode lists them
    try:
        patch(B1, GD)
        B1.B.NOTEBOOK_NAME = 'gradpred_domain_rehearsal_template.ipynb'
        payload, nb_bytes, manifest, _ = B1.B.build()
        jobs = {s: GD.job_list(s, ROOT / WORLDS[s]) for s in sorted(WORLDS)}
    finally:
        GD.P.TEST_MODE = saved
    notebooks = dict(notebook_for(s, nb_bytes, jobs[s]) for s in sorted(WORLDS))
    minutes = {s: minutes_for(jobs[s]) for s in jobs}
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    wiki_builder=dict(module='scripts/build_gradpred_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_gradpred_wiki_colab_v01.py').read_bytes())),
                    builder_sha256=sha(Path(__file__).read_bytes()), notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=sorted(WORLDS),
                    rehearsal=dict(status=STATUS, worlds=WORLDS, worlds_manifest_sha256={s: manifest['files'][WORLDS[s] + '/manifest.json'] for s in WORLDS},
                                   run_prefix=RUN_PREFIX, runner_test_env=dict(TPAMI_PILOT_TEST='1'), jobs={s: [j['id'] for j in jobs[s]] for s in jobs},
                                   allowed_gpus=list(GD.ALLOWED_GPUS), estimated_minutes=minutes,
                                   design_status='the prediction design and the domain run design are drafts; nothing is frozen by this bundle'))
    return payload, manifest, notebooks, note_text(manifest, max(minutes.values()))


def main():
    payload, manifest, notebooks, note = build()
    dist, nbdir = ROOT / DIST, ROOT / NOTEBOOK_DIR
    dist.mkdir(exist_ok=True); nbdir.mkdir(parents=True, exist_ok=True)
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1, ensure_ascii=False) + '\n').encode()),
               (dist / NOTE_NAME, note.encode())] + [(nbdir / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks'], estimated_minutes=manifest['rehearsal']['estimated_minutes']), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
