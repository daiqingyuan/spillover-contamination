# Public copy (2026-12-23); the original, SHA-256 e5cd76fa0cceb9472ff348d0115aaeaefd6ad885f5421845518ea654f16769e2, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the TPAMI station-domain REHEARSAL bundle (one ZIP) and its single Colab notebook; test only, runs no model.

The domain-run design (dry_run) exercises the builder, runner and verifier on the 2020 rehearsal worlds before the freeze.
This script builds that rehearsal with the domain builder's own functions (scripts/build_tpami_domain_colab_v01.py:
patch_domain, notebook_for, replace_once, on the main-grid and pilot builders), reloaded first and otherwise unchanged,
and then makes exact one-time text replacements for the rehearsal only:
  - one session, moirai2_ghcn_a, on the GHCN rehearsal worlds data/domains_rehearsal_v01/ghcn_2020_worlds; the bundle
    holds them at that path and the notebook passes them to the runner with --worlds, which the runner accepts only in
    its test mode, so the runner itself is unchanged;
  - every runner call (job list, adapter gate, jobs) in the runner's test mode: TPAMI_PILOT_TEST=1,
    TPAMI_PILOT_TEST_STEPS=2, TPAMI_PILOT_TEST_BATCH=8 (the runner's default batch) on the GPU; the moirai2 adapter gate
    and the Chronos-2 two-update gate run as in every session (the test mode does not change them);
  - every run, export, gate and notebook name contains 'rehearsal' (run prefix tpami_domain_rehearsal_<session>_), and
    the completion line reads 'TPAMI domain rehearsal completed'.
Outputs: dist_rehearsal/pretraining_exposure_tpami_domain_rehearsal_v01.zip, its manifest
dist_rehearsal/tpami_domain_rehearsal_bundle_manifest_v01.json, the note dist_rehearsal/REHEARSAL_SESSION_NOTE_v01.md and
notebooks/rehearsal/colab_tpami_domain_rehearsal_moirai2_ghcn_a_v01.ipynb. Nothing from the rehearsal enters any analysis;
the verifier checks its export only in its test mode (scripts/verify_tpami_domain_session_v01.py, TPAMI_PILOT_TEST=1).
Usage (project root): python3 scripts/build_tpami_domain_colab_rehearsal_v01.py
"""
from pathlib import Path
import hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

SESSION = 'moirai2_ghcn_a'
WORLDS = 'data/domains_rehearsal_v01/ghcn_2020_worlds'
DIST = 'dist_rehearsal'
ZIP_NAME = 'pretraining_exposure_tpami_domain_rehearsal_v01.zip'
MANIFEST_NAME = 'tpami_domain_rehearsal_bundle_manifest_v01.json'
NOTE_NAME = 'REHEARSAL_SESSION_NOTE_v01.md'
NOTEBOOK_DIR = 'notebooks/rehearsal'
NOTEBOOK_NAME = f'colab_tpami_domain_rehearsal_{SESSION}_v01.ipynb'
RUN_PREFIX = 'tpami_domain_rehearsal_'
STATUS = 'test_mode_rehearsal_not_a_result'
TEST_ENV = dict(TPAMI_PILOT_TEST='1', TPAMI_PILOT_TEST_STEPS='2', TPAMI_PILOT_TEST_BATCH='8')
JOB_SECONDS = 10      # estimate per test-mode job on the A100: process start, model load and evaluation dominate 2 steps
FIXED_SECONDS = 600   # installation and model download (about 7 minutes, as the formal notebooks), the two gates, export
COMPLETED = 'TPAMI domain rehearsal completed'
sha = lambda b: hashlib.sha256(b).hexdigest()


def fresh_builders():
    """The pilot, main-grid and domain builders freshly loaded: their stage texts are patched in place once per load
    (as in scripts/test_build_tpami_domain_colab_v01.py), so a formal build in the same process is not affected."""
    import build_tpami_lr_pilot_colab_v01, build_tpami_main_wiki_colab_v01, build_tpami_domain_colab_v01
    importlib.reload(build_tpami_lr_pilot_colab_v01)
    importlib.reload(build_tpami_main_wiki_colab_v01)
    return importlib.reload(build_tpami_domain_colab_v01)


def patch_rehearsal(D):
    """The rehearsal changes on top of D.patch_domain, each an exact one-time replacement."""
    B, r = D.B, D.replace_once
    B.ZIP_NAME = ZIP_NAME
    B.SETUP = r(B.SETUP, "RUN_PREFIX = 'tpami_domain_' + SESSION + '_'\n", f"RUN_PREFIX = '{RUN_PREFIX}' + SESSION + '_'\n")
    B.DOWNLOAD = r(B.DOWNLOAD, "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')\n",
                   "JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', "
                   + ', '.join(f"{k}='{v}'" for k, v in TEST_ENV.items()) + ")  # rehearsal: the runner's test mode\n")
    B.GATES = r(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_domain_v01.py'\n",
                "RUNNER = PROJECT / 'scripts/run_tpami_domain_v01.py'\n"
                f"WORLDS_ARG = ['--worlds', str(PROJECT / '{WORLDS}')]  # rehearsal worlds: accepted in the runner's test mode only\n")
    B.GATES = r(B.GATES, "'--session', SESSION, '--list'],", "'--session', SESSION, '--list'] + WORLDS_ARG,")
    B.GATES = r(B.GATES, "'--out', str(OUT)], 1800, JOB_ENV)\n", "'--out', str(OUT)] + WORLDS_ARG, 1800, JOB_ENV)\n")
    B.GATES = r(B.GATES, "('tpami_domain_chronos2_gate_' + RUN_ID)", "('tpami_domain_rehearsal_chronos2_gate_' + RUN_ID)")
    B.JOBS_STAGE = r(B.JOBS_STAGE, "'--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n",
                     "'--out', str(OUT)] + WORLDS_ARG, TIMEOUTS[job['family']], JOB_ENV)\n")
    B.EXPORT = r(B.EXPORT, "archive = EXPORT / ('tpami_domain_' + SESSION + '_results.tar.xz')\n",
                 "archive = EXPORT / ('tpami_domain_rehearsal_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = r(B.EXPORT, "    part = EXPORT / f'tpami_domain_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                 "    part = EXPORT / f'tpami_domain_rehearsal_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = r(B.EXPORT, "print('TPAMI domain session completed:', SESSION, RUN_ID)\n",
                 f"print('{COMPLETED} (test mode, not a result):', SESSION, RUN_ID)\n")
    for name in ('SETUP', 'GPU', 'INSTALL', 'DOWNLOAD', 'GATES', 'JOBS_STAGE', 'EXPORT'):
        text = getattr(B, name)
        if "'tpami_domain_' + SESSION" in text or "f'tpami_domain_{SESSION}" in text or 'TPAMI domain session completed' in text:
            raise RuntimeError('A formal session name is left in stage ' + name)


def minutes_for(n_runs):
    return round((n_runs * JOB_SECONDS + FIXED_SECONDS) / 60 / 5) * 5


def rehearsal_notebook(D, d, nb_bytes, n_runs):
    """D.notebook_for for the session on the rehearsal worlds, then the rehearsal texts: the introduction, the job
    heading, the closing cell, cell ids and the notebook name."""
    nb = json.loads(D.notebook_for(SESSION, 0, nb_bytes, d))
    cells = nb['cells']
    minutes = minutes_for(n_runs)
    cells[0]['source'] = (
        f'# TPAMI 新领域彩排（测试模式，不是正式结果）：GHCN 2020 彩排世界，moirai2，world_01..world_08\n\n'
        f'这是正式运行之前的一次**彩排测试**：用 2020 年的 GHCN 彩排世界，在运行器的测试模式下（每次训练只做 2 步），'
        f'把一个完整会话从头走一遍——核验源码包、安装环境、下载并核验模型、moirai2 GPU 自检与 Chronos-2 两步门槛、'
        f'全部 {n_runs} 个作业、每个作业回存 Drive、最后打包导出。它只检验流程与工程环节，**产生的任何数字都不进入任何分析**；'
        '所有运行名、导出名都带 rehearsal，不会和正式会话混淆。\n\n'
        f'GPU 选 **A100**，点"全部运行"，授权 Drive。预计约 {minutes} 分钟（安装与下载约 7 分钟，{n_runs} 个作业每个约 {JOB_SECONDS} 秒）。'
        'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；第 2 步若提示是别的型号：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n\n'
        '某个作业显示 nonfinite 属于正常记录；其他任何失败都会停在那里并保留记录，请不要重跑、改设置或删除记录，'
        '并保存报错（最后一段输出）。只有出现 **TPAMI domain rehearsal completed** 才算完成；完成后，导出的文件在 Drive 上 '
        f'`MyDrive/Pretraining_Exposure_Audit/runs/{RUN_PREFIX}{SESSION}_…/export/` 这个文件夹里，留在 Drive 上即可。'
    ).splitlines(keepends=True)
    old = f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）'
    hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
    if len(hits) != 1:
        raise RuntimeError('Expected exactly one heading: ' + old)
    hits[0]['source'] = [f'## 6. 运行全部 {n_runs} 个作业（测试模式，每次训练 2 步；每完成一个就回存 Drive）']
    if 'TPAMI domain session completed' not in ''.join(cells[-1]['source']):
        raise RuntimeError('Unexpected closing cell')
    cells[-1]['source'] = (f'只有出现 **{COMPLETED}** 才表示彩排完成。导出的文件在 Drive 上 `runs/{RUN_PREFIX}{SESSION}_…/export/` '
                           '文件夹里；彩排结果不进入任何分析。').splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'tpami-domain-rehearsal-{SESSION}-{i:02d}'
    nb['metadata']['colab']['name'] = NOTEBOOK_NAME
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    if f"'tpami_domain_' + SESSION" in text or 'TPAMI domain session completed' in text:
        raise RuntimeError('A formal session name is left in the notebook')
    return text.encode()


def note_text(manifest, n_runs):
    minutes = minutes_for(n_runs)
    return (
        '# TPAMI 新领域彩排会话说明（v01）\n\n'
        '这是正式运行之前的一次彩排测试，只检验 Colab 流程与工程环节，结果不进入任何分析。\n\n'
        '## 准备\n\n'
        f'1. 把 `{ZIP_NAME}` 放到 Google Drive 的 `MyDrive/Pretraining_Exposure_Audit/`（和正式源码包同一个文件夹，文件名不要改）。'
        f'它的 SHA-256 是 `{manifest["zip_sha256"]}`，Notebook 会自动核对。\n'
        f'2. 在 Colab 打开 `{NOTEBOOK_DIR}/{NOTEBOOK_NAME}`。\n\n'
        '## 运行\n\n'
        '1. 运行时类型选 GPU：**A100**（A100-SXM4-40GB 和 A100-SXM4-80GB 都可以；第 2 步若提示是别的型号，运行时 → 断开连接并删除运行时，重新连接后再运行全部）。\n'
        '2. 点"全部运行"，按提示授权 Drive。\n'
        f'3. 预计约 {minutes} 分钟：安装与下载约 7 分钟，然后是 moirai2 GPU 自检和 Chronos-2 两步门槛，再跑 {n_runs} 个作业'
        f'（测试模式，每次训练 2 步，每个约 {JOB_SECONDS} 秒），最后打包导出。\n\n'
        '## 完成的样子\n\n'
        f'最后一个代码单元打印出 `{COMPLETED} (test mode, not a result): {SESSION} {RUN_PREFIX}{SESSION}_…`。'
        '之前每个作业会打印一行 `[序号] 作业名 passed`；某个作业显示 nonfinite 也属于正常记录。\n\n'
        '## 导出位置\n\n'
        f'完成后，导出文件夹在 Drive 上的完整路径：`MyDrive/Pretraining_Exposure_Audit/runs/{RUN_PREFIX}{SESSION}_<时间>/export/`'
        '（里面是 export_index.json 和若干 .part 文件，留在 Drive 上即可，不用下载）。\n\n'
        '## 出错时\n\n'
        'Notebook 会停在出错的地方并保留记录。请不要重跑、改设置或删除 Drive 上的记录，并保存最后一段报错输出。'
        '同一个彩排会话一旦开始跑作业，再次运行会被拒绝，这是有意的。\n'
    )


def build(d=None):
    """The rehearsal bundle, manifest, notebook and note, in memory."""
    D = fresh_builders()
    M, B, MB = D.M, D.B, D.MB
    d = json.loads(json.dumps(d or M.design()))
    d['domains']['ghcn']['worlds'] = WORLDS
    d['input_pins']['ghcn'] = None                      # rehearsal worlds: never pinned
    files = [f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')]   # no freeze before the formal worlds
    saved = M.P.TEST_MODE
    M.P.TEST_MODE = True                                # the job list of the rehearsal worlds, as the runner's test mode lists it
    try:
        D.patch_domain([WORLDS], files)
        patch_rehearsal(D)
        B.NOTEBOOK_NAME = 'tpami_domain_rehearsal_template.ipynb'
        payload, nb_bytes, manifest, _ = B.build()
        jobs = M.job_list(SESSION, d)
        n_runs = sum(j['kind'] != 'gate' for j in jobs)
        notebook = rehearsal_notebook(D, d, nb_bytes, n_runs)
    finally:
        M.P.TEST_MODE = saved
    manifest.update(template_builder=dict(module='scripts/build_tpami_main_wiki_colab_v01.py', sha256=sha((ROOT / 'scripts/build_tpami_main_wiki_colab_v01.py').read_bytes()),
                                          pilot_builder_sha256=manifest.pop('builder_sha256')),
                    domain_builder=dict(module='scripts/build_tpami_domain_colab_v01.py', sha256=sha((ROOT / 'scripts/build_tpami_domain_colab_v01.py').read_bytes())),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=M.DESIGN_SHA, notebook=NOTEBOOK_NAME,
                    notebook_sha256=sha(notebook), notebooks={NOTEBOOK_NAME: sha(notebook)}, sessions=[SESSION],
                    rehearsal=dict(status=STATUS, worlds=WORLDS, worlds_manifest_sha256=manifest['files'][WORLDS + '/manifest.json'],
                                   run_prefix=RUN_PREFIX + SESSION + '_', runner_test_env=TEST_ENV, jobs=len(jobs), runs=n_runs,
                                   estimated_minutes=minutes_for(n_runs)))
    return payload, manifest, notebook, note_text(manifest, n_runs)


def main():
    payload, manifest, notebook, note = build()
    dist, nbdir = ROOT / DIST, ROOT / NOTEBOOK_DIR
    dist.mkdir(exist_ok=True); nbdir.mkdir(parents=True, exist_ok=True)
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1, ensure_ascii=False) + '\n').encode()),
               (dist / NOTE_NAME, note.encode()), (nbdir / NOTEBOOK_NAME, notebook)]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebook=NOTEBOOK_NAME, notebook_sha256=manifest['notebook_sha256'], runs=manifest['rehearsal']['runs'],
                          estimated_minutes=manifest['rehearsal']['estimated_minutes']), indent=1))


if __name__ == '__main__':
    main()
