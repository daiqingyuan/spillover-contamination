# Public copy (2026-12-23); the original, SHA-256 21b9812590ba317ec5edf1299c6f29bef6091e683e7b2f43df24c704bac45661, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the TPAMI main-grid Wikipedia bundle (one ZIP) and one Colab notebook per session; runs no model.

Starts from the reviewed pilot builder (scripts/build_tpami_lr_pilot_colab_v01.py: uv/CPython bootstrap, the two
isolated environments, pinned torch wheel and model files, gates, per-job Drive mirroring with read-back, export in
parts) and changes only what the main grid needs, each change an exact one-time text replacement: the runner is
run_tpami_main_wiki_v01.py with --session; the bundle holds the frozen Block-1, extension and batch-2 inputs; the GPU
must be an A100-SXM4-40GB; a new-family training job may finish with status 'nonfinite' and the session continues; a
session refuses to start when an earlier run of the same session started its jobs. Requires the frozen main design.
Usage (project root): python3 scripts/build_tpami_main_wiki_colab_v01.py
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B
import run_tpami_main_wiki_v01 as M

sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_tpami_main_wiki_v01.zip'
MANIFEST_NAME = 'tpami_main_wiki_bundle_manifest_v01.json'
NOTEBOOK_START = 20
TRAIN_SECONDS = dict(chronos2=245, timesfm25=31, moirai2=13, tirex=247)  # mean job seconds of one training in run 18 (A100)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one occurrence of: {old[:70]!r}')
    return text.replace(old, new)


def patch_common():
    B.ZIP_NAME = ZIP_NAME
    B.FILES = ['protocol/tpami_main_wiki_design_v01.json', 'protocol/wiki_batch2_design_v01.json', 'protocol/wiki_batch2_freeze_record_v01.json',
               'scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py',
               'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py']
    B.DATA_DIRS = ['data/controlled/real_exposure_v01', 'data/controlled/wiki_block1_extension_v01', 'data/controlled/wiki_batch2_v01']
    B.ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB',)
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_lr_pilot_v01_'\n", "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n")
    B.SETUP = replace_once(B.SETUP, "    raise RuntimeError('A previous pilot run already started its jobs; do not rerun: ' + ', '.join(previous))\n",
                           "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))\n")
    B.GPU = replace_once(B.GPU, "raise RuntimeError('Allocate an A100 (SXM4 40GB or 80GB); got ' + GPU_NAME)",
                         "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '\n"
                         "                                              'reconnect and run again. Got ' + GPU_NAME)")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_tpami_main_wiki_v01.py'\n")
    B.GATES = replace_once(B.GATES, "JOBS = json.loads(subprocess.run([str(PY['newfam']), str(RUNNER), '--list'],",
                           "JOBS = json.loads(subprocess.run([str(PY['newfam']), str(RUNNER), '--session', SESSION, '--list'],")
    B.GATES = replace_once(B.GATES, "    supervise(job['id'], [str(PY['newfam']), str(RUNNER), '--job', job['id'], '--out', str(OUT)], 1800, JOB_ENV)\n",
                           "    supervise(job['id'], [str(PY['newfam']), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], 1800, JOB_ENV)\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_pilot_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_main_chronos2_gate_' + RUN_ID)\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "    supervise(job['id'], [str(py), str(RUNNER), '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n",
                                "    supervise(job['id'], [str(py), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n")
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
        "write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, session=SESSION, nonfinite_jobs=NONFINITE,\n"
        "                                                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n"
        "print('non-finite training jobs recorded:', len(NONFINITE))\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / 'tpami_lr_pilot_results.tar.xz'\n", "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_lr_pilot_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI LR pilot completed:', RUN_ID)\n", "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n")


def notebook_for(session, index, base_nb):
    family, worlds = M.sessions()[session]
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    src = ''.join(cells[first_code]['source'])
    cells[first_code]['source'] = (f"SESSION = {session!r}\n" + src).splitlines(keepends=True)
    jobs = M.job_list(session)
    n_train = sum(j['kind'] == 'train' for j in jobs)
    hours = (n_train * TRAIN_SECONDS[family] + len(worlds) * 20 + 420) / 3600
    estimate = f'预计约 {max(0.5, round(hours * 2) / 2):g} 小时（按 18 号试跑每次训练约 {TRAIN_SECONDS[family]} 秒估算，含安装下载约 7 分钟）。'
    intro = (f'# {index} TPAMI 主网格：Wikipedia，{family}，{"旧世界 world_01..08" if worlds == M.OLD else "新世界 world_09..16"}\n\n'
             f'本会话训练并评价 {family} 在 {len(worlds)} 个世界上的全部政策，共 {len(jobs)} 个作业（含底座评价与一次重复）。{estimate}'
             'GPU 选 **A100**，点"全部运行"，授权 Drive。第 2 步若提示不是 A100-SXM4-40GB：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n\n'
             '某个作业显示 nonfinite 属于正常记录；其他任何失败都会停在那里并保留记录，请不要重跑、改种子或删除记录，并保存报错。'
             '只有出现 **TPAMI main grid session completed** 才算完成。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    gate_heading = '## 5. 工程门槛：Chronos-2 两步门槛' if family == 'chronos2' else f'## 5. 工程门槛：{family} GPU 自检 + Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个作业（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells[-1]
    last['source'] = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/',
                                  f'runs/tpami_main_wiki_{session}_…/export/').replace('TPAMI LR pilot completed', 'TPAMI main grid session completed').splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'tpami-main-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = f'{index}_colab_tpami_main_wiki_{session}_v01.ipynb'
    return (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def main():
    d = M.design()
    if M.DESIGN_SHA is None or not d['status'].startswith('frozen'):
        raise RuntimeError('Freeze protocol/tpami_main_wiki_design_v01.json and pin its SHA-256 in the runner first')
    patch_common()
    B.NOTEBOOK_NAME = 'tpami_main_wiki_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    runnable = [s for s in M.sessions() if d['learning_rates'][M.sessions()[s][0]] is not None]   # design: a family without a frozen rate is not run
    sessions = sorted(runnable, key=lambda s: (('chronos2', 'timesfm25', 'moirai2', 'tirex').index(M.sessions()[s][0]), s.endswith('new')))
    notebooks = {}
    for k, s in enumerate(sessions):
        name = f'{NOTEBOOK_START + k}_colab_tpami_main_wiki_{s}_v01.ipynb'
        notebooks[name] = notebook_for(s, NOTEBOOK_START + k, nb_bytes)
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=M.DESIGN_SHA, notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=sessions,
                    sessions_not_built=sorted(set(M.sessions()) - set(sessions)))
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks']), indent=1))


if __name__ == '__main__':
    main()
