# Public copy (2026-12-23); the original, SHA-256 ff92c5a5557f545c00f6f0b3e05f5bd94fae854f50e079d3ce3137ecd075a317, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Build the gradient-predictor bundle (one ZIP) and one Colab notebook per session (gate G0); runs no model.

Starts from the reviewed pilot builder (scripts/build_tpami_lr_pilot_colab_v01.py: uv/CPython bootstrap, the two
isolated environments, pinned torch wheel and model files, gates, per-job Drive mirroring with read-back, export in
parts), in the same way as the main-grid builder (scripts/build_tpami_main_wiki_colab_v01.py). Every change is an exact
one-time text replacement: the runner is run_gradpred_wiki_v01.py with --session; the bundle holds the frozen design,
the emulation code and the frozen Wikipedia inputs of the main grid; the GPU must be an A100-SXM4-40GB; a session
refuses to start when an earlier run of the same session started its jobs. Requires the frozen design and its freeze
record. Usage (project root): python3 scripts/build_gradpred_wiki_colab_v01.py
"""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_lr_pilot_colab_v01 as B
import run_gradpred_wiki_v01 as R

sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_NAME = 'pretraining_exposure_gradpred_wiki_v01.zip'
MANIFEST_NAME = 'gradpred_wiki_bundle_manifest_v01.json'
INSTRUCTIONS_NAME = 'START_HERE_GRADPRED_WIKI_v01.txt'
NOTEBOOKS = dict(fast3='28_colab_gradpred_wiki_fast3_v01.ipynb', tirex='29_colab_gradpred_wiki_tirex_v01.ipynb')
TIMEOUTS = dict(chronos2=2400, timesfm25=2400, moirai2=1500, tirex=3600)
# Rough seconds per world on an A100, from the main-grid job records (step and forecast times) and the number of
# gradient evaluations of the emulation; Chronos-2 is a guess (its training jobs timed the audited trainer).
WORLD_SECONDS = dict(moirai2=30, timesfm25=180, chronos2=240, tirex=700)
SETUP_SECONDS = 900


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Expected exactly one occurrence of: {old[:70]!r}')
    return text.replace(old, new)


def patch_common():
    B.ZIP_NAME = ZIP_NAME
    B.FILES = ['protocol/gradpred_wiki_design_v01.json', 'protocol/gradpred_wiki_freeze_record_v01.json', 'protocol/tpami_main_wiki_design_v01.json',
               'scripts/run_gradpred_wiki_v01.py', 'scripts/gradpred_core_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
               'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py',
               'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py']
    B.DATA_DIRS = ['data/controlled/real_exposure_v01', 'data/controlled/wiki_block1_extension_v01', 'data/controlled/wiki_batch2_v01']
    B.ALLOWED_GPUS = (R.REQUIRED_GPU,)
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_lr_pilot_v01_'\n", "RUN_PREFIX = 'gradpred_wiki_' + SESSION + '_'\n")
    B.SETUP = replace_once(B.SETUP, "    raise RuntimeError('A previous pilot run already started its jobs; do not rerun: ' + ', '.join(previous))\n",
                           "    raise RuntimeError('A previous run of this session already started its jobs; do not rerun: ' + ', '.join(previous))\n")
    B.GPU = replace_once(B.GPU, "raise RuntimeError('Allocate an A100 (SXM4 40GB or 80GB); got ' + GPU_NAME)",
                         "raise RuntimeError('An A100-SXM4-40GB is required. Disconnect and delete this runtime, '\n"
                         "                                              'reconnect and run again. Got ' + GPU_NAME)")
    B.GATES = replace_once(B.GATES, "RUNNER = PROJECT / 'scripts/run_tpami_lr_pilot_v01.py'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_wiki_v01.py'\n")
    B.GATES = replace_once(B.GATES, "JOBS = json.loads(subprocess.run([str(PY['newfam']), str(RUNNER), '--list'],",
                           "JOBS = json.loads(subprocess.run([str(PY['newfam']), str(RUNNER), '--session', SESSION, '--list'],")
    B.GATES = replace_once(B.GATES, "    supervise(job['id'], [str(PY['newfam']), str(RUNNER), '--job', job['id'], '--out', str(OUT)], 1800, JOB_ENV)\n",
                           "    supervise(job['id'], [str(PY['newfam']), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], 1800, JOB_ENV)\n")
    B.GATES = replace_once(B.GATES, "gate_dir = PROJECT / 'evidence/controlled_startup' / ('tpami_pilot_chronos2_gate_' + RUN_ID)\n",
                           "gate_dir = PROJECT / 'evidence/controlled_startup' / ('gradpred_chronos2_gate_' + RUN_ID)\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "TIMEOUTS = dict(chronos2=1800, timesfm25=1500, moirai2=1500, tirex=2400)\n", f"TIMEOUTS = {TIMEOUTS!r}\n")
    B.JOBS_STAGE = replace_once(B.JOBS_STAGE, "    supervise(job['id'], [str(py), str(RUNNER), '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n",
                                "    supervise(job['id'], [str(py), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], TIMEOUTS[job['family']], JOB_ENV)\n")
    B.JOBS_STAGE = replace_once(
        B.JOBS_STAGE,
        "write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n",
        "write_json(EVIDENCE / 'jobs_completed.json', dict(count=i, session=SESSION,\n"
        "                                                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n")
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / 'tpami_lr_pilot_results.tar.xz'\n", "archive = EXPORT / ('gradpred_wiki_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_lr_pilot_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'gradpred_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI LR pilot completed:', RUN_ID)\n", "print('Gradient predictor session completed:', SESSION, RUN_ID)\n")


def estimate(session):
    seconds = SETUP_SECONDS + sum(WORLD_SECONDS[f] for f in R.SESSIONS[session]) * len(R.WORLDS)
    return max(0.5, round(seconds / 3600 * 2) / 2)


def notebook_for(session, base_nb):
    name = NOTEBOOKS[session]
    index = name.split('_')[0]
    families = R.SESSIONS[session]
    jobs = R.job_list(session)
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code]['source'] = (f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source'])).splitlines(keepends=True)
    n_runs = sum(j['kind'] != 'gate' for j in jobs)
    intro = (f'# {index} 梯度预测器检验（G0）：Wikipedia，{"、".join(families)}\n\n'
             f'本会话不训练任何模型：只在底座模型上取梯度，把冻结的训练配方在这些梯度上重放，得到仿真模型并保存它们的预测。'
             f'共 {len(jobs)} 个作业（{len(jobs) - n_runs} 个工程门槛，{n_runs} 个世界仿真）。预计约 {estimate(session):g} 小时（估算，可能有出入）。'
             'GPU 选 **A100**，点"全部运行"，授权 Drive。第 2 步若提示不是 A100-SXM4-40GB：运行时 → 断开连接并删除运行时，重新连接后再运行全部。\n\n'
             '任何一步失败都会停在那里并保留记录；请不要重跑、改设置或删除记录，并保存报错。'
             '只有出现 **Gradient predictor session completed** 才算完成。')
    cells[0]['source'] = intro.splitlines(keepends=True)
    gate_names = [f for f in families if f != 'chronos2']
    gate_heading = '## 5. 工程门槛：' + ('、'.join(gate_names) + ' GPU 自检 + ' if gate_names else '') + 'Chronos-2 两步门槛'
    for old, new in (('## 5. 工程门槛：三个新模型 GPU 自检 + Chronos-2 两步门槛', gate_heading),
                     ('## 6. 运行全部 53 个作业（每完成一个就回存 Drive）', f'## 6. 运行全部 {n_runs} 个世界仿真（每完成一个就回存 Drive）')):
        hits = [c for c in cells if c['cell_type'] == 'markdown' and ''.join(c['source']) == old]
        if len(hits) != 1:
            raise RuntimeError('Expected exactly one heading: ' + old)
        hits[0]['source'] = [new]
    last = cells[-1]
    text = replace_once(''.join(last['source']), 'runs/tpami_lr_pilot_v01_…/export/', f'runs/gradpred_wiki_{session}_…/export/')
    last['source'] = replace_once(text, 'TPAMI LR pilot completed', 'Gradient predictor session completed').splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'gradpred-{session}-{i:02d}'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def main():
    d = R.design()
    freeze = ROOT / 'protocol/gradpred_wiki_freeze_record_v01.json'
    if R.DESIGN_SHA is None or not d['status'].startswith('frozen') or not freeze.is_file():
        raise RuntimeError('Freeze protocol/gradpred_wiki_design_v01.json and write its freeze record first')
    if json.loads(freeze.read_text())['design_sha256'] != R.DESIGN_SHA:
        raise RuntimeError('Freeze record belongs to another design')
    patch_common()
    B.NOTEBOOK_NAME = 'gradpred_wiki_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = dict(notebook_for(s, nb_bytes) for s in R.SESSIONS)
    manifest.update(template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=R.DESIGN_SHA, notebook=None, notebook_sha256=None,
                    notebooks={n: sha(b) for n, b in notebooks.items()}, sessions=list(R.SESSIONS),
                    estimated_hours={s: estimate(s) for s in R.SESSIONS})
    instructions = ('梯度预测器检验 G0（28、29 号）\n'
                    f'1. 把 {ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。\n'
                    f'2. 在 Colab 依次打开 {NOTEBOOKS["fast3"]}（约 {estimate("fast3"):g} 小时）和 {NOTEBOOKS["tirex"]}（约 {estimate("tirex"):g} 小时），'
                    'GPU 选 A100，运行全部，授权 Drive。两个会话互不依赖，可以先后跑，也可以同时跑。时间是估算。\n'
                    '3. 第 2 步若提示不是 A100-SXM4-40GB：断开并删除运行时，重新连接后再运行全部。\n'
                    '4. 出现 "Gradient predictor session completed" 才算完成。失败时保留报错与目录，不要重跑或改设置。'
                    '完成后从 Drive 取回 export/ 里的文件，做本地核验和分析。\n')
    dist = ROOT / 'dist'; dist.mkdir(exist_ok=True)
    outputs = [(dist / ZIP_NAME, payload), (dist / MANIFEST_NAME, (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / INSTRUCTIONS_NAME, instructions.encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
        path.write_bytes(data)
    print(json.dumps(dict(zip=ZIP_NAME, zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=manifest['notebooks'], estimated_hours=manifest['estimated_hours']), indent=1))


if __name__ == '__main__':
    main()
