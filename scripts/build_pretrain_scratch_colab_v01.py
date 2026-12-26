# Public copy (2026-12-23); the original, SHA-256 c08cf5c30f9952870ffd270da2a354a1db8579f49cfd144de55e74595cf5d16b, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Bundle and Colab notebooks of the from-scratch pretraining control (draft); runs no model.

Starts from the reviewed notebook template (scripts/build_tpami_lr_pilot_colab_v01.py with the common replacements of the
main-grid builder) and changes only what this study needs: one training environment; the corpus files are downloaded from the
pinned revision and checked against the corpus plan; the gates and jobs are those of scripts/run_pretrain_scratch_v01.py; the
runtime is released after the export or after a failed cell (the cells of the exposure-intensity builder); jobs of one round run
side by side, each in its own process; when one fails the others of the round are stopped; the records, and the per-step arrays of
the jobs, are copied to Drive after every round.
Stages: rehearsal, rehearsal2, rehearsal3 (before the freeze, not evidence); pilot_r10, pilot_r100, pilot_r1000 (one bundle each; a
bundle is built only when every pilot with fewer repeats was decided as not passed); confirmatory (needs the pilot choice). The
formal stages need the frozen files to equal the freeze record, and the record of the registration of the freeze.
Usage (project root): python3 scripts/build_pretrain_scratch_colab_v01.py STAGE
"""
from pathlib import Path
import ast, hashlib, importlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_intensity_wiki_colab_v01 as IB
import build_tpami_lr_pilot_colab_v01 as B
import build_tpami_main_wiki_colab_v01 as MB
import run_pretrain_scratch_v01 as R

sha = lambda b: hashlib.sha256(b).hexdigest()
replace_once = MB.replace_once
STAGES = dict(rehearsal=dict(first=110, sessions=('rehearsal',)), rehearsal2=dict(first=118, sessions=('rehearsal2',)), rehearsal3=dict(first=119, sessions=('rehearsal3',)),
              pilot_r10=dict(first=112, sessions=('pilot_r10',)), pilot_r100=dict(first=113, sessions=('pilot_r100',)), pilot_r1000=dict(first=114, sessions=('pilot_r1000',)),
              confirmatory=dict(first=115, sessions=('confirm_a', 'confirm_b', 'confirm_c')))
SCRIPTS = ['scripts/run_pretrain_scratch_v01.py', 'scripts/pretrain_scratch_job_v01.py', 'scripts/pretrain_scratch_data_v01.py', 'scripts/pretrain_scratch_v01.py']
REHEARSALS = ('rehearsal', 'rehearsal2', 'rehearsal3')

DOWNLOAD = r'''CORPUS = __CORPUS__
CORPUS_DIR = LOCAL / 'corpus'
DOWNLOAD_CODE = r"""import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
spec, target, out = json.loads(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''): h.update(block)
    return h.hexdigest()
record = {}
for f in spec['files']:
    p = Path(hf_hub_download(spec['repository'], f['path'], repo_type='dataset', revision=spec['revision'], token=False, local_dir=str(target))).resolve()
    got = dict(bytes=p.stat().st_size, sha256=sha(p))
    record[f['path']] = got
    if got['bytes'] != f['bytes'] or got['sha256'] != f['sha256'] or p != (target / f['path']).resolve():
        out.write_text(json.dumps(record, indent=1)); raise SystemExit('Corpus file differs from the plan: ' + f['path'])
out.write_text(json.dumps(dict(repository=spec['repository'], revision=spec['revision'], files=record), indent=1) + '\n'); print('verified', len(record), 'corpus files')
"""
supervise('04_download_corpus', [str(PY['chronos']), '-I', '-c', DOWNLOAD_CODE, json.dumps(CORPUS), str(CORPUS_DIR), str(EVIDENCE / 'corpus_files.json')], 3600, ENV)
JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', SCRATCH_CORPUS_DIR=str(CORPUS_DIR), SCRATCH_GPU_NAME=GPU_NAME__MODE__)
mirror()
'''

GATES = r'''RUNNER = PROJECT / 'scripts/run_pretrain_scratch_v01.py'
JOBS = json.loads(subprocess.run([str(PY['chronos']), str(RUNNER), '--session', SESSION, '--list'], capture_output=True, text=True, check=True,
                                 timeout=120, env=JOB_ENV).stdout)
write_json(EVIDENCE / 'job_list.json', JOBS)
for job in [j for j in JOBS if j['kind'] == 'gate']:
    py = sys.executable if job['gate'] == 'corpus' else str(PY['chronos'])     # the corpus files are read with the host Python (pyarrow)
    supervise(job['id'], [py, str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], 3600, JOB_ENV)
    r = json.loads((OUT / 'jobs' / job['id'] / 'result.json').read_text())
    if r['status'] != 'passed' or r.get('gate_passed') is not True or (job['gate'] != 'corpus' and r['environment']['gpu'] != GPU_NAME):
        mirror(); raise RuntimeError('Gate did not pass: ' + job['id'])
print('gates passed on', GPU_NAME); mirror()
'''

JOBS_STAGE = r'''(LOCAL / 'SCIENCE_STARTED').write_text(RUN_ID + '\n'); shutil.copyfile(LOCAL / 'SCIENCE_STARTED', DRIVE_RUN / 'SCIENCE_STARTED')
RUN_JOBS = [j for j in JOBS if j['kind'] != 'gate']
# jobs with the same `round` run side by side on the GPU, each in its own process; a list without rounds runs one job at a time
ROUNDS = ([[j for j in RUN_JOBS if j['round'] == k] for k in sorted({j['round'] for j in RUN_JOBS})] if all('round' in j for j in RUN_JOBS)
          else [[j] for j in RUN_JOBS])
ROUND_LOG, BIG_FILES = [], {}
def gpu_now():
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        return [float(x) for x in q.stdout.strip().split(',')]
    except Exception:
        return None
def run_round(number, jobs, timeout):
    t0 = time.monotonic(); live = []
    for job in jobs:
        f = open(EVIDENCE / 'logs' / (job['id'] + '.log'), 'w')
        p = subprocess.Popen([str(PY['chronos']), str(RUNNER), '--session', SESSION, '--job', job['id'], '--out', str(OUT)], stdout=f, stderr=subprocess.STDOUT, env=JOB_ENV)
        live.append(dict(job=job, file=f, process=p, rc=None, seconds=None))
    samples, due = [], time.monotonic() + 20
    while any(x['rc'] is None for x in live):
        time.sleep(1)
        for x in live:
            if x['rc'] is None:
                rc = x['process'].poll()
                if rc is None and time.monotonic() - t0 > timeout:
                    x['process'].kill(); x['process'].wait(); rc = 'timeout'
                if rc is not None:
                    x['file'].close(); x['rc'], x['seconds'] = rc, round(time.monotonic() - t0, 1)
        if any(x['rc'] not in (None, 0) for x in live):                          # a job failed: the other jobs of the round are stopped
            for x in live:
                if x['rc'] is None:
                    x['process'].kill(); x['process'].wait(); x['file'].close(); x['rc'], x['seconds'] = 'stopped', round(time.monotonic() - t0, 1)
        if time.monotonic() >= due and all(x['rc'] is None for x in live):      # sampled only while every job of the round is running
            due = time.monotonic() + 20; s = gpu_now()
            if s: samples.append(s)
    for x in live:
        STAGES.append(dict(stage=x['job']['id'], returncode=x['rc'], seconds=x['seconds']))
    write_json(EVIDENCE / 'stages.json', STAGES)
    ROUND_LOG.append(dict(round=number, jobs=[x['job']['id'] for x in live], seconds=round(time.monotonic() - t0, 1), cpus=os.cpu_count(), gpu_samples=len(samples),
                          gpu_utilization_mean=round(sum(s[0] for s in samples) / len(samples), 1) if samples else None,
                          gpu_memory_used_max_mib=max(s[1] for s in samples) if samples else None))
    write_json(EVIDENCE / 'rounds.json', ROUND_LOG)
    for x in live:                                                              # per-step batch digests and losses: kept on Drive, not in the export
        src = OUT.parent / 'big' / x['job']['id']
        for q in (sorted(src.iterdir()) if src.is_dir() else []):
            dest = DRIVE_RUN / 'big' / x['job']['id'] / q.name; dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(q, dest); BIG_FILES[x['job']['id'] + '/' + q.name] = sha_file(q)
            if sha_file(dest) != BIG_FILES[x['job']['id'] + '/' + q.name]: raise RuntimeError('Drive readback differs: big/' + x['job']['id'] + '/' + q.name)
    write_json(EVIDENCE / 'big_files.json', BIG_FILES)
    bad = []
    for x in live:
        path = OUT / 'jobs' / x['job']['id'] / 'result.json'
        r = json.loads(path.read_text()) if path.exists() else {}
        if x['rc'] != 'stopped' and (x['rc'] != 0 or r.get('status') != 'passed' or r.get('environment', {}).get('gpu') != GPU_NAME):
            bad.append(x['job']['id'])
    mirror()
    if bad:
        stopped = [x['job']['id'] for x in live if x['rc'] == 'stopped']
        raise RuntimeError('Job did not pass or changed GPU: ' + ', '.join(bad) + ('; stopped with it: ' + ', '.join(stopped) if stopped else '') + '; log tail:\n'
                           + (EVIDENCE / 'logs' / (bad[0] + '.log')).read_text(errors='replace')[-1500:])
t_start = time.monotonic()
for number, jobs in enumerate(ROUNDS, 1):
    run_round(number, jobs, __JOB_TIMEOUT__)
    print(f'[round {number}/{len(ROUNDS)}] ' + ', '.join(j['id'] for j in jobs) + f' passed; elapsed {round((time.monotonic() - t_start) / 60, 1)} min', flush=True)
write_json(EVIDENCE / 'jobs_completed.json', dict(count=len(RUN_JOBS), rounds=len(ROUNDS), session=SESSION, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
mirror()
'''

HEADINGS = ['挂载 Drive，核验源码包，拒绝重复运行', '核验 A100 与驱动', '建立训练环境', '下载并核验底座语料（34 个文件）',
            '门槛：读入语料并核对摘要；训练自检', '运行本会话的全部作业（同一轮的作业并排运行；每完成一轮就回存 Drive）', '打包结果（每份 ≤ 3.5 MB）供本地核验']


def corpus_spec(d):
    plan = json.loads((ROOT / d['corpus']['plan']).read_text(encoding='utf-8'))
    R.require(sha((ROOT / d['corpus']['plan']).read_bytes()) == d['corpus']['plan_sha256'], 'The corpus plan differs from the design')
    files = [f for r in plan['real'] for f in r['files']] + plan['synthetic']['files']
    return dict(repository=plan['repository'], revision=plan['revision'], files=files)


def patch(stage, d):
    importlib.reload(B)
    MB.patch_common()
    rehearsal = stage in REHEARSALS
    B.ZIP_NAME = f'pretraining_exposure_pretrain_scratch_{stage}_v01.zip'
    records = R.earlier_pilot_records(d, d['sessions'][stage]['repeats']) if stage.startswith('pilot') else [R.CHOICE_RECORD] if stage == 'confirmatory' else []
    records = ([] if rehearsal else [R.FREEZE_RECORD, R.REGISTRATION]) + records
    R.require(all(p.is_file() for p in records), 'A record that this stage needs is missing')
    B.FILES = ['protocol/pretrain_scratch_design_v01.json', d['corpus']['plan']] + [str(p.relative_to(ROOT)) for p in records] + SCRIPTS
    B.DATA_DIRS = [d['worlds']['pack']]
    B.ALLOWED_GPUS = tuple(d['gpus'])
    B.GPU = replace_once(B.GPU, "'An A100-SXM4-40GB is required. ", "'An A100-SXM4-40GB or A100-SXM4-80GB is required. ")
    B.SETUP = replace_once(B.SETUP, "RUN_PREFIX = 'tpami_main_wiki_' + SESSION + '_'\n", "RUN_PREFIX = 'pretrain_scratch_' + SESSION + '_'\n")
    B.SETUP = replace_once(B.SETUP, 'host_python=sys.version,', "host_python=sys.version, earlier_runs=sorted(p.name for p in RUNS.glob(RUN_PREFIX + '*') if p.name != RUN_ID) if RUNS.exists() else [],")
    B.INSTALL = replace_once(B.INSTALL, "(('chronos', __CHRONOS_PACKAGES__, []), ('newfam', __NEW_PACKAGES__, __NO_DEPS__)):", "(('chronos', __CHRONOS_PACKAGES__, []),):")
    B.DOWNLOAD = DOWNLOAD.replace('__CORPUS__', repr(corpus_spec(d))).replace('__MODE__', ", SCRATCH_REHEARSAL='1'" if rehearsal else '')
    B.GATES = GATES
    B.JOBS_STAGE = JOBS_STAGE.replace('__JOB_TIMEOUT__', str(int(d['execution']['job_timeout_seconds'])))
    B.EXPORT = replace_once(B.EXPORT, "archive = EXPORT / ('tpami_main_wiki_' + SESSION + '_results.tar.xz')\n", "archive = EXPORT / ('pretrain_scratch_' + SESSION + '_results.tar.xz')\n")
    B.EXPORT = replace_once(B.EXPORT, "    part = EXPORT / f'tpami_main_wiki_{SESSION}_results.tar.xz.part{len(parts):02d}'\n",
                            "    part = EXPORT / f'pretrain_scratch_{SESSION}_results.tar.xz.part{len(parts):02d}'\n")
    B.EXPORT = replace_once(B.EXPORT, "print('TPAMI main grid session completed:', SESSION, RUN_ID)\n", "print('Pretraining session completed:', SESSION, RUN_ID)\n")
    B.HEADINGS = HEADINGS


def code(source):
    ast.parse(source.replace('get_ipython()', 'get_ipython_placeholder()'))
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[])


def intro(session, index, jobs, d):
    s = d['sessions'][session]
    runs = [j for j in jobs if j['kind'] != 'gate']
    what = dict(rehearsal='工程预演（不算证据）：测速、一次短的对照训练和它的重复，不训练任何处理臂',
                rehearsal_parallel='工程预演 2（不算证据）：在同一块 A100 上并排运行 1、2、3、4 个测速作业，实测并排时的速度；只训练对照臂',
                rehearsal_full='工程预演 3（不算证据）：两个试点世界的对照臂按正式的步数并排训练一次；作业只训练对照臂',
                pilot=f"试点：曝光重复 {s.get('repeats')} 次，两个试点世界各训练 C、Q、C′ 三个模型，外加一次重复",
                confirmatory=f"确认性训练：{'、'.join(s.get('worlds', []))} 各训练 C、Q、C′ 三个模型，外加一次重复")[s['kind']]
    return (f'# {index} 从头预训练对照：{session}\n\n{what}。共 {len(runs)} 个作业。GPU 选 **A100**（40GB 或 80GB），点“全部运行”，授权 Drive。'
            '第 2 步若提示是别的型号，运行时会自动断开，重新连接后再点“全部运行”。\n\n'
            '任何失败都会停在那里，记录回存到 Drive 后运行时自动断开；请不要重跑、改种子或删除记录。'
            '出现 **Pretraining session completed** 才算完成；完成并导出后运行时自动断开。')


def notebook_for(session, index, base_nb, jobs, d):
    nb = json.loads(base_nb)
    cells = nb['cells']
    first_code = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
    cells[first_code] = code(f"SESSION = {session!r}\n" + ''.join(cells[first_code]['source']) + IB.RELEASE)
    cells[0]['source'] = intro(session, index, jobs, d).splitlines(keepends=True)
    cells.pop()
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    cells += [md('## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'), code(IB.FINAL),
              md(f'只有出现 **Pretraining session completed** 才表示全部完成。把 Drive 上 `runs/pretrain_scratch_{session}_…/export/` 里的文件取回本地核验。')]
    for i, c in enumerate(cells):
        c['id'] = f'scratch-{session}-{i:02d}'
    name = f'{index}_colab_pretrain_scratch_{session}_v01.ipynb'
    nb['metadata']['colab']['name'] = name
    return name, (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def build(stage):
    """(outputs, manifest): the files to write, as (path, bytes), and the bundle manifest."""
    R.require(stage in STAGES, 'rehearsal, speed, pilot or confirmatory')
    d = R.design()                                                             # refuses a design that differs from the frozen one
    rehearsal = stage in REHEARSALS
    R.require(rehearsal or R.frozen(d), 'Freeze the design first')
    if not rehearsal:
        R.require_frozen_files()
        R.require_registration()
    R.REHEARSAL = rehearsal
    job_lists = {s: R.job_list(s, d) for s in STAGES[stage]['sessions']}      # needs the steps record (pilot) and the pilot choice (confirmatory)
    patch(stage, d)
    B.NOTEBOOK_NAME = 'pretrain_scratch_template.ipynb'
    payload, nb_bytes, manifest, _ = B.build()
    notebooks = {}
    for k, s in enumerate(STAGES[stage]['sessions']):
        name, data = notebook_for(s, STAGES[stage]['first'] + k, nb_bytes, job_lists[s], d)
        notebooks[name] = data
    manifest.update(stage=stage, template_builder=dict(module='scripts/build_tpami_lr_pilot_colab_v01.py', sha256=manifest.pop('builder_sha256')),
                    builder_sha256=sha(Path(__file__).read_bytes()), design_sha256=sha(R.DESIGN.read_bytes()), design_frozen=R.frozen(d),
                    notebook=None, notebook_sha256=None, notebooks={n: sha(b) for n, b in notebooks.items()},
                    sessions={s: [j['id'] for j in jobs] for s, jobs in job_lists.items()})
    label = dict(rehearsal='工程预演（不算证据）', rehearsal2='工程预演 2：并排测速（不算证据）', rehearsal3='工程预演 3：全长的对照训练（不算证据）', confirmatory='确认性会话').get(stage)
    lines = ['从头预训练对照：' + (label or f"试点会话（曝光重复 {d['sessions'][stage]['repeats']} 次）"),
             f"1. 把 {B.ZIP_NAME} 放到 Drive 的 MyDrive/Pretraining_Exposure_Audit/。",
             '2. 打开下面的 Notebook，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive：'] + [f'   {n}' for n in notebooks]
    if stage.startswith('pilot'):
        lines.append('   这一档跑完后先核验，并按冻结的规则判定。下一档的包只有在这一档判为不满足之后才会生成。')
    lines += ['3. 跑完并导出后运行时会自动断开；出错时记录回存到 Drive 后也会自动断开。',
              '4. 失败或中断时不要重跑或改设置，保留记录。完成后从 Drive 取回 export/ 里的文件。', '']
    dist = ROOT / 'dist'
    outputs = [(dist / B.ZIP_NAME, payload), (dist / f'pretrain_scratch_{stage}_bundle_manifest_v01.json', (json.dumps(manifest, indent=1) + '\n').encode()),
               (dist / f'START_HERE_PRETRAIN_SCRATCH_{stage.upper()}_v01.txt', '\n'.join(lines).encode())]
    outputs += [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()]
    return outputs, manifest


def main(argv=None):
    stage = (argv if argv is not None else sys.argv[1:] or ['rehearsal'])[0]
    outputs, manifest = build(stage)
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError('Refusing to overwrite a different existing file: ' + str(path))
    for path, data in outputs:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(stage=stage, zip=manifest['zip_name'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(manifest['notebooks'])), indent=1))


if __name__ == '__main__':
    main()
