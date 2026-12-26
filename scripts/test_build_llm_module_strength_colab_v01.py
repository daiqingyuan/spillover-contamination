# E4 copy of scripts/test_build_llm_module_formal_colab_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_build_llm_module_formal_colab_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/build_llm_module_strength_colab_v01.py: bundles and notebooks are built in memory on 16 synthetic formal
worlds; the new job cell and the guard of the export cell are executed with stand-ins. No model is run."""
import ast, datetime, io, json, os, re, shutil, time, zipfile

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import build_llm_module_strength_colab_v01 as L
import llm_module_formal_inputs_v01 as F
import prepare_llm_module_worlds_v01 as W
from test_prepare_llm_module_worlds_v01 import TOKS, acquisition, similarity_file

P, B, X, Y = L.P, L.B, L.X, L.Y
FAMILIES = ['qwen3_17b', 'eurollm_17b', 'granite4_1b']
GPU = 'NVIDIA A100-SXM4-40GB'


def code_cells(nb_bytes):
    nb = json.loads(nb_bytes)
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'], [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_strength_build')
    d = json.loads((L.ROOT / L.DESIGN).read_text())
    folder = acquisition(tmp / 'acq', n_pairs=1100, n_background=1600, test=True)
    (folder / 'report.json').write_text(json.dumps(dict(design_frozen=True, test=True, master_seed=d['master_seed'])))
    (folder / 'manifest.json').write_text(json.dumps(dict(design_sha256='x', files={n: dict(sha256=W.file_sha(folder / n)) for n in W.INPUT_FILES})))
    saved = F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA
    F.ACQ_DESIGN_SHA = F.WORLDS_DESIGN_SHA = None
    try:
        F.build_worlds(folder, similarity_file(folder), tmp / 'worlds', TOKS, {}, test=True)
    finally:
        F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA = saved
    pin = dict(worlds_manifest_sha256=W.file_sha(tmp / 'worlds/manifest.json'), worlds_design_sha256=None)
    (tmp / 'pin.json').write_text(json.dumps(pin))
    man = json.loads((tmp / 'worlds/manifest.json').read_text())
    return dict(tmp=tmp, d=d, man=man, pin=pin, worlds=tmp / 'worlds', files={d['worlds']['pin']: tmp / 'pin.json'})


def test_nothing_is_built_before_the_freeze_and_the_pin(env, monkeypatch, tmp_path):
    for value in (None, '0' * 64):
        monkeypatch.setattr(X, 'DESIGN_SHA', value)
        for call in (lambda: L.build('emu'), lambda: L.build('train'), lambda: L.continuation('qwen3_17b_emu_a', 1)):
            with pytest.raises(RuntimeError, match='not frozen; nothing is built'):
                call()
    with pytest.raises(RuntimeError, match='The worlds are not pinned'):
        L.build('emu', require_frozen=False, worlds=env['worlds'], files={env['d']['worlds']['pin']: tmp_path / 'no_pin.json'})
    (tmp_path / 'pin.json').write_text(json.dumps(dict(env['pin'], worlds_manifest_sha256='1' * 64)))
    with pytest.raises(RuntimeError, match='differs from the worlds pin'):
        L.build('emu', require_frozen=False, worlds=env['worlds'], files={env['d']['worlds']['pin']: tmp_path / 'pin.json'})
    with pytest.raises(RuntimeError, match='Unknown kind'):
        L.build('pilot', require_frozen=False)


def test_emulation_bundle_and_notebooks(env, tmp_path):
    d, man = env['d'], env['man']
    payload, notebooks, manifest, instructions = L.build('emu', require_frozen=False, worlds=env['worlds'], files=env['files'])
    assert manifest['mode'] == 'emu' and manifest['zip_sha256'] == B.sha(payload) and manifest['design_sha256'] == B.sha((L.ROOT / L.DESIGN).read_bytes()) and manifest['worlds'] == 16
    assert manifest['worlds_manifest_sha256'] == env['pin']['worlds_manifest_sha256'] and 'prediction_archive_manifest_sha256' not in manifest
    sessions = [f'{f}_emu_{p}' for f in FAMILIES for p in 'ab']
    assert list(notebooks) == [f'{124 + k}_colab_llm_strength_{s}_v01.ipynb' for k, s in enumerate(sessions)] and manifest['sessions'] == {s: 74 + (s[-1] == 'b') for s in sessions}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names_in = sorted(z.namelist())
        z.extractall(tmp_path)
    project, wdir = tmp_path / 'Pretraining_Exposure_Audit', d['worlds']['folder']
    expected = [L.DESIGN, d['worlds']['pin'], L.RUNNER, L.PILOT_RUNNER, L.EMULATION, f'{wdir}/manifest.json'] + [f'{wdir}/{w}/{n}' for w in man['world_keys'] for n in ('world_metadata.json', 'arrays.npz')]
    assert names_in == sorted('Pretraining_Exposure_Audit/' + p for p in expected + ['SOURCE_CHECKSUMS.json']) and len(expected) == 38 and not any('texts' in n or 'predictions' in n for n in names_in)
    checks = json.loads((project / 'SOURCE_CHECKSUMS.json').read_text())
    assert checks == manifest['files'] and all(B.sha((project / p).read_bytes()) == h for p, h in checks.items())
    assert {k: manifest['files'][k] for k in (Y.RUNNER, Y.DESIGN, Y.PILOT_RUNNER, Y.EMULATION)} == {k: B.sha((L.ROOT / k).read_bytes()) for k in (Y.RUNNER, Y.DESIGN, Y.PILOT_RUNNER, Y.EMULATION)}
    pilot_manifest = json.loads((L.ROOT / 'dist/llm_pilot_bundle_manifest_v01.json').read_text())
    pilot_cells = {k: code_cells((L.ROOT / 'notebooks' / k).read_bytes())[0] for k in pilot_manifest['notebooks']}
    for k, s in enumerate(sessions):
        f, half = s.rsplit('_', 2)[0], s[-1]
        code, text = code_cells(notebooks[f'{124 + k}_colab_llm_strength_{s}_v01.ipynb'])
        assert len(code) == 7 and all(ast.parse(c) is not None for c in code) and not re.findall(r'__[A-Z][A-Z_]*__', ''.join(code[i] for i in (0, 1, 3, 4, 5, 6)))
        assert f"ZIP_NAME, ZIP_SHA = '{L.NAMES['emu']['zip']}', '{manifest['zip_sha256']}'" in code[0] and f"RUN_PREFIX = 'llm_strength_{s}_v01_'" in code[0]
        pilot = pilot_cells[f'{71 + FAMILIES.index(f)}_colab_llm_pilot_{f}_pilot_v01.ipynb']          # the cells of the pilot notebook of the family, which ran
        assert code[1] == pilot[1] and code[2] == pilot[2] and code[3] == pilot[3]                     # GPU, environment, download of the same pinned revision
        formal_gate = (pilot[4].replace("RUNNER = PROJECT / 'scripts/run_llm_module_pilot_v01.py'", "RUNNER = PROJECT / 'scripts/run_llm_module_strength_v01.py'\nRESUME = []")
                       .replace("'--session', session, '--list']", "'--session', session, *RESUME, '--list']")
                       .replace("'--session', session, '--job', job['id'], '--out', str(OUT)]", "'--session', session, *RESUME, '--job', job['id'], '--out', str(OUT)]").replace(f"['{f}_pilot']", f"['{s}']"))
        assert code[4] == formal_gate and 'run_llm_module_pilot_v01.py' not in code[4] and 'CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = False, []' in code[4]
        assert code[5] == L.JOBS_STAGE and 'SCIENCE_STARTED' in code[5] and "TIMEOUTS = dict(f_eval=1200, emu=2400, train=2400)" in code[5]
        export = pilot[6].replace(f'llm_pilot_{f}_pilot_results', f'llm_strength_{s}_results').replace(f'LLM pilot session {f}_pilot completed:', f'LLM strength session {s} completed:')
        assert code[6] == L.EXPORT_GUARD + export and code[6].index('jobs_completed.json') < code[6].index('EXPORT.mkdir()')
        worlds = '第 1–8 个世界' if half == 'a' else '第 9–16 个世界'
        assert '梯度仿真' in text[0] and worlds in text[0] and f'自检之外共 {73 + (half == "b")} 个作业' in text[0] and '共 64 个梯度仿真作业' in text[0] and ('a 段的第一个作业' in text[0]) == (half == 'b')
        assert f'{s} completed' in text[-1] and f'runs/llm_strength_{s}_v01_' in text[-1] and '续跑' in text[0]
    assert all(n in instructions for n in notebooks) and L.NAMES['emu']['zip'] in instructions and '才开始训练会话' in instructions
    again = L.build('emu', require_frozen=False, worlds=env['worlds'], files=env['files'])
    assert again[0] == payload and again[1] == notebooks                                       # the build is reproducible


def archive(env, folder):
    """A prediction archive of the shape that the comparison script writes, for this design and these worlds."""
    evidence = folder / 'evidence'
    (evidence / 'predictions').mkdir(parents=True)
    (evidence / 'sessions').mkdir()
    (evidence / 'sessions/qwen3_17b_emu_a_verification.json').write_text('{"status": "passed"}')
    (evidence / 'predictions/REFERENCES.json').write_text('{"R1": {}}')
    am = dict(record_id='llm_module_strength_prediction_archive_v01', design_sha256=B.sha((L.ROOT / L.DESIGN).read_bytes()), worlds_manifest_sha256=env['pin']['worlds_manifest_sha256'],
              no_training_result_exists=True, references_sha256=W.file_sha(evidence / 'predictions/REFERENCES.json'),
              files={'sessions/qwen3_17b_emu_a_verification.json': W.file_sha(evidence / 'sessions/qwen3_17b_emu_a_verification.json')})
    (evidence / 'predictions/ARCHIVE_MANIFEST.json').write_text(json.dumps(am))
    return evidence, dict(env['files'], **{L.ARCHIVE_FILE: evidence / 'predictions/ARCHIVE_MANIFEST.json'})


def test_training_bundle_needs_the_unchanged_prediction_archive(env, tmp_path):
    kw = dict(require_frozen=False, worlds=env['worlds'])
    with pytest.raises(RuntimeError, match='The predictions are not archived'):
        L.build('train', files=dict(env['files'], **{L.ARCHIVE_FILE: tmp_path / 'none.json'}), **kw)
    evidence, files = archive(env, tmp_path)
    payload, notebooks, manifest, instructions = L.build('train', files=files, evidence=evidence, **kw)
    assert manifest['mode'] == 'train' and manifest['prediction_archive_manifest_sha256'] == manifest['files'][L.ARCHIVE_FILE] == W.file_sha(evidence / 'predictions/ARCHIVE_MANIFEST.json')
    sessions = [f'{f}_train_{p}' for f in FAMILIES for p in 'ab']
    assert list(notebooks) == [f'{130 + k}_colab_llm_strength_{s}_v01.ipynb' for k, s in enumerate(sessions)] and len(manifest['files']) == 39
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert z.read('Pretraining_Exposure_Audit/' + L.ARCHIVE_FILE) == (evidence / 'predictions/ARCHIVE_MANIFEST.json').read_bytes()
    emu = L.build('emu', files=env['files'], **kw)
    for (n_e, b_e), (n_t, b_t) in zip(emu[1].items(), notebooks.items()):                      # the two kinds of notebooks differ in names and texts only
        (ce, te), (ct, tt) = code_cells(b_e), code_cells(b_t)
        swap = lambda s: s.replace('_emu_', '_train_').replace(L.NAMES['emu']['zip'], L.NAMES['train']['zip']).replace(emu[2]['zip_sha256'], manifest['zip_sha256'])
        assert [swap(c) for c in ce] == ct and '训练' in tt[0] and '共 64 个训练作业' in tt[0] and '预测存档的清单' in tt[0] and '梯度仿真' not in tt[0]
    assert '已经在 OSF 登记之后开始' in instructions
    (evidence / 'sessions/qwen3_17b_emu_a_verification.json').write_text('{"status": "changed"}')
    with pytest.raises(RuntimeError, match='An archived file changed: sessions/qwen3_17b_emu_a_verification.json'):
        L.build('train', files=files, evidence=evidence, **kw)
    other, files_other = archive(env, tmp_path / 'other')
    am = json.loads((other / 'predictions/ARCHIVE_MANIFEST.json').read_text())
    (other / 'predictions/ARCHIVE_MANIFEST.json').write_text(json.dumps(dict(am, design_sha256='3' * 64)))
    with pytest.raises(RuntimeError, match='belongs to another design or to other worlds'):
        L.build('train', files=files_other, evidence=other, **kw)


def test_continuation_notebook(env, tmp_path):
    d, man = env['d'], env['man']
    session, evidence = 'granite4_1b_train_b', tmp_path / 'evidence'
    bundle = dict(mode='train', zip_name=L.NAMES['train']['zip'], zip_sha256='7' * 64, design_sha256=B.sha((L.ROOT / L.DESIGN).read_bytes()), worlds_manifest_sha256=env['pin']['worlds_manifest_sha256'])
    kw = dict(require_frozen=False, worlds=env['worlds'], files=env['files'], evidence=evidence, bundle=bundle)
    with pytest.raises(RuntimeError, match='No verification record of ' + session):
        L.continuation(session, 1, **kw)
    resume = 'train_granite4_1b_world_11_R'
    record = dict(status='passed', complete=False, bundle_zip_sha256='7' * 64, gpu=GPU, resume_point=resume, run_id='llm_strength_granite4_1b_train_b_v01_20261125T000000_000000Z')
    Y.record_path(session, None, evidence).parent.mkdir(parents=True)
    Y.record_path(session, None, evidence).write_text(json.dumps(record))
    name, data, rec = L.continuation(session, 1, **kw)
    jobs = X.job_list(session, d, man, resume, 1)
    assert name == '135_colab_llm_strength_granite4_1b_train_b_r1_v01.ipynb' and rec['notebook_sha256'] == B.sha(data) and rec['jobs'] == len(jobs) == 2 + (5 * 8 + 4) + 2
    assert rec == dict(rec, session=session, part=1, run=session + '_r1', resume_after=resume, gpu=GPU, bundle_zip_sha256='7' * 64, parts_before=[record['run_id']])
    code, text = code_cells(data)
    args = f"['--resume-after', '{resume}', '--part', '1']"
    assert f"RUN_PREFIX = 'llm_strength_{session}_r1_v01_'" in code[0] and f"ZIP_NAME, ZIP_SHA = '{L.NAMES['train']['zip']}', '{'7' * 64}'" in code[0]
    assert f"ALLOWED_GPUS = ('{GPU}',)" in code[1] and f'RESUME = {args}' in code[4] and f"SESSIONS = ['{session}']" in code[4] and code[5] == L.JOBS_STAGE
    assert f'LLM strength session {session}_r1 completed:' in code[6] and f'llm_strength_{session}_r1_results' in code[6] and code[6].startswith(L.EXPORT_GUARD)
    assert '续跑' in text[0] and f'`{resume}`' in text[0] and GPU in text[0] and '第 1 次续跑' in text[0] and '第一个作业重跑一遍' in text[0] and f'自检之外共 {len(jobs) - 1} 个作业' in text[0]
    Y.record_path(session, 1, evidence).write_text(json.dumps(dict(record, run_id='x')))        # a continuation that completed none of the remaining jobs keeps the resume point
    name2, data2, rec2 = L.continuation(session, 2, **kw)
    assert name2 == '135_colab_llm_strength_granite4_1b_train_b_r2_v01.ipynb' and rec2['parts_before'] == [record['run_id'], 'x'] and "'--part', '2']" in code_cells(data2)[0][4]
    gate_only = dict(record, resume_point='gate_granite4_1b')
    Y.record_path('granite4_1b_train_a', None, evidence).write_text(json.dumps(gate_only))
    _, data3, rec3 = L.continuation('granite4_1b_train_a', 1, **kw)
    assert rec3['jobs'] == 74 and '第一个作业重跑一遍' not in code_cells(data3)[1][0]
    for change, message in ((dict(complete=True), 'not verified interrupted runs'), (dict(bundle_zip_sha256='8' * 64), 'not verified interrupted runs'), (dict(status='failed'), 'not verified interrupted runs')):
        Y.record_path(session, None, evidence).write_text(json.dumps(dict(record, **change)))
        with pytest.raises(RuntimeError, match=message):
            L.continuation(session, 1, **kw)
    with pytest.raises(RuntimeError, match='names a session and its part number'):
        L.continuation(session, 0, **kw)
    with pytest.raises(RuntimeError, match='is not the one of this design and these worlds'):
        L.continuation(session, 1, **dict(kw, bundle=dict(bundle, mode='emu')))


def test_rehearsal_bundle_and_notebooks(tmp_path, monkeypatch):
    if not (L.ROOT / 'data/llm_module_v01/pilot/worlds/manifest.json').is_file():
        pytest.skip('the pilot worlds are not built')
    monkeypatch.setattr(X, 'DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='before the formal design is frozen'):
        L.build_rehearsal()
    monkeypatch.setattr(X, 'DESIGN_SHA', None)
    payload, notebooks, manifest, instructions = L.build_rehearsal()
    d = json.loads((L.ROOT / L.DESIGN).read_text())
    wdir = 'data/llm_module_v01/pilot/worlds'
    assert manifest['mode'] == 'rehearsal' and manifest['not_evidence'] is True and manifest['world'] == 'pilot_01' and manifest['zip_sha256'] == B.sha(payload)
    assert manifest['worlds_manifest_sha256'] == json.loads((L.ROOT / d['base']['pilot_design']).read_text())['input_pins']['worlds_manifest_sha256']
    assert list(notebooks) == [f'{90 + k}_colab_llm_strength_rehearsal_{f}_v01.ipynb' for k, f in enumerate(FAMILIES)] and manifest['sessions'] == {f + '_rehearsal': 5 for f in FAMILIES}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names_in = sorted(z.namelist())
    expected = [L.DESIGN, d['base']['pilot_design'], L.RUNNER, L.PILOT_RUNNER, L.EMULATION, f'{wdir}/manifest.json', f'{wdir}/pilot_01/world_metadata.json', f'{wdir}/pilot_01/arrays.npz']
    assert names_in == sorted('Pretraining_Exposure_Audit/' + p for p in expected + ['SOURCE_CHECKSUMS.json']) and not any('texts' in n or 'pilot_02' in n or 'formal/worlds' in n for n in names_in)
    for k, f in enumerate(FAMILIES):
        code, text = code_cells(notebooks[f'{90 + k}_colab_llm_strength_rehearsal_{f}_v01.ipynb'])
        assert len(code) == 7 and all(ast.parse(c) is not None for c in code) and f"RUN_PREFIX = 'llm_strength_rehearsal_{f}_v01_'" in code[0]
        assert 'do not rerun' not in code[0] and 'a rehearsal may be run again' in code[0] and code[0] == L.SETUP_REHEARSAL.replace('__ZIP_NAME__', repr(L.REHEARSAL_NAMES['zip'])).replace(
            '__ZIP_SHA__', repr(manifest['zip_sha256'])).replace('__RUN_PREFIX__', repr(f'llm_strength_rehearsal_{f}_v01_'))
        assert "**{'LLM_FORMAL_REHEARSAL': '1'})" in code[3] and f"SESSIONS = ['{f}_rehearsal']" in code[4] and 'RESUME = []' in code[4] and "scripts/run_llm_module_strength_v01.py" in code[4]
        assert code[5] == L.JOBS_STAGE and code[6].startswith(L.EXPORT_GUARD) and f'LLM strength rehearsal {f} completed:' in code[6] and f'llm_strength_rehearsal_{f}_results' in code[6]
        assert '预演' in text[0] and '不算证据' in text[0] and '2025 年' in text[0] and '自检之外共 4 个作业' in text[0] and '算不出任何曝光效应' in text[0]
    assert all(n in instructions for n in notebooks)


class Stop(Exception):
    pass


def run_job_cell(tmp, statuses, gpu=GPU):
    """Execute the job cell with a stand-in for supervise() that writes the job records with the given statuses."""
    local, drive, out, evidence = tmp / 'local', tmp / 'drive', tmp / 'out', tmp / 'evidence'
    for p in (local, drive, out, evidence):
        p.mkdir(parents=True)
    session = 'qwen3_17b_emu_a'
    jobs = [dict(id='gate_q', kind='gate')] + [dict(id=k, kind='f_eval' if k.startswith('f_eval') else 'emu') for k in statuses]
    calls, mirrored = [], []

    def supervise(name, cmd, timeout, env):
        calls.append((name, cmd, timeout))
        folder = out / 'jobs' / name
        folder.mkdir(parents=True)
        (folder / 'result.json').write_text(json.dumps(dict(status=statuses[name], environment=dict(gpu=gpu))))

    def write_json(path, value):
        path.write_text(json.dumps(value))

    scope = dict(LOCAL=local, DRIVE_RUN=drive, RUN_ID='run_x', OUT=out, EVIDENCE=evidence, SESSIONS=[session], JOBS={session: jobs}, RESUME=['--resume-after', 'j', '--part', '1'], PY='py', RUNNER='runner',
                 JOB_ENV={}, GPU_NAME=GPU, supervise=supervise, write_json=write_json, mirror=lambda: mirrored.append(len(calls)), json=json, shutil=shutil, time=time, datetime=datetime)
    try:
        exec(L.JOBS_STAGE, scope)
    finally:
        scope.update(calls=calls, mirrored=mirrored)
    return scope


def test_job_cell_and_export_guard(tmp_path):
    with pytest.raises(RuntimeError, match='作业还没有全部跑完'):
        exec(L.EXPORT_GUARD, dict(EVIDENCE=tmp_path, json=json))
    done = run_job_cell(tmp_path / 'a', {'f_eval_1': 'passed', 'emu_1': 'passed', 'emu_2': 'nonfinite', 'emu_3': 'passed'})
    completed = json.loads((tmp_path / 'a/evidence/jobs_completed.json').read_text())
    assert completed['count'] == 4 and completed['ended'] == 'all jobs' and completed['nonfinite'] == ['emu_2'] and (tmp_path / 'a/drive/SCIENCE_STARTED').read_text() == 'run_x\n'
    assert [c[0] for c in done['calls']] == ['f_eval_1', 'emu_1', 'emu_2', 'emu_3'] and [c[2] for c in done['calls']] == [1200, 2400, 2400, 2400] and len(done['mirrored']) == 5
    assert done['calls'][1][1] == ['py', 'runner', '--session', 'qwen3_17b_emu_a', '--resume-after', 'j', '--part', '1', '--job', 'emu_1', '--out', str(tmp_path / 'a/out')]
    exec(L.EXPORT_GUARD, dict(EVIDENCE=tmp_path / 'a/evidence', json=json))                    # a completed session is packed
    for name, statuses, gpu in (('b', {'f_eval_1': 'nonfinite', 'emu_1': 'passed'}, GPU), ('c', {'f_eval_1': 'passed', 'emu_1': 'failed', 'emu_2': 'passed'}, GPU),
                                ('d', {'f_eval_1': 'passed', 'emu_1': 'passed'}, 'NVIDIA A100-SXM4-80GB')):
        with pytest.raises(RuntimeError, match='Job did not pass or changed GPU'):
            run_job_cell(tmp_path / name, statuses, gpu)
        assert not (tmp_path / name / 'evidence/jobs_completed.json').exists()
        with pytest.raises(RuntimeError, match='nothing is packed'):
            exec(L.EXPORT_GUARD, dict(EVIDENCE=tmp_path / name / 'evidence', json=json))
