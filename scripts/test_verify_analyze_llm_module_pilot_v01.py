"""Tests of scripts/verify_llm_module_pilot_session_v01.py and scripts/analyze_llm_module_pilot_v01.py on a session that the
runner produced in its CPU test mode; the job records are then rewritten to look like records of a real session."""
import json, os, shutil

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import analyze_llm_module_pilot_v01 as A
import run_llm_module_pilot_v01 as R
import verify_llm_module_pilot_session_v01 as V
from test_prepare_llm_module_worlds_v01 import acquisition, build, similarity_file

FAMILY, SESSION, GPU = 'eurollm_17b', 'eurollm_17b_pilot', 'NVIDIA A100-SXM4-40GB'


def rewrite(path, change):
    rep = json.loads(path.read_text())
    change(rep)
    path.write_text(json.dumps(rep, indent=1))


def formal(rep, d):
    """A test-mode job record with the fields that a real session writes."""
    rep.update(design_frozen=True)
    if rep['job']['kind'] != 'select':
        rep.update(test_mode=False, device='cuda:0', model=dict(repo=d['families'][FAMILY]['repo'], revision=d['families'][FAMILY]['revision']))
        rep['environment']['gpu'] = GPU
    if rep['job']['kind'] == 'gate':
        rep['gate']['weight_files_sha256'] = d['families'][FAMILY]['weights']


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_verify')
    acq = acquisition(tmp / 'acq')
    man = build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA
    R.DESIGN_SHA = None
    d = R.design()
    R.open_worlds(d, tmp / 'worlds')
    run_id = f'llm_pilot_{SESSION}_v01_20261112T000000_000000Z'
    folder = tmp / 'copies' / run_id
    jobs = R.job_list(SESSION, d, man)
    for job in jobs:
        R.main(['--session', SESSION, '--job', job['id'], '--out', str(folder / 'out'), '--worlds', str(tmp / 'worlds')])
        rewrite(folder / 'out/jobs' / job['id'] / 'result.json', lambda rep: formal(rep, d))
    R.DESIGN_SHA = R.file_sha(R.DESIGN)                      # as after the freeze
    d = dict(d, input_pins=dict(worlds_manifest_sha256=R.file_sha(tmp / 'worlds/manifest.json')))
    bundle = dict(mode='pilot', zip_sha256='z' * 64, design_sha256=R.DESIGN_SHA,
                  files={'scripts/run_llm_module_pilot_v01.py': R.file_sha(R.__file__), 'protocol/llm_module_pilot_design_v01.json': R.DESIGN_SHA})
    ev = folder / 'evidence'
    ev.mkdir()
    for name, value in (('run.json', dict(run_id=run_id, zip_sha256='z' * 64)), ('gpu.json', dict(name=GPU)), ('job_list.json', {SESSION: jobs}),
                        ('jobs_completed.json', dict(count=len(jobs) - 1, ended='all jobs'))):
        (ev / name).write_text(json.dumps(value))
    try:
        yield dict(tmp=tmp, worlds=tmp / 'worlds', design=d, manifest=man, folder=folder, jobs=jobs, bundle=bundle)
    finally:
        R.DESIGN_SHA = saved


def copy_of(env, name):
    dst = env['tmp'] / name / env['folder'].name
    shutil.copytree(env['folder'], dst)
    return dst


def test_a_session_passes_every_check(env):
    rec = V.verify(SESSION, env['folder'], env['design'], env['bundle'])
    assert rec['status'] == 'passed' and rec['jobs_present'] == rec['jobs_expected'] == 34 and rec['checks'] > 200 and rec['nonfinite_jobs'] == []
    assert rec['selection']['selected_lr'] in env['design']['learning_rate_rule']['grid'] and rec['gpu'] == GPU and len(rec['result_sha256']) == 34
    assert rec['runner_sha256'] == R.file_sha(R.__file__) and rec['verifier_sha256'] == R.file_sha(V.__file__)


def edit_evaluation(folder, job_id):
    path = folder / 'out/jobs' / job_id / 'evaluation.npz'
    with np.load(path) as z:
        ev = {k: z[k].copy() for k in z.files}
    ev['loss_target'][3] += 1e-9
    np.savez(path, **ev)
    rewrite(path.parent / 'result.json', lambda rep: rep['evaluation'].update(sha256=R.file_sha(path), arrays={k: R.array_hash(v) for k, v in ev.items()}))


CASES = {
    'unit losses': (lambda f: edit_evaluation(f, f'f_eval_{FAMILY}_pilot_02'), 'Unit losses differ from the token losses'),
    'evaluation file': (lambda f: (f / 'out/jobs' / f'f_eval_{FAMILY}_pilot_02' / 'evaluation.npz').write_bytes(b'x'), 'Evaluation file differs'),
    'learning rates': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_01_Z_lr2' / 'result.json', lambda r: r['learning_rates'].__setitem__(1, 0.5)), 'Training log malformed'),
    'batches': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_03_Q_sel' / 'result.json', lambda r: r['intended_batches'][4]['fragment_ids'].reverse()), 'Batches or seed differ'),
    'weights': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_04_C_sel' / 'result.json', lambda r: r.update(initial_state_sha256='0' * 64)), 'did not start from the same weights'),
    'selection': (lambda f: rewrite(f / 'out/jobs' / f'select_{FAMILY}' / 'result.json', lambda r: r['selection'].update(selected_lr=1.0)), 'differs from its recomputation'),
    'repeat': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_02_C_sel' / 'result.json', lambda r: r['repeat'].update(identical=False)), 'A repeat differs'),
    'bundle': (lambda f: rewrite(f / 'evidence/run.json', lambda r: r.update(zip_sha256='y' * 64)), 'did not use the bundle'),
    'gpu': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_01_C_lr0' / 'result.json', lambda r: r['environment'].update(gpu='Tesla T4')), 'GPU or mode of a job differs'),
    'rehearsal': (lambda f: rewrite(f / 'out/jobs' / f'f_eval_{FAMILY}_pilot_01' / 'result.json', lambda r: r.update(rehearsal=True)), 'Runner, design or worlds of a job differ'),
    'missing job': (lambda f: shutil.move(str(f / 'out/jobs' / f'train_{FAMILY}_pilot_04_Q_sel'), str(f / 'moved')), 'Stage B is not complete'),
    'job list': (lambda f: rewrite(f / 'evidence/job_list.json', lambda r: r[SESSION].pop()), 'job list of the run differs'),
    'state': (lambda f: rewrite(f / 'out/jobs' / f'train_{FAMILY}_pilot_03_C_sel' / 'result.json', lambda r: r.update(final_state_sha256=r['initial_state_sha256'])), 'incomplete or without effect'),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_changed_sessions_are_refused(name, env):
    folder = copy_of(env, 'case_' + name.replace(' ', '_'))
    edit, message = CASES[name]
    edit(folder)
    with pytest.raises(RuntimeError, match=message):
        V.verify(SESSION, folder, env['design'], env['bundle'])


def test_unpack(env, tmp_path):
    import hashlib, io, tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for base in ('out', 'evidence'):
            for p in sorted((env['folder'] / base).rglob('*')):
                if p.is_file():
                    tar.add(p, arcname=base + '/' + str(p.relative_to(env['folder'] / base)), recursive=False)
    data = buf.getvalue()
    export = tmp_path / 'export'
    export.mkdir()
    cut = len(data) // 2
    parts = []
    for k, blob in enumerate((data[:cut], data[cut:])):
        (export / f'r.tar.xz.part{k:02d}').write_bytes(blob)
        parts.append(dict(name=f'r.tar.xz.part{k:02d}', bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
    index = dict(run_id=env['folder'].name, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data), parts=parts)
    (export / 'export_index.json').write_text(json.dumps(index))
    folder, got = V.unpack(export, tmp_path / 'dest')
    assert got == index and V.verify(SESSION, folder, env['design'], env['bundle'])['status'] == 'passed'
    with pytest.raises(RuntimeError, match='unpacked before'):
        V.unpack(export, tmp_path / 'dest')
    (export / 'r.tar.xz.part01').write_bytes(data[cut:] + b'0')
    with pytest.raises(RuntimeError, match='export part differs'):
        V.unpack(export, tmp_path / 'dest2')


def by_hand(env, loss='loss_target'):
    """lambda_sib of policy Q with plain loops: means within strata, strata equal, mean over worlds, ratio."""
    taus, sibs, fars = [], [], []
    for world in env['manifest']['world_keys']:
        mask = R.load_world(world)[1]['mask_Q'].astype(int)
        q, c = (A.read_losses(env['folder'], f'train_{FAMILY}_{world}_{p}_sel')[loss] for p in ('Q', 'C'))
        delta = q - c
        t, s, f = [], [], []
        for k in range(4):
            units = range(16 * k, 16 * k + 16)
            t.append(np.mean([delta[i] for i in units if mask[i] == 1]))
            s.append(np.mean([delta[i] for i in units if mask[i] == 0 and mask[i ^ 1] == 1]))
            f.append(np.mean([delta[i] for i in units if mask[i] == 0 and mask[i ^ 1] == 0]))
        taus.append(np.mean(t)); sibs.append(np.mean(s)); fars.append(np.mean(f))
    return np.array(taus), np.array(sibs), np.array(fars)


def test_stage_b_against_plain_loops(env):
    result, rows = A.stage_b(env['folder'], FAMILY, env['design'], env['manifest'])
    index = A.bootstrap_index(env['design']['master_seed'], 4)
    assert index.shape == (10000, 4) and index.min() == 0 and index.max() == 3
    assert np.array_equal(index, np.random.default_rng(np.random.SeedSequence([env['design']['master_seed'], 40])).integers(0, 4, size=(10000, 4)))
    for loss in A.LOSSES:
        tau, sib, far = by_hand(env, loss)
        got = result[loss]['overall']
        assert got['tau']['point'] == pytest.approx(tau.mean(), rel=1e-12) and got['sigma_sib']['point'] == pytest.approx(sib.mean(), rel=1e-12, abs=1e-15)
        assert got['lambda_sib']['point'] == pytest.approx(sib.mean() / tau.mean(), rel=1e-10) and got['lambda_far']['point'] == pytest.approx(far.mean() / tau.mean(), rel=1e-10)
        assert got['sib_minus_far_over_tau']['point'] == pytest.approx((sib.mean() - far.mean()) / tau.mean(), rel=1e-10)
        draws = sib[index].mean(axis=1) / tau[index].mean(axis=1)
        assert got['lambda_sib']['interval'] == pytest.approx(np.quantile(draws, [0.025, 0.975]).tolist(), rel=1e-10) and got['lambda_sib']['draws_dropped'] == 0
    assert len(rows) == 4 * 3 * 5 and {r['scope'] for r in rows} == set(A.SCOPES) and all(r['max_identity_residual'] < 1e-9 for r in rows)
    first = [r for r in rows if r['world'] == 'pilot_01' and r['loss'] == 'loss_target']
    assert [(r['n_exposed'], r['n_sib'], r['n_far']) for r in first] == [(16, 16, 32)] + [(4, 4, 8)] * 4
    strata = [result['loss_target'][f'stratum_{k}']['tau']['point'] for k in range(4)]
    assert np.mean(strata) == pytest.approx(result['loss_target']['overall']['tau']['point'], rel=1e-10)
    assert A.summarize(1.0, np.array([np.nan, 1.0, 3.0])) == dict(point=1.0, interval=[1.05, 2.95], draws_dropped=1)
    assert np.isnan(A.ratio(np.array([1.0]), np.array([0.0]))[0])


def test_family_analysis_and_g1(env, tmp_path, monkeypatch):
    rec = V.verify(SESSION, env['folder'], env['design'], env['bundle'])
    record_path = tmp_path / 'verification.json'
    record_path.write_text(json.dumps(rec))
    freeze = tmp_path / 'freeze.json'
    freeze.write_text(json.dumps(dict(design=dict(sha256=R.DESIGN_SHA), analysis_sha256=R.file_sha(A.__file__), scorer_sha256=R.file_sha(A.S.__file__),
                                      verifier_sha256=R.file_sha(V.__file__))))
    monkeypatch.setattr(A, 'FREEZE_RECORD', freeze)
    monkeypatch.setattr(A, 'RUN_COPIES', env['folder'].parent)
    result, rows = A.analyze(FAMILY, record_path, env['worlds'])
    assert result['family'] == FAMILY and result['selection'] == rec['selection'] and result['stage_b'] is not None and len(rows) == 60
    lam = result['stage_b']['loss_target']['overall']['lambda_sib']
    assert result['g1'] == dict(lambda_sib=lam, counts_for_g1=rec['selection']['flag'] is None,
                                interval_above_zero=bool(rec['selection']['flag'] is None and lam['interval'][0] > 0))
    out = A.write_family(result, rows, tmp_path / 'analysis')
    assert json.loads((out / 'RESULT.json').read_text())['run_id'] == rec['run_id'] and (out / 'RECORDS.csv').read_text().count('\n') == 61
    with pytest.raises(RuntimeError, match='analysed before'):
        A.write_family(result, rows, tmp_path / 'analysis')
    rewrite(env['folder'] / 'out/jobs' / f'f_eval_{FAMILY}_pilot_01' / 'result.json', lambda r: r.update(note='changed'))
    try:
        with pytest.raises(RuntimeError, match='changed after the verification'):
            A.analyze(FAMILY, record_path, env['worlds'])
    finally:
        rewrite(env['folder'] / 'out/jobs' / f'f_eval_{FAMILY}_pilot_01' / 'result.json', lambda r: r.pop('note'))
    monkeypatch.setattr(R, 'DESIGN', R.DESIGN)

    def family_file(f, lam, flag=None, lr=1e-6):
        folder = tmp_path / 'g1' / f
        folder.mkdir(parents=True)
        counts = flag is None and lr is not None
        g = dict(lambda_sib=lam, counts_for_g1=counts, interval_above_zero=bool(counts and lam is not None and lam['interval'][0] > 0))
        (folder / 'RESULT.json').write_text(json.dumps(dict(design_sha256=R.file_sha(R.DESIGN), family=f, g1=g, selection=dict(selected_lr=lr, flag=flag))))
    up, mixed = dict(point=0.2, interval=[0.05, 0.4], draws_dropped=0), dict(point=0.1, interval=[-0.02, 0.3], draws_dropped=0)
    family_file('qwen3_17b', up)
    family_file('eurollm_17b', mixed)
    with pytest.raises(RuntimeError, match='No result of the family'):
        A.g1(env['design'], tmp_path / 'g1')
    family_file('granite4_1b', up, flag='no_detectable_effect')
    res = A.g1(env['design'], tmp_path / 'g1')
    assert res['g1_passed'] is False and res['families_passing'] == ['qwen3_17b'] and res['families']['granite4_1b']['counts_for_g1'] is False
    shutil.rmtree(tmp_path / 'g1' / 'granite4_1b')
    family_file('granite4_1b', up)
    res = A.g1(env['design'], tmp_path / 'g1')
    assert res['g1_passed'] is True and res['families_passing'] == ['qwen3_17b', 'granite4_1b']


def test_no_test_mode_for_the_formal_entry_points():
    with pytest.raises(RuntimeError, match='no test mode'):
        V.main(['--session', SESSION, '--export', 'x', '--dest', 'y', '--record', 'z'])
    with pytest.raises(RuntimeError, match='no test mode'):
        A.main(['--g1'])
