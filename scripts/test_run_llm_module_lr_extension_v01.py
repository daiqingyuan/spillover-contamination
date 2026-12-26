"""Tests of scripts/run_llm_module_lr_extension_v01.py in the CPU test mode of the pilot runner (a small random model; synthetic worlds)."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import run_llm_module_lr_extension_v01 as X
import run_llm_module_pilot_v01 as R
from test_prepare_llm_module_worlds_v01 import acquisition, build, similarity_file

FAMILY, SESSION = 'granite4_1b', 'granite4_1b_lrx'


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_lrx')
    acq = acquisition(tmp / 'acq')
    build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA, X.DESIGN_SHA
    R.DESIGN_SHA = X.DESIGN_SHA = None                      # the test mode runs with the designs as they are, pinned or not
    x, d = X.design()
    jobs = X.job_list(SESSION, x, d)
    for job in jobs:
        X.main(['--session', SESSION, '--job', job['id'], '--out', str(tmp / 'out'), '--worlds', str(tmp / 'worlds')])
    try:
        yield dict(tmp=tmp, worlds=tmp / 'worlds', x=x, d=d, jobs=jobs, reports={j['id']: R.read_result(tmp / 'out', j['id']) for j in jobs})
    finally:
        R.DESIGN_SHA, X.DESIGN_SHA = saved


def test_job_list(env):
    x, d, jobs = env['x'], env['d'], env['jobs']
    ids = [j['id'] for j in jobs]
    assert X.sessions(d) == ['qwen3_17b_lrx', 'eurollm_17b_lrx', 'granite4_1b_lrx'] and len(jobs) == 13 == x['sessions']['jobs_per_session'] and len(set(ids)) == 13
    assert ids[:3] == ['gate_granite4_1b', 'f_eval_granite4_1b_pilot_01', 'f_eval_granite4_1b_pilot_02']
    assert ids[3:11] == [f'train_granite4_1b_{w}_{p}_x{i}' for w in ('pilot_01', 'pilot_02') for i in (0, 1) for p in ('C', 'Z')]
    assert ids[11:] == ['train_granite4_1b_pilot_01_C_x0_again', 'train_granite4_1b_pilot_01_C_pilot_lr0']
    assert [j['lr'] for j in jobs[3:11]] == [1e-08, 1e-08, 3e-08, 3e-08] * 2 and jobs[11]['lr'] == 1e-08 and jobs[12]['lr'] == 1e-07 == d['learning_rate_rule']['grid'][0]
    assert x['grid_union'] == [1e-08, 3e-08, 1e-07, 3e-07, 1e-06, 3e-06, 1e-05] and all(j.get('stage') == 'A' for j in jobs[3:]) and not any('repeat_of' in j for j in jobs)
    assert {j['kind'] for j in jobs} == {'gate', 'f_eval', 'train'}            # the kinds that the job cell of the pilot notebook knows
    with pytest.raises(RuntimeError, match='Unknown session'):
        X.job_list('granite4_1b_pilot', x, d)


def test_a_session_in_the_test_mode(env):
    reports = env['reports']
    assert all(r['status'] == 'passed' and r['test_mode'] and r['rehearsal'] is False and r['design_frozen'] is False for r in reports.values())
    assert all(r['runner_sha256'] == R.file_sha(X.__file__) and r['pilot_runner_sha256'] == R.file_sha(R.__file__) and r['design_sha256'] == R.file_sha(X.DESIGN)
               and r['pilot_design_sha256'] == R.file_sha(R.DESIGN) and r['worlds_manifest_sha256'] == R.file_sha(env['worlds'] / 'manifest.json') for r in reports.values())
    assert len({r['initial_state_sha256'] for r in reports.values()}) == 1 and reports['gate_granite4_1b']['gate_passed'] is True
    for job in env['jobs'][3:]:
        r = reports[job['id']]
        assert r['learning_rates'] == [job['lr'] * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(R.TEST_STEPS)] and r['steps_completed'] == R.TEST_STEPS
        assert r['final_state_sha256'] != r['initial_state_sha256'] and len(r['intended_batches']) == 96 and r['evaluation']['finite'] is True
    first, again = reports['train_granite4_1b_pilot_01_C_x0'], reports['train_granite4_1b_pilot_01_C_x0_again']
    assert again['repeat'] == dict(of='train_granite4_1b_pilot_01_C_x0', identical=True) and again['final_state_sha256'] == first['final_state_sha256']
    assert 'repeat' not in reports['train_granite4_1b_pilot_01_C_pilot_lr0']
    states = [reports[f'train_granite4_1b_pilot_01_{p}_x{i}']['final_state_sha256'] for i in (0, 1) for p in ('C', 'Z')]
    assert len(set(states)) == 4                                                # the learning rate and the policy both change the model


def test_the_jobs_are_jobs_of_the_pilot_runner(env):
    """The same training through the pilot runner gives the same model: the extension adds no training code."""
    tmp, d = env['tmp'], env['d']
    for job_id in ('f_eval_granite4_1b_pilot_01', 'train_granite4_1b_pilot_01_C_lr0'):
        R.main(['--session', 'granite4_1b_pilot', '--job', job_id, '--out', str(tmp / 'pilot_out'), '--worlds', str(tmp / 'worlds')])
    f_pilot, c_pilot = (R.read_result(tmp / 'pilot_out', j) for j in ('f_eval_granite4_1b_pilot_01', 'train_granite4_1b_pilot_01_C_lr0'))
    f_ext, c_ext = env['reports']['f_eval_granite4_1b_pilot_01'], env['reports']['train_granite4_1b_pilot_01_C_pilot_lr0']
    assert f_pilot['evaluation']['arrays'] == f_ext['evaluation']['arrays'] and c_pilot['initial_state_sha256'] == c_ext['initial_state_sha256']
    assert c_pilot['final_state_sha256'] == c_ext['final_state_sha256'] and c_pilot['losses'] == c_ext['losses'] and c_pilot['evaluation']['arrays'] == c_ext['evaluation']['arrays']
    assert c_pilot['intended_batches'] == c_ext['intended_batches'] and c_pilot['learning_rates'] == c_ext['learning_rates']
    assert X.R is R and 'def train' not in open(X.__file__).read() and 'def evaluate' not in open(X.__file__).read()


def test_refusals(env, monkeypatch):
    with pytest.raises(RuntimeError, match='Unknown job'):
        X.main(['--session', SESSION, '--job', 'train_granite4_1b_pilot_01_C_lr0', '--out', str(env['tmp'] / 'out2'), '--worlds', str(env['worlds'])])
    with pytest.raises(FileExistsError):                                        # a job is run once
        X.main(['--session', SESSION, '--job', 'f_eval_granite4_1b_pilot_01', '--out', str(env['tmp'] / 'out'), '--worlds', str(env['worlds'])])
    monkeypatch.setattr(X, 'DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='differs from the frozen one'):
        X.design()
    monkeypatch.setattr(X, 'DESIGN_SHA', None)
    monkeypatch.setattr(R, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='not frozen; only the test mode'):
        X.design()
    monkeypatch.setattr(R, 'TEST_MODE', True)
    monkeypatch.setattr(R, 'REHEARSAL', True)
    with pytest.raises(RuntimeError, match='no rehearsal mode'):
        X.design()


def test_a_nonfinite_training_ends_the_job_only(env, monkeypatch):
    job_id = 'train_granite4_1b_pilot_02_Z_x1'
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', job_id)
    X.main(['--session', SESSION, '--job', job_id, '--out', str(env['tmp'] / 'out3'), '--worlds', str(env['worlds'])])
    r = R.read_result(env['tmp'] / 'out3', job_id)
    assert r['status'] == 'nonfinite' and 'evaluation' not in r and r['nonfinite']['stage'] in ('loss', 'gradient')
