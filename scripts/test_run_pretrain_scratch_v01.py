"""Tests of the session runner of the from-scratch pretraining control (draft), in test mode on CPU with a micro model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
pytest.importorskip('torch')
pytest.importorskip('chronos')
pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq

import pretrain_scratch_data_v01 as D
import run_pretrain_scratch_v01 as R

SCALE = dict(steps=90, batch=8, repeats=2, size='tiny', selftest_steps=10, selftest_batch=8, selftest_repeats=1, speed_test_steps=30, timed_from_step=10)
RUNNER = HERE / 'run_pretrain_scratch_v01.py'


def toy_plan(tmp):
    rng = np.random.default_rng(0)
    def write(rel, n):
        path = tmp / 'raw' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        series = [list(map(float, 5 + np.sin(np.arange(L) / 3.0) + 0.1 * rng.normal(size=L))) for L in rng.integers(D.NEED, D.NEED + 90, size=n)]
        pq.write_table(pa.table({'id': [str(i) for i in range(n)], 'target': series}), path)
        return dict(path=rel, bytes=path.stat().st_size, sha256=D.file_sha(path))
    plan = dict(shares=dict(real=0.9, synthetic=0.1), real=[dict(config='a', columns=['target'], files=[write('a/train-0.parquet', 30)])],
                synthetic=dict(config='s', columns=['target'], files=[write('s/train-0.parquet', 12)]))
    (tmp / 'plan.json').write_text(json.dumps(plan))
    return tmp / 'plan.json', tmp / 'raw'


def run(session, job, out, env, check=True):
    cmd = [sys.executable, str(RUNNER), '--session', session, '--job', job, '--out', str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if check and p.returncode != 0:
        raise AssertionError(p.stdout[-800:] + p.stderr[-1500:])
    path = out / 'jobs' / job / 'result.json'
    return p, (json.loads(path.read_text()) if path.exists() else None)


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('scratch')
    plan, raw = toy_plan(tmp)
    env = dict(os.environ, SCRATCH_TEST='1', SCRATCH_TEST_SCALE=json.dumps(SCALE), SCRATCH_CORPUS_DIR=str(raw), SCRATCH_TEST_PLAN=str(plan), PYTHONDONTWRITEBYTECODE='1')
    out = tmp / 'run' / 'out'
    out.mkdir(parents=True)
    jobs = json.loads(subprocess.run([sys.executable, str(RUNNER), '--session', 'pilot_r10', '--list'], capture_output=True, text=True, env=env, check=True).stdout)
    results = {j['id']: run('pilot_r10', j['id'], out, env)[1] for j in jobs}
    return dict(tmp=tmp, env=env, out=out, jobs=jobs, results=results)


def test_job_list_orders_gates_arms_and_one_repeat(session):
    ids = [j['id'] for j in session['jobs']]
    assert ids == ['gate_corpus', 'gate_selftest', 'world_01_C_r10', 'world_01_Q_r10', 'world_01_C2_r10', 'world_02_C_r10', 'world_02_Q_r10', 'world_02_C2_r10',
                   'world_01_C_r10_repeat']
    assert all(j['steps'] == SCALE['steps'] for j in session['jobs'] if j['kind'] in ('train', 'repeat'))
    d = json.loads(R.DESIGN.read_text())
    assert [s for s in d['sessions']] == ['pilot_r10', 'pilot_r100', 'pilot_r1000', 'confirm_a', 'confirm_b', 'confirm_c', 'rehearsal', 'rehearsal2', 'rehearsal3']
    run_jobs = [dict(j) for j in session['jobs'][2:]]
    planned = R.with_rounds([{k: v for k, v in j.items() if k != 'round'} for j in run_jobs[:-1]], {k: v for k, v in run_jobs[-1].items() if k != 'round'}, d['execution']['parallel'])
    assert planned == run_jobs and all(j['round'] >= 1 for j in run_jobs) and 'round' not in session['jobs'][0]
    assert sorted(w for s in d['sessions'].values() if s['kind'] == 'confirmatory' for w in s['worlds']) == list(D.CONFIRMATORY_WORLDS)


def test_session_records(session):
    r = session['results']
    assert all(v['status'] == 'passed' and v['test_mode'] is True for v in r.values())
    assert r['gate_corpus']['corpus']['real'] == 30 and r['gate_corpus']['corpus']['synthetic'] == 12 and r['gate_corpus']['gate_passed']
    assert r['gate_selftest']['selftest'] == dict(repeat_identical=True, equals_reference=True, final_state_sha256=r['gate_selftest']['selftest']['final_state_sha256'], steps=10, arm='Q', world='world_01')
    for w in ('world_01', 'world_02'):
        c, q, c2 = (r[f'{w}_{a}_r10']['record'] for a in ('C', 'Q', 'C2'))
        assert c['initial_state_sha256'] == q['initial_state_sha256'] == c2['initial_state_sha256'] and c['plan_sha256'] == q['plan_sha256'] == c2['plan_sha256']
        assert len({c['final_state_sha256'], q['final_state_sha256'], c2['final_state_sha256']}) == 3
        assert q['equal_to_control_outside_exposed_steps'] and q['steps_differing_from_control'] == q['exposed_steps'] >= 1
        assert c2['equal_to_control_outside_exposed_steps'] and c2['steps_differing_from_control'] == c2['exposed_steps']
        assert c['corpus_digest'] == r['gate_corpus']['corpus']['digest'] and c['partner'] == D.PARTNER[w]
    rep = r['world_01_C_r10_repeat']
    assert rep['repeat']['identical'] and rep['record']['final_state_sha256'] == r['world_01_C_r10']['record']['final_state_sha256']
    job_dir = session['out'] / 'jobs' / 'world_02_Q_r10'
    assert np.load(job_dir / 'forecasts.npy').shape == (3, 64, 16) and np.load(job_dir / 'losses_binned.npy').shape == (90,)
    big = session['out'].parent / 'big' / 'world_02_Q_r10'
    assert np.load(big / 'digests.npy').shape == (90, 32) and not (job_dir / 'digests.npy').exists()
    world = D.load_pack(R.PACK, 'world_02')
    assert np.isfinite(D.unit_losses(np.load(job_dir / 'forecasts.npy'), world)).all()


def test_speed_test_and_the_steps_rule(session):
    out = session['tmp'] / 'speed' / 'out'
    out.mkdir(parents=True)
    for job in ('gate_corpus', 'speed_world_01'):
        p, res = run('rehearsal', job, out, session['env'])
    assert res['status'] == 'passed' and res['speed']['timed_from_step'] == 10 and res['speed']['timed_to_step'] == 30 and res['speed']['seconds_per_1000_steps'] > 0
    d = json.loads(R.DESIGN.read_text())
    assert R.steps_rule(d, 18.0) == dict(steps=200000, proceed=True)             # fast enough: the maximum
    assert R.steps_rule(d, 25.0) == dict(steps=144000, proceed=True)             # 3600 / 25 = 144 thousand steps
    assert R.steps_rule(d, 71.9) == dict(steps=50000, proceed=True) and R.steps_rule(d, 72.1) == dict(steps=49000, proceed=False)
    assert d['training']['steps'] == 72000 == R.steps_rule(d, 49.895)['steps'] and R.steps_rule(d, 48.924)['steps'] == 73000 and 'speed' not in d['sessions']   # the steps of the design


def test_refusals(session):
    env, tmp = session['env'], session['tmp']
    out = tmp / 'refuse' / 'out'
    out.mkdir(parents=True)
    run('pilot_r10', 'gate_corpus', out, env)
    p, res = run('pilot_r10', 'world_01_Q_r10', out, env, check=False)             # a treated arm before its control
    assert p.returncode != 0 and res['status'] == 'failed' and 'control of this world has not run' in res['error_message']
    p, res = run('pilot_r10', 'world_01_Q_r10', out, env, check=False)             # a job directory is never reused
    assert p.returncode != 0
    p, _ = run('pilot_r10', 'world_09_C_r10', out, env, check=False)               # not a job of this session
    assert p.returncode != 0 and 'Unknown job' in p.stderr
    formal = {k: v for k, v in env.items() if not k.startswith('SCRATCH_TEST')}
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'pilot_r10', '--list'], capture_output=True, text=True, env=formal)
    assert p.returncode == 0 and {j['steps'] for j in json.loads(p.stdout)[2:]} == {72000}      # outside test mode the steps are those of the design
    if not (R.PILOT_RECORDS / 'PILOT_r10.json').exists():                                       # a pilot with more repeats waits for the decision on the one before
        p = subprocess.run([sys.executable, str(RUNNER), '--session', 'pilot_r100', '--list'], capture_output=True, text=True, env=formal)
        assert p.returncode != 0 and 'decided first' in p.stderr
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'pilot_r10', '--job', 'gate_corpus', '--out', str(tmp / 'formal')], capture_output=True, text=True, env=formal)
    assert p.returncode != 0 and (R.DESIGN_SHA is not None or 'not frozen' in p.stderr)         # before the freeze no formal job starts; the toy corpus is never the corpus of the design


def test_rehearsal_session_trains_the_control_only(session):
    env = dict(session['env'])
    jobs = json.loads(subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal', '--list'], capture_output=True, text=True, env=env, check=True).stdout)
    assert [j['id'] for j in jobs] == ['gate_corpus', 'gate_selftest', 'speed_world_01', 'world_01_C_r10', 'world_01_C_r10_repeat']
    assert {j.get('arm') for j in jobs if j['kind'] in ('train', 'repeat')} == {'C'}
    formal = {k: v for k, v in env.items() if not k.startswith('SCRATCH_TEST')}
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal', '--list'], capture_output=True, text=True, env=formal)
    assert p.returncode != 0 and 'only in rehearsal mode' in p.stderr
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal', '--list'], capture_output=True, text=True, env=dict(formal, SCRATCH_REHEARSAL='1'))
    assert p.returncode == 0 and json.loads(p.stdout)[3]['steps'] == 3000
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'pilot_r10', '--job', 'gate_corpus', '--out', str(session['tmp'] / 'x')], capture_output=True, text=True,
                       env=dict(formal, SCRATCH_REHEARSAL='1'))
    assert p.returncode != 0 and ('not frozen' in p.stderr or 'rehearsal sessions only' in p.stderr)      # rehearsal mode never runs a formal session


def test_rounds_put_the_worlds_of_an_arm_side_by_side():
    def rounds(worlds, parallel):
        jobs = [dict(id=f'{w}_{a}', world=w, arm=a) for w in worlds for a in ('C', 'Q', 'C2')]
        out = R.with_rounds(jobs, dict(id='rep'), parallel)
        assert [j['id'] for j in out] == [f'{w}_{a}' for w in worlds for a in ('C', 'Q', 'C2')] + ['rep']          # the order of the list is kept
        r = {j['id']: j['round'] for j in out}
        assert r['rep'] > r[worlds[0] + '_C'] and all(r[w + '_C'] < r[w + '_Q'] < r[w + '_C2'] for w in worlds)  # a control ends before what needs it starts
        assert max(sum(v == k for v in r.values()) for k in set(r.values())) <= parallel
        return [r[f'{w}_{a}'] for a in ('C', 'Q', 'C2') for w in worlds] + [r['rep']]
    assert rounds(['a', 'b'], 1) == [1, 2, 3, 4, 5, 6, 7]
    assert rounds(['a', 'b'], 2) == [1, 1, 2, 2, 3, 3, 4]                # the group of arm Q is full: the repeat runs last, alone
    assert rounds(['a', 'b'], 3) == [1, 1, 2, 2, 3, 3, 2]                # room beside arm Q
    assert rounds(['a', 'b', 'c'], 2) == [1, 1, 2, 3, 3, 4, 5, 5, 6, 4]
    assert rounds(['a', 'b', 'c'], 3) == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4]
    assert rounds(['a', 'b', 'c'], 4) == [1, 1, 1, 2, 2, 2, 3, 3, 3, 2]
    for bad in (0, 5, True, '2', 2.0, None):
        with pytest.raises(RuntimeError):
            rounds(['a', 'b'], bad)


def test_second_rehearsal_runs_speed_tests_side_by_side(session):
    env = dict(session['env'])
    listing = [sys.executable, str(RUNNER), '--session', 'rehearsal2', '--list']
    jobs = json.loads(subprocess.run(listing, capture_output=True, text=True, env=env, check=True).stdout)
    probes = jobs[2:]
    assert [j['id'] for j in jobs[:2]] == ['gate_corpus', 'gate_selftest'] and all(j['kind'] == 'speed' for j in probes) and len({j['id'] for j in probes}) == 10
    assert [sum(j['round'] == k for j in probes) for k in (1, 2, 3, 4)] == [1, 2, 3, 4] and {j['world'] for j in probes} == set(D.PILOT_WORLDS)
    out = session['tmp'] / 'rehearsal2' / 'out'
    out.mkdir(parents=True)
    run('rehearsal2', 'gate_corpus', out, env)
    group = [j for j in probes if j['round'] == 3]
    procs = [subprocess.Popen([sys.executable, str(RUNNER), '--session', 'rehearsal2', '--job', j['id'], '--out', str(out)], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, env=env) for j in group]
    assert [p.wait(timeout=900) for p in procs] == [0, 0, 0]
    res = [json.loads((out / 'jobs' / j['id'] / 'result.json').read_text()) for j in group]
    assert all(r['status'] == 'passed' and r['speed']['seconds_per_1000_steps'] > 0 for r in res)
    assert [j['world'] for j in group] == ['world_01', 'world_02', 'world_01']
    assert res[0]['record'] == res[2]['record'] and res[0]['record']['final_state_sha256'] != res[1]['record']['final_state_sha256']   # one world twice, side by side
    formal = {k: v for k, v in env.items() if not k.startswith('SCRATCH_TEST')}
    p = subprocess.run(listing, capture_output=True, text=True, env=formal)
    assert p.returncode != 0 and 'only in rehearsal mode' in p.stderr
    p = subprocess.run(listing, capture_output=True, text=True, env=dict(formal, SCRATCH_REHEARSAL='1'))
    assert p.returncode == 0 and len(json.loads(p.stdout)) == 12


def test_third_rehearsal_lists_full_length_controls(session):
    formal = {k: v for k, v in session['env'].items() if not k.startswith('SCRATCH_TEST')}
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal3', '--list'], capture_output=True, text=True, env=dict(formal, SCRATCH_REHEARSAL='1'))
    jobs = json.loads(p.stdout)
    assert [j['id'] for j in jobs[:2]] == ['gate_corpus', 'gate_selftest']
    assert [(j['id'], j['kind'], j['arm'], j['steps'], j['round']) for j in jobs[2:]] == [('world_01_C_r10', 'train', 'C', 72000, 1), ('world_02_C_r10', 'train', 'C', 72000, 1)]
    p = subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal3', '--list'], capture_output=True, text=True, env=formal)
    assert p.returncode != 0 and 'only in rehearsal mode' in p.stderr


def test_a_pilot_with_more_repeats_needs_the_failed_decisions_before_it(tmp_path, monkeypatch):
    d = json.loads(R.DESIGN.read_text())
    assert R.earlier_pilot_records(d, 10) == [] and [p.name for p in R.earlier_pilot_records(d, 1000)] == ['PILOT_r10.json', 'PILOT_r100.json']
    monkeypatch.setattr(R, 'PILOT_RECORDS', tmp_path)
    R.require_earlier_pilots_failed(d, 10)
    with pytest.raises(RuntimeError, match='decided first'):
        R.require_earlier_pilots_failed(d, 100)
    (tmp_path / 'PILOT_r10.json').write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, rule=dict(passes=True))))
    with pytest.raises(RuntimeError, match='did not fail'):
        R.require_earlier_pilots_failed(d, 100)
    (tmp_path / 'PILOT_r10.json').write_text(json.dumps(dict(design_sha256='another design', rule=dict(passes=False))))
    with pytest.raises(RuntimeError, match='did not fail'):
        R.require_earlier_pilots_failed(d, 100)
    (tmp_path / 'PILOT_r10.json').write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, rule=dict(passes=False))))
    R.require_earlier_pilots_failed(d, 100)
    with pytest.raises(RuntimeError, match='decided first'):
        R.require_earlier_pilots_failed(d, 1000)


def test_the_training_constants_of_the_design_bind_the_job_module(monkeypatch):
    import pretrain_scratch_job_v01 as J
    R.design()
    monkeypatch.setattr(J, 'LEARNING_RATE', 3e-3)
    with pytest.raises(RuntimeError, match='training constants'):
        R.design()


def test_third_rehearsal_runs_its_controls_side_by_side(session):
    env, out = dict(session['env']), session['tmp'] / 'rehearsal3' / 'out'
    out.mkdir(parents=True)
    jobs = json.loads(subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal3', '--list'], capture_output=True, text=True, env=env, check=True).stdout)
    for j in jobs[:2]:
        run('rehearsal3', j['id'], out, env)
    procs = [subprocess.Popen([sys.executable, str(RUNNER), '--session', 'rehearsal3', '--job', j['id'], '--out', str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
             for j in jobs[2:]]
    assert [p.wait(timeout=900) for p in procs] == [0, 0]
    res = [json.loads((out / 'jobs' / j['id'] / 'result.json').read_text()) for j in jobs[2:]]
    assert all(r['status'] == 'passed' and r['record']['arm'] == 'C' and r['record']['steps'] == SCALE['steps'] for r in res) and [r['record']['world'] for r in res] == list(D.PILOT_WORLDS)
    assert all((out.parent / 'big' / j['id'] / n).exists() for j in jobs[2:] for n in ('digests.npy', 'losses.npy')) and all((out / 'jobs' / j['id'] / 'forecasts.npy').exists() for j in jobs[2:])
