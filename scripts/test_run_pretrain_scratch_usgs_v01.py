"""Tests of the session runner of the control pretrained from scratch in the streamflow domain (E8), in test mode on CPU with a
micro model, a toy corpus and the stand-in pack."""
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
pytest.importorskip('pyarrow')

import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_standin_v01 as T
import pretrain_scratch_usgs_v01 as U
import run_pretrain_scratch_usgs_v01 as R

SCALE = dict(steps=90, batch=8, repeats=2, size='tiny', selftest_steps=10, selftest_batch=8, selftest_repeats=1)
RUNNER = HERE / 'run_pretrain_scratch_usgs_v01.py'
SESSION = 'usgs_pilot'


def mode_env(tmp):
    plan, raw = T.toy_plan(tmp)
    manifest = T.stand_in_pack(tmp / 'pack')
    env = dict(os.environ, SCRATCH_TEST='1', SCRATCH_TEST_SCALE=json.dumps(SCALE), SCRATCH_CORPUS_DIR=str(raw), SCRATCH_TEST_PLAN=str(plan), SCRATCH_TEST_PACK=str(tmp / 'pack'),
               PYTHONDONTWRITEBYTECODE='1')
    return env, manifest


def listing(session, env):
    p = subprocess.run([sys.executable, str(RUNNER), '--session', session, '--list'], capture_output=True, text=True, env=env, timeout=120)
    return p, (json.loads(p.stdout) if p.returncode == 0 else None)


def run(session, job, out, env, check=True):
    p = subprocess.run([sys.executable, str(RUNNER), '--session', session, '--job', job, '--out', str(out)], capture_output=True, text=True, env=env, timeout=600)
    if check and p.returncode != 0:
        raise AssertionError(p.stdout[-800:] + p.stderr[-1500:])
    path = Path(out) / 'jobs' / job / 'result.json'
    return p, (json.loads(path.read_text()) if path.exists() else None)


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('scratch_usgs')
    env, manifest = mode_env(tmp)
    out = tmp / 'run' / 'out'
    out.mkdir(parents=True)
    jobs = listing(SESSION, env)[1]
    results = {j['id']: run(SESSION, j['id'], out, env)[1] for j in jobs}
    return dict(tmp=tmp, env=env, out=out, jobs=jobs, results=results, pack=manifest)


def test_job_lists_follow_the_design(session):
    ids = [j['id'] for j in session['jobs']]
    assert ids == ['gate_corpus', 'gate_selftest', 'world_01_C_r2', 'world_01_Q_r2', 'world_01_C2_r2', 'world_02_C_r2', 'world_02_Q_r2', 'world_02_C2_r2', 'world_01_C_r2_repeat']
    assert all(j['steps'] == SCALE['steps'] and j['size'] == 'tiny' for j in session['jobs'] if j['kind'] in ('train', 'repeat'))
    d = json.loads(R.DESIGN.read_text())
    assert list(d['sessions']) == ['usgs_pilot', 'usgs_confirm_a', 'usgs_confirm_b', 'usgs_confirm_c', 'usgs_confirm_d', 'usgs_confirm_e']
    assert d['sessions']['usgs_pilot'] == dict(kind='pilot', worlds=list(U.PILOT_WORLDS))
    assert [w for s in d['sessions'].values() if s['kind'] == 'confirmatory' for w in s['worlds']] == list(U.CONFIRMATORY_WORLDS)
    assert d['exposure']['repeats'] == U.REPEATS == 1000 and d['worlds']['partner'] == U.PARTNER and d['training']['steps'] == 72000
    rounds = {}
    for name in d['sessions']:
        jobs = listing(name, session['env'])[1]                                # test mode: a confirmatory session lists its jobs without the decision of the pilot
        run_jobs = [j for j in jobs if j['kind'] != 'gate']
        rounds[name] = [sum(j['round'] == k for j in run_jobs) for k in sorted({j['round'] for j in run_jobs})]
        arms = [(j['world'], j['arm']) for j in run_jobs if j['kind'] == 'train']
        assert arms == [(w, a) for w in d['sessions'][name]['worlds'] for a in ('C', 'Q', 'C2')] and [j['kind'] for j in run_jobs].count('repeat') == 1
        assert all(j['round'] == 1 for j in run_jobs if j['kind'] == 'train' and j['arm'] == 'C') and run_jobs[-1]['repeat_of'] == run_jobs[0]['id']
    assert rounds == dict(usgs_pilot=[2, 3, 2], usgs_confirm_a=[3, 4, 3], usgs_confirm_b=[3, 4, 3], usgs_confirm_c=[3, 4, 3], usgs_confirm_d=[2, 3, 2], usgs_confirm_e=[2, 3, 2])


def test_session_records(session):
    r = session['results']
    assert all(v['status'] == 'passed' and v['test_mode'] is True and v['rehearsal'] is False for v in r.values())
    assert all(sorted(v['sources']) == sorted(R.SOURCES) and v['pack_sha256'] == session['pack']['worlds_sha256'] for v in r.values())
    assert r['gate_corpus']['corpus']['real'] == 30 and r['gate_corpus']['corpus']['synthetic'] == 12 and r['gate_corpus']['gate_passed']
    st = r['gate_selftest']['selftest']
    assert (st['repeat_identical'], st['equals_reference'], st['steps'], st['arm'], st['world']) == (True, True, 10, 'Q', 'world_01')
    for w in U.PILOT_WORLDS:
        c, q, c2 = (r[f'{w}_{a}_r2']['record'] for a in ('C', 'Q', 'C2'))
        assert c['initial_state_sha256'] == q['initial_state_sha256'] == c2['initial_state_sha256'] and c['plan_sha256'] == q['plan_sha256'] == c2['plan_sha256']
        assert len({c['final_state_sha256'], q['final_state_sha256'], c2['final_state_sha256']}) == 3 and c['partner'] == U.PARTNER[w]
        for a in (q, c2):
            assert a['equal_to_control_outside_exposed_steps'] is True and a['steps_differing_from_control'] == a['exposed_steps'] == c['exposed_steps'] >= 1
        f = np.load(session['out'] / 'jobs' / f'{w}_Q_r2' / 'forecasts.npy')
        assert f.shape == (3, 64, 16) and np.isfinite(f).all() and D.file_sha(session['out'] / 'jobs' / f'{w}_Q_r2' / 'forecasts.npy') == q['forecasts_sha256']
    rep = r['world_01_C_r2_repeat']
    assert rep['repeat']['identical'] is True and rep['record']['final_state_sha256'] == r['world_01_C_r2']['record']['final_state_sha256']
    assert r['world_01_C_r2']['record']['seeds'] != r['world_02_C_r2']['record']['seeds']


def test_a_job_is_not_run_twice_and_unknown_jobs_are_refused(session):
    p, _ = run(SESSION, 'world_01_C_r2', session['out'], session['env'], check=False)
    assert p.returncode != 0 and 'FileExistsError' in p.stderr
    p, r = run(SESSION, 'world_03_C_r2', session['out'], session['env'], check=False)
    assert p.returncode != 0 and r is None and 'Unknown job' in p.stderr


def test_formal_mode_needs_the_freeze_and_the_decision_of_the_pilot(session, tmp_path, monkeypatch):
    formal = {k: v for k, v in session['env'].items() if not k.startswith('SCRATCH_TEST')}
    p, _ = run(SESSION, 'gate_selftest', tmp_path / 'out', formal, check=False)       # no test mode: a draft is refused; a frozen design needs the corpus gate and a GPU
    assert p.returncode != 0
    monkeypatch.setattr(R, 'PILOT_DECISION', tmp_path / 'decision.json')
    monkeypatch.setattr(R, 'TEST', False)
    d = json.loads(R.DESIGN.read_text())
    with pytest.raises(RuntimeError, match='pilot comes first'):
        R.job_list('usgs_confirm_a', d)
    R.PILOT_DECISION.write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, passes=False)))
    with pytest.raises(RuntimeError, match='did not pass'):
        R.job_list('usgs_confirm_a', d)
    R.PILOT_DECISION.write_text(json.dumps(dict(design_sha256='0' * 64, passes=True)))
    with pytest.raises(RuntimeError, match='another design'):
        R.job_list('usgs_confirm_a', d)
    R.PILOT_DECISION.write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, passes=True)))
    jobs = R.job_list('usgs_confirm_a', d)
    assert [j['id'] for j in jobs][2:5] == ['world_03_C_r1000', 'world_03_Q_r1000', 'world_03_C2_r1000'] and all(j['steps'] == 72000 for j in jobs[2:]) and len(jobs) == 12
    assert [j['id'] for j in R.job_list('usgs_pilot', d)][-1] == 'world_01_C_r1000_repeat'


def test_the_registered_functions_read_the_pack_of_this_study():
    import run_pretrain_scratch_v01 as R0
    R.configure()
    assert R0.PACK == R.PACK and R0.DESIGN_SHA == R.DESIGN_SHA and R.PACK == U.ROOT / U.PACK
    w = D.load_pack(R0.PACK, 'world_16')
    assert w['partner'] == 'world_03' and w['mask'].sum() == 16
