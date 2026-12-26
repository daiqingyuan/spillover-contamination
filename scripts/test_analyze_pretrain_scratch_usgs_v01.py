"""Tests of the stage records and of the analysis of the control pretrained from scratch in the streamflow domain (E8), on
constructed forecasts for the worlds of the stand-in pack. No model is trained."""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pretrain_scratch_usgs_v01 as A
import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_standin_v01 as T
import pretrain_scratch_usgs_v01 as U
import run_pretrain_scratch_usgs_v01 as R

T0 = datetime.datetime(2027, 1, 1, tzinfo=datetime.timezone.utc)
stamp = lambda hours: (T0 + datetime.timedelta(hours=hours)).isoformat()


@pytest.fixture(scope='module')
def pack(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('standin')
    T.stand_in_pack(tmp / 'pack')
    return tmp / 'pack'


def forecasts(w, seed, control_error=0.5, exposed_factor=0.1, sibling_factor=0.6, far_factor=1.0):
    """Constructed forecasts [3, 64, 16] of the three arms: the control misses the targets by control_error scales; arm Q keeps
    exposed_factor of the error at exposed units, sibling_factor at their siblings and far_factor at far units (pre period);
    the placebo arm changes the errors of every unit by about one per cent."""
    rng = np.random.default_rng(seed)
    err = control_error * rng.normal(size=(3, 64, 16)) * w['scale'][None, :, None]
    mask = w['mask'] == 1
    sib = (~mask) & mask[np.arange(64) ^ 1]
    far = (~mask) & ~mask[np.arange(64) ^ 1]
    q = err.copy()
    q[0, mask], q[0, sib], q[0, far] = q[0, mask] * exposed_factor, q[0, sib] * sibling_factor, q[0, far] * far_factor
    c2 = err * (1 + 0.01 * rng.normal(size=(3, 64, 1)))
    return {arm: w['targets'] + e for arm, e in (('C', err), ('Q', q), ('C2', c2))}


def make_session(root, pack, session, stage, worlds, started, seed=0, **kw):
    """A run copy with constructed forecasts and its verification record under root/sessions."""
    run = root / 'run_copies' / f'pretrain_scratch_{session}_T'
    (run / 'evidence').mkdir(parents=True)
    (run / 'evidence/run.json').write_text(json.dumps(dict(started_utc=stamp(started))))
    jobs = {}
    for i, name in enumerate(worlds):
        f = forecasts(U.load_pack(pack, name), seed + U.number(name), **kw)
        for arm, value in f.items():
            path = run / 'out/jobs' / f'{name}_{arm}_r1000' / 'forecasts.npy'
            path.parent.mkdir(parents=True)
            np.save(path, value)
            jobs[f'{name}_{arm}_r1000'] = dict(forecasts_sha256=D.file_sha(path))
    rec = dict(status='passed_session_export_verification', session=session, stage=stage, evidence=True, design_sha256=R.DESIGN_SHA, verifier_sha256='v' * 64,
               run_copy=str(run), run_id=run.name, training_jobs=jobs)
    path = root / 'sessions' / f'{session}_verification.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return run


@pytest.fixture()
def study(pack, tmp_path):
    d = json.loads(R.DESIGN.read_text())
    make_session(tmp_path, pack, 'usgs_pilot', 'pilot', d['worlds']['pilot'], started=0)
    for k, (name, s) in enumerate((n, s) for n, s in d['sessions'].items() if s['kind'] == 'confirmatory'):
        make_session(tmp_path, pack, name, 'confirmatory', s['worlds'], started=10 + k)
    decision = dict(design_sha256=R.DESIGN_SHA, passes=True, created_utc=stamp(5))
    return dict(d=d, root=tmp_path, pack=pack, decision=decision)


def test_pilot_result_reads_exposed_units_and_the_control(study):
    s = study
    r = A.pilot_result(s['d'], evidence=s['root'], pack=s['pack'], verifier_sha='v' * 64)
    assert r['passes'] is True and r['rule']['conditions'] == dict(competent_simple=True, competent_public=True, exposure=True, consistent=True, placebo=True)
    assert r['repeats'] == 1000 and sorted(r['per_world']) == ['world_01', 'world_02'] and r['looked_at'] == 'exposed units and the control model only'
    assert all(v['exposure_effect'] < 0 and abs(v['placebo_effect']) < 0.05 for v in r['per_world'].values())
    assert sorted(r['rule']['public_means']) == sorted(U.FAMILIES) and 0.5 < r['rule']['public_mean'] < 1.2          # the base forecasts pinned by the design
    assert not any(k in json.dumps(r) for k in ('sigma_sib', 'sigma_far'))


def test_a_weak_control_does_not_pass_the_pilot(study, tmp_path):
    s = study
    root = tmp_path / 'weak'
    make_session(root, s['pack'], 'usgs_pilot', 'pilot', s['d']['worlds']['pilot'], started=0, control_error=4.0)
    r = A.pilot_result(s['d'], evidence=root, pack=s['pack'])
    assert r['passes'] is False and r['rule']['conditions']['competent_simple'] is False and r['rule']['conditions']['competent_public'] is False
    assert r['rule']['conditions']['exposure'] is True


def test_confirmatory_result(study):
    s = study
    r = A.confirmatory_result(s['d'], s['decision'], evidence=s['root'], pack=s['pack'], verifier_sha='v' * 64)
    assert r['readings'] == dict(R1_exposure='established', R2_siblings='established', R3_far_units='equivalent') and r['interpretable'] is True
    assert r['worlds'] == list(U.CONFIRMATORY_WORLDS) and sorted(r['per_world']) == sorted(U.CONFIRMATORY_WORLDS) and len(r['sessions']) == 5
    assert r['competence']['worlds'] == 13 and r['competence']['worlds_needed'] == 10 and r['competence']['competent'] is True
    assert r['tests']['tau']['p_two_sided'] == 2 / 8192 and r['tests']['sib_minus_far']['worlds_below_0'] == 13 and r['siblings_themselves_improved'] is True
    assert all(abs(v['Q']['sigma_far']) < 1e-12 and v['Q']['tau'] < 0 and v['Q']['sigma_sib'] < 0 for v in r['per_world'].values())
    desc = r['descriptive']
    assert sorted(desc['by_stratum']) == [f'stratum_{k}' for k in range(4)] and all(v['Q']['sib_minus_far']['worlds_below_0'] == 13 for v in desc['by_stratum'].values())
    assert sum(v['n_far'] for v in desc['far_units_by_distance'].values()) == 13 * 32 and list(desc['far_units_by_distance']) == list(U.DISTANCE_BINS)
    masked = desc['flagged_target_days_masked']
    assert masked['Q']['tau']['worlds'] == 13 and masked['Q']['tau']['mean'] < 0 and masked['Q']['sib_minus_far']['sign_flip']['worlds'] == 13
    assert sorted(desc['continued_training_same_date']) == sorted(U.FAMILIES) and all(v['tau'] < 0 for v in desc['continued_training_same_date'].values())
    assert set(desc['post_periods']) == {'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far'}
    assert abs(r['pooled']['lambda_far']['point']) < 1e-9 and 0 < r['pooled']['sib_minus_far_over_tau']['point'] < 1


def test_siblings_like_far_units_leave_r2_not_established(study, tmp_path):
    s = study
    root = tmp_path / 'null'
    for k, (name, spec) in enumerate((n, x) for n, x in s['d']['sessions'].items() if x['kind'] == 'confirmatory'):
        make_session(root, s['pack'], name, 'confirmatory', spec['worlds'], started=10 + k, sibling_factor=1.0)
    r = A.confirmatory_result(s['d'], s['decision'], evidence=root, pack=s['pack'])
    assert r['readings']['R1_exposure'] == 'established' and r['readings']['R2_siblings'] == 'not established' and r['siblings_themselves_improved'] is False
    weak = tmp_path / 'weak'
    for k, (name, spec) in enumerate((n, x) for n, x in s['d']['sessions'].items() if x['kind'] == 'confirmatory'):
        make_session(weak, s['pack'], name, 'confirmatory', spec['worlds'], started=10 + k, control_error=4.0)
    r = A.confirmatory_result(s['d'], s['decision'], evidence=weak, pack=s['pack'])
    assert r['interpretable'] is False and r['competence']['competent'] is False and r['readings']['R1_exposure'] == 'established' and 'not interpreted' in r['note']


def test_order_and_pins_are_required(study):
    s = study
    kw = dict(evidence=s['root'], pack=s['pack'])
    with pytest.raises(RuntimeError, match='did not pass'):
        A.confirmatory_result(s['d'], dict(s['decision'], passes=False), **kw)
    with pytest.raises(RuntimeError, match='another design'):
        A.confirmatory_result(s['d'], dict(s['decision'], design_sha256='0' * 64), **kw)
    with pytest.raises(RuntimeError, match='before the pilot was decided'):
        A.confirmatory_result(s['d'], dict(s['decision'], created_utc=stamp(12)), **kw)
    with pytest.raises(RuntimeError, match='another verifier'):
        A.confirmatory_result(s['d'], s['decision'], verifier_sha='w' * 64, **kw)
    path = s['root'] / 'run_copies/pretrain_scratch_usgs_confirm_c_T/out/jobs/world_11_Q_r1000/forecasts.npy'
    f = np.load(path)
    f[0, 0, 0] += 1.0
    np.save(path, f)
    with pytest.raises(RuntimeError, match='Forecasts differ'):
        A.confirmatory_result(s['d'], s['decision'], **kw)
    rec = s['root'] / 'sessions/usgs_confirm_a_verification.json'
    rec.write_text(json.dumps(dict(json.loads(rec.read_text()), stage='pilot')))
    with pytest.raises(RuntimeError, match='another stage'):
        A.confirmatory_result(s['d'], s['decision'], **kw)
    rec.rename(rec.with_name('moved.json'))
    with pytest.raises(RuntimeError, match='No verification record'):
        A.confirmatory_result(s['d'], s['decision'], **kw)


def test_pilot_worlds_are_exploratory(study):
    s = study
    r = A.pilot_worlds_result(s['d'], evidence=s['root'], pack=s['pack'])
    assert r['status'].startswith('exploratory') and sorted(r['per_world']) == ['world_01', 'world_02'] and 'tests' not in r
    assert all(v['sib_minus_far'] < 0 for v in r['per_world'].values())


def test_main_writes_each_record_once(study, monkeypatch, tmp_path):
    s = study
    ev, decision = tmp_path / 'evidence', tmp_path / 'decision.json'
    monkeypatch.setattr(A, 'EVIDENCE', ev)
    monkeypatch.setattr(R, 'PILOT_DECISION', decision)
    monkeypatch.setattr(R, 'design', lambda: s['d'])
    monkeypatch.setattr(R, 'frozen', lambda d: True)
    monkeypatch.setattr(R, 'require_frozen_files', lambda: dict(scripts={A.VERIFIER: 'v' * 64}))
    real_pilot, real_conf, real_worlds = A.pilot_result, A.confirmatory_result, A.pilot_worlds_result
    monkeypatch.setattr(A, 'pilot_result', lambda d, verifier_sha=None: real_pilot(d, evidence=s['root'], pack=s['pack'], verifier_sha=verifier_sha))
    monkeypatch.setattr(A, 'confirmatory_result', lambda d, dec, verifier_sha=None: real_conf(d, dict(dec, created_utc=stamp(5)), evidence=s['root'], pack=s['pack'], verifier_sha=verifier_sha))
    monkeypatch.setattr(A, 'pilot_worlds_result', lambda d, verifier_sha=None: real_worlds(d, evidence=s['root'], pack=s['pack'], verifier_sha=verifier_sha))
    with pytest.raises(FileNotFoundError):
        A.main(['confirmatory'])                                                    # no decision of the pilot yet
    A.main(['pilot'])
    dec = json.loads(decision.read_text())
    assert dec['passes'] is True and dec['design_sha256'] == R.DESIGN_SHA and dec['next'] == 'the confirmatory sessions'
    assert dec['pilot_result_sha256'] == D.file_sha(ev / 'pilot/PILOT.json') and sorted(dec['conditions']) == sorted(json.loads((ev / 'pilot/PILOT.json').read_text())['rule']['conditions'])
    with pytest.raises(RuntimeError, match='decided already'):
        A.main(['pilot'])
    with pytest.raises(RuntimeError, match='follows the confirmatory result'):
        A.main(['pilot_worlds'])
    A.main(['confirmatory'])
    assert json.loads((ev / 'analysis/RESULT.json').read_text())['readings']['R2_siblings'] == 'established'
    with pytest.raises(RuntimeError, match='Exists already'):
        A.main(['confirmatory'])
    A.main(['pilot_worlds'])
    assert (ev / 'exploratory/PILOT_WORLDS.json').exists()
    with pytest.raises(SystemExit):
        A.main(['something'])
