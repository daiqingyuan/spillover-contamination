"""Tests of scripts/analyze_station_same_date_v01.py (E2). The registered domain sessions are read where they are. The same-date
forecasts of the new worlds are stand-ins: the previous-year forecasts of the same worlds, so that every difference between
the controls is zero in the new worlds and the previous-year side of the primary set is the registered analysis. One test runs
the whole analysis on a made-up session folder (helpers of the verifier tests). Nothing is written into the project."""
from pathlib import Path
import json, sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_station_same_date_v01 as AN
import prepare_station_same_date_v01 as E
from test_verify_station_same_date_session_v01 import REGISTERED, frozen, make_run, setup   # fixtures and the made-up run folder

R, V, X, DA = AN.R, AN.V, AN.X, AN.DA
P = AN.PRIMARY
DOMAIN, FAMILY = 'ghcn', 'timesfm25'
STAND_IN = dict(C_sd='C', Z_sd='Z', Q_sd='Q')


@pytest.fixture(scope='module')
def reg():
    return AN.registered(DOMAIN, FAMILY)


@pytest.fixture(scope='module')
def case(reg, tmp_path_factory):
    out = tmp_path_factory.mktemp('inputs') / DOMAIN
    blobs, man = E.build(DOMAIN)
    E.write(out, blobs, man)
    saved, X.TEST_MODE = X.TEST_MODE, True
    try:
        Wx, replaced, excluded = AN.same_date_worlds(reg, R.design(), out)
    finally:
        X.TEST_MODE = saved
    new = [w for w in Wx if w not in reg['bridge']]
    preds = dict(reg['preds'])
    for w in new:
        for sd, py in STAND_IN.items():
            preds[f'train_{FAMILY}_{DOMAIN}_{w}_{sd}'] = reg['preds'][f'train_{FAMILY}_{DOMAIN}_{w}_{py}']
    return dict(Wx=Wx, replaced=replaced, new=new, preds=preds, excluded=excluded)


def run_sets(reg, case, preds):
    L = AN.losses(reg, case['Wx'], preds)
    sets = AN.world_sets(reg, case['new'], case['replaced'])
    rows, by_key = AN.records(reg, case['Wx'], L, sets['primary'])
    return sets, {name: AN.analyze_set(name, reg, case['Wx'], L, by_key, worlds, case['replaced']) for name, worlds in sets.items()}, rows


def test_world_sets_and_draws(reg, case):
    sets, res, rows = run_sets(reg, case, case['preds'])
    master = reg['dom']['master']
    assert sets['primary'] == reg['worlds'] and len(sets['primary']) == 12 and sets['new_worlds'] == [f'world_{i:02d}' for i in range(5, 13)]
    assert case['excluded'] == [] and [w for w in sets['primary'] if w not in sets['sensitivity']] == ['world_05', 'world_06']
    assert res['primary']['world_draws']['seed_sequence'] == [master, 40] and res['primary']['world_and_cluster']['draws']['seed_sequence'] == [master, 41]
    assert res['new_worlds']['world_draws']['seed_sequence'] == [master, 60, 1] and res['sensitivity']['world_and_cluster']['draws']['seed_sequence'] == [master, 61, 2]
    assert len(rows) == 12 * len(DA.METRICS) * 4 and res['primary']['world_and_cluster']['clusters']['rule'] == '5-degree cells'
    roles = {r['world']: (r['role'], r['replaced_slots']) for r in res['primary']['per_world']}
    assert roles['world_01'] == ('bridge world', 0) and roles['world_05'] == ('new world', 33)


def test_the_previous_year_side_is_the_registered_analysis(reg, case):
    sets, res, _ = run_sets(reg, case, case['preds'])
    assert AN.registered_check(reg, res['primary']) == dict(applies=True, pooled_Q_equal=True, world_and_cluster_equal=True,
                                                            note='equal unless a world is left out of the pair Q, Q_sd for this family')
    assert AN.registered_check(reg, res['new_worlds']) == dict(applies=False)
    theirs = reg['result']['bins'][P]['Q']['all']['distance_covariate'] if 'bins' in reg['result'] else None
    if theirs is not None:
        assert res['primary']['far_units_by_distance']['previous_year'] == theirs


def test_equal_forecasts_give_no_difference(reg, case):
    sets, res, _ = run_sets(reg, case, case['preds'])
    for metric in DA.METRICS:
        for block in res['new_worlds']['metrics'][metric].values():
            d = block['same_date_minus_previous_year']
            assert d['tau_ratio']['point'] == 1.0 and d['tau_ratio']['interval'] == [1.0, 1.0]
            assert all(v['point'] == 0.0 and v['interval'] == [0.0, 0.0] for k, v in d.items() if not k.endswith('ratio'))
            assert block['same_date']['quantities'] == block['previous_year']['quantities']
    wc = res['new_worlds']['world_and_cluster']
    assert all(v['interval'] == [0.0, 0.0] for v in wc['same_date_minus_previous_year'].values())
    assert res['new_worlds']['far_units_by_distance']['same_date'] == res['new_worlds']['far_units_by_distance']['previous_year']
    q = res['primary']['metrics'][P]['quarter_saturation']                       # the bridge worlds differ between the controls
    assert q['same_date_minus_previous_year']['tau_ratio']['point'] != 1.0 and q['same_date']['quantities'] != q['previous_year']['quantities']
    h = res['primary']['metrics'][P]['half_saturation']['same_date']['quantities']
    assert abs(h['DE_over_tau']['point'] + h['lambda_X']['point'] - 1.0) < 1e-12
    assert abs(h['recovery_G']['point'] - h['DE_over_tau']['point'] - h['bG_over_tau']['point']) < 1e-12
    out = AN.readings(res['primary'])
    assert out['near_spillover']['reading'] in ('present', 'present_under_world_resampling_only', 'not_present', AN.NOT_READ)
    assert out['far_spillover']['reading'] in ('lower', 'not_lower', AN.NOT_READ)


def test_a_world_without_a_same_date_record_leaves_the_pair_on_both_sides(reg, case):
    preds = dict(case['preds'])
    preds[f'train_{FAMILY}_{DOMAIN}_world_07_Q_sd'] = None
    sets, res, _ = run_sets(reg, case, preds)
    prim = res['primary']
    assert prim['left_out_of_pairs'][P] == dict(Q=['world_07'])
    q, h = prim['metrics'][P]['quarter_saturation'], prim['metrics'][P]['half_saturation']
    assert q['same_date']['records'] == q['previous_year']['records'] == 11 and h['same_date']['records'] == h['previous_year']['records'] == 12
    check = AN.registered_check(reg, prim)
    assert check['applies'] is True and check['pooled_Q_equal'] is False
    d = res['new_worlds']['metrics'][P]['quarter_saturation']['same_date_minus_previous_year']
    assert d['tau_ratio']['point'] == 1.0 and d['lambda_far']['point'] == 0.0


def summary_of(point, lo, hi):
    return dict(point=point, interval=[lo, hi], draws_dropped=0)


@pytest.mark.parametrize('tau_sd,tau_py,near,cluster,far,expected', [
    ((-2, -1), (-2, -1), (0.5, 0.1, 0.9), (0.05, 0.9), (-0.3, -0.1), ('present', 'lower')),
    ((-2, -1), (-2, -1), (0.5, 0.1, 0.9), (-0.05, 0.9), (-0.3, 0.1), ('present_under_world_resampling_only', 'not_lower')),
    ((-2, -1), (-2, -1), (0.5, -0.1, 0.9), (0.05, 0.9), (0.1, 0.3), ('not_present', 'not_lower')),
    ((-2, 1), (-2, -1), (0.5, 0.1, 0.9), (0.05, 0.9), (-0.3, -0.1), (AN.NOT_READ, AN.NOT_READ)),
    ((-2, -1), (-2, 0), (0.5, 0.1, 0.9), (0.05, 0.9), (-0.3, -0.1), ('present', AN.NOT_READ)),
    ((-2, -1), (-2, -1), (-0.5, -0.9, -0.1), (-0.9, -0.1), (-0.3, -0.1), ('not_present', 'lower'))])
def test_readings(tau_sd, tau_py, near, cluster, far, expected):
    q = dict(same_date=dict(quantities=dict(tau=summary_of(-1.5, *tau_sd), sib_minus_far_over_tau=summary_of(*near), lambda_far=summary_of(0.1, 0, 0.2))),
             previous_year=dict(quantities=dict(tau=summary_of(-1.5, *tau_py))),
             same_date_minus_previous_year=dict(lambda_far=summary_of(sum(far) / 2, *far), lambda_far_ratio=summary_of(0.5, 0.2, 0.8)))
    primary = dict(metrics={P: dict(quarter_saturation=q, half_saturation={})},
                   world_and_cluster=dict(same_date=dict(sib_minus_far_over_tau=summary_of(near[0], *cluster))))
    out = AN.readings(primary)
    assert (out['near_spillover']['reading'], out['far_spillover']['reading']) == expected


def test_the_whole_analysis_on_a_made_up_session(frozen, reg, tmp_path, monkeypatch):
    session = f'{FAMILY}_{DOMAIN}_sd'
    real_open = R.open_inputs

    def open_inputs(domain, d=None, inputs_dir=None):
        saved, X.TEST_MODE = X.TEST_MODE, True
        try:
            return real_open(domain, d, frozen['inputs'][domain])
        finally:
            X.TEST_MODE = saved
    monkeypatch.setattr(R, 'open_inputs', open_inputs)

    def tweak(j, r, dd):
        if j['kind'] == 'gate':
            return
        meta, _ = R.load_world(j['world'])
        r['training_seed'] = meta['training_seed']
        if j['kind'] == 'train':
            frag, batches = (AN.M.load_policy if j['world'] == R.REPRO_WORLD else R.load_policy)(j['world'], meta, j['policy'])
            r.update(intended_batches=X.intended_batches(frag, batches), steps_completed=X.STEPS)
            if 'reproduces' not in j:        # the reproduction keeps the states of its registered job record
                r.update(initial_state_sha256='a' * 64, final_state_sha256='b' * 64)
            source = j['id'].replace('repro_', '').replace('repeat_', '')
            if j['world'] != R.REPRO_WORLD:
                source = source[:-len(j['policy'])] + STAND_IN[j['policy']]
        else:
            source = j['id']
        median = reg['preds'][source]
        np.savez(dd / 'predictions.npz', median=median)
        r['predictions'] = dict(file_sha256=X.file_sha(dd / 'predictions.npz'), median_array_hash=X.array_hash(median))
    run, jobs = make_run(tmp_path / 'run', session, frozen, tweak)
    ver = V.verify(session, run, REGISTERED)
    ver.update(status=V.STATUS, run_copy=str(run), verifier_sha256=X.file_sha(AN.ROOT / AN.VERIFIER))
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')
    (tmp_path / 'evidence/sessions').mkdir(parents=True)
    (tmp_path / 'evidence/sessions' / f'{session}_verification.json').write_text(json.dumps(ver))
    fr2 = dict(files={AN.VERIFIER: X.file_sha(AN.ROOT / AN.VERIFIER), AN.SELF: X.file_sha(AN.ROOT / AN.SELF)})
    registration = dict(verifier_registered_utc=REGISTERED, registration_url='https://osf.io/xxxxx')
    monkeypatch.setattr(AN, 'frozen_state', lambda: (R.design(), {}, fr2, registration))
    monkeypatch.setattr(AN, 'FREEZE1', Path(AN.__file__)); monkeypatch.setattr(AN, 'FREEZE2', Path(AN.__file__))
    result, rows = AN.analyze(DOMAIN, FAMILY)
    assert result['status'] == AN.STATUS and result['registered_values']['pooled_Q_equal'] is True and result['session']['jobs'] == len(jobs)
    cmp = result['session']['comparisons']
    assert len(cmp) == 11 and all(c['compared'] and c['identical'] and c['max_relative_difference'] == 0.0 for c in cmp.values())
    assert cmp[f'repro_train_{FAMILY}_{DOMAIN}_world_01_C_sd']['reference'] == f'train_{FAMILY}_{DOMAIN}_world_01_C_sd'
    d = result['sets']['new_worlds']['metrics'][P]['quarter_saturation']['same_date_minus_previous_year']
    assert d['tau_ratio']['point'] == 1.0 and d['lambda_far']['interval'] == [0.0, 0.0] and len(rows) == 12 * len(DA.METRICS) * 4
    assert set(result['readings']) == {'near_spillover', 'far_spillover', 'half_saturation'} and result['replaced_slots']['world_05'] == 33
    json.dumps(result)
