"""Tests of the analysis script of the exposure-intensity study on synthetic predictions (no model output is used). The
pooled values, intervals and comparisons are recomputed here directly from the predictions and the frozen evaluation
arrays, without the scorer and without the pooling functions of the main analysis."""
from pathlib import Path
import json, sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_intensity_wiki_v01 as A
import run_intensity_wiki_v01 as R
import verify_intensity_wiki_session_v01 as V
import test_verify_intensity_wiki_session_v01 as H

MA, M = A.MA, A.M
FAMILY = 'timesfm25'
STRATA = np.repeat(np.arange(4), 16)


@pytest.fixture(scope='module')
def design():
    return R.design()


@pytest.fixture(scope='module')
def inputs():
    d = M.design()
    return {w: MA.world_inputs(w, d) for w in R.WORLDS}


@pytest.fixture(scope='module')
def index():
    return MA.bootstrap_index()['all16']


def synthetic(design, same_as_b=('LM',), shifted=('A9',)):
    """Predictions for every job of the family. The models of the conditions in same_as_b copy those of B; in the
    conditions in shifted the models of the exposed policies are moved towards the level of F."""
    preds = {}
    for session, (family, worlds) in R.sessions().items():
        if family != FAMILY:
            continue
        for j in R.job_list(session, design):
            if j['kind'] == 'gate' or 'repeat_of' in j:
                continue
            preds[j['id']] = H.median_of(j['id'])
    for w in R.WORLDS:
        for c in same_as_b:
            for p in ('C', 'Z', 'Z_complement'):
                preds[f'train_{FAMILY}_{w}_{c}_{p}'] = preds[f'train_{FAMILY}_{w}_B_{p}']
        for c in shifted:
            for p in ('Z', 'Z_complement'):
                k = f'train_{FAMILY}_{w}_{c}_{p}'
                preds[k] = (0.5 * preds[k] + 0.5 * preds[f'F_{FAMILY}_{w}']).astype(np.float32)
    return preds


def rows_of(preds, inputs, design):
    rows = []
    for w in R.WORLDS:
        rows += A.world_records(FAMILY, w, inputs[w], preds, design)
    return rows, {(r['world'], r['condition'], r['metric'], r['policy'], r['scope']): r for r in rows}


def direct(preds, inputs, design, condition, worlds=R.WORLDS, strata=(0, 1, 2, 3)):
    """Per world the sums over the two policies of tau, sigma_X and Ghat (scaled MAE, lag-7 scale, first period), computed
    from the definitions: within-stratum means, strata weighted equally."""
    out = np.zeros((16, 3))
    for i, w in enumerate(R.WORLDS):
        if w not in worlds:
            continue
        wi = inputs[w]
        ids = A.condition_jobs(FAMILY, w, condition, design)
        loss = lambda job: np.abs(preds[job][0].astype(np.float64) - wi['targets'][0].astype(np.float64)).mean(axis=1) / wi['scale7'].astype(np.float64)
        F, C = loss(ids['F']), loss(ids['C'])
        for pol in A.POLICIES:
            Y, mask = loss(ids[pol]), wi['masks'][pol]
            mean = lambda v, sel: np.mean([v[(STRATA == k) & sel].mean() for k in strata])
            tau, sigma = mean(Y - C, mask == 1), mean(Y - C, mask == 0)
            ghat = mean(Y - F, mask == 1) - mean(Y - F, mask == 0)
            out[i] += (tau, sigma, ghat)
    return out


def test_readings():
    tau = dict(point=-0.1, interval=[-0.12, -0.08], draws_dropped=0)
    diff = lambda lo, hi, dropped=0: dict(point=(lo + hi) / 2, interval=[lo, hi], draws_dropped=dropped)
    read = lambda q, d, t=tau: A.reading(q, d, t)['reading']
    assert read('lambda_X', diff(0.2, 0.3)) == 'changed'
    assert read('lambda_X', diff(-0.3, -0.11)) == 'changed'
    assert read('lambda_X', diff(-0.05, 0.05)) == 'stable'
    assert read('lambda_X', diff(-0.10, 0.10)) == 'stable'
    assert read('lambda_X', diff(0.0, 0.0)) == 'stable'
    assert read('lambda_X', diff(0.01, 0.05)) == 'changed_within_stable_margin'
    assert read('lambda_X', diff(-0.05, 0.12)) == 'undetermined'
    assert read('lambda_X', diff(-0.12, 0.12)) == 'undetermined'
    assert read('recovery_G', diff(-0.12, 0.12)) == 'stable'
    assert read('recovery_G', diff(-0.16, 0.12)) == 'undetermined'
    assert read('recovery_G', diff(0.02, 0.2)) == 'changed'
    assert read('lambda_X', diff(-0.05, 0.05, dropped=1)) == 'undetermined'
    assert read('lambda_X', dict(point=None, interval=None, draws_dropped=10000)) == 'undetermined'
    assert read('lambda_X', diff(0.2, 0.3), dict(point=-0.01, interval=[-0.03, 0.01], draws_dropped=0)) == 'not_read_no_detectable_exposure_effect'
    assert read('lambda_X', diff(0.2, 0.3), dict(point=None, interval=None, draws_dropped=10000)) == 'not_read_no_detectable_exposure_effect'
    r = A.reading('lambda_X', diff(0.01, 0.05), tau)
    assert r['excludes_0'] is True and r['inside_margin'] is True and r['margin'] == 0.10
    assert A.MARGINS == dict(lambda_X=0.10, recovery_G=0.15)


def test_summary_counts_an_interval_that_meets_both_criteria_under_both():
    names = dict(A1='stable', A9='changed', D='changed_within_stable_margin', D1='undetermined', LP='not_read_no_detectable_exposure_effect', LM='stable')
    out = A.summary({c: {q: dict(reading=names[c]) for q in A.MARGINS} for c in names})
    for q in A.MARGINS:
        assert out[q] == dict(conditions=6, stable=3, changed=2, of_which_both_changed_and_inside_the_margin=1, undetermined=1,
                              not_read_no_detectable_exposure_effect=1, by_condition=names)


def test_controls_of_the_conditions(design):
    job = lambda c: A.condition_jobs('chronos2', 'world_07', c, design)['C']
    assert [job(c) for c in A.CONDITIONS] == [f'train_chronos2_world_07_{c}_C' for c in ('B', 'B', 'A9', 'D', 'D', 'LP', 'LM')]
    assert A.condition_jobs('chronos2', 'world_07', 'D1', design) == dict(
        F='F_chronos2_world_07', C='train_chronos2_world_07_D_C', Z='train_chronos2_world_07_D1_Z', Z_complement='train_chronos2_world_07_D1_Z_complement')


def test_pooled_values_and_intervals_equal_a_direct_computation(design, inputs, index):
    preds = synthetic(design)
    rows, by_key = rows_of(preds, inputs, design)
    assert len(rows) == 16 * 7 * 3 * 2 * 5 and all(r['defined'] for r in rows)
    rng = np.random.default_rng(np.random.SeedSequence([2420474105, 40]))
    old = rng.integers(0, 8, size=(10000, 8))
    new = rng.integers(0, 8, size=(10000, 8)) + 8
    own = np.concatenate([old, new], axis=1)
    assert np.array_equal(own, index)
    for condition in ('B', 'D1', 'A9'):
        s = direct(preds, inputs, design, condition)
        q = A.pooled(by_key, condition, 'scaled_mae', 'overall', index)['quantities']
        assert q['tau']['point'] == pytest.approx(s[:, 0].sum() / 32, rel=1e-10, abs=1e-12)
        assert q['lambda_X']['point'] == pytest.approx(s[:, 1].sum() / s[:, 0].sum(), rel=1e-9)
        assert q['recovery_G']['point'] == pytest.approx(s[:, 2].sum() / s[:, 0].sum(), rel=1e-9)
        draws = s[own].sum(axis=1)
        for name, values in (('tau', draws[:, 0] / 32), ('lambda_X', draws[:, 1] / draws[:, 0]), ('recovery_G', draws[:, 2] / draws[:, 0])):
            assert q[name]['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-9, abs=1e-12)
            assert q[name]['draws_dropped'] == 0
    s3 = direct(preds, inputs, design, 'B', strata=(3,))
    q3 = A.pooled(by_key, 'B', 'scaled_mae', 'stratum_3', index)['quantities']
    assert q3['lambda_X']['point'] == pytest.approx(s3[:, 1].sum() / s3[:, 0].sum(), rel=1e-9)


def test_comparison_with_b(design, inputs, index):
    preds = synthetic(design)
    rows, by_key = rows_of(preds, inputs, design)
    same = A.comparison(by_key, 'LM', 'scaled_mae', 'overall', index)
    assert same['n_worlds'] == 16 and same['tau_ratio']['point'] == 1.0 and same['tau_ratio']['interval'] == [1.0, 1.0]
    assert all(v['point'] == 0.0 and v['interval'] == [0.0, 0.0] and v['draws_dropped'] == 0 for v in same['differences'].values())
    b, c = direct(preds, inputs, design, 'B'), direct(preds, inputs, design, 'A9')
    out = A.comparison(by_key, 'A9', 'scaled_mae', 'overall', index)
    assert out['tau_ratio']['point'] == pytest.approx(c[:, 0].sum() / b[:, 0].sum(), rel=1e-9)
    assert out['differences']['lambda_X']['point'] == pytest.approx(c[:, 1].sum() / c[:, 0].sum() - b[:, 1].sum() / b[:, 0].sum(), rel=1e-8, abs=1e-12)
    db, dc = b[index].sum(axis=1), c[index].sum(axis=1)
    values = dc[:, 2] / dc[:, 0] - db[:, 2] / db[:, 0]
    assert out['differences']['recovery_G']['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-8, abs=1e-12)
    assert out['tau_ratio']['interval'] == pytest.approx(list(np.quantile(dc[:, 0] / db[:, 0], [0.025, 0.975])), rel=1e-9)


def test_a_condition_without_all_its_models_is_undefined_in_that_world(design, inputs, index):
    preds = synthetic(design)
    preds['train_timesfm25_world_03_LP_Z'] = None      # one model of LP
    preds['train_timesfm25_world_11_D_C'] = None       # the control of D and of D1
    rows, by_key = rows_of(preds, inputs, design)
    undefined = sorted({(r['world'], r['condition']) for r in rows if not r['defined']})
    assert undefined == [('world_03', 'LP'), ('world_11', 'D'), ('world_11', 'D1')]
    p = A.pooled(by_key, 'LP', 'scaled_mae', 'overall', index)
    assert p['n_worlds'] == 15 and p['worlds_excluded_nonfinite'] == ['world_03'] and p['records'] == 30
    rest = [w for w in R.WORLDS if w != 'world_03']
    s = direct(preds, inputs, design, 'LP', worlds=rest)
    assert p['quantities']['lambda_X']['point'] == pytest.approx(s[:, 1].sum() / s[:, 0].sum(), rel=1e-9)
    out = A.comparison(by_key, 'LP', 'scaled_mae', 'overall', index)
    b = direct(preds, inputs, design, 'B', worlds=rest)       # B on the worlds where LP is defined
    assert out['n_worlds'] == 15 and out['worlds_excluded_nonfinite'] == ['world_03']
    assert out['tau_ratio']['point'] == pytest.approx(s[:, 0].sum() / b[:, 0].sum(), rel=1e-9)
    db, dc = b[index].sum(axis=1), s[index].sum(axis=1)
    values = dc[:, 1] / dc[:, 0] - db[:, 1] / db[:, 0]
    assert out['differences']['lambda_X']['draws_dropped'] == 0
    assert out['differences']['lambda_X']['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-8, abs=1e-12)
    assert A.pooled(by_key, 'B', 'scaled_mae', 'overall', index)['n_worlds'] == 16
    assert A.comparison(by_key, 'D1', 'scaled_mae', 'overall', index)['worlds_excluded_nonfinite'] == ['world_11']


def test_family_analysis_from_verified_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', H.second_record(tmp_path / 'second_freeze_record.json'))
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')
    monkeypatch.setattr(A, 'OUT_ROOT', tmp_path / 'evidence/analysis')
    with pytest.raises(RuntimeError, match='Session not verified'):
        A.main(['--family', FAMILY])
    bad = 'train_timesfm25_world_13_A1_Z'
    for session in ('timesfm25_int_a', 'timesfm25_int_b'):
        run = H.make_run(tmp_path / 'colab', session, nonfinite=(bad,) if session.endswith('b') else ())
        V.main(['--session', session, '--export', str(H.export(run, tmp_path / 'exports' / session)), '--registered-utc', H.REGISTERED])
    A.main(['--family', FAMILY])
    out = tmp_path / 'evidence/analysis' / FAMILY
    result = json.loads((out / 'RESULT.json').read_text())
    assert result['nonfinite_jobs'] == [bad] and set(result['sessions']) == {'timesfm25_int_a', 'timesfm25_int_b'}
    assert result['records'] == 16 * 7 * 3 * 2 * 5 and result['records_defined'] == result['records'] - 3 * 2 * 5
    assert result['pooled']['scaled_mae']['A1']['overall']['worlds_excluded_nonfinite'] == ['world_13']
    assert result['comparisons_with_B']['mae']['A1']['stratum_3']['n_worlds'] == 15
    assert set(result['readings']) == {'A1', 'A9', 'D', 'D1', 'LP', 'LM'} and set(result['summary']) == {'lambda_X', 'recovery_G'}
    assert all(sum(v[k] for k in ('stable', 'changed', 'undetermined', 'not_read_no_detectable_exposure_effect'))
               - v['of_which_both_changed_and_inside_the_margin'] == 6 for v in result['summary'].values())
    assert result['analysis_sha256'] == R.file_sha(V.ROOT / A.SELF) and result['max_identity_residual'] < 1e-12
    assert result['max_abs_recovery_G_plus_lambda_X_minus_1'] < 1e-9
    assert result['baseline_reproduction']['jobs'] == 64
    assert (out / 'RECORDS.csv').read_text().count('\n') == result['records'] + 1
    with pytest.raises(RuntimeError, match='Result folder exists'):
        A.main(['--family', FAMILY])
