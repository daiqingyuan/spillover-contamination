"""Tests of the analysis script of the persistence study on synthetic predictions (no model output is used). The pooled
values, intervals and comparisons are recomputed here directly from the predictions and the frozen evaluation arrays,
without the scorer and without the pooling functions of the main analysis. The frozen state is stood in for as in the tests
of the session verifier.
Run from the project root: python3 -m pytest -q scripts/test_analyze_persistence_wiki_v01.py"""
from pathlib import Path
import json, sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_persistence_wiki_v01 as A
import run_persistence_wiki_v01 as R
import verify_persistence_wiki_session_v01 as V
import test_verify_persistence_wiki_session_v01 as H

MA, M = A.MA, A.M
FAMILY = 'timesfm25'
STRATA = np.repeat(np.arange(4), 16)


@pytest.fixture(autouse=True)
def frozen_state(monkeypatch, tmp_path_factory):
    return H.use_stand_in(monkeypatch, tmp_path_factory)


@pytest.fixture(scope='module')
def inputs():
    d = M.design()
    return {w: MA.world_inputs(w, d) for w in R.WORLDS}


@pytest.fixture(scope='module')
def index():
    return MA.bootstrap_index()['all16']


def synthetic(same_as_k000=('k128',), shifted=('k384',)):
    """Predictions of every F job and of every checkpoint of every training job of the family. At the checkpoints in
    same_as_k000 every model equals its model at k000; at the checkpoints in shifted the models of the exposed policies are
    moved towards the level of F."""
    preds = {}
    for w in R.WORLDS:
        ids = A.checkpoint_jobs(FAMILY, w)
        preds[(ids['F'], None)] = H.median_of(ids['F'])
        for p in ('C',) + A.POLICIES:
            for k in R.CHECKPOINTS:
                preds[(ids[p], k)] = H.median_of(ids[p], k)
            for k in same_as_k000:
                preds[(ids[p], k)] = preds[(ids[p], 'k000')]
        for k in shifted:
            for p in A.POLICIES:
                preds[(ids[p], k)] = (0.5 * preds[(ids[p], k)] + 0.5 * preds[(ids['F'], None)]).astype(np.float32)
    return preds


def rows_of(preds, inputs):
    rows = []
    for w in R.WORLDS:
        rows += A.world_records(FAMILY, w, inputs[w], preds)
    return rows, {(r['world'], r['checkpoint'], r['metric'], r['policy'], r['scope']): r for r in rows}


def direct(preds, inputs, checkpoint, worlds=R.WORLDS, strata=(0, 1, 2, 3)):
    """Per world the sums over the two policies of tau, sigma_X and Ghat (scaled MAE, lag-7 scale, first period), computed
    from the definitions: within-stratum means, strata weighted equally."""
    out = np.zeros((16, 3))
    for i, w in enumerate(R.WORLDS):
        if w not in worlds:
            continue
        wi = inputs[w]
        ids = A.checkpoint_jobs(FAMILY, w)
        loss = lambda key: np.abs(preds[key][0].astype(np.float64) - wi['targets'][0].astype(np.float64)).mean(axis=1) / wi['scale7'].astype(np.float64)
        F, C = loss((ids['F'], None)), loss((ids['C'], checkpoint))
        for pol in A.POLICIES:
            Y, mask = loss((ids[pol], checkpoint)), wi['masks'][pol]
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


def test_summary_gives_the_primary_reading_and_the_course():
    names = dict(k128='stable', k256='changed_within_stable_margin', k384='changed')
    out = A.summary({k: {q: dict(reading=names[k]) for q in A.MARGINS} for k in names})
    for q in A.MARGINS:
        assert out[q] == dict(primary_checkpoint='k384', primary='changed', course=dict(k128='stable', k256='changed_within_stable_margin'))


def test_jobs_and_checkpoints():
    assert A.checkpoint_jobs('chronos2', 'world_07') == dict(F='F_chronos2_world_07', C='train_chronos2_world_07_C', Z='train_chronos2_world_07_Z',
                                                             Z_complement='train_chronos2_world_07_Z_complement')
    assert A.CHECKPOINTS == ('k000', 'k128', 'k256', 'k384') and A.BASELINE == 'k000' and A.PRIMARY_CHECKPOINT == 'k384'
    assert A.BACKGROUND_STEPS == dict(k000=0, k128=128, k256=256, k384=384)


def test_pooled_values_and_intervals_equal_a_direct_computation(inputs, index):
    preds = synthetic()
    rows, by_key = rows_of(preds, inputs)
    assert len(rows) == 16 * 4 * 3 * 2 * 5 and all(r['defined'] for r in rows)
    rng = np.random.default_rng(np.random.SeedSequence([2420474105, 40]))
    old = rng.integers(0, 8, size=(10000, 8))
    new = rng.integers(0, 8, size=(10000, 8)) + 8
    own = np.concatenate([old, new], axis=1)
    assert np.array_equal(own, index)
    for checkpoint in ('k000', 'k256', 'k384'):
        s = direct(preds, inputs, checkpoint)
        q = A.pooled(by_key, checkpoint, 'scaled_mae', 'overall', index)['quantities']
        assert q['tau']['point'] == pytest.approx(s[:, 0].sum() / 32, rel=1e-10, abs=1e-12)
        assert q['lambda_X']['point'] == pytest.approx(s[:, 1].sum() / s[:, 0].sum(), rel=1e-9)
        assert q['recovery_G']['point'] == pytest.approx(s[:, 2].sum() / s[:, 0].sum(), rel=1e-9)
        draws = s[own].sum(axis=1)
        for name, values in (('tau', draws[:, 0] / 32), ('lambda_X', draws[:, 1] / draws[:, 0]), ('recovery_G', draws[:, 2] / draws[:, 0])):
            assert q[name]['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-9, abs=1e-12)
            assert q[name]['draws_dropped'] == 0
    s3 = direct(preds, inputs, 'k000', strata=(3,))
    q3 = A.pooled(by_key, 'k000', 'scaled_mae', 'stratum_3', index)['quantities']
    assert q3['lambda_X']['point'] == pytest.approx(s3[:, 1].sum() / s3[:, 0].sum(), rel=1e-9)


def test_comparison_with_k000(inputs, index):
    preds = synthetic()
    rows, by_key = rows_of(preds, inputs)
    same = A.comparison(by_key, 'k128', 'scaled_mae', 'overall', index)
    assert same['n_worlds'] == 16 and same['tau_ratio']['point'] == 1.0 and same['tau_ratio']['interval'] == [1.0, 1.0]
    assert all(v['point'] == 0.0 and v['interval'] == [0.0, 0.0] and v['draws_dropped'] == 0 for v in same['differences'].values())
    b, c = direct(preds, inputs, 'k000'), direct(preds, inputs, 'k384')
    out = A.comparison(by_key, 'k384', 'scaled_mae', 'overall', index)
    assert out['tau_ratio']['point'] == pytest.approx(c[:, 0].sum() / b[:, 0].sum(), rel=1e-9)
    assert out['differences']['lambda_X']['point'] == pytest.approx(c[:, 1].sum() / c[:, 0].sum() - b[:, 1].sum() / b[:, 0].sum(), rel=1e-8, abs=1e-12)
    db, dc = b[index].sum(axis=1), c[index].sum(axis=1)
    values = dc[:, 2] / dc[:, 0] - db[:, 2] / db[:, 0]
    assert out['differences']['recovery_G']['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-8, abs=1e-12)
    assert out['tau_ratio']['interval'] == pytest.approx(list(np.quantile(dc[:, 0] / db[:, 0], [0.025, 0.975])), rel=1e-9)


def test_a_checkpoint_without_all_its_models_is_undefined_in_that_world(inputs, index):
    preds = synthetic()
    preds[('train_timesfm25_world_03_Z', 'k384')] = None                 # failure after 256 background steps
    for k in ('k128', 'k256', 'k384'):
        preds[('train_timesfm25_world_11_C', k)] = None                  # failure of the control before 128 background steps
    rows, by_key = rows_of(preds, inputs)
    undefined = sorted({(r['world'], r['checkpoint']) for r in rows if not r['defined']})
    assert undefined == [('world_03', 'k384'), ('world_11', 'k128'), ('world_11', 'k256'), ('world_11', 'k384')]
    p = A.pooled(by_key, 'k384', 'scaled_mae', 'overall', index)
    assert p['n_worlds'] == 14 and p['worlds_excluded_nonfinite'] == ['world_03', 'world_11'] and p['records'] == 28
    rest = [w for w in R.WORLDS if w not in ('world_03', 'world_11')]
    s = direct(preds, inputs, 'k384', worlds=rest)
    assert p['quantities']['lambda_X']['point'] == pytest.approx(s[:, 1].sum() / s[:, 0].sum(), rel=1e-9)
    out = A.comparison(by_key, 'k384', 'scaled_mae', 'overall', index)
    b = direct(preds, inputs, 'k000', worlds=rest)       # k000 on the worlds where k384 is defined
    assert out['n_worlds'] == 14 and out['worlds_excluded_nonfinite'] == ['world_03', 'world_11']
    assert out['tau_ratio']['point'] == pytest.approx(s[:, 0].sum() / b[:, 0].sum(), rel=1e-9)
    db, dc = b[index].sum(axis=1), s[index].sum(axis=1)
    values = dc[:, 1] / dc[:, 0] - db[:, 1] / db[:, 0]
    assert out['differences']['lambda_X']['draws_dropped'] == 0
    assert out['differences']['lambda_X']['interval'] == pytest.approx(list(np.quantile(values, [0.025, 0.975])), rel=1e-8, abs=1e-12)
    assert A.pooled(by_key, 'k000', 'scaled_mae', 'overall', index)['n_worlds'] == 16
    assert A.comparison(by_key, 'k128', 'scaled_mae', 'overall', index)['worlds_excluded_nonfinite'] == ['world_11']


def test_family_analysis_from_verified_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')
    monkeypatch.setattr(A, 'OUT_ROOT', tmp_path / 'evidence/analysis')
    with pytest.raises(RuntimeError, match='Session not verified'):
        A.main(['--family', 'chronos2'])
    bad = 'train_chronos2_world_13_Z'
    for session in ('chronos2_per_a', 'chronos2_per_b'):
        run = H.make_run(tmp_path / 'colab', session, nonfinite={bad: 200} if session.endswith('b') else None)
        V.main(['--session', session, '--export', str(H.export(run, tmp_path / 'exports' / session)), '--registered-utc', H.REGISTERED])
    A.main(['--family', 'chronos2'])
    out = tmp_path / 'evidence/analysis/chronos2'
    result = json.loads((out / 'RESULT.json').read_text())
    assert result['nonfinite_jobs'] == [bad] and result['missing_checkpoints'] == [bad + '/k256', bad + '/k384']
    assert set(result['sessions']) == {'chronos2_per_a', 'chronos2_per_b'}
    assert result['sessions']['chronos2_per_b']['checkpoints_of_nonfinite_jobs'] == {bad: ['k000', 'k128']}
    assert result['records'] == 16 * 4 * 3 * 2 * 5 and result['records_defined'] == result['records'] - 2 * 3 * 2 * 5
    assert result['pooled']['scaled_mae']['k384']['overall']['worlds_excluded_nonfinite'] == ['world_13']
    assert result['pooled']['scaled_mae']['k128']['overall']['n_worlds'] == 16
    assert result['comparisons_with_k000']['mae']['k256']['stratum_3']['n_worlds'] == 15
    assert set(result['readings']) == {'k128', 'k256', 'k384'} and set(result['summary']) == {'lambda_X', 'recovery_G'}
    assert all(v['primary'] == result['readings']['k384'][q]['reading'] for q, v in result['summary'].items())
    assert result['analysis_sha256'] == R.file_sha(V.ROOT / A.SELF) and result['max_identity_residual'] < 1e-12
    assert result['max_abs_recovery_G_plus_lambda_X_minus_1'] < 1e-9
    assert result['baseline_reproduction']['jobs'] == 64 and result['learning_rate'] == 1e-06
    assert (out / 'RECORDS.csv').read_text().count('\n') == result['records'] + 1
    with pytest.raises(RuntimeError, match='Result folder exists'):
        A.main(['--family', 'chronos2'])
