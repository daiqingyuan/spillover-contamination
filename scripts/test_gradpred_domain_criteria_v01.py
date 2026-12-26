"""Tests of the decision functions of the station-domain prediction design (scripts/gradpred_domain_criteria_v01.py).

Run: cd scripts && python3 -m pytest -q test_gradpred_domain_criteria_v01.py
The functions are tested on constructed numbers. One test reads the Wikipedia cells of gate G0 and the main-grid
records (exploratory, already analysed) and is skipped when these files are absent.
"""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gradpred_domain_criteria_v01 as K

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('a', 'b', 'c', 'd')


def make_cells(measured, predicted, low=None, high=None, families=FAMILIES):
    measured, predicted = list(measured), list(predicted)
    low = [v - 0.01 if v is not None else None for v in measured] if low is None else list(low)
    high = [v + 0.01 if v is not None else None for v in measured] if high is None else list(high)
    return [dict(family=f, stratum=f'stratum_{k}', measured=measured[4 * i + k], predicted=predicted[4 * i + k],
                 interval=None if low[4 * i + k] is None else [low[4 * i + k], high[4 * i + k]])
            for i, f in enumerate(families) for k in range(4)]


def tight_draws(values, draws=200, sd=1e-6, seed=1):
    v = np.array([np.nan if x is None else x for x in values], dtype=np.float64)
    return v[None, :] + np.random.default_rng(seed).normal(0, sd, (draws, len(v)))


def table_of_the_design(rho, n, m, stable):
    """comparison.criteria.statement, written out independently of the module."""
    r = -1.0 if rho is None else rho
    if r >= 0.8 and n >= 4 and 5 * m >= 4 * n:
        return 'close_agreement'
    if r >= 0.6 and n >= 3 and 3 * m >= 2 * n:
        return 'consistent'
    if (n >= 3 and 3 * m < 2 * n) or (r < 0.6 and stable):
        return 'not_confirmed'
    return 'not_informative'


def test_decision_table_is_the_table_of_the_design():
    seen = set()
    for rho in (None, -1.0, -0.2, 0.0, 0.59, 0.5999999, 0.6, 0.7, 0.7999999, 0.8, 0.95, 1.0):
        for n in range(17):
            for m in range(n + 1):
                for stable in (True, False):
                    statement, rank, calibration = K.decide(rho, n, m, stable)
                    assert statement == table_of_the_design(rho, n, m, stable)
                    assert rank == ('met' if rho is not None and rho >= 0.6 else 'not_met' if stable else 'not_informative')
                    assert calibration == ('not_informative' if n < 3 else 'met' if 3 * m >= 2 * n else 'not_met')
                    if statement == 'close_agreement':
                        assert rank == 'met' and calibration == 'met'
                    if statement == 'consistent':
                        assert rank == 'met' and calibration == 'met'
                    if statement == 'not_confirmed':
                        assert 'not_met' in (rank, calibration)
                    if statement == 'not_informative':
                        assert 'not_met' not in (rank, calibration) and 'not_informative' in (rank, calibration)
                    seen.add(statement)
    assert seen == {'close_agreement', 'consistent', 'not_confirmed', 'not_informative'}


@pytest.mark.parametrize('rho, n, m, stable, expected', [
    (0.9, 5, 4, True, 'close_agreement'),      # 5*4 = 20 >= 4*5
    (0.9, 6, 4, True, 'consistent'),           # 5*4 = 20 < 24, 3*4 = 12 >= 12
    (0.9, 4, 3, True, 'consistent'),           # 15 < 16
    (0.9, 4, 4, True, 'close_agreement'),
    (0.9, 3, 3, True, 'consistent'),           # fewer than four informative cells
    (0.7, 6, 4, True, 'consistent'),
    (0.7, 6, 3, True, 'not_confirmed'),        # 9 < 12
    (0.7, 3, 2, True, 'consistent'),           # 6 >= 6
    (0.7, 3, 1, True, 'not_confirmed'),
    (0.9, 2, 2, True, 'not_informative'),      # too few informative cells, nothing failed
    (0.9, 0, 0, True, 'not_informative'),
    (0.5, 2, 2, True, 'not_confirmed'),        # the ranking failed and could be tested
    (0.5, 2, 2, False, 'not_informative'),
    (0.5, 6, 6, False, 'not_informative'),     # magnitudes agree, the ranking could not be tested
    (0.5, 6, 6, True, 'not_confirmed'),
    (0.5, 6, 3, False, 'not_confirmed'),       # the calibration failed
    (None, 6, 6, True, 'not_confirmed'),       # an undefined rho counts as below every threshold
    (None, 6, 6, False, 'not_informative'),
])
def test_statements_at_the_thresholds(rho, n, m, stable, expected):
    assert K.decide(rho, n, m, stable)[0] == expected


def test_malformed_counts_are_refused():
    for args in ((0.9, 3, 4, True), (0.9, -1, 0, True), (0.9, 3.0, 2, True), (0.9, 3, 2, 1)):
        with pytest.raises(ValueError):
            K.decide(*args)


def test_spearman_and_ranks():
    assert list(K.average_ranks([10, 30, 20, 20])) == [1.0, 4.0, 2.5, 2.5]
    assert K.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert K.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert K.spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None and K.spearman([1, 2, 3, 4], [2, 2, 2, 2]) is None
    rng = np.random.default_rng(0)
    d = rng.integers(0, 5, (300, 12)).astype(float)          # many ties
    rows = K._rank_rows(d)
    assert all(np.array_equal(rows[i], K.average_ranks(d[i])) for i in range(len(d)))
    e = rng.normal(size=(50, 12))
    got = K._row_correlations(K._rank_rows(e), K._rank_rows(d[:50]))
    assert np.allclose(got, [K.spearman(e[i], d[i]) for i in range(50)], atol=1e-12)


def test_stability():
    points = np.linspace(0.0, 1.5, 16)
    st = K.stability(points, tight_draws(points))
    assert st['S'] == pytest.approx(1.0) and st['stable'] and st['draws_used'] == 200
    rng = np.random.default_rng(3)
    noisy = points[None, :] * 0 + rng.normal(0, 1, (400, 16))          # draws unrelated to the points
    st = K.stability(points, noisy)
    assert abs(st['S']) < 0.2 and not st['stable']
    half = tight_draws(points)
    half[:101, 0] = np.nan                                               # fewer than half of the draws usable
    st = K.stability(points, half)
    assert st['draws_used'] == 99 and st['S'] == pytest.approx(1.0) and not st['stable']
    half[100, 0] = points[0]                                             # exactly half
    assert K.stability(points, half)['stable']
    st = K.stability(np.full(16, 0.3), tight_draws(np.full(16, 0.3)))
    assert st['S'] is None and st['draws_used'] == 0 and not st['stable']
    with pytest.raises(ValueError):
        K.stability(points, np.zeros((10, 15)))


def test_evaluate_on_constructed_domains():
    measured = [0.02, 0.15, 0.05, 0.50, 0.03, 0.10, 0.04, 0.30, 0.06, 0.18, 0.11, 0.35, 0.01, 0.12, 0.07, 0.40]
    predicted = [v * 1.2 for v in measured]
    out = K.evaluate(make_cells(measured, predicted), tight_draws(measured))
    assert out['statement'] == 'close_agreement' and out['rho'] == pytest.approx(1.0) and out['informative_cells'] == 15 and out['within_factor_2'] == 15
    assert out['evaluable'] and out['cells_used'] == 16 and out['complete_families'] == list(FAMILIES)
    assert out['rank_criterion'] == 'met' and out['calibration_criterion'] == 'met' and out['ranking_stability']['stable']
    assert out['mean_absolute_error'] == pytest.approx(np.mean([0.2 * v for v in measured]))
    cell = out['used'][0]                                       # 0.02 with interval [0.01, 0.03]: informative
    assert cell['informative'] and cell['ratio'] == pytest.approx(1.2) and cell['within_factor_2'] is True
    # 0.01 with interval [0.0, 0.02] is not informative (the lower bound is not above 0)
    assert [c for c in out['used'] if c['measured'] == 0.01][0]['informative'] is False
    # magnitudes off by a factor of three: the calibration fails
    out = K.evaluate(make_cells(measured, [3 * v for v in measured]), tight_draws(measured))
    assert out['statement'] == 'not_confirmed' and out['rank_criterion'] == 'met' and out['calibration_criterion'] == 'not_met' and out['within_factor_2'] == 0
    # reversed order with a stable measured ranking: the ranking fails
    reverse = sorted(measured, reverse=True)
    order = np.argsort(np.argsort(measured))
    out = K.evaluate(make_cells(measured, [reverse[i] for i in order]), tight_draws(measured))
    assert out['rho'] == pytest.approx(-1.0) and out['rank_criterion'] == 'not_met' and out['statement'] == 'not_confirmed'
    # all intervals include 0: nothing can be said about magnitudes
    out = K.evaluate(make_cells(measured, predicted, low=[-1] * 16, high=[1] * 16), tight_draws(measured))
    assert out['statement'] == 'not_informative' and out['informative_cells'] == 0 and out['calibration_criterion'] == 'not_informative'
    # a homogeneous domain: values close together, noisy draws; a prediction with a small error misses the order
    rng = np.random.default_rng(5)
    flat = list(0.45 + rng.uniform(-0.01, 0.01, 16))
    wrong_order = list(0.45 - (np.array(flat) - 0.45))
    draws = np.array(flat)[None, :] + rng.normal(0, 0.05, (500, 16))
    out = K.evaluate(make_cells(flat, wrong_order, low=[v - 0.1 for v in flat], high=[v + 0.1 for v in flat]), draws)
    assert out['rho'] == pytest.approx(-1.0) and out['within_factor_2'] == 16 and not out['ranking_stability']['stable']
    assert out['rank_criterion'] == 'not_informative' and out['statement'] == 'not_informative'
    # the same numbers with a stable measured ranking are a failed ranking
    out = K.evaluate(make_cells(flat, wrong_order, low=[v - 0.1 for v in flat], high=[v + 0.1 for v in flat]), tight_draws(flat))
    assert out['statement'] == 'not_confirmed'
    # constant measured values: rho undefined, stability undefined
    same = [0.3] * 16
    out = K.evaluate(make_cells(same, list(np.linspace(0.2, 0.5, 16)), low=[0.2] * 16, high=[0.4] * 16), tight_draws(same, sd=0.0))
    assert out['rho'] is None and out['ranking_stability']['S'] is None and out['within_factor_2'] == 16 and out['statement'] == 'not_informative'
    out = K.evaluate(make_cells(same, predicted, low=[0.2] * 16, high=[0.4] * 16), tight_draws(same, sd=0.0))
    assert out['statement'] == 'not_confirmed' and out['calibration_criterion'] == 'not_met'      # magnitudes outside the range
    # a measured point of exactly 0 with an interval that excludes 0 counts as outside the range
    zero = list(measured); zero[1] = 0.0
    out = K.evaluate(make_cells(zero, predicted, low=[0.01] * 16, high=[0.9] * 16), tight_draws(zero))
    assert out['informative_cells'] == 16 and out['within_factor_2'] == 15 and out['used'][1]['ratio'] is None and out['used'][1]['within_factor_2'] is False


def test_complete_families_and_evaluability():
    measured = [0.02, 0.15, 0.05, 0.50, 0.03, 0.10, 0.04, 0.30, 0.06, 0.18, 0.11, 0.35, 0.01, 0.12, 0.07, 0.40]
    predicted = [v * 1.1 for v in measured]
    missing = list(predicted); missing[5] = None                    # one cell of family b is not predicted
    cells = make_cells(measured, missing)
    out = K.evaluate(cells, tight_draws(measured))
    assert out['complete_families'] == ['a', 'c', 'd'] and out['cells_used'] == 12 and out['evaluable'] and out['statement'] == 'close_agreement'
    assert all(c['family'] != 'b' for c in out['used'])            # the three defined cells of b are not used either
    assert K.used_cells(cells)[0] == [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15]
    missing[9] = float('nan')                                       # a second family is incomplete
    out = K.evaluate(make_cells(measured, missing), tight_draws(measured))
    assert out == dict(complete_families=['a', 'd'], cells=16, cells_used=8, evaluable=False, statement='not_evaluable')
    no_interval = make_cells(measured, predicted); no_interval[0]['interval'] = None
    assert K.used_cells(no_interval)[1] == ['b', 'c', 'd']
    undefined_measured = list(measured); undefined_measured[15] = None
    assert K.used_cells(make_cells(undefined_measured, predicted))[1] == ['a', 'b', 'c']
    three = make_cells(measured[:12], predicted[:12], families=('a', 'b', 'c'))      # a family without any result
    assert K.evaluate(three, tight_draws(measured[:12]))['cells_used'] == 12
    with pytest.raises(ValueError):
        K.used_cells(three[:-1])                                    # a family with three cells
    twice = make_cells(measured, predicted); twice[1]['stratum'] = 'stratum_0'
    with pytest.raises(ValueError):
        K.used_cells(twice)
    other = make_cells(measured, predicted)
    for c in other[4:8]:
        c['stratum'] = 'bin_' + c['stratum'][-1]
    with pytest.raises(ValueError):
        K.used_cells(other)
    with pytest.raises(ValueError):
        K.evaluate(make_cells(measured, predicted), tight_draws(measured)[:, :15])


def test_beyond_references():
    rng = np.random.default_rng(11)
    truth = np.array([0.02, 0.15, 0.05, 0.50, 0.03, 0.10, 0.04, 0.30, 0.06, 0.18, 0.11, 0.35, 0.01, 0.12, 0.07, 0.40])
    noise = rng.normal(0, 0.02, (600, 16))
    dm = truth[None, :] + noise                                     # measured values of the draws
    dp = dm + rng.normal(0, 0.004, (600, 16))                       # an emulation that follows the worlds
    predicted = truth + 0.003
    cells = make_cells(truth, predicted)
    refs = dict(R1=list(truth + 0.08), R2=list(np.full(16, truth.mean())), R3=list(truth * 2.0))
    out = K.beyond_references(cells, dm, dp, refs)
    assert out['draws'] == out['draws_used'] == 600 and out['closer_than_the_references'] is True
    for name, ref in refs.items():
        d = out['differences'][name]
        assert d['mae_emulation'] == pytest.approx(0.003) and d['mae_reference'] == pytest.approx(np.abs(np.array(ref) - truth).mean())
        assert d['difference'] == pytest.approx(d['mae_reference'] - 0.003) and d['claim'] and d['interval'][0] > 0
        direct = np.array([np.abs(np.array(ref) - dm[b]).mean() - np.abs(dp[b] - dm[b]).mean() for b in range(600)])
        assert d['interval'] == pytest.approx(list(np.quantile(direct, [0.025, 0.975])))
    # R4: the stratum mean of the emulated values, recomputed per draw
    strata = np.tile(np.arange(4), 4)
    r4_point = np.array([predicted[strata == k].mean() for k in range(4)])[strata]
    direct = []
    for b in range(600):
        r4 = np.array([dp[b][strata == k].mean() for k in range(4)])[strata]
        direct.append(np.abs(r4 - dm[b]).mean() - np.abs(dp[b] - dm[b]).mean())
    d = out['differences']['R4']
    assert d['mae_reference'] == pytest.approx(np.abs(r4_point - truth).mean()) and d['interval'] == pytest.approx(list(np.quantile(direct, [0.025, 0.975])))
    assert out['family_specific_information'] is True and d['claim']
    # an emulation without family information is not better than its own stratum mean
    flat_pred = r4_point.copy()
    flat_draws = np.stack([np.array([dp[b][strata == k].mean() for k in range(4)])[strata] for b in range(600)])
    out2 = K.beyond_references(make_cells(truth, flat_pred), dm, flat_draws, refs)
    assert out2['differences']['R4']['difference'] == pytest.approx(0.0, abs=1e-15) and out2['family_specific_information'] is False
    # a reference that is closer than the emulation: no claim
    out3 = K.beyond_references(make_cells(truth, truth + 0.05), dm, dm + 0.05, dict(R1=list(truth + 0.001), R2=refs['R2'], R3=refs['R3']))
    assert out3['differences']['R1']['difference'] < 0 and not out3['differences']['R1']['claim'] and out3['closer_than_the_references'] is False
    # an interval that includes 0: no claim although the point favours the emulation
    wide = truth[None, :] + rng.normal(0, 0.2, (600, 16))
    out4 = K.beyond_references(make_cells(truth, predicted), wide, wide + rng.normal(0, 0.2, (600, 16)), dict(R1=list(truth + 0.01), R2=refs['R2'], R3=refs['R3']))
    d = out4['differences']['R1']
    assert d['difference'] > 0 and d['interval'][0] < 0 < d['interval'][1] and not d['claim'] and out4['closer_than_the_references'] is False
    # missing fixed references, unusable draws, misuse
    assert K.beyond_references(cells, dm, dp, dict(R1=refs['R1']))['closer_than_the_references'] is None
    bad = dp.copy(); bad[:301, 3] = np.nan
    out5 = K.beyond_references(cells, dm, bad, refs)
    assert out5['draws_used'] == 299 and out5['closer_than_the_references'] is False and not out5['differences']['R4']['claim']
    none = dp.copy(); none[:, 0] = np.nan
    out6 = K.beyond_references(cells, dm, none, refs)
    assert out6['draws_used'] == 0 and out6['differences']['R1']['interval'] is None and not out6['differences']['R1']['claim']
    for wrong in (dict(R4=refs['R1']), dict(R1=refs['R1'][:15]), dict(R1=[None] + refs['R1'][1:])):
        with pytest.raises((ValueError, TypeError)):
            K.beyond_references(cells, dm, dp, wrong)
    # three complete families: the incomplete family is left out on every side
    part = list(predicted); part[6] = None
    out7 = K.beyond_references(make_cells(truth, part), dm, dp, refs)
    use = [i for i in range(16) if not 4 <= i < 8]
    assert out7['differences']['R2']['mae_reference'] == pytest.approx(np.abs(np.array(refs['R2'])[use] - truth[use]).mean())
    r4 = np.array([predicted[use][strata[use] == k].mean() for k in range(4)])[strata[use]]
    assert out7['differences']['R4']['mae_reference'] == pytest.approx(np.abs(r4 - truth[use]).mean())


def test_reference_statistics_paired_rho_and_assignments():
    truth = [0.02, 0.15, 0.05, 0.50, 0.03, 0.10, 0.04, 0.30, 0.06, 0.18, 0.11, 0.35, 0.01, 0.12, 0.07, 0.40]
    predicted = [v * 1.3 + 0.001 * i for i, v in enumerate(truth)]
    cells = make_cells(truth, predicted)
    out = K.evaluate(cells, tight_draws(truth))
    same = K.reference_statistics(cells, predicted)
    assert same == dict(rho=out['rho'], informative_cells=out['informative_cells'], within_factor_2=out['within_factor_2'], mean_absolute_error=out['mean_absolute_error'])
    const = K.reference_statistics(cells, [0.2] * 16)
    assert const['rho'] is None and const['informative_cells'] == out['informative_cells']
    rng = np.random.default_rng(2)
    dm = np.array(truth)[None, :] + rng.normal(0, 0.03, (300, 16))
    dp = dm + rng.normal(0, 0.01, (300, 16))
    pr = K.paired_rho(cells, dm, dp)
    direct = [K.spearman(dp[b], dm[b]) for b in range(300)]
    assert pr['draws_used'] == 300 and pr['median'] == pytest.approx(np.median(direct)) and pr['interval'] == pytest.approx(list(np.quantile(direct, [0.025, 0.975])))
    dp[:10, 2] = np.nan
    assert K.paired_rho(cells, dm, dp)['draws_used'] == 290
    fa = K.family_assignments(cells)
    assert fa['assignments'] == 24 and fa['rank_of_true_assignment'] == 1 and fa['true_assignment'] == fa['smallest'] == pytest.approx(out['mean_absolute_error'])
    swapped = make_cells(truth, predicted[4:8] + predicted[0:4] + predicted[8:])        # the profiles of a and b exchanged
    fb = K.family_assignments(swapped)
    assert fb['rank_of_true_assignment'] > 1 and fb['smallest'] == pytest.approx(fa['smallest'])
    part = list(predicted); part[13] = None
    assert K.family_assignments(make_cells(truth, part))['assignments'] == 6


def test_wikipedia_cells_of_g0_under_the_rules_of_the_design():
    """Exploratory numbers that the design quotes: with its rules the Wikipedia comparison of G0 reads 'close agreement'
    (rho 0.979, n = 6, m = 6) and the measured ranking has S = 0.912."""
    cells_csv = ROOT / 'evidence/gradpred_wiki_v01/analysis_v01a/CELLS.csv'
    records = {f: ROOT / f'evidence/tpami_main_wiki_v01/{f}/RECORDS.csv' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex')}
    if not cells_csv.is_file() or not all(p.is_file() for p in records.values()):
        pytest.skip('the Wikipedia evidence is not in this copy of the project')
    import analyze_tpami_main_wiki_v01 as AN
    rows = list(csv.DictReader(cells_csv.open()))
    cells = [dict(family=r['family'], stratum=r['stratum'], measured=float(r['measured']), predicted=float(r['predicted']),
                  interval=[float(r['interval_low']), float(r['interval_high'])]) for r in rows]
    index = AN.bootstrap_index()['all16']
    draws = np.empty((index.shape[0], len(cells)))
    for j, c in enumerate(cells):
        tau, sigma = np.zeros(16), np.zeros(16)
        for r in csv.DictReader(records[c['family']].open()):
            if r['metric'] == 'scaled_mae' and r['policy'] in AN.HALF and r['scope'] == c['stratum']:
                assert r['defined'] == 'True'
                i = AN.WORLDS.index(r['world'])
                tau[i] += float(r['tau']); sigma[i] += float(r['sigma_sib'])
        assert sigma.sum() / tau.sum() == pytest.approx(c['measured'], abs=1e-12)
        draws[:, j] = sigma[index].sum(axis=1) / tau[index].sum(axis=1)
        assert list(np.quantile(draws[:, j], [0.025, 0.975])) == pytest.approx(c['interval'], rel=1e-9, abs=1e-12)
    out = K.evaluate(cells, draws)
    g0 = json.loads((ROOT / 'evidence/gradpred_wiki_v01/analysis_v01a/RESULT.json').read_text())['g0']
    assert out['statement'] == 'close_agreement' and out['rho'] == pytest.approx(g0['spearman'], abs=1e-15)
    assert out['informative_cells'] == g0['informative_cells'] == 6 and out['within_factor_2'] == g0['within_factor_2'] == 6
    assert out['ranking_stability']['S'] == pytest.approx(0.912, abs=5e-4) and out['ranking_stability']['stable'] and out['ranking_stability']['draws_used'] == 10000
    assert out['mean_absolute_error'] == pytest.approx(0.0331, abs=5e-5)
    strata_mean = {s: np.mean([c['predicted'] for c in cells if c['stratum'] == s]) for s in {c['stratum'] for c in cells}}
    no_family = K.evaluate([dict(c, predicted=float(strata_mean[c['stratum']])) for c in cells], draws)
    assert no_family['statement'] == 'close_agreement'            # the levels can be reached without family information
    assert K.family_assignments(cells)['rank_of_true_assignment'] == 1
