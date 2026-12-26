"""Tests of scripts/prevalence_rules_v01.py on fictitious values only."""

import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_rules_v01 as R  # noqa: E402


def test_parse_timestamp_zones_and_types():
    assert R.parse_timestamp('2020-01-01T08:00:00+08:00') == datetime(2020, 1, 1, 0, 0)
    assert R.parse_timestamp('2020-01-01T00:00:00Z') == datetime(2020, 1, 1)
    assert R.parse_timestamp(date(2020, 1, 2)) == datetime(2020, 1, 2)
    assert R.parse_timestamp(np.datetime64('2020-01-03T12:00')) == datetime(2020, 1, 3, 12)
    assert R.parse_timestamp(pd.Timestamp('2020-01-04 06:30', tz='UTC')) == datetime(2020, 1, 4, 6, 30)
    assert R.parse_timestamp('2020-01-05 01:00') == datetime(2020, 1, 5, 1)


def test_periods_absorb_written_forms():
    p = lambda t, iv: R.period_start(R.period_index(t, iv), iv)
    assert p('2013-03-01 05:00:01', '1h') == datetime(2013, 3, 1, 5)            # seconds after the hour
    assert p('2013-03-01 05:44:00', '15min') == datetime(2013, 3, 1, 5, 30)
    assert p('1994-03-01 12:00:00', '1D') == datetime(1994, 3, 1)               # noon labels of daily data
    assert p('2015-01-31', '1M') == p('2015-01-01', '1M') == datetime(2015, 1, 1)
    assert p('2015-03-31', '1Q') == p('2015-01-01', '1Q') == datetime(2015, 1, 1)
    assert p('1999-12-31', '1Y') == datetime(1999, 1, 1)
    assert p('2023-01-01', '1W') == p('2022-12-26', '1W') == datetime(2022, 12, 26)   # Sunday end label, Monday label
    assert p('1750-01-01', '1W') == datetime(1749, 12, 29)
    assert p('1970-01-01 10:00', '7h') == datetime(1970, 1, 1, 7)                # not dividing a day: from 1970-01-01
    assert p('2020-06-01', '6M') == datetime(2020, 6, 1)                          # multiples: the calendar month
    for iv in ('10s', '5min', '1h', '1D', '1W', '1M', '1Q', '1Y', '2D'):
        for t in ('1750-01-01', '1969-12-31 23:59:59', '2024-02-29 13:17:41'):
            k = R.period_index(t, iv)
            assert R.period_index(R.period_start(k, iv), iv) == k
            assert R.period_start(k, iv) <= R.parse_timestamp(t) < R.period_end(k, iv)


def test_map_to_periods_and_collision():
    assert R.map_to_periods(['2020-01-01 00:00:01', '2020-01-01 01:00:01'], '1h') == [datetime(2020, 1, 1, 0),
                                                                                       datetime(2020, 1, 1, 1)]
    assert R.map_to_periods(['2020-01-01 00:00', '2020-01-01 00:15'], '1h') is None


def test_placeholder_axes():
    assert R.is_placeholder_axis(['1749-12-29'] * 3, '1W')
    assert R.is_placeholder_axis(['1970-01-31'] * 2, '1M')
    assert R.is_placeholder_axis(['1750-01-01'] * 2, '1h')
    assert not R.is_placeholder_axis(['1970-01-01'], '1D')                          # a single series
    assert not R.is_placeholder_axis(['1969-01-01'] * 2, '1D')
    assert not R.is_placeholder_axis(['1970-01-01', '1970-01-02'], '1D')
    assert not R.is_placeholder_axis(['1970-01-02'] * 2, '1D')


def test_positions_and_modes():
    assert R.positions(['1750-01-01', '1750-01-03', '1750-01-04'], '1D') == [0, 2, 3]
    assert R.positions(['1906-06-19 12:00', '1906-06-20 12:00'], '1D') == [0, 1]
    with pytest.raises(ValueError):
        R.positions(['2020-01-02', '2020-01-01'], '1D')
    assert R.comparison_mode('1D', False, '1D', False) == 'periods'
    assert R.comparison_mode('1D', True, '1D', False) == 'positions'
    assert R.comparison_mode('1M', True, '1D', False) == 'none'
    assert R.aligned(1, 1.0) and not R.aligned(0, 1.0) and not R.aligned(200, 0.985)


def test_published_precision():
    big = np.array([123456789., 98765432., 55555555.])
    p32 = R.published_precision(big.astype(np.float32), 'float32')
    p64 = R.published_precision(big, 'float64')
    assert p32['p'] == 8.0 and p64['p'] == 1.0
    assert abs(float(np.float32(123456789.)) - 123456789.) <= 0.5 * max(p32['p'], p64['p'])
    one = np.array([23.4, 19.9, -3.2, 0.1])
    assert R.published_precision(one, 'float64')['p'] == pytest.approx(0.1)
    assert R.published_precision(one.astype(np.float32), 'float32')['p'] == pytest.approx(0.1)
    rt = np.array([0.123456789012, 0.98765432101]).astype(np.float32).astype(np.float64)
    r = R.published_precision(rt, 'float64')
    assert r['kind'] == 'float32' and r['p'] == pytest.approx(1e-7)
    assert R.published_precision([1, 2, 3], 'int') == dict(p=1.0, d=1.0, f=0.0, k=0, kind='int')
    assert R.published_precision([0.5, 1.5], 'text')['kind'] == 'float64'
    assert R.published_precision([math.nan, None, True], 'float64') is None
    assert R.published_precision([1 / 3, 2 / 3], 'float64')['p'] == 1e-10          # no k up to 10
    assert R.published_precision([0.30000000000000004, 1.1], 'float64')['p'] == pytest.approx(0.1)


def test_gift_eval_windows():
    assert R.gift_eval_windows(40, 19, '1Y', 'm4_yearly', ['short']) == [(34, 39)]
    w = R.gift_eval_windows(1000, 1000, '15min', 'electricity/15T', ['short', 'medium'])
    assert w[:3] == [(1000 - 48 * 3, 1000 - 48 * 2 - 1), (1000 - 48 * 2, 1000 - 48 - 1), (1000 - 48, 999)]
    assert w[3:] == [(520, 999)]                                                  # medium: 480 x 1
    n = math.ceil(0.1 * 4800 / 48)                                                # floating arithmetic as in D20
    assert len(R.gift_eval_windows(10000, 4800, '1h', 'x/H', ['short'])) == min(max(1, n), 20)
    with pytest.raises(ValueError):
        R.gift_eval_windows(100, 100, '1h', 'x/H', ['long'])


def test_fev_windows():
    ts = pd.date_range('2020-01-01', periods=100, freq='D')
    assert R.fev_windows(ts, 24) == [(76, 99)]
    assert R.fev_windows(ts, 10, num_windows=3) == [(70, 79), (80, 89), (90, 99)]
    assert R.fev_windows(ts, 24, initial_cutoff=-96) == [(4, 27)]
    assert R.fev_windows(ts, 24, initial_cutoff=-96, min_context_length=5) == []
    assert R.fev_windows(ts[:30], 10, num_windows=3, min_context_length=5) == [(10, 19), (20, 29)]
    d = R.fev_windows(ts, 5, num_windows=2, initial_cutoff='2020-03-01', freq='D')
    assert d == [(61, 65), (66, 70)]                                              # 2020-03-01 is the 61st day
    assert R.fev_windows(ts, 5, initial_cutoff='2020-04-08') == []                # fewer than 5 days after


def test_scopes():
    own = [datetime(2020, 1, d) for d in range(1, 11)]
    win = [(datetime(2020, 1, 8), datetime(2020, 1, 9))]
    assert R.scope_timestamps(own, '全部') == (own, None)
    assert R.scope_timestamps(own, '测试窗口之前', win)[0] == own[:7]
    assert R.scope_timestamps(own, '测试窗口之前', None) == ([], False)
    assert R.scope_timestamps(own, '去掉测试部分', win)[0] == own[:7] + own[9:]
    assert R.scope_timestamps(own, '去掉测试部分', None)[0] == own
    assert R.scope_timestamps(own, '部分（未说明哪部分）') == ([], False)
    per = [(t, t, t + timedelta(days=1)) for t in own]
    span = [(datetime(2020, 1, 3, 23), datetime(2020, 1, 4, 1))]                   # an hourly window across midnight
    assert R.remove_other_frequency_spans(per, span) == own[:2] + own[4:]


def test_labels():
    rows = [('X', ['X']), ('E', ['E']), ('T', ['X', 'E']), ('T', ['E', 'F']), ('I', ['E']), ('S', None), ('N', None),
            ('D', None), ('U', None)]
    a = R.label_bounds(rows, 'A')
    assert (a['contradicted']['lower'], a['contradicted']['upper']) == (1, 1 + 1 + 2)   # X; T with X, D, U
    assert (a['outside']['lower'], a['outside']['upper']) == (3, 3 + 1 + 1 + 2)         # E, T without X, S; +T, I, D, U
    assert (a['unexposed']['lower'], a['unexposed']['upper']) == (1, 1 + 1 + 2)         # N; I, D, U
    b = R.label_bounds(rows, 'B')
    assert (b['contradicted']['lower'], b['contradicted']['upper']) == (4, 7)
    assert (b['outside']['lower'], b['outside']['upper']) == (1, 4)
    assert R.unit_class([('N', None), ('S', None)], 'B') == 'outside_only'
    assert R.unit_class([('N', None), ('I', ['E'])], 'A') == 'undetermined'
    assert R.unit_class([('N', None), ('I', ['X'])], 'A') == 'possible_contradiction'
    assert R.unit_class([('N', None), ('E', ['E'])], 'B') == 'determined_contradiction'
    assert R.unit_class([('N', None)], 'A') == 'unexposed'
