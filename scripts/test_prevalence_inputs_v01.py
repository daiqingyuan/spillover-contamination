"""Tests of scripts/prevalence_inputs_v01.py on fictitious files and rows."""

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_inputs_v01 as I  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402


def test_read_arrow(tmp_path):
    t = pa.table({'item_id': ['0', '1'], 'start': pa.array([datetime(1750, 1, 1), datetime(1750, 1, 1)], pa.timestamp('s')),
                  'freq': ['M', 'M'], 'target': pa.array([[1.5, 2.0, 3.25], [4.0, None, 6.0]], pa.list_(pa.float32()))})
    f = tmp_path / 'data-00000-of-00001.arrow'
    with pa.OSFile(str(f), 'wb') as sink, ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    rows = I.read_arrow([f], '1M')
    assert [r['id'] for r in rows] == ['0', '1'] and rows[0]['kinds']['1'] == 'float32'
    assert E.from_us(E.us(rows[0]))[-1] == datetime(1750, 3, 1) and rows[0]['idx'].dtype == np.int32
    assert np.isnan(rows[1]['cols']['1'][1])
    assert I.placeholder_entry(rows, '1M')


def test_read_parquet_maps_periods_and_keeps_raw(tmp_path):
    ts = [pd.date_range('2020-01-31', periods=4, freq='ME').to_pydatetime().tolist(),
          [datetime(2020, 1, 1, 0, 0), datetime(2020, 1, 1, 0, 10)]]
    t = pa.table({'id': ['a', 'b'], 'timestamp': pa.array(ts, pa.list_(pa.timestamp('ms'))),
                  'target': pa.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0]], pa.list_(pa.float64())),
                  'n': pa.array([[1, 2, 3, 4], [5, 6]], pa.list_(pa.int64()))})
    f = tmp_path / 'x.parquet'
    pq.write_table(t, f)
    rows = I.read_parquet([f], '1M')
    assert E.from_us(E.us(rows[0]))[0] == datetime(2020, 1, 1) and E.from_us(rows[0]['raw'])[0] == datetime(2020, 1, 31)
    assert rows[1]['idx'] is None                                  # two timestamps in one month: kept as read
    assert rows[0]['kinds'] == {'target': 'float64', 'n': 'int'}


def test_targets_windows_and_series():
    rows = [dict(id=str(i), idx=np.arange(100) + 18262, us=E.period_start_us(np.arange(100) + 18262, '1D'), raw=None,
                 cols={'target': np.arange(100.0) + i, 'other': np.ones(100)}, kinds={'target': 'float64', 'other': 'float64'})
            for i in range(3)]
    rows[2] = dict(rows[2], idx=rows[2]['idx'][:20], us=rows[2]['us'][:20], cols={'target': np.arange(20.0), 'other': np.ones(20)})
    tasks = {'fev-bench': [dict(dataset_config='x', horizon=10, num_windows=2, min_context_length=30)]}
    a = {'行号': 'A9', '基准': 'fev-bench', '条目名（基准中的写法）': 'x', '来源键': 'S', '版本规范编号': None, '变量类别': 'other'}
    assert I.targets(a, rows[0]['cols'], tasks) == [('target', [0])]
    rec = dict(rows=3, positions=[1], series=[[0, 1, 'S', C.identifier('a', 'v', '1D', '原值')], [1, 1, 'S', None]])
    evs, dropped = I.evaluation_series(a, rows, rec, tasks, None, '1D', False)
    assert dropped == 1 and len(evs) == 2                          # the 20-day series is evaluated in no window
    assert evs[0]['windows'][0][0] == E.from_us(rows[0]['us'])[80] and evs[1]['source'] == 'S'
    rec2 = dict(rows=3, positions=[1], series=[[0, 1, 'S', None]])
    evs2, _ = I.evaluation_series(a, rows, rec2, tasks, None, '1D', False)
    assert [e['source'] for e in evs2] == ['S', I.UNASSIGNED]


def test_identifier_parts_and_scope():
    assert I.identifier_parts(C.identifier('MT_001', 'kW', '15min', '原值')) == ('mt001', 'kw', '15min', '原值')
    s = dict(us=np.arange(10, dtype=np.int64) * E.DAY_US, vals=np.arange(10.0), scope='测试窗口之前', complete=True,
             idx=np.arange(10), interval='1D', on_grid=True, other=False)
    I.apply_scope(s, [(7 * E.DAY_US, 9 * E.DAY_US)], [])
    assert s['nvalid'] == 7 and s['complete']
    s2 = dict(s, vals=np.arange(10.0), scope='测试窗口之前', complete=True)
    I.apply_scope(s2, None, [])
    assert s2['nvalid'] == 0 and s2['complete'] is False


def _first_apply_scope(cs, same_windows, other_spans):
    """The first version of apply_scope() (always new values), as the reference."""
    us = E.us(cs)
    keep = np.isfinite(cs['vals'])
    if cs['scope'] == '部分（未说明哪部分）':
        keep[:] = False
        cs['complete'] = False
    elif cs['scope'] == '测试窗口之前':
        if not same_windows:
            keep[:] = False
            cs['complete'] = False
        else:
            keep &= us < min(a for a, _ in same_windows)
    elif cs['scope'] == '去掉测试部分':
        for a, b in same_windows or ():
            keep &= ~((us >= a) & (us <= b))
        if cs['other'] and other_spans:
            ends = E.period_start_us(cs['idx'] + 1, cs['interval']) if cs['on_grid'] else us
            for a, b in other_spans:
                keep &= ~((us < b) & (ends > a))
    cs['vals'] = np.where(keep, cs['vals'], np.nan)
    valid = np.isfinite(cs['vals'])
    cs['nvalid'] = int(valid.sum())
    cs['distinct'] = int(np.unique(cs['vals'][valid]).size)
    return cs


def test_apply_scope_matches_the_first_version():
    rng = np.random.default_rng(3)
    at = lambda i, hours=0: int(E.period_start_us(np.array([18000 + i]), '1D')[0]) + hours * 3600 * E.US
    for trial in range(400):
        n = int(rng.integers(5, 60))
        vals = np.round(rng.normal(0, 1, n), 1)
        vals[rng.random(n) < 0.2] = np.nan
        idx = np.arange(n) + 18000
        scope = ['全部', '部分（未说明哪部分）', '测试窗口之前', '去掉测试部分'][trial % 4]
        ok = np.isfinite(vals)
        s = dict(us=None, idx=idx, interval='1D', on_grid=True, vals=vals, scope=scope, complete=True,
                 other=bool(trial % 3), nvalid=int(ok.sum()), distinct=int(np.unique(vals[ok]).size))
        windows = None if trial % 5 == 0 else [(at(a, int(rng.integers(0, 2)) * 12), at(a + int(rng.integers(0, 6))))
                                               for a in rng.integers(-5, n + 5, int(rng.integers(1, 3)))]
        spans = [(at(a, 6), at(a + 2, 6)) for a in rng.integers(0, n, int(rng.integers(0, 3)))]
        new, old = dict(s), dict(s, vals=vals.copy())
        kind = I.apply_scope(new, windows, spans)
        _first_apply_scope(old, windows, spans)
        assert np.array_equal(np.asarray(new['vals']), old['vals'], equal_nan=True)
        assert (new['nvalid'], new['distinct'], new['complete']) == (old['nvalid'], old['distinct'], old['complete'])
        pos = np.flatnonzero(np.isfinite(old['vals']))
        assert E.valid_bounds(new) == ((int(idx[pos[0]]), int(idx[pos[-1]])) if pos.size else (None, None))
        if kind == 'same':
            assert new['vals'] is vals
        if kind == 'nan':
            assert not new['vals'].flags.writeable and new['nvalid'] == 0


def test_store_round_trip_columns_and_deadline(tmp_path):
    ts = [pd.date_range('2020-01-31', periods=4, freq='ME').to_pydatetime().tolist(),
          [datetime(2020, 1, 1, 0, 0), datetime(2020, 1, 1, 0, 10)],
          pd.date_range('2019-11-01', periods=6, freq='MS').to_pydatetime().tolist()]
    t = pa.table({'id': ['a', 'b', 'c'], 'timestamp': pa.array(ts, pa.list_(pa.timestamp('ms'))),
                  'target': pa.array([[1.0, float('inf'), 3.5, 4.0], [5.0, 6.0], [None, 2.25, 2.5, None, 7.0, 8.0]],
                                     pa.list_(pa.float64())),
                  'n': pa.array([[1, 2, 3, 4], [5, 6], [1, 1, 2, 3, 5, 8]], pa.list_(pa.int64())),
                  'z': pa.array([[0.5] * 4, [0.5] * 2, [0.5] * 6], pa.list_(pa.float32()))})
    f = tmp_path / 'x.parquet'
    pq.write_table(t, f)
    ram = list(I._parquet_file(f, '1M', ['target', 'n']))
    assert set(ram[0]['cols']) == {'target', 'n'} and ram[0]['names'] == ['target', 'n', 'z']
    work, files = tmp_path / 'work', [('x.parquet', 'digest1')]
    with pytest.raises(I.Pending):                                          # too little time left: the file is not read
        I._stored('k', files, [f], I._parquet_file, '1M', ['target', 'n'], work, time.time())
    rows = I._stored('k', files, [f], I._parquet_file, '1M', ['target', 'n'], work, None)
    kept = I._stored('k', files, [f], I._parquet_file, '1M', ['target', 'n'], work, time.time())   # kept: no reading
    assert not I._segment_ready(I._store_dir(work, 'k', ['target', 'n'], '1M'), 0, 'digest2')
    for a, b, c in zip(ram, rows, kept):
        for k in ('id', 'interval', 'names', 'kinds'):
            assert a[k] == b[k] == c[k]
        for k in ('idx', 'us', 'raw'):
            assert (a[k] is None) == (b[k] is None) == (c[k] is None)
            if a[k] is not None:
                assert np.array_equal(a[k], b[k]) and np.asarray(b[k]).dtype == np.asarray(a[k]).dtype
        for col in ('target', 'n'):
            assert np.array_equal(np.where(np.isfinite(a['cols'][col]), a['cols'][col], np.nan), b['cols'][col], equal_nan=True)
            m = b['meta'][col]
            assert m['precision'] == R.published_precision(a['cols'][col], a['kinds'][col])
            s_ram = I._engine_series(('k',), 'S', None, '1M', False, a, a['cols'][col], m['precision'])
            s_kept = I._engine_series(('k',), 'S', None, '1M', False, b, b['cols'][col], m['precision'], m)
            for k in ('nvalid', 'distinct', 'first_idx', 'first_valid', 'last_valid', 'on_grid', 'p'):
                assert s_ram[k] == s_kept[k]
    assert rows[1]['idx'] is None and rows[1]['raw'] is rows[1]['us']      # two timestamps in one month: as read
    assert rows[0]['raw'] is not None and rows[2]['raw'] is None


def test_arrow_columns_and_store(tmp_path):
    t = pa.table({'item_id': ['0', '1'], 'start': pa.array([datetime(2020, 1, 1)] * 2, pa.timestamp('s')), 'freq': ['D', 'D'],
                  'target': pa.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]], [[7.0, None, 9.0], [1.5, 2.5, 3.5]]],
                                     pa.list_(pa.list_(pa.float32())))})
    f = tmp_path / 'data-00000-of-00001.arrow'
    with pa.OSFile(str(f), 'wb') as sink, ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    ram = I.read_arrow([f], '1D', ['2'])
    assert ram[0]['names'] == ['1', '2'] and list(ram[0]['cols']) == ['2'] and ram[0]['kinds'] == {'1': 'float32', '2': 'float32'}
    rows = I._stored('a', [('f', 'd')], [f], I._arrow_file, '1D', ['2'], tmp_path / 'w', None)
    assert np.array_equal(rows[1]['cols']['2'], ram[1]['cols']['2']) and rows[0]['meta']['2']['nvalid'] == 3
    assert np.array_equal(rows[0]['idx'], ram[0]['idx'])
