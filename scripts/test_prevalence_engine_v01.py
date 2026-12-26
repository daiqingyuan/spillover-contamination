"""Tests of scripts/prevalence_engine_v01.py against the frozen functions, on fictitious series only."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402


def _series(key, item, start, values, interval='1D', placeholder=False, column='float64'):
    n, unit = R.parse_interval(interval)
    k0 = R.period_index(start, interval)
    ts = [R.period_start(k0 + i, interval) for i in range(len(values))]
    pr = R.published_precision(values, column)
    return E.make_series(key, 'SRC', item, interval, placeholder, ts, values, pr['p'] if pr else None)


def _world(seed):
    rng = np.random.default_rng(seed)
    base = [np.round(np.cumsum(rng.normal(0, 1, 400)) + 50, 1) for _ in range(6)]
    evs, cs = [], []
    for i, b in enumerate(base):
        b = b.copy()
        if i == 1:
            b[rng.choice(400, 5, replace=False)] = np.nan
        evs.append(_series(f'e{i}', f'id{i}' if i % 2 == 0 else None, datetime(2015, 1, 1) + timedelta(days=10 * i), b))
    j = 0

    def add(item, start, vals):
        nonlocal j
        cs.append(_series(f'c{j}', item, start, vals))
        j += 1
    for i, b in enumerate(base):
        s = datetime(2015, 1, 1) + timedelta(days=10 * i)
        add(f'id{i}', s, b)                                                      # same values, same identifier
        add(f'x{i}', s, b)                                                       # same values, other identifier
        add(None, s + timedelta(days=50), b[50:])                                # truncated copy without identifier
        near = b.copy()
        near[rng.choice(400, 6, replace=False)] += 3.0                            # 98.5% agreement
        add(None, s, near)
        add(None, s, b + 0.04)                                                    # inside half the precision
        add(None, s + timedelta(days=1), b)                                       # shifted by one day: diverges
        add(f'y{i}', s, np.round(rng.normal(50, 5, 400), 1))                     # unrelated
        add(None, s, b[:100])                                                     # too short
        add(None, s, np.where(np.arange(400) % 2 == 0, 1.0, 2.0))                 # two distinct values
    return evs, cs


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_pair_states_equal_frozen_identity(seed):
    evs, cs = _world(seed)
    g = E.Group(cs)
    distinct = frozenset({frozenset((F.normalise('id0'), F.normalise('x0')))})
    for ev in evs:
        st = E.as_tuples(E.pair_states(ev, g, 'periods', distinct, need_diverge=np.ones(len(cs), bool)))
        evd = E.as_dict(ev)
        for s, (state, how, div) in zip(cs, st):
            ref = F.identity(dict(item=ev['item'], values=evd, precision=ev['p']), dict(item=s['item'], values=E.as_dict(s), precision=s['p']), distinct)
            assert (state, how) == ref or (ref[1] in ('values_diverge', None) and state == ref[0] and how == ref[1]), \
                (ev['key'], s['key'], (state, how), ref)
            if state == 'undetermined' and how != 'conflict':
                assert (how == 'values_diverge') == (ref[1] == 'values_diverge')


def test_pair_states_without_diverge_need_agree_on_state():
    evs, cs = _world(4)
    g = E.Group(cs)
    for ev in evs:
        st = E.as_tuples(E.pair_states(ev, g, 'periods'))
        evd = E.as_dict(ev)
        for s, (state, how, div) in zip(cs, st):
            ref = F.identity(dict(item=ev['item'], values=evd, precision=ev['p']), dict(item=s['item'], values=E.as_dict(s), precision=s['p']))
            assert state == ref[0]
            if ref[1] == 'conflict' or state == 'same':
                assert how == ref[1]


def test_positions_mode_against_frozen_on_the_copy_as_given():
    """Amendment B: pair states by position equal the frozen identity() on the copy as given to the frozen functions under
    2.4 (on the evaluation axis when aligned, without own data otherwise); the 50% flag is never set."""
    rng = np.random.default_rng(7)
    b = np.round(np.cumsum(rng.normal(0, 1, 300)) + 20, 1)
    ev = _series('e', None, '1750-01-01', b, placeholder=True)
    copies = [_series('c0', None, '1906-06-19', b), _series('c1', None, '1990-01-01', b[:250]),
              _series('c2', None, '1990-01-01', np.round(rng.normal(0, 1, 300), 1))]
    for c in copies:
        g = E.Group([c])
        st = E.as_tuples(E.pair_states(ev, g, 'positions', need_diverge=np.ones(1, bool)))[0]
        given = E.represent(ev, c, 'positions', keep_values=E.alignment(ev, c))
        ref = F.identity(dict(item=None, values=E.as_dict(ev), precision=ev['p']), dict(item=None, values=given['values'], precision=c['p']))
        assert (st[0], st[1]) == ref and st[2] is False
    assert E.as_tuples(E.pair_states(ev, E.Group([copies[0]]), 'positions'))[0][0] == 'same'


def test_none_mode():
    ev = _series('e', 'a', '1750-01-01', np.arange(200.0), placeholder=True)
    c = _series('c', 'b', '2000-01-01', np.arange(200.0), interval='1M')
    assert E.as_tuples(E.pair_states(ev, E.Group([c]), 'none'))[0] == ('different', 'identifier', False)
    c2 = _series('c', None, '2000-01-01', np.arange(200.0), interval='1M')
    assert E.as_tuples(E.pair_states(ev, E.Group([c2]), 'none'))[0] == ('undetermined', None, False)


def test_vectorised_periods():
    for iv, t in (('1D', '2020-03-05 12:00'), ('1M', '2021-07-31'), ('1Q', '1999-11-02'), ('1Y', '1750-01-01'),
                  ('1W', '2023-01-01'), ('15min', '2020-01-01 10:44')):
        us = E.to_us([R.parse_timestamp(t)])
        k = E.period_index_us(us, iv)[0]
        assert k == R.period_index(t, iv)
        assert E.from_us(E.period_start_us([k], iv))[0] == R.period_start(k, iv)


def test_min_agree_and_slack():
    for c in range(128, 3000, 7):
        a = E.min_agree(c, 0.99)
        assert a / c >= 0.99 and (a == 0 or (a - 1) / c < 0.99)
    s = E.slack_table(1000)
    assert s[127] == -1 and s[128] == 1 and all(s[i] <= s[i + 1] for i in range(128, 1000))


def _model_world(seed):
    """Sources S1 (complete list), S2 (incomplete list), S3 absent, S4 undetermined, S5 without a series-level list; the
    evaluation series cover the categories E, F, X, T, I and S and an identity conflict."""
    rng = np.random.default_rng(seed)
    walk = lambda n: np.round(np.cumsum(rng.normal(0, 1, n)) + 40, 1)
    s0 = datetime(2016, 1, 1)
    evs, cs = [], []

    def ev(key, src, item, vals):
        e = _series(key, item, s0, vals)
        e['source'] = src
        evs.append(e)

    def c(key, src, item, start, vals):
        x = _series(key, item, start, vals)
        x['source'] = src
        cs.append(x)
    b = [walk(300) for _ in range(8)]
    ev('e0', 'S1', 'id0', b[0]); c('c0', 'S1', 'id0', s0, b[0][:250])                     # E (complete list)
    ev('e1', 'S1', None, b[1]); c('c1', 'S1', None, s0, b[1])                           # X by values
    ev('e2', 'S1', 'id2', b[2]); c('c2', 'S1', 'w2', s0, b[2])                          # conflict
    ev('e3', 'S1', 'id3', b[3])                                                         # S: only different series
    ev('e4', 'S1', None, b[4]); c('c4', 'S1', None, s0 + timedelta(days=5), walk(200))   # I
    ev('e5', 'S2', 'id5', b[5]); c('c5', 'S2', 'id5', s0, b[5][:250])                   # T (incomplete list)
    ev('e6', 'S2', None, b[6]); c('c6', 'S2', 'zz', s0, walk(300))                      # I (incomplete list)
    ev('e7', 'S1', 'id7', b[7]); c('c7', 'S1', 'id7', s0 + timedelta(days=301), walk(50))  # F (complete list)
    for k in range(3):
        c(f'u{k}', 'S1', f'other{k}', s0, walk(300))
        c(f'v{k}', 'S1', None, s0 + timedelta(days=2), walk(150))
    for src in ('S3', 'S4', 'S5'):
        ev(f'e{src}', src, 'q', b[0])
    model = dict(sources=dict(S1='present', S2='present', S3='absent', S4='undetermined', S5='present'),
                 source_basis=dict(S1='documented', S2='documented', S3='documented', S5='documented'),
                 releases={}, series_listed=dict(S1=True, S2=True, S5=False),
                 series_list_complete=dict(S1=True, S2=False), distinct_entities={})
    return evs, cs, model


@pytest.mark.parametrize('seed', [11, 12])
@pytest.mark.parametrize('sensitivity', [False, True])
def test_reduced_classify_equals_full(seed, sensitivity):
    evs, cs_series, model = _model_world(seed)
    for ev in evs:
        ts = E.from_us(ev['us'])
        windows = [(ts[-30], ts[-1])]
        evd = E.ev_dict(ev, windows)
        src_cs = [c for c in cs_series if c['source'] == ev['source']]
        ms = E.restrict_model(model, ev['source'])
        if not src_cs:
            ref = F.classify(evd, dict(ms, series=[]), divergence_as_different=sensitivity)
            assert ref['category'] in ('N', 'U', 'D')
            continue
        dicts = [E.represent(ev, c, 'periods') for c in src_cs]
        full = F.classify(evd, dict(ms, series=dicts), divergence_as_different=sensitivity)
        g = E.Group(src_cs)
        st = E.pair_states(ev, g, 'periods', need_diverge=np.ones(len(src_cs), bool))
        complete = bool(model['series_list_complete'].get(ev['source']))
        wins = F.target_windows(evd)
        picked = E.members(st, complete, sensitivity, lambda r: F.copy_classes(dicts[r], wins)['possible'],
                           lambda r: dicts[r].get('training') is not None)
        red = E.classify_reduced(evd, ms, dicts, picked, sensitivity)
        assert red == full, (ev['key'], red, full)
        assert len(picked) <= len(src_cs)
        if ev['source'] == 'S1':
            assert len(picked) < len(src_cs)


def test_best_sibling_equals_frozen():
    rng = np.random.default_rng(5)
    base = np.cumsum(rng.normal(0, 1, 400)) + 100
    sibs = []
    for k in range(25):
        v = np.round(base * (0.5 + rng.random()) + rng.normal(0, 1 + k, 400), 1)
        if k % 7 == 3:
            v[rng.integers(150, 300)] = np.nan
        sibs.append(_series(f's{k}', f'x{k}', '2019-01-01', v))
    sibs.append(_series('const', 'k', '2019-01-01', np.full(400, 5.0)))
    ev = _series('e', 'e', '2019-01-01', np.round(base, 1))
    ts = E.from_us(ev['us'])
    ev['windows'] = [(ts[300], ts[329]), (ts[330], ts[359])]
    for vc in ('extensive', 'other'):
        got = E.best_sibling(ev, sibs, vc, total_siblings=len(sibs) + 2)
        ref = F.sibling_similarity(dict(windows=ev['windows'], values=E.as_dict(ev)),
                                   [dict(values=E.as_dict(s)) for s in sibs], vc)
        assert got['r'] == ref['r'] and got['bin'] == ref['bin'] and got['computed'] == ref['computed']
        assert got['siblings'] == len(sibs) + 2 and got['siblings_partial']


def test_memory_mapped_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(E, 'DENSE_LIMIT', 10)
    evs, cs = _world(9)
    g_mm = E.Group(cs, work=tmp_path, name='g')
    g_mm.layout('period')
    monkeypatch.setattr(E, 'DENSE_LIMIT', 10 ** 9)
    g_ram = E.Group(cs)
    for ev in evs[:3]:
        need = np.ones(len(cs), bool)
        assert E.as_tuples(E.pair_states(ev, g_mm, 'periods', need_diverge=need)) == E.as_tuples(E.pair_states(ev, g_ram, 'periods', need_diverge=need))
    assert any(p.suffix == '.npy' for p in tmp_path.iterdir())


@pytest.mark.parametrize('seed', [21, 22, 23])
def test_probes_change_no_state(seed, monkeypatch):
    evs, cs = _world(seed)
    g = E.Group(cs)
    monkeypatch.setattr(E, 'PROBE_MIN_ROWS', 10 ** 9)
    plain = [E.as_tuples(E.pair_states(ev, g, 'periods')) for ev in evs]
    monkeypatch.setattr(E, 'PROBE_MIN_ROWS', 1)
    probed = [E.as_tuples(E.pair_states(ev, g, 'periods')) for ev in evs]
    assert [[s[:2] for s in x] for x in plain] == [[s[:2] for s in x] for x in probed]
    rng = np.random.default_rng(seed)
    b = np.round(np.cumsum(rng.normal(0, 1, 300)) + 20, 1)
    ev = _series('e', None, '1750-01-01', b, placeholder=True)
    copies = [_series(f'c{k}', None, '1990-01-01', np.round(rng.normal(0, 1, 300), 1)) for k in range(30)]
    copies.append(_series('same', None, '1906-06-19', b))
    near = b.copy()
    near[[0, 1]] += 5.0                                              # disagrees at the first probes, still identical
    copies.append(_series('near', None, '1990-01-01', near))
    g2 = E.Group(copies)
    st = E.as_tuples(E.pair_states(ev, g2, 'positions'))
    assert st[-2][0] == 'same' and st[-1][0] == 'same'


def test_memory_mapped_layout_written_in_steps_kept_and_keyed_by_content(tmp_path, monkeypatch):
    monkeypatch.setattr(E, 'DENSE_LIMIT', 10)
    monkeypatch.setattr(E, 'LAYOUT_CHUNK_BYTES', 3 * 8 * E.BLOCK * 8)       # a few rows per step
    evs, cs = _world(4)
    ram = E.Group(cs)
    for kind in ('period', 'position'):
        assert np.array_equal(np.asarray(E.Group(cs, work=tmp_path).layout(kind)), ram.layout(kind), equal_nan=True)
    files = sorted(tmp_path.glob('*.npy'))
    stamp = [f.stat().st_mtime_ns for f in files]
    assert len(files) == 2
    kept = E.Group(cs, work=tmp_path, deadline=0.0)                         # kept layouts: nothing to write
    kept.layout('period')
    kept.layout('position')
    assert [f.stat().st_mtime_ns for f in files] == stamp
    other = [dict(c) for c in cs]
    other[0] = dict(other[0], vals=E.all_nan(len(other[0]['vals'])), nvalid=0, first_valid=None, last_valid=None,
                    scoped='nan')
    with pytest.raises(E.Pending):                                          # other content, not written before the deadline
        E.Group(other, work=tmp_path, deadline=0.0).layout('period')
    lay = E.Group(other, work=tmp_path).layout('period')
    assert len(sorted(tmp_path.glob('*.npy'))) == 3 and not np.isfinite(np.asarray(lay)[:, 0, :]).any()


def test_window_hits_against_the_timestamps():
    rng = np.random.default_rng(8)
    cs = []
    for k in range(40):
        v = np.round(rng.normal(0, 1, 200), 1)
        v[rng.random(200) < 0.6] = np.nan
        cs.append(_series(f'c{k}', None, datetime(2020, 1, 1) + timedelta(days=int(rng.integers(0, 50))), v))
    g = E.Group(cs)
    base = int(E.to_us([datetime(2020, 1, 1)])[0])
    for trial in range(30):
        a = base + int(rng.integers(0, 260)) * E.DAY_US + int(rng.integers(0, 3)) * 10 * 3600 * E.US
        b = a + int(rng.integers(0, 10)) * E.DAY_US
        wins = [(a, b)] + ([(b + 5 * E.DAY_US, b + 8 * E.DAY_US)] if trial % 2 else [])
        got = E.window_hits(g, np.arange(len(cs)), wins)
        for r, c in enumerate(cs):
            t = E.us(c)[np.isfinite(c['vals'])]
            assert got[r] == any(((t >= x) & (t <= y)).any() for x, y in wins)


def test_best_sibling_with_vectors_computed_once():
    rng = np.random.default_rng(6)
    base = np.cumsum(rng.normal(0, 1, 400)) + 100
    sibs = [_series(f's{k}', f'x{k}', '2019-01-01', np.round(base * (0.5 + rng.random()) + rng.normal(0, 2, 400), 1))
            for k in range(12)]
    ev = _series('e', 'e', '2019-01-01', np.round(base, 1))
    ts = E.from_us(ev['us'])
    ev['windows'] = [(ts[300], ts[329])]
    for vc in ('extensive', 'other'):
        U, ok = E.daily_vectors(sibs, ts[300], vc)
        assert E.best_sibling(ev, sibs, vc, 14, sibling_vectors=(U, ok)) == E.best_sibling(ev, sibs, vc, 14)
        sel = np.array([11, 2, 5, 7])                                     # rows of the siblings among every daily copy
        sub = [sibs[i] for i in sel]
        assert E.best_sibling(ev, sub, vc, 6, sibling_vectors=(U, ok, sel)) == E.best_sibling(ev, sub, vc, 6)


@pytest.mark.parametrize('seed', [31, 32])
def test_hint_changes_no_state(seed, monkeypatch):
    monkeypatch.setattr(E, 'PROBE_MIN_ROWS', 1)
    evs, cs = _world(seed)
    g = E.Group(cs)
    for ev in evs:
        h = np.full(len(cs), -5.0)
        with_hint = E.pair_states(ev, g, 'periods', hint=h)
        assert E.as_tuples(with_hint) == E.as_tuples(E.pair_states(ev, g, 'periods'))
        assert np.all(np.isnan(h) | ((h >= 0) & (h <= 1)))


def test_seasonal_position_equals_the_frozen_one():
    rng = np.random.default_rng(12)
    us = rng.integers(-2_000_000_000_000_000, 2_500_000_000_000_000, 3000)
    for freq in ('D', 'H', '30T', '15T', '10T', '5T', 'M', 'Q'):
        got = E.seasonal_position(us, freq)
        assert got.tolist() == [F._position(t, freq) for t in E.from_us(us)]
    assert E.seasonal_position(us, '1W') is None and E.frozen_freq('1W') not in F.SEASONAL and E.frozen_freq('15min') == '15T'


def _desc_world(seed, interval, n=500):
    rng = np.random.default_rng(seed)
    k0 = R.period_index('2019-01-01', interval)
    season = np.sin(np.arange(n) * 2 * np.pi / 24)
    base = np.cumsum(rng.normal(0, 1, n)) + 5 * season + 40
    ev = _series('e', 'e', R.period_start(k0, interval), np.round(base, 2), interval)
    sibs, kinds = [], []
    for k in range(24):
        shift = int(rng.integers(-50, 50))
        m = n + int(rng.integers(-100, 100))
        v = np.round(base[0] + np.cumsum(rng.normal(0, 1, m)) * (0.5 + k % 3) + 5 * np.sin(np.arange(m) * 2 * np.pi / 24), 2)
        v[rng.random(m) < 0.1] = np.nan
        kind = 'plain'
        if k == 3:
            v[:] = 7.25                                                      # constant: variance near 0
            kind = 'degenerate'
        if k == 4:
            v = np.arange(m, dtype=np.float64) * 0.5                          # linear: constant differences without seasons
            kind = 'linear'
        if k == 5:
            v = v[:100]                                                       # too few common timestamps
            kind = 'short'
        sibs.append(_series(f's{k}', f'x{k}', R.period_start(k0 + shift, interval), v, interval))
        kinds.append(kind)
    return ev, sibs, kinds


ENGINES = ['numpy'] + (['c'] if E.desc_engine() == 'c' else [])


@pytest.mark.parametrize('interval', ['1h', '15min', '1M', '1Q', '1W', '1D'])
@pytest.mark.parametrize('vc', ['extensive', 'other'])
@pytest.mark.parametrize('engine', ENGINES)
def test_descriptive_rows_against_the_frozen_function(interval, vc, engine):
    ev, sibs, kinds = _desc_world(13, interval)
    freq = E.frozen_freq(interval)
    g = E.Group(sibs)
    r, unstable = E.descriptive_rows(ev, g, np.arange(g.n), freq, vc, engine=engine)
    evd = E.as_dict(ev)
    for j, s in enumerate(sibs):
        ref = F.similarity_descriptive(evd, E.as_dict(s), freq, vc)
        if ref is None:
            assert np.isnan(r[j]) and kinds[j] == 'short'
            continue
        assert np.isfinite(r[j])
        if kinds[j] == 'degenerate' or (kinds[j] == 'linear' and freq not in F.SEASONAL and vc == 'other'):
            assert unstable[j]
        if not unstable[j]:
            assert abs(r[j] - ref) < 1e-10, (j, r[j], ref)


@pytest.mark.parametrize('engine', ENGINES)
def test_descriptive_rows_on_a_finer_grid_and_settle_largest(engine):
    ev, _, _ = _desc_world(14, '1h', n=400)
    rng = np.random.default_rng(14)
    hourly = np.array([v for v in E.as_dict(ev).values()], dtype=np.float64)
    fine = []
    for k in range(6):
        v = np.repeat(hourly, 4) + rng.normal(0, 0.5 * k, hourly.size * 4)
        fine.append(_series(f'q{k}', None, E.from_us(ev['us'][:1])[0], np.round(v, 2), '15min'))
    g = E.Group(fine)
    r, unstable = E.descriptive_rows(ev, g, np.arange(g.n), 'H', 'other', engine=engine)
    ref = [F.similarity_descriptive(E.as_dict(ev), E.as_dict(s), 'H', 'other') for s in fine]
    assert np.allclose(r, ref, atol=1e-10, rtol=0) and abs(r[0] - 1.0) < 1e-12
    values = {i: v + (1e-13 if i % 2 else -1e-13) for i, v in enumerate(ref)}
    calls = []
    best = E.settle_largest(values, set(), lambda i: (calls.append(i), ref[i])[1])
    assert best == max(ref) and calls and set(calls) <= {i for i, v in enumerate(ref) if v >= max(ref) - 1e-8}
    assert E.settle_largest({0: None}, set(), lambda i: 0.0) is None


@pytest.mark.parametrize('interval', ['5min', '1h', '1W', '1M'])
def test_descriptive_rows_with_gaps_and_the_entry_grid(interval):
    """Evaluation series and siblings with gaps on both sides, the evaluation entry's grid with a cache, both engines:
    every stable value equals the frozen function within 1e-10, the engines agree, and the cache changes nothing."""
    rng = np.random.default_rng(15)
    n = 700
    k0 = R.period_index('2020-03-01', interval)
    evs, sibs = [], []
    for k in range(4):
        v = np.round(np.cumsum(rng.normal(0, 1, n)) + 3 * np.sin(np.arange(n) * 2 * np.pi / 12) + 100, 3)
        v[rng.random(n) < 0.15] = np.nan
        evs.append(_series(f'e{k}', None, R.period_start(k0 + int(rng.integers(0, 30)), interval), v, interval))
    for k in range(40):
        m = n + int(rng.integers(-200, 50))
        v = np.round(np.cumsum(rng.normal(0, 1 + k % 4, m)) + 50 + 10 * (k % 3), 3)
        v[rng.random(m) < [0.0, 0.05, 0.3, 0.6][k % 4]] = np.nan
        if k == 7:
            v[:] = 3.1                                                        # constant
        sibs.append(_series(f's{k}', None, R.period_start(k0 + int(rng.integers(-40, 40)), interval), v, interval))
    g = E.Group(sibs, name='grid_test')
    freq = E.frozen_freq(interval)
    grid = np.unique(np.concatenate([e['us'][np.isfinite(e['vals'])] for e in evs]))
    cache = E.DescCache()
    for e in evs:
        e2 = dict(e, grid_us=grid, grid_key='entry')
        evd = E.as_dict(e)
        ref = [F.similarity_descriptive(evd, E.as_dict(s), freq, 'extensive') for s in sibs]
        got = {}
        for engine in ENGINES:
            for c in (None, cache):
                r, u = E.descriptive_rows(e2 if c is not None else e, g, np.arange(g.n), freq, 'extensive', cache=c, engine=engine)
                got[(engine, c is None)] = (r, u)
                for j, x in enumerate(ref):
                    if x is None:
                        assert np.isnan(r[j])
                    else:
                        assert np.isfinite(r[j]) and (u[j] or abs(r[j] - x) < 1e-10), (engine, j, r[j], x)
                assert u[7] or np.isnan(r[7])
        first = next(iter(got.values()))
        for r, u in got.values():
            assert np.array_equal(np.isnan(r), np.isnan(first[0]))
            ok = ~np.isnan(r) & ~u & ~first[1]
            assert np.allclose(r[ok], first[0][ok], atol=1e-10, rtol=0)
    assert len(cache.items) == 1 and E.DescCache(limit=0).get('k', lambda: (1, np.zeros(3)))[0] == 1
