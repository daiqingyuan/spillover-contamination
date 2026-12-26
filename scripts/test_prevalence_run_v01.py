"""Tests of scripts/prevalence_run_v01.py on fictitious series (no file is read)."""

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C  # noqa: E402
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_inputs_v01 as I  # noqa: E402
import prevalence_run_v01 as RUN  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402


def ser(key, item, start, vals, interval='1D', placeholder=False, source='S'):
    k0 = R.period_index(start, interval)
    idx = k0 + np.arange(len(vals), dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    pr = R.published_precision(vals, 'float64')
    v = np.isfinite(vals)
    return dict(key=key, source=source, item=item, interval=interval, placeholder=placeholder,
                us=E.period_start_us(idx, interval), vals=vals, idx=idx, on_grid=True, p=pr['p'] if pr else None,
                nvalid=int(v.sum()), distinct=int(np.unique(vals[v]).size), first_idx=int(idx[0]))


def ev_of(s, bench='GIFT-Eval', last=30, vc='other'):
    ts = E.from_us(s['us'])
    return dict(series=s, windows=[(ts[-last], ts[-1])], entry=s['key'][0], benchmark=bench, row=s['key'][1],
                variable=s['key'][2], name='1', tasks=None, source=s['source'], release=None, variable_class=vc)


def copy_of(s, scope, bench='', other=False, complete=True, twin=None):
    return dict(s, complete=complete, coverage=None, training=None, twin=twin, scope=scope, benchmark=bench, other=other)


def ident(site, var, iv):
    return C.identifier(site, var, iv, '原值')


def world(seed):
    rng = np.random.default_rng(seed)
    walk = lambda n: np.round(np.cumsum(rng.normal(0, 1, n)) + 50, 1)
    t0 = datetime(2018, 1, 1)
    base = [walk(400) for _ in range(6)]
    evs = [ev_of(ser(('A1', i, 1), ident(f's{i}', 'v', '1D') if i < 4 else None, t0, b)) for i, b in enumerate(base)]
    hourly = np.repeat(base[0], 24) + 0.0
    evs.append(ev_of(ser(('A2', 0, 1), ident('s0', 'v', '1h'), t0, hourly[:2400], interval='1h'), last=48))
    ph = ev_of(ser(('A3', 0, 1), None, '1750-01-01', base[5], placeholder=True))
    evs.append(ph)
    c1 = [copy_of(ser(('M1', 'K1', i, 1), ident(f's{i}', 'v', '1D') if i < 4 else None, t0, b), '去掉测试部分', 'GIFT-Eval', True)
          for i, b in enumerate(base[:5])]
    c1.append(copy_of(ser(('M1', 'K2', 0, 1), ident('s0', 'v', '1h'), t0, hourly[:2400], interval='1h'), '去掉测试部分', 'GIFT-Eval', True))
    c1.append(copy_of(ser(('M1', 'K3', 0, 1), None, '1995-03-01', base[5]), '去掉测试部分', 'GIFT-Eval', True))
    c1.append(copy_of(ser(('M1', 'K4', 0, 1), ident('z', 'v', '1D'), t0, walk(400)), '全部'))
    c2 = [copy_of(ser(('M2', 'A1', i, 1), e['series']['item'], t0, base[i]), '测试窗口之前', 'GIFT-Eval', twin=('A1', i, 1))
          for i, e in enumerate(evs[:6])]
    c2.append(copy_of(ser(('M2', 'K9', 0, 1), ident('k9', 'v', '1D'), t0, walk(300)), '部分（未说明哪部分）', complete=False))
    models = {}
    for m, status, complete in (('M1', 'present', False), ('M2', 'present', True), ('M3', 'absent', False)):
        models[m] = dict(sources=dict(S=status), source_basis=dict(S='documented'), releases={},
                         series_listed=dict(S=status == 'present'), series_list_complete=dict(S=complete),
                         distinct_entities={})
    return evs, dict(M1=c1, M2=c2), models


@pytest.mark.parametrize('seed', [1, 2])
def test_scopes_and_classification(seed):
    evs, copies, models = world(seed)
    twins = {e['series']['key']: e for e in evs}
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    keys = frozenset(f"{m}|{'|'.join(map(str, e['series']['key']))}" for m in models for e in evs)
    rec, fin = RUN.classify_source('S', evs, copies, models, {}, verify_keys=keys)
    assert fin and len(rec) == len(evs) * 3 and all(r['verified'] for r in rec.values())
    cat = {k: r['main']['category'] for k, r in rec.items()}
    # M1: test windows removed for identified series (by identifier, by value, by position) and at the other frequency
    assert cat['M1|A1|0|1'] == 'T'                         # incomplete list: an unlisted copy may cover the window
    for k in ('M1|A1|0|1', 'M1|A1|1|1', 'M1|A1|4|1', 'M1|A2|0|1', 'M1|A3|0|1'):
        assert 'X' in rec[k]['main']['possible']           # incomplete list: an unlisted copy may cover the window
        assert rec[k]['main']['observed'] == 'E'
    assert cat['M1|A1|5|1'] == 'I'                          # no identifier, no identical copy: undetermined
    # M2: before the window, complete list; K9 (no own data) cannot be this series where identifiers differ, but may be
    # any series without an identifier
    for i in range(4):
        assert cat[f'M2|A1|{i}|1'] == 'E'
    for i in (4, 5):
        assert cat[f'M2|A1|{i}|1'] == 'T' and rec[f'M2|A1|{i}|1']['main']['observed'] == 'E'
    assert all(cat[f'M3|{k}'] == 'N' for k in ('A1|0|1', 'A2|0|1', 'A3|0|1'))


def test_other_frequency_span_removed():
    evs, copies, models = world(3)
    twins = {e['series']['key']: e for e in evs}
    RUN.apply_scopes(copies['M1'], evs, twins)
    daily_copy = copies['M1'][0]
    hourly_ev = evs[6]
    a, b = hourly_ev['windows'][0]
    day_a = int(E.to_us([datetime(a.year, a.month, a.day)])[0])
    k = (day_a - int(daily_copy['us'][0])) // E.DAY_US
    removed = set(np.flatnonzero(~np.isfinite(daily_copy['vals'])).tolist())
    assert removed == {k, k + 1} | set(range(370, 400))     # the two days of the hourly window and its own window


def test_similarity_record():
    evs, copies, models = world(4)
    ev = evs[3]
    sibs = [i for i, c in enumerate(copies['M1']) if c['item'] and c['item'] != ev['series']['item']]
    out = RUN.similarity(ev, copies['M1'], sibs)
    daily = [copies['M1'][i] for i in sibs if copies['M1'][i]['interval'] == '1D']
    ref = F.sibling_similarity(dict(windows=ev['windows'], values=E.as_dict(ev['series'])),
                               [dict(values=E.as_dict(c)) for c in daily], 'other')
    assert out['r'] == ref['r'] and out['siblings'] == len(sibs) and out['computed'] == ref['computed']


def _same_copies(a, b):
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x['vals']), np.asarray(y['vals']), equal_nan=True)
        assert (x['nvalid'], x['distinct'], x['complete'], x.get('scoped')) == (y['nvalid'], y['distinct'], y['complete'], y.get('scoped'))
        assert E.valid_bounds(x) == E.valid_bounds(y)


def test_scopes_kept_restored_and_resumed(tmp_path):
    evs, copies, models = world(5)
    ref = RUN.apply_scopes(copies['M1'], evs, {e['series']['key']: e for e in evs})
    evs2, copies2, _ = world(5)
    twins2 = {e['series']['key']: e for e in evs2}
    with pytest.raises(I.Pending):                                          # stopped before the first identification
        RUN.apply_scopes(copies2['M1'], evs2, twins2, state=tmp_path / 'a', deadline=time.time() - 1)
    assert RUN.apply_scopes(copies2['M1'], evs2, twins2, state=tmp_path / 'a') == ref
    _same_copies(copies2['M1'], copies['M1'])
    lines = (tmp_path / 'a' / 'identify.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(lines) > 2
    (tmp_path / 'b').mkdir()
    (tmp_path / 'b' / 'identify.jsonl').write_text(lines[0] + '\n' + lines[1][:7], encoding='utf-8')   # cut while writing
    evs3, copies3, _ = world(5)
    twins3 = {e['series']['key']: e for e in evs3}
    assert RUN.apply_scopes(copies3['M1'], evs3, twins3, state=tmp_path / 'b') == ref
    _same_copies(copies3['M1'], copies['M1'])
    evs4, copies4, _ = world(5)
    assert RUN.apply_scopes(copies4['M1'], evs4, {e['series']['key']: e for e in evs4}, state=tmp_path / 'b',
                            deadline=time.time() - 1) == ref                 # restored: nothing computed
    _same_copies(copies4['M1'], copies['M1'])
    assert any(isinstance(c['vals'], np.memmap) for c in copies4['M1'])


def test_partial_scope_has_no_own_data():
    evs, copies, models = world(6)
    k9 = copies['M2'][-1]
    assert k9['scope'] == '部分（未说明哪部分）' and k9['nvalid'] > 0
    RUN.apply_scopes(copies['M2'], evs, {e['series']['key']: e for e in evs})
    assert k9['nvalid'] == 0 and k9['complete'] is False and not np.isfinite(k9['vals']).any()


def _extra_copies(seed, t0):
    """Copies without identifier (undetermined against every evaluation series) with every kind of coverage."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(24):
        start = t0 + timedelta(days=int(rng.choice([0, 30, 200, 371, 385, 400])))
        n = int(rng.choice([5, 40, 150]))
        v = np.round(rng.normal(0, 1, n), 1)
        if k % 6 == 5:
            v[:] = np.nan
        out.append(copy_of(ser(('M2', 'KX', k, 1), None, start, v), '全部', complete=bool(k % 2)))
    return out


@pytest.mark.parametrize('seed', [7, 8])
def test_class_lookup_matches_frozen_copy_classes(seed):
    evs, copies, models = world(seed)
    RUN.apply_scopes(copies['M2'], evs, {e['series']['key']: e for e in evs})
    cl = copies['M2'] + _extra_copies(seed, datetime(2018, 1, 1))
    groups, off = RUN._groups(cl, None, 't')
    checked = 0
    for ev in evs:
        s = ev['series']
        states, modes = RUN._states(s, cl, groups, off, frozenset(), need_mask=None)
        wins = F.target_windows(E.ev_dict(s, ev['windows']))
        cache = {}

        def dicts_for(rows):
            cache.update(RUN._corpus_dicts(s, cl, [r for r in rows if r not in cache], modes))
            return cache
        possible = RUN._class_lookup(cl, groups, modes, wins, states, dicts_for)
        for r in np.flatnonzero((states[0] == 2) & (states[1] != 2)):
            assert possible(r) == F.copy_classes(RUN._corpus_dicts(s, cl, [r], modes)[r], wins)['possible']
            checked += 1
    assert checked > 100


@pytest.mark.parametrize('seed', [11, 12, 13])
def test_verification_with_sampled_copies(seed, monkeypatch):
    evs, copies, models = world(seed)
    twins = {e['series']['key']: e for e in evs}
    copies['M2'] += _extra_copies(seed, datetime(2018, 1, 1))
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    monkeypatch.setattr(RUN, 'VERIFY_FULL_VALUES', 0)
    for extra in (1, 3, 10 ** 6):                                           # lists between the reduced and the full one
        monkeypatch.setattr(RUN, 'VERIFY_EXTRA_MAX', extra)
        keys = frozenset(f"{m}|{'|'.join(map(str, e['series']['key']))}" for m in models for e in evs)
        rec, fin = RUN.classify_source('S', evs, copies, models, {}, verify_keys=keys)
        assert fin and all(r['verified'] for r in rec.values())
        assert any(str(r['verified']).startswith('reduced list') for r in rec.values())


def test_records_resumed_and_written(tmp_path):
    evs, copies, models = world(10)
    twins = {e['series']['key']: e for e in evs}
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    full, fin = RUN.classify_source('S', evs, copies, models, {})
    keys = sorted(full)
    done = {k: full[k] for k in keys[::2]}
    got = []
    rec, fin = RUN.classify_source('S', evs, copies, models, {}, done=done, sink=lambda k, r: got.append(k))
    assert fin and sorted(got) == sorted(set(keys) - set(done)) and rec == full
    stopped, fin = RUN.classify_source('S', evs, copies, models, {}, deadline=time.time() - 1)
    assert not fin and not stopped
    p = tmp_path / 'S.jsonl'
    p.write_text(''.join(json.dumps(dict(key=k, **full[k]), default=RUN._jsonable) + '\n' for k in keys), encoding='utf-8')
    assert [r['key'] for r in RUN._read_jsonl(p)] == keys


def test_jsonl_cut_line_removed(tmp_path):
    p = tmp_path / 'x.jsonl'
    p.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a": 3')
    assert RUN._read_jsonl(p) == [{'a': 1}, {'a': 2}] and p.read_bytes() == b'{"a": 1}\n{"a": 2}\n'
    p.write_bytes(b'{"a": 1}\n{"a": 2}')
    assert RUN._read_jsonl(p) == [{'a': 1}] and p.read_bytes() == b'{"a": 1}\n'


def test_similarity_with_kept_vectors():
    evs, copies, models = world(4)
    ev = evs[3]
    sibs = [i for i, c in enumerate(copies['M1']) if c['item'] and c['item'] != ev['series']['item']]
    cache = {}
    assert RUN.similarity(ev, copies['M1'], sibs, cache) == RUN.similarity(ev, copies['M1'], sibs) and cache


def test_keys_only_when_resumed():
    evs, copies, models = world(12)
    twins = {e['series']['key']: e for e in evs}
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    full, _ = RUN.classify_source('S', evs, copies, models, {})
    keys = sorted(full)
    got = {}
    rec, fin = RUN.classify_source('S', evs, copies, models, {}, done=set(keys[:5]), sink=got.__setitem__, keep=False)
    assert fin and set(rec) == set(keys) and all(v is None for v in rec.values())
    assert got == {k: full[k] for k in keys[5:]}


def test_run_one_writes_records_resumes_and_empties_its_files(tmp_path, monkeypatch):
    evs, copies, models = world(13)
    twins = {e['series']['key']: e for e in evs}
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    ref, _ = RUN.classify_source('S', evs, copies, models, {})
    ref = {k: json.loads(json.dumps(v, default=RUN._jsonable)) for k, v in ref.items()}
    monkeypatch.setattr(E, 'DENSE_LIMIT', 10)                              # memory-mapped layouts in the work directory
    monkeypatch.setattr(E, 'LAYOUT_FILES', set())
    monkeypatch.setattr(RUN, '_ready', lambda: None)
    monkeypatch.setattr(RUN, 'load_context', lambda wb, cache: dict(models=models))

    def prepare(ctx, source, work=None, deadline=None, state=None, scopes=True):
        e, c, _ = world(13)
        tw = {x['series']['key']: x for x in e}
        notes = []
        for m in ('M1', 'M2'):
            notes += RUN.apply_scopes(c[m], e, tw, state=state / m, work=work / 'groups', deadline=deadline)
        return e, c, dict(dropped={}, notes=notes, entries=['A1'])
    monkeypatch.setattr(RUN, 'prepare_source', prepare)
    out, work = tmp_path / 'out', tmp_path / 'work'
    assert RUN.run_one('wb', out, 'S', 0, work) == RUN.PENDING             # no time: stopped before any identification
    keys = sorted(ref)
    (out / 'sources').mkdir(parents=True, exist_ok=True)
    (out / 'sources' / 'S.jsonl').write_text(''.join(json.dumps(dict(key=k, **ref[k])) + '\n' for k in keys[:5])
                                             + '{"key": "cut', encoding='utf-8')
    assert RUN.run_one('wb', out, 'S', 100, work) == 0
    lines = RUN._read_jsonl(out / 'sources' / 'S.jsonl')
    assert sorted(r['key'] for r in lines) == keys and [r['key'] for r in lines[:5]] == keys[:5]
    for r in lines:
        rec = {k: v for k, v in r.items() if k != 'key'}
        assert {k: rec[k] for k in ('main', 'sensitivity', 'similarity')} == {k: ref[r['key']][k] for k in ('main', 'sensitivity', 'similarity')}
    done = json.loads((out / 'sources' / 'S.done').read_text(encoding='utf-8'))
    assert done['records'] == len(keys)
    layouts = list((work / 'groups').glob('*.npy'))
    assert layouts and all(f.stat().st_size == 0 for f in layouts)          # emptied once the source is finished
    assert all(f.stat().st_size == 0 for f in (work / 'scopes' / 'S').rglob('*') if f.is_file())


def test_run_goes_source_by_source(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, '_ready', lambda: None)
    monkeypatch.setattr(I, 'consensus_models', lambda: ([{'来源键': 'A; B'}, {'来源键': 'C'}], {}))
    seen, pending = [], {'B'}

    def sub(args, timeout):
        source = args[3]
        seen.append(source)
        if source in pending:
            return RUN.PENDING
        (tmp_path / 'sources').mkdir(exist_ok=True)
        (tmp_path / 'sources' / f'{source}.done').write_text('{}', encoding='utf-8')
        return 0
    monkeypatch.setattr(RUN, '_subprocess', sub)
    assert RUN.run('wb', tmp_path, 1000) is False and seen == ['A', 'B']
    pending.clear()
    assert RUN.run('wb', tmp_path, 1000) is True and seen == ['A', 'B', 'B', 'C', I.UNASSIGNED]
    monkeypatch.setattr(RUN, '_subprocess', lambda args, timeout: 1)
    (tmp_path / 'sources' / 'C.done').unlink()
    with pytest.raises(ValueError, match='failed for C'):
        RUN.run('wb', tmp_path, 1000)


# ---------------------------------------------------------------- amendment A: the similarity of every evaluation series with siblings

def _sim_world(seed, ev_interval='1h'):
    rng = np.random.default_rng(seed)
    t0 = datetime(2019, 3, 4)
    days = 300
    daily = np.cumsum(rng.normal(0, 1, days + 80)) + 60
    per = {'1h': 24, '15min': 96}[ev_interval]
    fine = np.repeat(daily[:days], per) + rng.normal(0, 0.3, days * per)
    ev = ev_of(ser(('A9', 0, 1), ident('e', 'v', ev_interval), t0, np.round(fine, 2), interval=ev_interval), last=48)
    copies = []
    for k in range(6):                                    # daily siblings, some with gaps
        v = np.round(daily + rng.normal(0, 0.5 + k, daily.size), 2)
        v[rng.random(v.size) < 0.1 * (k % 3)] = np.nan
        copies.append(copy_of(ser(('M1', 'K1', k, 1), ident(f'd{k}', 'v', '1D'), t0 - timedelta(days=int(rng.integers(0, 40))), v), '全部'))
    v = np.round(fine + rng.normal(0, 2, fine.size), 2)
    v[rng.random(v.size) < 0.2] = np.nan
    copies.append(copy_of(ser(('M1', 'K2', 0, 1), ident('h', 'v', ev_interval), t0, v, interval=ev_interval), '全部'))
    q = np.round(np.repeat(daily[:days], 96) + rng.normal(0, 1, days * 96), 2)
    copies.append(copy_of(ser(('M1', 'K3', 0, 1), ident('q', 'v', '15min'), t0, q, interval='15min'), '全部'))
    copies.append(copy_of(ser(('M1', 'K4', 0, 1), ident('p', 'v', '1D'), '1750-01-01', daily, placeholder=True), '全部'))
    copies.append(copy_of(ser(('M1', 'K5', 0, 1), ident('s', 'v', '1D'), t0, daily[:60]), '全部'))      # too short
    copies.append(copy_of(ser(('M1', 'K6', 0, 1), ident('c', 'v', '1D'), t0, np.full(200, 4.2)), '全部'))  # constant
    return ev, copies


def _brute(ev, copies, sibs, freq, vc):
    evd = E.as_dict(ev['series'])
    vals = [F.similarity_descriptive(evd, E.as_dict(copies[i]), freq, vc) for i in sibs if not copies[i]['placeholder']]
    ok = [v for v in vals if v is not None]
    return (max(ok) if ok else None), len(ok)


@pytest.mark.parametrize('seed,interval', [(21, '1h'), (22, '1h'), (23, '15min')])
@pytest.mark.parametrize('engine', ['c', 'numpy'])
def test_descriptive_similarity_equals_the_frozen_maximum(seed, interval, engine, monkeypatch):
    if engine == 'c' and E.desc_engine() != 'c':
        pytest.skip('no C compiler')
    monkeypatch.setattr(E, 'desc_engine', lambda: engine)
    ev, copies = _sim_world(seed, interval)
    sibs = list(range(len(copies)))
    groups, off = RUN._groups(copies, None, 'T')
    RUN._attach_grids([ev])
    shared = dict(cache=E.DescCache(), reuse={})
    ctx = RUN._model_context(copies, groups, shared)
    out = RUN.similarity(ev, copies, sibs, {}, groups, ctx)
    best, computed = _brute(ev, copies, sibs, E.frozen_freq(interval), 'other')
    assert out['kind'] == 'descriptive' and out['freq'] == E.frozen_freq(interval)
    assert out['r'] == best and out['computed'] == computed and out['siblings'] == len(sibs)
    assert out['siblings_partial'] == (0 < computed < len(sibs))
    again = RUN.similarity(ev, copies, sibs, {}, groups, RUN._model_context(copies, groups, shared))
    assert again == out and len(shared['reuse']) == 1                     # the same content in another model: reused
    assert RUN.similarity(ev, copies, sibs, {}, groups) == out             # without a context or a grid


def test_not_computable_and_daily_records():
    ev, copies = _sim_world(24)
    ph = dict(ev, series=dict(ev['series'], placeholder=True))
    assert RUN.similarity(ph, copies, [0, 1], {}) == dict(kind='not computable', reason='placeholder axis', siblings=2)
    assert RUN.similarity(dict(ev, variable_class=None), copies, [0], {})['reason'] == 'variable class'
    assert RUN.similarity(ev, copies, [], {}) is None
    evs, cs, models = world(4)
    d = evs[3]
    sibs = [i for i, c in enumerate(cs['M1']) if c['item'] and c['item'] != d['series']['item']]
    out = RUN.similarity(d, cs['M1'], sibs, {}, *RUN._groups(cs['M1'], None, 'T')[:1])
    assert out['kind'] == 'daily' and out['siblings'] == len(sibs)


def test_records_hold_the_similarity_of_every_category():
    evs, copies, models = world(6)
    twins = {e['series']['key']: e for e in evs}
    for m in ('M1', 'M2'):
        RUN.apply_scopes(copies[m], evs, twins)
    rec, fin = RUN.classify_source('S', evs, copies, models, {})
    with_sim = {k: r for k, r in rec.items() if r['similarity'] is not None}
    cats = {r['main']['category'] for r in with_sim.values()}
    assert fin and with_sim and cats - {'S'}                                # not only S
    assert all(r['similarity']['kind'] in ('daily', 'descriptive', 'not computable') for r in with_sim.values())
    assert any(r['similarity']['kind'] == 'descriptive' for r in with_sim.values())   # the hourly series


def test_settle_largest_on_arrays():
    ids = np.array([10, 11, 12, 13])
    approx = np.array([0.5, 0.9 + 4e-10, np.nan, 0.9 - 4e-10])
    exact_vals = {10: 0.5, 11: 0.89, 12: None, 13: 0.9}
    calls = []
    best, n = RUN.settle_largest(ids, approx, np.zeros(4, bool), lambda i: (calls.append(i), exact_vals[i])[1])
    assert best == 0.9 and n == 3 and sorted(calls) == [11, 13]
    assert RUN.settle_largest(ids[:1], np.array([np.nan]), np.zeros(1, bool), lambda i: 0.0) == (None, 0)
    best, n = RUN.settle_largest(ids[:2], np.array([0.3, 0.3]), np.array([True, False]), lambda i: None)
    assert best == 0.3 and n == 1
