"""Tests of amendment B on fictitious series (no file of the project is read but the scripts). Without comparisons by
position, members() with a boolean array of trained copies, the batch skip of _find_diverging() and classify_source() give
exactly what the versions of amendment A give (kept in evidence/prevalence_v01/rules_v01/as_amended_a/), with short and long
series, incomplete and complete lists, trained copies and identical copies. With comparisons by position, the results equal
the frozen classify() on every copy as given to the frozen functions (2.4), where amendment A could differ in the sibling
flag of the sensitivity analysis and the verification of section 7, item 5, stopped the run.)"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_run_v01 as RUN  # noqa: E402
import test_prevalence_run_v01 as T  # noqa: E402

AS_A = HERE.parent / 'evidence/prevalence_v01/rules_v01/as_amended_a'


def _load(name, path, engine=None):
    saved = sys.modules.get('prevalence_engine_v01')
    if engine is not None:
        sys.modules['prevalence_engine_v01'] = engine
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.modules['prevalence_engine_v01'] = saved
    return mod


EA = _load('prevalence_engine_amended_a', AS_A / 'prevalence_engine_v01.py')
RA = _load('prevalence_run_amended_a', AS_A / 'prevalence_run_v01.py', engine=EA)


@pytest.mark.parametrize('seed', range(40))
def test_members_with_an_array_equal_amendment_a(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 80))
    state = rng.choice([0, 1, 2], n, p=[0.05, 0.25, 0.7]).astype(np.int8)
    how = rng.integers(0, 6, n).astype(np.int8)
    div = rng.choice([-1, 0, 1], n).astype(np.int8)
    tr = rng.random(n) < 0.3
    classes = [frozenset(c for c in 'XEF' if rng.random() < 0.5) or frozenset('E') for _ in range(n)]
    for complete in (False, True):
        for sens in (False, True):
            args = ((state, how, div), complete, sens, lambda r: classes[r])
            try:
                want = EA.members(*args, lambda r: bool(tr[r]))
            except EA.FreezeError if hasattr(EA, 'FreezeError') else Exception as e:
                with pytest.raises(type(e), match='50% flag'):
                    E.members(*args, tr)
                continue
            assert E.members(*args, tr) == want
            assert E.members(*args, lambda r: bool(tr[r])) == want


def _m4_like(seed, n_ev=12, n_copies=160, trained_share=0.2, placeholder=False):
    """Monthly series without usable identifiers, on a dated axis (or a placeholder axis): short ones (fewer than 128
    readings) and long ones, some copies identical to evaluation series, some trained."""
    rng = np.random.default_rng(seed)
    walk = lambda n: np.round(np.cumsum(rng.normal(0, 1, n)) + 500, 1)
    start = '1750-01-01' if placeholder else '1990-01-01'
    base = [walk(int(rng.choice([40, 60, 100, 130, 200, 320]))) for _ in range(n_ev)]
    evs = [T.ev_of(T.ser(('A3', i, 1), None, start, b, interval='1M', placeholder=placeholder), last=12) for i, b in enumerate(base)]
    copies = []
    for k in range(n_copies):
        if k < n_ev // 2:
            v = base[k].copy()
        else:
            v = walk(int(rng.choice([40, 60, 110, 140, 260, 400])))
        c = T.copy_of(T.ser(('M1', 'K1', k, 1), None, start, v, interval='1M', placeholder=placeholder), '全部')
        if rng.random() < trained_share:
            c['training'] = dict(coverage=None)
        copies.append(c)
    return evs, copies


def _models(complete):
    return {'M1': dict(sources=dict(S='present'), source_basis=dict(S='documented'), releases={}, series_listed=dict(S=True),
                       series_list_complete=dict(S=complete), distinct_entities={})}


@pytest.mark.parametrize('seed', range(6))
def test_find_diverging_equals_amendment_a(seed, tmp_path):
    evs, copies = _m4_like(seed)
    ga, offa = RA._groups(copies, tmp_path / 'a', 'g')
    gb, offb = RUN._groups(copies, tmp_path / 'b', 'g')
    for ev in evs:
        s = ev['series']
        hint = np.full(len(copies), np.nan)
        states, _ = RUN._states(s, copies, gb, offb, frozenset(), hint=hint)
        sa = tuple(x.copy() for x in states)
        sb = tuple(x.copy() for x in states)
        fa = RA._find_diverging(s, copies, ga, sa, frozenset(), hint.copy())
        fb = RUN._find_diverging(s, copies, gb, sb, frozenset(), hint.copy())
        assert fa == fb and all(np.array_equal(x, y) for x, y in zip(sa, sb))


@pytest.mark.parametrize('seed, complete', [(s, c) for s in range(4) for c in (False, True)])
def test_records_equal_amendment_a(seed, complete, tmp_path):
    evs, copies = _m4_like(100 + seed)
    w_evs, w_copies, w_models = T.world(seed % 2 + 1)
    for name, ev_list, cps, models in (('m4', evs, dict(M1=copies), _models(complete)), ('world', w_evs, w_copies, w_models)):
        want, done_a = RA.classify_source('S', ev_list, cps, models, {}, work=tmp_path / f'{name}_a')
        got, done_b = RUN.classify_source('S', ev_list, cps, models, {}, work=tmp_path / f'{name}_b')
        assert done_a and done_b and got == want


def test_cannot_diverge_is_the_bound_of_scan(tmp_path):
    evs, copies = _m4_like(7, n_ev=4, n_copies=40)
    groups, _ = RUN._groups(copies, tmp_path, 'g')
    for ev in evs:
        s = ev['series']
        for g, idx in groups:
            m = RUN.mode_of(s, g.series[0])
            small = RUN._cannot_diverge(s, g, m)
            st, hw, dv = E.pair_states(s, g, m, frozenset(), need_diverge=np.ones(g.n, bool))
            assert not (dv[small] == 1).any() and (dv[small & (st != 0)] == 0).all()
            if s['nvalid'] < 128:
                assert small.all()


def _mixed(seed, complete):
    """A dated daily evaluation series of a source whose copies are on a placeholder axis (compared by position, not
    aligned) and on dated axes (one diverging copy among them): the case that stopped the first run."""
    rng = np.random.default_rng(seed)
    walk = lambda n: np.round(np.cumsum(rng.normal(0, 1, n)) + 20, 1)
    t0 = '2015-01-01'
    evs = [T.ev_of(T.ser(('A7', i, 1), None, t0, walk(400)), last=30) for i in range(3)]
    copies = [T.copy_of(T.ser(('M1', 'K8', k, 1), None, '1750-01-01', walk(int(rng.choice([150, 300]))), placeholder=True), '全部')
              for k in range(40)]
    copies += [T.copy_of(T.ser(('M1', 'K9', k, 1), None, t0, walk(400)), '全部') for k in range(6)]
    copies.append(T.copy_of(T.ser(('M1', 'K9', 6, 1), None, t0, evs[0]['series']['vals'].copy()), '全部'))
    return evs, copies, _models(complete)


def _frozen_on_every_copy(ev, copies, ms, sens, tmp_path):
    groups, off = RUN._groups(copies, tmp_path / 'f', 'g')
    s = ev['series']
    _, modes = RUN._states(s, copies, groups, off, frozenset())
    d = RUN._corpus_dicts(s, copies, list(range(len(copies))), modes)
    evd = E.ev_dict(s, ev['windows'], ev['release'])
    return F.classify(evd, dict(ms, series=[d[r] for r in range(len(copies))]), divergence_as_different=sens)


@pytest.mark.parametrize('seed, complete', [(s, c) for s in range(3) for c in (False, True)])
def test_positions_equal_the_frozen_classify_on_every_copy(seed, complete, tmp_path):
    evs, copies, models = _mixed(seed, complete)
    recs, done = RUN.classify_source('S', evs, dict(M1=copies), models, {}, work=tmp_path / 'b',
                                     verify_keys=frozenset(f"M1|{'|'.join(map(str, ev['series']['key']))}" for ev in evs))
    assert done
    ms = E.restrict_model(models['M1'], 'S')
    for ev in evs:
        rec = recs[f"M1|{'|'.join(map(str, ev['series']['key']))}"]
        assert rec['verified'] == 'every copy'
        for sens in (False, True):
            assert rec['sensitivity' if sens else 'main'] == _frozen_on_every_copy(ev, copies, ms, sens, tmp_path / str(sens))


def test_amendment_a_failed_the_verification_on_positions(tmp_path):
    evs, copies, models = _mixed(0, False)
    keys = frozenset(f"M1|{'|'.join(map(str, ev['series']['key']))}" for ev in evs)
    with pytest.raises(ValueError, match='Reduced and frozen classify differ'):
        RA.classify_source('S', evs, dict(M1=copies), models, {}, work=tmp_path / 'a', verify_keys=keys)
    recs, done = RUN.classify_source('S', evs, dict(M1=copies), models, {}, work=tmp_path / 'b', verify_keys=keys)
    assert done and all(r['verified'] == 'every copy' for r in recs.values())


def test_positions_never_reach_the_flag(tmp_path):
    evs, copies = _m4_like(3, placeholder=True)
    groups, _ = RUN._groups(copies, tmp_path, 'g')
    for ev in evs:
        for g, idx in groups:
            st, hw, dv = E.pair_states(ev['series'], g, 'positions', frozenset(), need_diverge=np.ones(g.n, bool))
            assert (dv == 0).all() and not (hw == 4).any()
