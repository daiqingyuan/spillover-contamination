"""Tests of scripts/prevalence_classify_v01.py on fictitious lists only (no corpus or benchmark list is opened): every
category with planted answers; identity in three states, identity conflicts and the divergence flag; valid readings and the
symmetry of value matching; every record of a copy counted, continuous records on their step grid, contradictions refused;
possible classes with incomplete lists, series of undetermined identity and category I; training records per copy; evidence
levels; strict types of the coding; the sibling flag and its denominators; bounds and dataset weighting; the projection
with its denominators, signs and missing siblings; the frozen daily similarity at the origin of the earliest window
(checked against the frozen analyses' own functions); the descriptive similarity; the counterexamples of the reviews of
drafts v03, v04 and v05."""
import copy
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_classify_v01 as V

WINDOWS = [('2021-06-01', '2021-06-14'), ('2021-08-01', '2021-08-14')]       # two discontinuous test windows
PARSED = [(V._parse(s), V._parse(e)) for s, e in WINDOWS]


def days(start, n):
    d0 = date.fromisoformat(start)
    return [(d0 + timedelta(days=i)).isoformat() for i in range(n)]


def series(start, n, seed, scale=10.0, level=100.0):
    rng = np.random.default_rng(seed)
    return dict(zip(days(start, n), np.round(level + scale * rng.normal(size=n).cumsum(), 2)))


def tail(spec, n=200):
    return dict(list(series(*spec).items())[-n:])


def ev_of(source, item, **kw):
    return dict(dict(source=source, item=item, windows=WINDOWS, values=None, precision=0.01), **kw)


def pts(ts, complete):
    return dict(kind='points', timestamps=list(ts), complete=complete)


def cont(s, e, complete, step='D'):
    return dict(kind='continuous', start=s, end=e, complete=complete, step=step)


def rng_(s, e):
    return dict(kind='range', start=s, end=e)


def fifteen_and_sixteen():
    """Two series that agree everywhere within half of the coarser precision 1.0: b holds 15 distinct values; a holds 13.5
    where b holds 13 twice, and 13.5 rounds to 14, a sixteenth value."""
    t = days('2020-01-01', 130)
    b = dict(zip(t, [float(i % 15) if i % 15 < 14 else 15.0 for i in range(130)]))
    a = dict(b)
    for s in [s for s in t if b[s] == 13.0][:2]:
        a[s] = 13.5
    return a, b


def one_source(copies, complete=True, **extra):
    return dict(dict(sources={'Src': 'present'}, series_listed={'Src': True}, series_list_complete={'Src': complete},
                     series=[dict(dict(source='Src', precision=1.0), **c) for c in copies]), **extra)


def src_ev(windows=WINDOWS, **kw):
    return dict(dict(source='Src', item='a', windows=windows, values=None, precision=1.0), **kw)


def test_identifiers_are_normalised():
    assert V.normalise('Electricity–Load (UCI) ') == V.normalise('electricity load uci') == 'electricityloaduci'
    assert V.normalise('ＭＴ_001') == 'mt001'
    assert V.normalise('站点甲') == '站点甲' and V.normalise('站点甲') != V.normalise('站点乙')     # every script is kept
    assert V.normalise('Straße') == V.normalise('STRASSE') == 'strasse'
    assert V.normalise(' —(?)— ') == '' and not V.usable(' —(?)— ') and not V.usable(None) and V.usable('站点甲')
    with pytest.raises(RuntimeError):
        V.normalise(17)


def test_identity_by_values():
    a = series('2020-01-01', 200, 1)
    assert V.same_by_values(a, dict(a), 0.01, 0.01)[0]
    coarse = {t: round(v, 1) for t, v in a.items()}                      # another release published at 0.1
    assert V.same_by_values(a, coarse, 0.01, 0.1)[0] and V.same_by_values(coarse, a, 0.1, 0.01)[0]
    flat = {t: 5.0 for t in a}
    assert not V.same_by_values(flat, dict(flat), 0.01, 0.01)[0]       # fewer than 16 distinct values
    short = dict(list(a.items())[:127])
    assert not V.same_by_values(short, dict(short), 0.01, 0.01)[0]     # fewer than 128 common timestamps
    edited = dict(a)
    for t in list(a)[:3]:
        edited[t] += 7.0
    ok, diag = V.same_by_values(a, edited, 0.01, 0.01)
    assert not ok and diag['equal_share'] == pytest.approx(197 / 200)    # 98.5% < 99%
    assert V.same_by_values(a, {date.fromisoformat(t): v for t, v in a.items()}, 0.01, 0.01)[0]   # parsed timestamps


def test_only_valid_readings_count():
    a = series('2020-01-01', 128, 4)
    holes = {t: (v if i < 32 else float('nan')) for i, (t, v) in enumerate(a.items())}
    ok, d = V.same_by_values(a, holes, 0.01, 0.01)
    assert not ok and (d['common'], d['common_listed'], d['equal_share']) == (32, 128, 1.0)
    assert V.identity(dict(item='', values=a, precision=0.01), dict(item='', values=holes, precision=0.01)) == ('undetermined', None)
    odd = dict(a)
    for t, bad in zip(list(a)[:4], (None, float('inf'), True, 'n/a')):
        odd[t] = bad
    assert V.same_by_values(a, odd, 0.01, 0.01)[1]['common'] == 124
    assert V.copy_records(dict(item='m1', values=holes, precision=0.01))[0][1]['timestamps'] == list(a)[:32]   # no reading, no date


def test_value_matching_is_symmetric():
    a, b = fifteen_and_sixteen()
    ab, ba = V.same_by_values(a, b, 0.5, 1.0), V.same_by_values(b, a, 1.0, 0.5)
    assert ab == ba and not ab[0] and ab[1]['distinct_equal_values'] == 15 and ab[1]['equal_share'] == 1.0
    rng = np.random.default_rng(8)
    for seed in range(5):
        x = series('2020-01-01', 160, seed)
        y = {t: v + rng.choice([-0.005, 0.0, 0.004]) for t, v in x.items()}
        assert V.same_by_values(x, y, 0.01, 0.01) == V.same_by_values(y, x, 0.01, 0.01)


def test_tolerance_does_not_grow_with_magnitude():
    """At 1e9 the agreement tolerance stays half the published precision (plus two units in the last place)."""
    big = series('2020-01-01', 200, 11, scale=1000.0, level=1e9)
    off = {t: v + 0.5 for t, v in big.items()}
    ok, diag = V.same_by_values(big, off, 0.01, 0.01)
    assert not ok and diag['equal_share'] == 0.0
    half = {t: v + 0.005 for t, v in big.items()}                          # exactly half the precision: agrees
    assert V.same_by_values(big, half, 0.01, 0.01)[0]
    over = {t: v + 0.0051 for t, v in big.items()}                         # just above half: disagrees everywhere
    assert V.same_by_values(big, over, 0.01, 0.01)[1]['equal_share'] == 0.0
    assert V.identity(dict(item='', values=big, precision=0.01), dict(item='', values=off, precision=0.01)) == ('undetermined', 'values_diverge')


def test_identity_has_three_states_and_conflicts():
    a = series('2020-01-01', 200, 1)
    other = series('2020-01-01', 200, 9)
    I = lambda x, y, vx=None, vy=None, distinct=frozenset(): V.identity(dict(item=x, values=vx, precision=0.01),
                                                                     dict(item=y, values=vy, precision=0.01), distinct)
    assert I('m1', 'M1') == ('same', 'identifier')
    assert I('站点甲', '站点甲') == ('same', 'identifier') and I('站点甲', '站点乙') == ('different', 'identifier')
    assert I('', '') == ('undetermined', None) and I(None, 'm1') == ('undetermined', None)
    assert I('—', '—') == ('undetermined', None)                           # unusable identifiers never match
    assert I('', 'corpus-17', a, dict(a)) == ('same', 'values') and I('m7', '', a, dict(a)) == ('same', 'values')
    assert I('m7', 'm2', a, dict(a)) == ('undetermined', 'conflict')       # two canonical entities, identical values
    assert I('m7', 'm2', a, dict(a), frozenset({frozenset({'m7', 'm2'})})) == ('different', 'confirmed_distinct')
    assert I('m1', 'm1', a, other) == ('same', 'identifier')               # equal identifiers decide
    assert I('', '', a, other) == ('undetermined', 'values_diverge')       # values alone never establish 'different'
    revised, distant = dict(a), dict(a)
    for t in list(a)[:20]:
        revised[t] += 7.0                                                  # 90% agree
    for t in list(a)[:120]:
        distant[t] += 7.0                                                  # 40% agree
    assert I('', '', a, revised) == ('undetermined', None) and I('', '', a, distant) == ('undetermined', 'values_diverge')
    assert I('m1', 'm2', a, revised) == ('different', 'identifier') and I('m1', 'm1', a, distant) == ('same', 'identifier')
    flat = {t: 5.0 for t in a}
    assert I('', '', flat, dict(flat)) == ('undetermined', None)          # a near-constant agreement decides nothing
    assert I('', 'm2', dict(list(a.items())[:100]), dict(a)) == ('undetermined', None)   # 100 common timestamps
    assert I('m1', 'm2', flat, dict(flat)) == ('different', 'identifier')


def fictitious_model():
    corpus = [
        dict(source='Utility A meters', item='m1', values=series('2021-03-01', 200, 2), precision=0.01),     # inside June 2021
        dict(source='Utility A meters', item='m2', values=series('2019-01-01', 300, 3), precision=0.01),     # strictly earlier
        dict(source='Utility A meters', item='m3', values=None, timestamps=None, precision=0.01),            # timing unknown
        dict(source='Utility A meters', item='m5', timestamps=days('2021-06-15', 47), precision=0.01),       # gap only
        dict(source='Utility A meters', item='m6', timestamps=days('2021-09-01', 60), precision=0.01),       # after all
        dict(source='Utility A meters', item='m8', timestamps=days('2021-01-01', 120) + days('2021-07-01', 10), precision=0.01),
        dict(source='Utility A meters', item='m10', coverage=rng_('2021-01-01', '2021-12-31'), precision=0.01),
        dict(source='Utility A meters', item='m11', coverage=cont('2021-01-01', '2021-12-31', True), precision=0.01),
        dict(source='Utility A meters', item='m12', coverage=rng_('2021-06-20', '2021-07-20'), precision=0.01),
        dict(source='Utility A meters', item='m13', coverage=rng_('2019-01-01', '2019-12-31'), precision=0.01),
        dict(source='Road B sensors', item='r9', timestamps=days('2018-01-01', 100), precision=1.0),
        dict(source='Lake G levels', item='g1', timestamps=days('2019-01-01', 100), precision=0.01),          # partial list
        dict(source='River K gauges', item='', timestamps=days('2019-01-01', 100), precision=0.01),          # not mappable
        dict(source='水文站 L', item='站点甲', timestamps=days('2019-01-01', 100), precision=0.01),
        dict(source='Grid M feeders', item='f1', timestamps=days('2019-01-01', 100), precision=0.01),
        dict(source='Grid M feeders', item='—', timestamps=days('2021-06-01', 5), precision=0.01),          # unusable, overlaps
        dict(source='Grid N feeders', item='n1', timestamps=days('2019-01-01', 100), precision=0.01),
        dict(source='Grid N feeders', item=None, timestamps=days('2018-01-01', 100), precision=0.01),       # unusable, earlier
        dict(source='Meter R', item='', values=series('2019-06-01', 400, 7), precision=0.01),               # corpus name only
        dict(source='Meter Q', item='q2', values=series('2019-01-01', 300, 3), precision=0.01),              # q9's values
    ]
    listed = ['Utility A meters', 'Road B sensors', 'Lake G levels', 'River K gauges', '水文站 L', 'Grid M feeders',
              'Grid N feeders', 'Meter R', 'Meter Q']
    return dict(
        sources=dict({k: 'present' for k in listed}, **{'Weather C': 'absent', 'Shop D sales': 'present',
                                                         'Port H cargo': 'present', 'Mystery E': 'undetermined'}),
        source_basis={'Utility A meters': 'documented', 'Road B sensors': 'metadata', 'Weather C': 'documented',
                      'Shop D sales': 'documented', 'Port H cargo': 'metadata', 'Lake G levels': 'documented'},
        releases={'Shop D sales': ['2019 release']},
        series_listed={k: True for k in listed},
        series_list_complete={k: k != 'Lake G levels' for k in listed},
        series=corpus)


@pytest.mark.parametrize('source, item, extra, expected', [
    # (category, identity, evidence level, sibling flag)
    ('Utility A meters', 'm1', {}, ('X', 'identifier', 'series', 'yes')),
    ('Utility A Meters', 'M2', {}, ('E', 'identifier', 'series', 'yes')),
    ('Utility A meters', 'm3', {}, ('T', 'identifier', 'series', 'yes')),
    ('Utility A meters', 'm5', {}, ('F', 'identifier', 'series', 'yes')),     # between the two windows only
    ('Utility A meters', 'm6', {}, ('F', 'identifier', 'series', 'yes')),     # after every window
    ('Utility A meters', 'm8', {}, ('F', 'identifier', 'series', 'yes')),     # earlier and between, no overlap
    ('Utility A meters', 'm10', {}, ('T', 'identifier', 'series', 'yes')),    # start and end only, spanning the windows
    ('Utility A meters', 'm11', {}, ('X', 'identifier', 'series', 'yes')),    # confirmed continuous over the windows
    ('Utility A meters', 'm12', {}, ('F', 'identifier', 'series', 'yes')),    # start and end only, inside the gap
    ('Utility A meters', 'm13', {}, ('E', 'identifier', 'series', 'yes')),    # start and end only, earlier
    ('Utility A meters', 'm4', {}, ('S', None, 'series', 'yes')),
    ('Meter R', 'r7', {'values': ('2019-06-01', 400, 7)}, ('E', 'values', 'series', 'no')),   # same values, corpus name only
    ('Meter Q', 'q9', {'values': ('2019-01-01', 300, 3)}, ('I', None, 'series', 'unknown')),  # identity conflict with q2
    ('Road B sensors', 'r9', {}, ('E', 'identifier', 'series', 'no')),       # complete list, no other series
    ('Road B sensors', 'r1', {}, ('S', None, 'series', 'yes')),
    ('Lake G levels', 'g1', {}, ('T', 'identifier', 'series', 'unknown')),   # partial list: a left-out copy may overlap
    ('Lake G levels', 'g2', {}, ('I', None, 'series', 'yes')),               # partial list holding only other series
    ('River K gauges', 'k2', {}, ('I', None, 'series', 'unknown')),          # a corpus series of undetermined identity
    ('水文站 L', '站点乙', {}, ('S', None, 'series', 'yes')),
    ('水文站 L', '站点甲', {}, ('E', 'identifier', 'series', 'no')),
    ('Grid M feeders', 'f1', {}, ('T', 'identifier', 'series', 'unknown')),  # an undetermined copy could overlap
    ('Grid M feeders', 'f2', {}, ('I', None, 'series', 'yes')),
    ('Grid N feeders', 'n1', {}, ('E', 'identifier', 'series', 'unknown')),  # an undetermined copy changes nothing
    ('Shop D sales', 's1', {'release': '2019 Release'}, ('D', None, 'release', 'unknown')),
    ('Shop D sales', 's2', {'release': '2020 release'}, ('D', None, 'source', 'unknown')),
    ('Shop D sales', 's3', {}, ('D', None, 'source', 'unknown')),
    ('Port H cargo', 'p1', {}, ('D', None, 'source', 'unknown')),
    ('Weather C', 'w1', {}, ('N', None, None, 'no')),
    ('Mystery E', 'e1', {}, ('U', None, None, 'unknown')),
    ('Never coded F', 'f1', {}, ('U', None, None, 'unknown'))])
def test_every_category_from_planted_lists(source, item, extra, expected):
    model = fictitious_model()
    ev = ev_of(source, item, **extra)
    if isinstance(ev.get('values'), tuple):
        ev['values'] = tail(ev['values'])
    got = V.classify(ev, model)
    assert (got['category'], got['identity'], got['evidence'], got['sibling']) == expected
    assert got['trained_time'] is None
    assert got['source_basis'] == (None if expected[0] == 'U' else V.prepare(model)['source_basis'].get(V.normalise(source)))
    assert (got['possible'] is None) == (expected[0] not in V.PRESENT + ('I',))
    assert got['conflicts'] == (['q2'] if item == 'q9' else None if expected[0] in ('U', 'N', 'D') else [])
    assert V.classify(ev, V.prepare(model)) == got                       # a prepared model gives the same answer


@pytest.mark.parametrize('source, item, possible, observed', [
    ('Utility A meters', 'm1', ['X'], 'X'),
    ('Utility A meters', 'm2', ['E'], 'E'),
    ('Utility A meters', 'm3', ['X', 'E', 'F'], 'T'),
    ('Utility A meters', 'm5', ['F'], 'F'),
    ('Utility A meters', 'm10', ['X', 'F'], 'F'),       # the start and the end lie outside the windows; the inside is unknown
    ('Utility A meters', 'm12', ['F'], 'F'),
    ('Utility A meters', 'm13', ['E'], 'E'),
    ('Lake G levels', 'g1', ['X', 'E', 'F'], 'E'),       # the seen copy is earlier; a copy left out of the list may be anything
    ('Grid M feeders', 'f1', ['X', 'E'], 'E'),           # the overlapping series of undetermined identity may be this one
    ('Grid N feeders', 'n1', ['E'], 'E')])
def test_possible_and_observed_classes(source, item, possible, observed):
    got = V.classify(ev_of(source, item), fictitious_model())
    assert (got['possible'], got['observed']) == (possible, observed)
    assert got['category'] == (possible[0] if len(possible) == 1 else 'T')


def test_category_I_carries_the_classes_its_candidates_allow():
    model = fictitious_model()
    k = V.classify(ev_of('River K gauges', 'k2'), model)                  # complete list, candidate dated 2019
    assert (k['category'], k['possible']) == ('I', ['E'])
    assert V.shares([k['category']], possible=[k['possible']])['by_series']['X'] == [0.0, 0.0]
    assert V.classify(ev_of('Grid M feeders', 'f2'), model)['possible'] == ['X']      # its only candidate overlaps
    assert V.classify(ev_of('Lake G levels', 'g2'), model)['possible'] == ['X', 'E', 'F']   # incomplete list
    q = V.classify(ev_of('Meter Q', 'q9', values=tail(('2019-01-01', 300, 3))), model)
    assert (q['category'], q['possible'], q['conflicts']) == ('I', ['E'], ['q2'])
    m = copy.deepcopy(model)
    m['distinct_entities'] = {'Meter Q': [['q9', 'Q2']]}                   # the source confirms two entities
    q = V.classify(ev_of('Meter Q', 'q9', values=tail(('2019-01-01', 300, 3))), m)
    assert (q['category'], q['sibling'], q['conflicts']) == ('S', 'yes', [])
    assert [cs['item'] for cs in V.siblings_of(ev_of('Meter Q', 'q9', values=tail(('2019-01-01', 300, 3))), m)] == ['q2']


def test_every_record_counts_and_contradictions_are_refused():
    cls = lambda **cs: V.copy_classes(dict(dict(item='m1', precision=0.01), **cs), PARSED)['possible']
    gap, early, june, late = days('2021-06-20', 10), days('2019-01-01', 50), days('2021-06-02', 3), days('2021-09-01', 20)
    assert cls(coverage=pts(gap, True)) == {'F'} and cls(coverage=pts(gap, False)) == {'X', 'F'}
    assert cls(coverage=pts(early, True)) == {'E'} and cls(coverage=pts(early, False)) == {'X', 'E', 'F'}
    assert cls(coverage=pts(june, False)) == {'X'}
    assert cls(coverage=cont('2021-01-01', '2021-12-31', True)) == {'X'}
    assert cls(coverage=cont('2021-06-15', '2021-07-31', True)) == {'F'}
    assert cls(coverage=cont('2021-06-15', '2021-07-31', False)) == {'X', 'F'}
    assert cls(coverage=rng_('2021-01-01', '2021-12-31')) == {'X', 'F'} and cls(coverage=rng_('2021-06-20', '2021-07-20')) == {'F'}
    assert cls(coverage=rng_('2019-01-01', '2019-12-31')) == {'E'} and cls() == {'X', 'E', 'F'}
    tr = lambda cov: dict(coverage=cov)
    assert cls(timestamps=early, training=tr(pts(early[:10], False))) == {'E'}                  # a trained subset of the copy
    assert cls(timestamps=early, complete=False, training=tr(pts(late, False))) == {'X', 'F'}   # later trained dates count
    assert cls(training=tr(pts(early, True))) == {'E'} and cls(training=tr(pts(early, False))) == {'X', 'E', 'F'}
    assert cls(timestamps=days('2021-06-01', 3), coverage=cont('2021-06-01', '2021-06-03', True)) == {'X'}   # consistent
    for bad in (dict(timestamps=early, training=tr(pts(late, False))),                         # complete own data
                dict(coverage=rng_('2021-01-01', '2021-12-31'), training=tr(pts(early, False))),
                dict(coverage=pts(early, True), training=tr(cont('2020-01-01', '2020-02-01', True))),
                dict(timestamps=['2021-06-01', '2021-06-03'], training=tr(cont('2021-06-01', '2021-06-03', False))),
                dict(values={'2021-06-02': 5.0}, complete=False, coverage=pts(early, True))):
        with pytest.raises(RuntimeError, match='contradict'):
            cls(**bad)
    for bad in (dict(coverage=dict(kind='points', timestamps=early)), dict(coverage=dict(kind='interval', start='2021-01-01', end='2021-02-01')),
                dict(coverage=rng_('2021-02-01', '2021-01-01')), dict(coverage=pts([], True)),
                dict(coverage=dict(kind='continuous', start='2021-01-01', end='2021-02-01', complete=True)),       # no step
                dict(coverage=cont('2021-01-01', '2021-02-01', True, step='fortnight')),
                dict(coverage=cont('2021-01-01T00:00', '2021-01-03T12:00', True))):                         # end off the grid
        with pytest.raises(RuntimeError):
            cls(**bad)
    assert V.combine_possible([{'E'}], [{'X', 'E', 'F'}]) == {'X', 'E', 'F'}
    assert V.combine_possible([{'E'}, {'F'}], []) == {'F'} and V.combine_possible([{'X'}], [{'E', 'F'}]) == {'X'}
    assert V.combine_possible([{'E'}], [{'F'}]) == {'E', 'F'} and V.combine_possible([{'X', 'F'}], []) == {'X', 'F'}
    assert V.observed_class(set(), PARSED) == 'T'


def test_step_grids():
    g = lambda s, e, step: [t.isoformat() for t in V._grid(V._parse(s), V._parse(e), step)]
    assert g('2021-01-01', '2021-01-03', 'D') == ['2021-01-01T00:00:00', '2021-01-02T00:00:00', '2021-01-03T00:00:00']
    assert len(g('2021-01-01T00:00', '2021-01-01T23:45', '15T')) == 96 and len(g('2021-01-01T00:00', '2021-01-01T23:45', '15min')) == 96
    assert g('2021-01-31', '2021-04-30', 'M') == ['2021-01-31T00:00:00', '2021-02-28T00:00:00', '2021-03-31T00:00:00', '2021-04-30T00:00:00']
    assert g('2021-01-15', '2021-07-15', 'Q') == ['2021-01-15T00:00:00', '2021-04-15T00:00:00', '2021-07-15T00:00:00']
    assert len(g('2020-01-06', '2020-12-28', 'W')) == 52
    with pytest.raises(RuntimeError):
        V._grid(V._parse('2021-01-01'), V._parse('2021-03-15'), 'M')          # the end is not a month step


def test_training_record_classes_and_the_union_of_windows():
    C = lambda cov: V.record_class(cov, PARSED)
    P = lambda *ts: pts(ts, False)
    assert C(P(*days('2021-07-01', 10))) == 'F'                                       # between the windows
    assert V.record_class(P(*days('2021-07-01', 10)), [(PARSED[0][0], PARSED[1][1])]) == 'X'   # the span would say X
    assert C(P('2021-08-14')) == 'X' and C(P('2021-05-31')) == 'E' and C(P('2021-05-31', '2021-09-01')) == 'F'
    assert C(rng_('2021-01-01', '2021-12-31')) == 'T' and C(cont('2021-01-01', '2021-12-31', False)) == 'X'
    assert C(rng_('2021-06-02', '2021-07-31')) == 'X'                                  # a known start inside a window
    assert C(rng_('2021-06-15', '2021-07-31')) == 'F' and C(rng_('2019-01-01', '2021-05-31')) == 'E' and C(None) == 'T'
    assert V.combine(['E', 'T']) == 'T' and V.combine(['E', 'X', 'T']) == 'X' and V.combine(['E', 'F']) == 'F'
    with pytest.raises(RuntimeError):
        V.target_windows(dict(windows=[]))
    with pytest.raises(RuntimeError):
        V.target_windows(dict(windows=[('2021-06-14', '2021-06-01')]))


def training_model(*copies, partial=False):
    corpus = [dict(dict(source='Utility A meters', precision=0.01), **c) for c in copies]
    return dict(sources={'Utility A meters': 'present'}, source_basis={'Utility A meters': 'documented'},
                series_listed={'Utility A meters': True}, series_list_complete={'Utility A meters': not partial}, series=corpus)


def test_training_records_belong_to_their_copy():
    early, june, after = days('2019-01-01', 100), days('2021-05-20', 30), days('2021-09-01', 30)
    rec = lambda ts, complete=False: dict(coverage=pts(ts, complete))
    got = lambda m, item='m1': V.classify(ev_of('Utility A meters', item), m)
    key = lambda r: (r['category'], r['evidence'], r['trained_time'])
    m = training_model(dict(item='m1', timestamps=early, training=rec(early)), dict(item='m1', timestamps=june))
    assert key(got(m)) == ('X', 'trained', 'E')                          # public overlap and early training reported apart
    m = training_model(dict(item='m1', timestamps=early), dict(item='m1', timestamps=june, training=rec(june)))
    assert key(got(m)) == ('X', 'trained', 'X')
    m = training_model(dict(item='m1', timestamps=early, training=dict(coverage=None)))   # the record locates the series only
    assert key(got(m)) == ('E', 'trained', 'T')
    m = training_model(dict(item='m1', timestamps=early, training=rec(june)))            # complete own data contradicted
    with pytest.raises(RuntimeError, match='contradict'):
        got(m)
    m = training_model(dict(item='m1', timestamps=early, complete=False, training=rec(june)))
    assert key(got(m)) == ('X', 'trained', 'X')                          # trained dates are in the corpus
    m = training_model(dict(item='m1', training=rec(early, complete=True)))              # known from the training record only
    assert key(got(m)) == ('E', 'trained', 'E')
    r = got(training_model(dict(item='m1', training=rec(early))))
    assert key(r) == ('T', 'trained', 'E') and (r['possible'], r['observed']) == (['X', 'E', 'F'], 'E')
    r = got(training_model(dict(item='m1', timestamps=early, complete=False, training=rec(after))))
    assert key(r) == ('T', 'trained', 'F') and (r['possible'], r['observed']) == (['X', 'F'], 'F')
    r = got(training_model(dict(item='m1', training=dict(coverage=rng_('2021-06-02', '2021-07-31')))))
    assert key(r) == ('X', 'trained', 'X')                               # the start of the record is a known date
    m = training_model(dict(item='m1', timestamps=early),
                       dict(item='', timestamps=days('2018-01-01', 50), training=rec(days('2018-01-01', 50))))
    assert key(got(m)) + (got(m)['sibling'],) == ('E', 'series', 'I', 'unknown')
    m = training_model(dict(item='m1', timestamps=early, training=rec(early)),
                       dict(item='', timestamps=days('2018-01-01', 50), complete=False, training=rec(june)))
    assert key(got(m)) == ('T', 'trained', 'T') and got(m)['possible'] == ['X', 'E']
    m = training_model(dict(item='m1', timestamps=early), dict(item='m2', timestamps=early, training=rec(early)))
    s = got(m, 'm3')
    assert (s['category'], s['evidence'], s['sibling_evidence'], s['trained_time']) == ('S', 'trained', 'trained', None)
    assert (got(m)['evidence'], got(m)['sibling_evidence'], got(m)['source_basis']) == ('series', 'trained', 'documented')
    m = training_model(dict(item='', timestamps=early, training=rec(early)), partial=True)
    assert (got(m)['category'], got(m)['trained_time']) == ('I', 'I')
    assert set(V.LEVELS) == {'source', 'release', 'series', 'trained'}


def test_divergent_values_only_in_the_sensitivity_analysis():
    a = series('2020-01-01', 200, 1)
    other = series('2020-01-01', 200, 9)
    m = training_model(dict(item='', values=other))
    main = V.classify(ev_of('Utility A meters', 'm1', values=a), m)
    relaxed = V.classify(ev_of('Utility A meters', 'm1', values=a), m, divergence_as_different=True)
    assert (main['category'], main['sibling']) == ('I', 'unknown') and (relaxed['category'], relaxed['sibling']) == ('S', 'yes')
    m = training_model(dict(item='m1', timestamps=days('2019-01-01', 50)), dict(item='', values=other))
    assert V.classify(ev_of('Utility A meters', 'm1', values=a), m)['sibling'] == 'unknown'
    assert V.classify(ev_of('Utility A meters', 'm1', values=a), m, divergence_as_different=True)['sibling'] == 'yes'
    assert len(V.siblings_of(ev_of('Utility A meters', 'm1', values=a), m)) == 0
    assert len(V.siblings_of(ev_of('Utility A meters', 'm1', values=a), m, divergence_as_different=True)) == 1


def test_inconsistent_coding_is_refused():
    base = fictitious_model()
    ev = ev_of('Weather C', 'w1')
    m = copy.deepcopy(base)
    m['sources']['Weather C'] = 'present'
    m['series_listed']['Weather C'] = m['series_list_complete']['Weather C'] = True
    with pytest.raises(RuntimeError, match='fix the coding'):
        V.classify(ev, m)                                                  # complete list without any series of the source
    m = copy.deepcopy(base)
    m['series'].append(dict(source='Weather C', item='w1', timestamps=days('2019-01-01', 5), precision=0.1))
    with pytest.raises(RuntimeError, match='not coded present'):
        V.classify(ev, m)
    m = copy.deepcopy(base)
    m['series'].append(dict(source='Port H cargo', item='p1', timestamps=days('2019-01-01', 5), precision=0.1))
    with pytest.raises(RuntimeError, match='without a series-level list'):
        V.prepare(m)
    m = copy.deepcopy(base)
    m['series_list_complete']['Port H cargo'] = True
    with pytest.raises(RuntimeError, match='must be a series-level list'):
        V.prepare(m)
    m = copy.deepcopy(base)
    m['sources']['UTILITY A  METERS'] = 'absent'                          # the same key after normalisation
    with pytest.raises(RuntimeError, match='distinct'):
        V.prepare(m)
    for field, value, match in (('training', 'yes', 'training record'), ('complete', 'yes', 'complete'),
                                ('item', 17, 'strings or empty')):
        m = copy.deepcopy(base)
        m['series'][0][field] = value
        with pytest.raises(RuntimeError, match=match):
            V.prepare(m)
    for name, value in (('series_list_complete', 'false'), ('series_listed', 'true'), ('series_list_complete', 0),
                        ('series_listed', None)):
        m = copy.deepcopy(base)
        m[name]['Lake G levels'] = value
        with pytest.raises(RuntimeError, match=f"{name} of source 'lakeglevels' must be true or false"):
            V.prepare(m)
    for name, value, match in (('sources', 'gone', 'status'), ('source_basis', 'guess', 'source_basis'),
                               ('releases', '2019 release', 'list of strings'), ('distinct_entities', [['q9']], 'pair'),
                               ('distinct_entities', [['q9', 'Q-9']], 'pair')):
        m = copy.deepcopy(base)
        m[name] = dict(m.get(name) or {}, **{'Meter Q': value})
        with pytest.raises(RuntimeError, match=match):
            V.prepare(m)
    with pytest.raises(RuntimeError):
        V.classify(ev_of('—', 'w1'), base)                                 # a source key must keep a letter or digit
    with pytest.raises(RuntimeError, match='strings or empty'):
        V.classify(ev_of('Meter Q', 9), base)


def test_shares_bounds_and_denominators():
    labels = ['X', 'E', 'F', 'T', 'I', 'S', 'D', 'N', 'U', 'U']
    sib = ['yes', 'no', 'yes', 'unknown', 'unknown', 'yes', 'unknown', 'no', 'unknown', 'unknown']
    computable = [False] * 5 + [True] + [False] * 4
    trained = ['E', None, None, 'T', 'I', None, None, None, None, None]
    out = V.shares(labels, datasets=['a'] * 5 + ['b'] * 5, siblings=sib, similarity_computable=computable, trained_times=trained,
                   conflicts=[0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    s = out['by_series']
    assert s['n'] == 10 and s['counts']['I'] == 1 and s['counts']['U'] == 2 and s['series_with_identity_conflicts'] == 1
    assert s['confirmed_members'] == 4 and s['undetermined_at_series_level'] == 1 and s['similarity_computable'] == 1
    assert s['X'] == [0.1, 0.6] and s['E'] == [0.1, 0.6] and s['F'] == [0.1, 0.6] and s['S'] == [0.1, 0.5]
    assert s['source_overlap'] == [0.7, 0.9]
    assert s['sibling_any'] == [0.3, 0.8] and s['sibling_among_present'] == [0.5, 0.75]
    assert s['trained_time_counts'] == dict(X=0, E=1, F=0, T=1, I=1, none=7)
    by = out['by_dataset']                                                # dataset a: X E F T I; dataset b: S D N U U
    assert out['datasets'] == 2 and by['X'] == dict(bounds=pytest.approx([0.1, 0.6]), datasets=2)
    assert by['sibling_any'] == dict(bounds=pytest.approx([(0.4 + 0.2) / 2, (0.8 + 0.8) / 2]), datasets=2)
    assert by['sibling_among_present'] == dict(bounds=pytest.approx([0.5, 0.75]), datasets=1)
    assert out['per_dataset']['b']['sibling_among_present'] is None and out['per_dataset']['b']['confirmed_members'] == 0
    possible = [['X'], ['E'], ['F'], ['X', 'F'], ['E'], None, None, None, None, None]
    observed = ['X', 'E', 'F', 'F'] + [None] * 6
    narrow = V.shares(labels, possible=possible, observed=observed)['by_series']
    assert narrow['X'] == [0.1, 0.5] and narrow['E'] == [0.1, 0.5] and narrow['F'] == [0.1, 0.5]
    assert narrow['observed_among_T'] == dict(X=0, E=0, F=1, T=0)
    none_present = V.shares(['S', 'N'], datasets=['a', 'b'], siblings=['yes', 'no'])
    assert none_present['by_series']['sibling_among_present'] is None
    assert none_present['by_dataset']['sibling_among_present'] == dict(bounds=None, datasets=0)
    assert 'sibling_any' not in V.shares(labels)['by_series']
    with pytest.raises(RuntimeError):
        V.shares(['X', 'Z'])
    for lab, sb in ((['S', 'N'], ['no', 'no']), (['X', 'D'], ['yes', 'no']), (['I'], ['no'])):
        with pytest.raises(RuntimeError, match='inconsistent'):
            V.shares(lab, siblings=sb)
    for lab, pos in ((['X'], [['X', 'E']]), (['T'], [['E']]), (['S'], [['E']]), (['I'], [[]]), (['D'], [['E']])):
        with pytest.raises(RuntimeError, match='inconsistent'):
            V.shares(lab, possible=pos)
    with pytest.raises(RuntimeError, match='inconsistent'):
        V.shares(['S'], trained_times=['E'])
    with pytest.raises(RuntimeError, match='inconsistent'):
        V.shares(['S'], observed=['E'])


def test_projection_denominators_signs_and_missing_siblings():
    sc = dict(domain='usgs', family='chronos2', policy='Z', batch='b1')
    lam = {0: (-0.02, 0.05), 1: (0.05, 0.20), 2: (0.30, 0.60)}
    S = lambda cat, b=None, freq='D', partial=False: dict(category=cat, bin=b, freq=freq, siblings_partial=partial)
    evs = [S('N'), S('N'), S('S', 0, partial=True), S('S', 2), S('S'), S('I'), S('D'), S('U'), S('S', 1, 'H'), S('X'), S('T')]
    p = V.projection(evs, lam, sc)
    assert p['scenario'] == sc and p['counts']['not_daily'] == 1 and p['counts']['daily']['S'] == 3
    assert p['main'] == dict(unseen_confirmed=5, projected=4, S_not_projectable=1, S_bin_from_part_of_siblings=1,
                             interval=pytest.approx([(0 + 0 - 0.02 + 0.30) / 4, (0 + 0 + 0.05 + 0.60) / 4]))
    wide = p['sensitivity']
    assert (wide['added_S_not_projectable'], wide['added_I_D_U'], wide['widened_partial_S'], wide['n']) == (1, 3, 1, 8)
    assert wide['interval'] == pytest.approx([(0.30 - 5 * 0.02) / 8, (0.60 * 6) / 8])   # the partial S of bin 0: [-0.02, 0.60]
    assert V.projection([S('S', 2, partial=True)], lam, sc)['sensitivity']['interval'] == pytest.approx([0.30, 0.60])
    neg = V.projection(evs, {0: (-0.10, -0.02), 1: (-0.05, 0.0), 2: (0.0, 0.10)}, sc)
    assert neg['main']['interval'] == pytest.approx([(-0.10 + 0.0) / 4, (-0.02 + 0.10) / 4])     # signs are kept
    assert neg['sensitivity']['interval'] == pytest.approx([(-0.10 * 5) / 8, (0.10 * 6) / 8])
    gap = V.projection(evs, {0: lam[0], 1: lam[1], 2: None}, sc)
    assert gap['main']['S_not_projectable'] == 2 and gap['main']['projected'] == 3 and gap['main']['S_bin_from_part_of_siblings'] == 1
    assert gap['sensitivity']['interval'] is None and 'without coefficient' in gap['sensitivity']['reason']
    none = V.projection(evs, {}, sc)
    assert none['main'] is None and none['sensitivity'] is None and none['counts']['series'] == 11
    assert V.projection([S('N')], lam, sc)['main']['interval'] == [0.0, 0.0]
    with pytest.raises(RuntimeError, match='scenario'):
        V.projection(evs, lam, dict(domain='usgs', family='chronos2'))
    with pytest.raises(RuntimeError):
        V.projection(evs, {3: (0.0, 0.1)}, sc)
    with pytest.raises(RuntimeError):
        V.projection(evs, {0: (0.2, 0.1)}, sc)


def test_review_counterexamples_of_draft_v03():
    """Each case gave a wrong answer under draft v03."""
    model = fictitious_model()
    k = V.classify(ev_of('River K gauges', 'k2'), model)
    assert (k['category'], k['sibling']) == ('I', 'unknown')               # was S: an empty identifier counted as a sibling
    cjk = V.classify(ev_of('水文站 L', '站点乙'), model)
    assert (cjk['category'], cjk['sibling']) == ('S', 'yes')               # was X: CJK identifiers normalised to ''
    early, june = days('2019-01-01', 100), days('2021-05-20', 30)
    m = training_model(dict(item='m1', timestamps=early, training=dict(coverage=pts(early, False))), dict(item='m1', timestamps=june))
    r = V.classify(ev_of('Utility A meters', 'm1'), m)
    assert (r['category'], r['trained_time']) == ('X', 'E')                # was X 'trained' with nothing apart
    assert V.copy_classes(dict(coverage=rng_('2021-01-01', '2021-12-31')), PARSED)['possible'] == {'X', 'F'}   # was F
    big = series('2020-01-01', 200, 11, scale=1000.0, level=1e9)
    assert not V.same_by_values(big, {t: v + 0.5 for t, v in big.items()}, 0.01, 0.01)[0]  # was identical, share 1.0
    out = V.shares(['X', 'S'], datasets=['a', 'b'], siblings=['yes', 'yes'])
    assert out['by_dataset']['sibling_among_present'] == dict(bounds=[1.0, 1.0], datasets=1)   # was missing


def test_review_counterexamples_of_draft_v04():
    """Each case gave a wrong or order-dependent answer under draft v04."""
    ts = days('2020-01-01', 128)
    rng = np.random.default_rng(1)
    base = {t: float(v) for t, v in zip(ts, np.round(1000 + rng.normal(0, 30, 128).cumsum()))}   # whole units
    ev = lambda **kw: src_ev(**dict(dict(item='x'), **kw))
    for k, relaxed in ((64, 'I'), (65, 'S')):                             # revised copies: 50.00% and 49.22% agree
        rev = dict(base)
        for t in ts[:k]:
            rev[t] += 1.0
        m = one_source([dict(item='', values=rev)])
        main = V.classify(ev(values=base), m)
        assert (main['category'], main['sibling']) == ('I', 'unknown')    # v04: 65 days gave S, a confirmed sibling
        assert V.classify(ev(values=base), m, divergence_as_different=True)['category'] == relaxed
    r = V.classify(ev(item='a'), one_source([dict(item='a', timestamps=days('2019-01-01', 100))], complete=False))
    assert (r['category'], r['observed'], r['possible']) == ('T', 'E', ['X', 'E', 'F'])   # v04: E
    assert V.shares([r['category']], possible=[r['possible']])['by_series']['X'] == [0.0, 1.0]   # v04: [0, 0]
    holes = {t: (v if i < 32 else float('nan')) for i, (t, v) in enumerate(base.items())}
    assert V.identity(dict(item='', values=base, precision=1.0), dict(item='', values=holes, precision=1.0)) == ('undetermined', None)
    a, b = fifteen_and_sixteen()
    assert V.same_by_values(a, b, 0.5, 1.0) == V.same_by_values(b, a, 1.0, 0.5)   # v04: identical in one order only
    rec = lambda stamps, complete=False: dict(coverage=pts(stamps, complete))
    r = V.classify(ev(item='a'), one_source([dict(item='a', training=rec(days('2019-01-01', 100), complete=True))]))
    assert (r['category'], r['trained_time']) == ('E', 'E')                # v04: T
    r = V.classify(ev(item='a'), one_source([dict(item='a', timestamps=days('2019-01-01', 100), complete=False,
                                                  training=rec(days('2021-09-01', 30)))]))
    assert (r['category'], r['possible'], r['trained_time']) == ('T', ['X', 'F'], 'F')   # v04: E


def test_review_counterexamples_of_draft_v05():
    """Each case gave a determined or wrong answer under draft v05."""
    june2 = [('2021-06-02', '2021-06-02')]
    tr = lambda cov: dict(coverage=cov)
    m = one_source([dict(item='a', coverage=pts(['2021-06-01', '2021-06-03'], True), training=tr(cont('2021-06-01', '2021-06-03', False)))])
    with pytest.raises(RuntimeError, match='lacks 2021-06-02'):
        V.classify(src_ev(june2), m)                                       # v05: X, X share [1, 1]
    m = one_source([dict(item='a', coverage=pts(['2021-06-01', '2021-06-02', '2021-06-03'], True),
                         training=tr(cont('2021-06-01', '2021-06-03', False)))])
    assert V.classify(src_ev(june2), m)['category'] == 'X'                 # the compatible pair
    m = one_source([dict(item='a', values={'2021-06-02': 5.0, '2019-03-01': 4.0}, complete=False,
                         coverage=pts(days('2019-01-01', 100), True))])
    with pytest.raises(RuntimeError, match='lacks 2021-06-02'):
        V.classify(src_ev(june2), m)                                       # v05: E, X share [0, 0]
    r = V.classify(src_ev(june2), one_source([dict(item='a', training=tr(rng_('2021-06-02', '2021-07-31')))]))
    assert (r['category'], r['trained_time']) == ('X', 'X')                # v05: X, T
    v = dict(zip(days('2020-01-01', 128), np.round(1000 + np.random.default_rng(2).normal(0, 30, 128).cumsum())))
    r = V.classify(src_ev(item='A', values=dict(v)), one_source([dict(item='B', values=dict(v))]))
    assert (r['category'], r['sibling'], r['conflicts']) == ('I', 'unknown', ['b'])   # v05: same by values, no sibling
    r = V.classify(src_ev(item='A', values=dict(v)), one_source([dict(item='B', values=dict(v))], distinct_entities={'Src': [['A', 'B']]}))
    assert (r['category'], r['sibling']) == ('S', 'yes')
    m = one_source([dict(item='z', timestamps=days('2019-01-01', 10))])
    m['series_list_complete'] = {'Src': 'false'}
    with pytest.raises(RuntimeError, match="series_list_complete of source 'src' must be true or false"):
        V.classify(src_ev(), m)                                            # v05: S
    r = V.classify(src_ev(), one_source([dict(item='', timestamps=days('2019-01-01', 100))]))
    assert (r['category'], r['possible']) == ('I', ['E'])
    assert V.shares([r['category']], possible=[r['possible']])['by_series']['X'] == [0.0, 0.0]   # v05: [0, 1]


def two_origin_pair():
    """A daily evaluation series and a sibling equal to it before the earliest window and mirrored before the later one."""
    windows = [('2021-06-01', '2021-06-14'), ('2021-12-01', '2021-12-14')]
    t = days('2021-01-01', 360)
    rng = np.random.default_rng(12)
    a = dict(zip(t, 50 + rng.normal(0, 5, 360).cumsum()))
    b = {d: (v if d < '2021-06-01' else 200.0 - v) for d, v in a.items()}
    return windows, a, b


def test_similarity_at_the_origin_of_the_earliest_window():
    windows, a, b = two_origin_pair()
    assert V.similarity_daily(a, b, date(2021, 6, 1), 'other') == pytest.approx(1.0)
    assert V.similarity_daily(a, b, date(2021, 12, 1), 'other') == pytest.approx(-1.0)
    ev = dict(source='Src', item='a', windows=list(reversed(windows)), values=a, precision=0.01)
    assert V.daily_origin(ev) == datetime(2021, 6, 1)
    s = V.sibling_similarity(ev, [dict(item='b', values=b), dict(item='c', values=None)], 'other')
    assert (s['origin'], s['bin'], s['computed'], s['siblings'], s['siblings_partial']) == ('2021-06-01T00:00:00', 2, 1, 2, True)
    assert s['r'] == pytest.approx(1.0)
    none = V.sibling_similarity(ev, [dict(item='c', values=None)], 'other')
    assert (none['r'], none['bin'], none['siblings_partial']) == (None, None, False)


def frozen_reference(x, y, transform):
    """r of two 128-day windows through the frozen analyses' own unit vectors (64 x 128 input; rows 0 and 1 are the pair)."""
    import analyze_tpami_domain_v01 as DA
    rng = np.random.default_rng(0)
    pre = np.abs(rng.normal(50, 5, size=(64, 128)))
    pre[0], pre[1] = x, y
    U = DA.unit_vectors(pre, transform)
    return float(U[0] @ U[1])


def test_daily_similarity_is_the_frozen_measure():
    import analyze_tpami_main_wiki_v01 as A
    import analyze_tpami_domain_v01 as DA
    rng = np.random.default_rng(3)
    origin = date(2021, 6, 1)
    ts = days('2020-12-01', 300)                                          # the window is 2021-01-24 .. 2021-05-31
    base = np.abs(rng.normal(80, 20, size=300)).cumsum() % 400 + 60                 # positive with the noise
    a = dict(zip(ts, base + rng.normal(0, 5, size=300)))
    b = dict(zip(ts, base + rng.normal(0, 5, size=300)))
    window = [(origin - timedelta(days=k)).isoformat() for k in range(128, 0, -1)]
    xa, xb = np.array([a[d] for d in window]), np.array([b[d] for d in window])
    r = V.similarity_daily(a, b, origin, 'extensive')
    assert r == pytest.approx(frozen_reference(xa, xb, DA.TRANSFORMS['usgs']), abs=1e-12)
    pre = np.abs(rng.normal(50, 5, size=(64, 128)))
    pre[0], pre[1] = xa, xb
    U = A.unit_vectors(pre)                                               # the Wikipedia rule (log1p)
    assert r == pytest.approx(float(U[0] @ U[1]), abs=1e-12)
    temp = {t: v - 200 for t, v in a.items()}, {t: v - 200 for t, v in b.items()}   # negative values, raw (GHCN rule)
    assert V.similarity_daily(*temp, origin, 'other') == pytest.approx(frozen_reference(xa - 200, xb - 200, DA.TRANSFORMS['ghcn']), abs=1e-12)
    after = dict(a)
    for t in ts:
        if date.fromisoformat(t) >= origin:
            after[t] = 1e6 * rng.random()                                  # data from the origin on is not used
    assert V.similarity_daily(after, b, origin, 'extensive') == r
    gap, nan = dict(a), dict(a)
    del gap[window[40]]
    nan[window[10]] = float('nan')
    assert V.similarity_daily(gap, b, origin, 'extensive') is None       # a missing day in the 128-day window
    assert V.similarity_daily(nan, b, origin, 'extensive') is None       # a day without a valid reading
    assert V.similarity_daily(a, b, date(2020, 12, 1) + timedelta(days=127), 'extensive') is None   # 127 days available
    assert V.similarity_daily(a, b, date(2020, 12, 1) + timedelta(days=128), 'extensive') is not None
    assert V.similarity_daily(a, dict(a), origin, 'extensive') == pytest.approx(1.0)
    flat = {t: 7.0 for t in ts}
    assert V.similarity_daily(flat, b, origin, 'other') == 0.0           # zero variance gives 0
    with pytest.raises(RuntimeError):
        V.similarity_daily(a, b, origin, 'unknown')


def test_descriptive_similarity():
    rng = np.random.default_rng(5)
    ts = days('2020-01-06', 300)
    week = np.array([0, 5, 5, 5, 5, 20, 30], dtype=float)
    pos = np.array([date.fromisoformat(t).weekday() for t in ts])
    a = {t: 100 + week[p] + rng.normal() for t, p in zip(ts, pos)}
    b = {t: 100 + week[p] + rng.normal() for t, p in zip(ts, pos)}       # shared weekly pattern, independent noise
    r = V.similarity_descriptive(a, b, 'D', 'other')
    assert abs(r) < 0.2 and V.similarity_bin(r) == 0
    assert V.similarity_descriptive({date.fromisoformat(t): v for t, v in a.items()}, b, 'D', 'other') == pytest.approx(r)
    holes = dict(a)
    for t in ts[:5]:
        holes[t] = float('nan')
    assert V.similarity_descriptive(holes, b, 'D', 'other') == pytest.approx(
        V.similarity_descriptive({t: v for t, v in a.items() if t not in ts[:5]}, b, 'D', 'other'))
    assert V.similarity_descriptive(a, dict(a), 'D', 'other') == pytest.approx(1.0)
    no_season = V.similarity_descriptive(a, b, 'W', 'other')             # without removal the weekly pattern dominates
    assert no_season > 0.6 and V.similarity_bin(no_season) == 2
    counts = {t: float(v) for t, v in zip(ts, rng.poisson(20, size=300))}
    assert V.similarity_descriptive(counts, dict(counts), 'D', 'extensive') == pytest.approx(1.0)
    assert V.similarity_descriptive(dict(list(a.items())[:128]), b, 'D', 'other') is None    # 127 differences
    months = [datetime(2000 + i // 12, i % 12 + 1, 1).isoformat() for i in range(240)]
    season = np.sin(2 * np.pi * np.arange(240) / 12) * 10
    m1 = {t: s + rng.normal() for t, s in zip(months, season)}
    m2 = {t: s + rng.normal() for t, s in zip(months, season)}
    assert abs(V.similarity_descriptive(m1, m2, 'M', 'other')) < 0.25
    with pytest.raises(RuntimeError):
        V.similarity_descriptive(a, b, 'D', 'unknown')
    assert not hasattr(V, 'similarity')                                   # no unlabelled similarity left
