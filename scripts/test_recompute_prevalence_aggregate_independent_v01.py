"""Tests of scripts/recompute_prevalence_aggregate_independent_v01.py on fictitious records and fictitious inputs (and of its
input reading on the pinned documents and label files, which holds no evaluation data): it agrees with the aggregation
script on the fictitious run of that script's tests, with and without projection scenarios; it finds a changed category, a
changed similarity and a stratum that does not follow r; its label groups, unit classes, shares and projection equal the
frozen functions on random fictitious inputs; it reads the inputs as the aggregation script does; it refuses unfinished,
duplicated or incomplete records and an existing output."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_aggregate_v01 as A  # noqa: E402
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402
import recompute_prevalence_aggregate_independent_v01 as IND  # noqa: E402
import test_prevalence_aggregate_v01 as T  # noqa: E402

INP = dict(T.INP, files={})


def both(tmp_path, recs=None, scenarios=None):
    ok, agg = T.run(tmp_path, recs=recs, scenarios=scenarios)
    assert ok
    out = tmp_path / 'out' / 'INDEPENDENT.json'
    sc = tmp_path / 'scenarios.json' if scenarios else None
    assert IND.run(tmp_path / 'run', agg, out, sc, work=tmp_path / 'work_independent', root=tmp_path, inp=INP)
    return json.loads(out.read_text(encoding='utf-8'))


@pytest.mark.parametrize('scenarios', [None, T.SCENARIO, [dict(T.SCENARIO[0], lambda_sib={'0': [-0.1, 0.0], '2': [0.2, 0.4]})]])
def test_agrees_with_the_aggregation(tmp_path, scenarios):
    res = both(tmp_path, scenarios=scenarios)
    assert res['agree'] and res['differences'] == 0 and res['bins_differing_from_r'] == 0
    assert res['run']['records'] == 4 * len(T.SERIES) and res['run']['evaluation_series'] == len(T.SERIES)
    assert res['recomputed']['labels'][0]['bounds']['contradicted'] == dict(lower=1, upper=4, lower_share=0.125, upper_share=0.5)


def test_finds_differences(tmp_path):
    ok, agg = T.run(tmp_path / 'a')
    recs = T.records()
    r = next(x for x in recs['SRC_A'] if x['model'] == 'TiRex' and x['main']['category'] == 'N')
    r['main'] = T.cls('S')
    rundir = T.write_run(tmp_path / 'b', recs)
    out = tmp_path / 'b' / 'INDEPENDENT.json'
    assert IND.run(rundir, agg, out, work=tmp_path / 'b' / 'work', root=tmp_path, inp=INP)
    res = json.loads(out.read_text(encoding='utf-8'))
    paths = [d['path'] for d in res['first_differences']]
    assert not res['agree'] and any(p.startswith('/run/sources/SRC_A') for p in paths)
    assert any('/shares/' in p and '/TiRex/main/' in p for p in paths)


def test_finds_a_stratum_that_does_not_follow_r(tmp_path):
    recs = T.records()
    for x in recs['SRC_A']:
        if x['similarity'] and x['similarity'].get('kind') == 'daily' and x['similarity']['r'] == 0.7:
            x['similarity'] = dict(x['similarity'], r=0.5)            # the record keeps bin 2
    res = both(tmp_path, recs=recs)
    assert res['bins_differing_from_r'] == 4 and not res['agree']
    assert any('/similarity/' in d['path'] and 'strata' in d['path'] for d in res['first_differences'])


def _random_series(rng):
    cat = rng.choice(IND.CATEGORIES)
    sibling = dict(S='yes', N='no', D='unknown', U='unknown').get(cat) or rng.choice(
        ['yes', 'unknown'] if cat == 'I' else ['yes', 'no', 'unknown'])
    if cat in IND.TIME:
        possible, observed = [cat], cat
    elif cat == 'T':
        possible = sorted(rng.sample(IND.TIME, rng.choice([2, 3])))
        observed = rng.choice(possible + ['T'])
    elif cat == 'I':
        possible, observed = sorted(rng.sample(IND.TIME, rng.choice([1, 2, 3]))), None
    else:
        possible, observed = None, None
    trained = rng.choice([None, cat]) if cat in IND.PRESENT else rng.choice([None, 'I']) if cat == 'I' else None
    return dict(category=cat, possible=possible, observed=observed, sibling=sibling, trained_time=trained,
                conflicts=['c'] if rng.random() < 0.2 else None)


@pytest.mark.parametrize('seed', range(40))
def test_labels_units_and_shares_equal_the_frozen_functions(seed):
    rng = random.Random(seed)
    rows = [_random_series(rng) for _ in range(rng.randint(1, 30))]
    datasets = [rng.choice('abc') for _ in rows]
    computable = [rng.random() < 0.5 for _ in rows]
    for kind in ('A', 'B'):
        g = IND._zero_group()
        for c in rows:
            g['n'] += 1
            certain, poss = IND.label_group(c['category'], c['possible'], kind)
            if certain:
                g[kind]['lower'][certain] += 1
            for h in poss:
                g[kind]['possible'][h] += 1
            g[kind]['undetermined'] += bool(poss)
        pairs = [(c['category'], c['possible']) for c in rows]
        assert json.loads(json.dumps(IND.bounds(g, kind))) == json.loads(json.dumps(R.label_bounds(pairs, kind)))
        assert IND.unit_class(g, kind) == R.unit_class(pairs, kind)
    blocks = {}
    for c, d, s in zip(rows, datasets, computable):
        IND._add_share(blocks.setdefault(d, IND._zero_share()), c, s)
    mine = IND.shares(blocks)
    frozen = F.shares([c['category'] for c in rows], datasets=datasets, siblings=[c['sibling'] for c in rows],
                      similarity_computable=computable, trained_times=[c['trained_time'] for c in rows],
                      possible=[c['possible'] for c in rows], observed=[c['observed'] for c in rows],
                      conflicts=[1 if c['conflicts'] else 0 for c in rows])
    assert IND.compare(mine, json.loads(json.dumps(frozen))) == []


@pytest.mark.parametrize('seed', range(40))
def test_projection_equals_the_frozen_function(seed):
    rng = random.Random(seed)
    series, g = [], IND._zero_group()
    for _ in range(rng.randint(0, 25)):
        cat = rng.choice(IND.CATEGORIES)
        freq = rng.choice(['D', 'D', 'D', 'H'])
        b = rng.choice([None, 0, 1, 2]) if cat == 'S' else None
        p = rng.random() < 0.3
        series.append(dict(category=cat, freq=freq, bin=b, siblings_partial=p))
        g['n'] += 1
        if freq == 'D':
            g['daily'][cat] += 1
            if cat == 'S':
                k = f"{'none' if b is None else b}|{int(p)}"
                g['S_bins'][k] = g['S_bins'].get(k, 0) + 1
        else:
            g['not_daily'] += 1
    lam = {}
    for b in range(3):
        if rng.random() < 0.8:
            lo = round(rng.uniform(-0.3, 0.6), 3)
            lam[b] = [lo, round(lo + rng.uniform(0, 0.4), 3)]
    sc = dict(domain='d', family='f', policy='p', batch='b', lambda_sib={str(k): v for k, v in lam.items()})
    frozen = F.projection(series, {k: tuple(v) for k, v in lam.items()}, {k: sc[k] for k in F.SCENARIO_KEYS})
    assert IND.compare(IND.project(g, sc), json.loads(json.dumps(frozen))) == []


def test_reads_the_inputs_as_the_aggregation():
    mine, theirs = IND.read_inputs(), A.inputs()
    for k in ('gift_configs', 'zs', 'fev_tasks', 'fev_trained'):
        assert mine[k] == theirs[k], k
    assert {c: (e['benchmark'], e['name']) for c, e in mine['entries'].items()} == {
        c: (e['benchmark'], e['name']) for c, e in theirs['entries'].items()}
    assert all(theirs['files'][p] == h for p, h in mine['files'].items() if p in theirs['files'])
    assert {m: (v.count(False), v.count(True), v.count(None)) for m, v in mine['fev_trained'].items()} == {
        'Chronos-2': (100, 0, 0), 'TimesFM 2.5': (90, 10, 0), 'Moirai-2': (72, 28, 0), 'TiRex': (99, 1, 0)}


def test_refusals(tmp_path):
    ok, agg = T.run(tmp_path / 'a')
    rundir = T.write_run(tmp_path / 'b', T.records(), done=('SRC_A',))
    with pytest.raises(IND.IndependentError, match='not finished'):
        IND.run(rundir, agg, tmp_path / 'b' / 'o.json', work=tmp_path / 'b' / 'w', root=tmp_path, inp=INP)
    rundir = T.write_run(tmp_path / 'c', T.records(duplicate=True))
    with pytest.raises(IND.IndependentError, match='appears twice'):
        IND.run(rundir, agg, tmp_path / 'c' / 'o.json', work=tmp_path / 'c' / 'w', root=tmp_path, inp=INP)
    rundir = T.write_run(tmp_path / 'd', T.records(skip=('TiRex', 3)))
    with pytest.raises(IND.IndependentError, match='without the record of every model'):
        IND.run(rundir, agg, tmp_path / 'd' / 'o.json', work=tmp_path / 'd' / 'w', root=tmp_path, inp=INP)
    out = tmp_path / 'a' / 'out' / 'AGGREGATE.json'
    with pytest.raises(IND.IndependentError, match='exists'):
        IND.run(tmp_path / 'a' / 'run', agg, out, work=tmp_path / 'a' / 'w', root=tmp_path, inp=INP)


def test_budget_and_resumption(tmp_path):
    ok, agg = T.run(tmp_path)
    out = tmp_path / 'out' / 'INDEPENDENT.json'
    assert not IND.run(tmp_path / 'run', agg, out, budget=0.0, work=tmp_path / 'w', root=tmp_path, inp=INP)
    assert not out.exists()
    assert IND.run(tmp_path / 'run', agg, out, work=tmp_path / 'w', root=tmp_path, inp=INP)
    assert len(list((tmp_path / 'w').glob('*.json'))) == 2
