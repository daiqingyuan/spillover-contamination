"""Tests of scripts/prevalence_aggregate_v01.py on fictitious records and fictitious inputs (and of its input reading on
the pinned documents and label files, which holds no evaluation data): the frozen statistics receive the records
unchanged, the label bounds, unit classes, verdicts and the fev-bench consistency table follow the rules, the similarity
and the projection are reported as specified, and incomplete or inconsistent records are refused."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_aggregate_v01 as A  # noqa: E402
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402

DEFAULTS = dict(X=(['X'], 'X', 'no'), E=(['E'], 'E', 'unknown'), F=(['F'], 'F', 'yes'), T=(['X', 'E'], 'T', 'no'),
                I=(['X', 'F'], None, 'unknown'), S=(None, None, 'yes'), D=(None, None, 'unknown'), N=(None, None, 'no'),
                U=(None, None, 'unknown'))
DAILY = dict(kind='daily', origin='2020-01-01T00:00:00', r=0.7, bin=2, computed=2, siblings=3, siblings_partial=True)
DAILY_MID = dict(kind='daily', origin='2020-01-01T00:00:00', r=0.4, bin=1, computed=1, siblings=1, siblings_partial=False)
DESC = dict(kind='descriptive', freq='H', r=0.2, computed=1, siblings=1, siblings_partial=False)
DESC_F = dict(kind='descriptive', freq='H', r=0.65, computed=2, siblings=2, siblings_partial=False)
NOT_COMPUTABLE = dict(kind='not computable', reason='placeholder axis', siblings=2)


def cls(category, conflicts=None, trained_time=None):
    possible, observed, sibling = DEFAULTS[category]
    evidence = 'series' if category in 'XEFTIS' else 'source' if category == 'D' else None
    return dict(category=category, possible=possible, observed=observed, evidence=evidence,
                source_basis=None if category == 'U' else 'documented', identity='identifier' if category in 'XEFT' else None,
                sibling=sibling, sibling_evidence='series' if category in 'SF' else None, trained_time=trained_time,
                conflicts=conflicts)


# (source, entry, benchmark, row, freq, tasks, category, similarity, sensitivity category)
SERIES = [
    ('SRC_A', 'G1', 'GIFT-Eval', 0, 'D', None, 'X', None, None),
    ('SRC_A', 'G1', 'GIFT-Eval', 1, 'D', None, 'S', DAILY, None),
    ('SRC_A', 'G1', 'GIFT-Eval', 2, 'D', None, 'N', None, None),
    ('SRC_A', 'G1', 'GIFT-Eval', 3, 'D', None, 'I', None, 'S'),
    ('SRC_B', 'G2', 'GIFT-Eval', 0, '1h', None, 'E', None, None),
    ('SRC_B', 'G2', 'GIFT-Eval', 1, '1h', None, 'S', DESC, None),
    ('SRC_B', 'G2', 'GIFT-Eval', 2, '1h', None, 'T', None, None),
    ('SRC_B', 'G2', 'GIFT-Eval', 3, '1h', None, 'U', None, None),
    ('SRC_A', 'C1', 'Chronos Benchmark II', 0, 'D', [0], 'N', None, None),
    ('SRC_A', 'C1', 'Chronos Benchmark II', 1, 'D', [0], 'S', DAILY_MID, None),
    ('SRC_A', 'C2', 'Chronos Benchmark II', 0, '1W', [1], 'D', None, None),
    ('SRC_A', 'C2', 'Chronos Benchmark II', 1, '1W', [1], 'N', None, None),
    ('SRC_B', 'V1', 'fev-bench', 0, '1h', [0], 'X', None, None),
    ('SRC_B', 'V1', 'fev-bench', 1, '1h', [0], 'N', None, None),
    ('SRC_B', 'V2', 'fev-bench', 0, '1h', [1], 'S', NOT_COMPUTABLE, None),
    ('SRC_B', 'V2', 'fev-bench', 1, '1h', [2], 'N', None, None),
    ('SRC_B', 'V2', 'fev-bench', 2, '1h', [1, 2], 'F', DESC_F, None),
]
INP = dict(
    entries={'G1': dict(benchmark='GIFT-Eval', name='alpha/D', details=''), 'G2': dict(benchmark='GIFT-Eval', name='beta/H', details=''),
             'C1': dict(benchmark='Chronos Benchmark II', name='gamma', details=''),
             'C2': dict(benchmark='Chronos Benchmark II', name='delta', details=''),
             'V1': dict(benchmark='fev-bench', name='eps', details=''), 'V2': dict(benchmark='fev-bench', name='zeta', details='')},
    gift_configs={'G1': ['alpha/D/short'], 'G2': ['beta/H/long', 'beta/H/medium', 'beta/H/short']},
    zs=['beta/H/long', 'beta/H/medium', 'beta/H/short'],
    fev_tasks=['eps', 'zeta_a', 'zeta_b', 'empty'],
    fev_trained={'Chronos-2': [False, False, False, False], 'TimesFM 2.5': [False, True, False, False],
                 'Moirai-2': [True, False, None, False], 'TiRex': [False, False, False, False]},
    files={})
SCENARIO = [dict(domain='fictitious', family='f', policy='p', batch='b', lambda_sib={'0': [0.1, 0.2], '1': [0.2, 0.3], '2': [0.3, 0.5]})]


def records(skip=None, duplicate=False):
    out = {}
    for model in A.MODELS:
        for k, (src, entry, bench, row, freq, tasks, cat, sim, sens) in enumerate(SERIES):
            if skip == (model, k):
                continue
            rec = dict(key=f'{model}|{entry}|{row}|1', model=model, entry=entry, benchmark=bench, row=row, variable=1,
                       tasks=tasks, freq=freq, main=cls(cat, conflicts=['abc'] if k == 2 else None),
                       sensitivity=cls(sens or cat), similarity=sim, verified='every copy' if k == 0 else None)
            out.setdefault(src, []).append(rec)
            if duplicate and k == 0:
                out[src].append(rec)
    return out


def write_run(tmp_path, recs, done=('SRC_A', 'SRC_B')):
    rundir = tmp_path / 'run'
    (rundir / 'sources').mkdir(parents=True)
    for src, rs in recs.items():
        (rundir / 'sources' / f'{src}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rs), encoding='utf-8')
        if src in done:
            (rundir / 'sources' / f'{src}.done').write_text(json.dumps(dict(source=src, records=len(rs), info=dict(dropped={}))),
                                                             encoding='utf-8')
    return rundir


def run(tmp_path, recs=None, scenarios=None, **kw):
    rundir = write_run(tmp_path, recs or records())
    out = tmp_path / 'out' / 'AGGREGATE.json'
    sc = None
    if scenarios:
        sc = tmp_path / 'scenarios.json'
        sc.write_text(json.dumps(scenarios), encoding='utf-8')
    ok = A.run(rundir, out, sc, work=tmp_path / 'work', root=tmp_path, sources=['SRC_A', 'SRC_B'], inp=INP, **kw)
    return ok, out


def test_shares_receive_the_records_unchanged(tmp_path):
    ok, out = run(tmp_path)
    assert ok
    res = json.loads(out.read_text(encoding='utf-8'))
    gift = [s for s in SERIES if s[2] == 'GIFT-Eval']
    order = sorted(range(len(gift)), key=lambda i: 0 if gift[i][0] == 'SRC_A' else 1)
    gift = [gift[i] for i in order]
    expect = F.shares([s[6] for s in gift], datasets=[s[1] for s in gift], siblings=[DEFAULTS[s[6]][2] for s in gift],
                      similarity_computable=[s[7] is not None and s[7].get('r') is not None for s in gift],
                      trained_times=[None] * len(gift), possible=[DEFAULTS[s[6]][0] for s in gift],
                      observed=[DEFAULTS[s[6]][1] for s in gift], conflicts=[1 if s[1] == 'G1' and s[3] == 2 else 0 for s in gift])
    got = res['shares']['GIFT-Eval']['Moirai-2']['main']
    assert json.loads(json.dumps(expect)) == got
    assert got['by_series']['series_with_identity_conflicts'] == 1 and got['by_series']['similarity_computable'] == 2
    sens = res['shares']['GIFT-Eval']['Moirai-2']['sensitivity']['by_series']['counts']
    assert sens['S'] == got['by_series']['counts']['S'] + 1 and sens['I'] == 0
    assert res['series'] == {b: dict.fromkeys(A.MODELS, n) for b, n in (('GIFT-Eval', 8), ('Chronos Benchmark II', 4), ('fev-bench', 5))}
    assert res['verification']['GIFT-Eval']['TiRex'] == {'every copy': 1, 'not sampled': 7}
    assert res['run']['records'] == 4 * len(SERIES) and res['run']['evaluation_series'] == len(SERIES)
    ev = res['evidence']['GIFT-Eval']['TiRex']
    assert ev['evidence'] == {'X': {'series': 1}, 'E': {'series': 1}, 'T': {'series': 1}, 'I': {'series': 1}, 'S': {'series': 2},
                              'N': {'none': 1}, 'U': {'none': 1}}
    assert ev['identity']['X'] == {'identifier': 1} and ev['source_basis']['U'] == {'none': 1}
    assert ev['sibling_evidence']['S'] == {'series': 2}


def test_labels_follow_the_rules(tmp_path):
    ok, out = run(tmp_path)
    labels = {L['id']: L for L in json.loads(out.read_text(encoding='utf-8'))['labels']}
    b1 = labels['L1']['bounds']
    assert (b1['n'], b1['contradicted']['lower'], b1['contradicted']['upper'], b1['outside']['lower'], b1['outside']['upper'],
            b1['unexposed']['lower'], b1['unexposed']['upper']) == (8, 1, 4, 3, 6, 1, 3)
    assert labels['L1']['verdict']['code'] == 'inconsistent'
    assert labels['L1']['units']['per_unit'] == {'alpha/D/short': 'determined_contradiction', 'beta/H/long': 'possible_contradiction',
                                                 'beta/H/medium': 'possible_contradiction', 'beta/H/short': 'possible_contradiction'}
    assert labels['L1']['outside_S'] == dict(S=2, S_daily=1, S_daily_similarity_computable=1, S_daily_highest_stratum=1)
    assert labels['L3']['role'] == 'report only' and 'bounds' not in labels['L3'] and 'verdict' not in labels['L3']
    assert labels['L3']['contradicted_upper']['count'] == 4 and labels['L3']['outside']['lower'] == 3
    assert labels['L4']['series'] == 8 and 'bounds' not in labels['L4'] and labels['L4']['reason'] == A.NOT_COMPARED
    b5 = labels['L5']['bounds']
    assert labels['L5']['series'] == 4 and (b5['contradicted']['lower'], b5['contradicted']['upper'], b5['outside']['lower']) == (2, 3, 1)
    assert labels['L5']['units']['counts']['determined_contradiction'] == 3 and len(labels['L5']['units']['per_unit']) == 3
    b6 = labels['L6']['bounds']
    assert (b6['contradicted']['lower'], b6['contradicted']['upper'], b6['outside']['lower'], b6['unexposed']['lower']) == (0, 1, 1, 2)
    assert labels['L6']['verdict']['code'] == 'not_excluded'
    assert labels['L6']['units']['per_unit'] == {'gamma': 'outside_only', 'delta': 'possible_contradiction'}
    assert labels['L8']['series'] == 5 and labels['L8']['units']['per_unit'] == {
        '0': 'determined_contradiction', '1': 'determined_contradiction', '2': 'determined_contradiction', '3': A.NO_SERIES}
    assert labels['L9']['series'] == 4 and set(labels['L9']['units']['per_unit']) == {'0', '2', '3'}
    assert labels['L10']['series'] == 2 and labels['L10']['bounds']['contradicted']['lower'] == 1
    assert set(labels['L10']['units']['per_unit']) == {'1', '3'}
    rows = [(c, DEFAULTS[c][0]) for c in ('X', 'S', 'N', 'I', 'E', 'S', 'T', 'U')]
    assert b1 == json.loads(json.dumps(R.label_bounds(rows, 'A')))


def test_fev_consistency_table(tmp_path):
    ok, out = run(tmp_path)
    table = json.loads(out.read_text(encoding='utf-8'))['fev_consistency']
    moirai = table['Moirai-2']['table']
    assert moirai['True']['determined_contradiction'] == 1 and moirai['False']['determined_contradiction'] == 1
    assert moirai['False'][A.NO_SERIES] == 1 and moirai['absent']['determined_contradiction'] == 1
    assert [t['trained_on_this_dataset'] for t in table['Moirai-2']['tasks']] == [True, False, None, False]


def test_similarity_and_projection(tmp_path):
    ok, out = run(tmp_path, scenarios=SCENARIO)
    res = json.loads(out.read_text(encoding='utf-8'))
    sim = res['similarity']['GIFT-Eval']['TiRex']
    assert sim['without_siblings'] == 6 and sim['daily']['strata'] == [0, 0, 1] and sim['daily']['siblings_partial'] == 1
    assert sim['descriptive'] == {'H': dict(series=1, computed=1, not_computed=0, strata=[1, 0, 0], siblings_partial=0,
                                            quartiles=[0.2] * 5)}
    assert res['similarity']['fev-bench']['TiRex']['not_computable'] == {'placeholder axis': 1}
    assert res['similarity']['fev-bench']['TiRex']['descriptive']['H']['strata'] == [0, 0, 1]      # r = 0.65
    series = [dict(category=s[6], freq=s[4], bin=s[7]['bin'] if s[7] and s[7]['kind'] == 'daily' else None,
                   siblings_partial=bool(s[7] and s[7].get('siblings_partial'))) for s in SERIES if s[2] == 'GIFT-Eval']
    sc = SCENARIO[0]
    expect = F.projection(series, {int(k): v for k, v in sc['lambda_sib'].items()}, {k: sc[k] for k in F.SCENARIO_KEYS})
    got = res['projection']['GIFT-Eval']['Chronos-2'][0]
    assert got['main'] == json.loads(json.dumps(expect))['main'] and got['main']['interval'] == pytest.approx([0.15, 0.25])
    labels = {L['id']: L for L in res['labels']}
    assert labels['L6']['projection'][0]['main']['projected'] == 2


def test_projection_without_scenarios_gives_counts(tmp_path):
    ok, out = run(tmp_path)
    p = json.loads(out.read_text(encoding='utf-8'))['projection']['GIFT-Eval']['TiRex'][0]
    assert p['main'] is None and p['counts']['daily']['S'] == 1 and p['counts']['not_daily'] == 4


def test_refusals(tmp_path):
    with pytest.raises(A.AggregateError, match='appears twice'):
        run(tmp_path / 'a', recs=records(duplicate=True))
    with pytest.raises(A.AggregateError, match='lacks the record of a model'):
        run(tmp_path / 'b', recs=records(skip=('TiRex', 3)))
    rundir = write_run(tmp_path / 'c', records(), done=('SRC_A',))
    with pytest.raises(A.AggregateError, match='Sources not finished'):
        A.run(rundir, tmp_path / 'c' / 'out.json', work=tmp_path / 'c' / 'work', root=tmp_path, sources=['SRC_A', 'SRC_B'], inp=INP)
    ok, out = run(tmp_path / 'd')
    with pytest.raises(A.AggregateError, match='exists'):
        A.run(tmp_path / 'd' / 'run', out, work=tmp_path / 'd' / 'work', root=tmp_path, sources=['SRC_A', 'SRC_B'], inp=INP)


def test_budget_and_resumption(tmp_path):
    ok, out = run(tmp_path, budget=0.0)
    assert not ok and not out.exists() and not list((tmp_path / 'work').glob('*.npz'))
    ok = A.run(tmp_path / 'run', out, work=tmp_path / 'work', root=tmp_path, sources=['SRC_A', 'SRC_B'], inp=INP)
    assert ok and out.exists() and len(list((tmp_path / 'work').glob('*.npz'))) == 2


def test_compact_lines_round_trip():
    recs = records()['SRC_B']
    arrays, strings = A.compact_lines([json.dumps(r).encode() for r in recs])
    k = next(i for i, r in enumerate(recs) if r['main']['category'] == 'T')
    assert A._possible(int(arrays['m_poss'][k])) == ['X', 'E'] and F.CATEGORIES[arrays['m_cat'][k]] == 'T'
    j = next(i for i, r in enumerate(recs) if r['similarity'] == NOT_COMPUTABLE)
    assert arrays['sim_kind'][j] == 2 and np.isnan(arrays['sim_r'][j]) and strings['sim_reason'][arrays['sim_reason'][j]] == 'placeholder axis'


def test_inputs_from_the_pinned_files():
    inp = A.inputs()
    assert sum(len(v) for v in inp['gift_configs'].values()) == 97 and len(inp['gift_configs']) == 55
    assert len(inp['zs']) == 81 and set(inp['zs']) <= {c for v in inp['gift_configs'].values() for c in v}
    assert len(inp['fev_tasks']) == 100 and len(set(inp['fev_tasks'])) == 100 and None not in inp['fev_tasks']
    counts = {m: (v.count(False), v.count(True), v.count(None)) for m, v in inp['fev_trained'].items()}
    assert counts == {'Chronos-2': (100, 0, 0), 'TimesFM 2.5': (90, 10, 0), 'Moirai-2': (72, 28, 0), 'TiRex': (99, 1, 0)}
    assert sum(a['benchmark'] == 'Chronos Benchmark II' for a in inp['entries'].values()) == 27
    zs_entries = {code for code, cs in inp['gift_configs'].items() if set(cs) & set(inp['zs'])}
    assert all(set(inp['gift_configs'][c]) <= set(inp['zs']) for c in zs_entries) and len(zs_entries) == 45
