"""Counterexamples of the reviews of the prevalence design drafts v03, v04 and v05, on fictitious data only: every case is run
on the current scripts/prevalence_classify_v01.py and, when given, on an earlier copy of that file; the outputs are written
as JSON. No corpus or benchmark list is used.

    python3 scripts/prevalence_review_cases_v01.py --earlier <earlier prevalence_classify_v01.py> --out <file.json>
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WINDOWS = [('2021-06-01', '2021-06-14'), ('2021-08-01', '2021-08-14')]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def days(start, n):
    d0 = date.fromisoformat(start)
    return [(d0 + timedelta(days=i)).isoformat() for i in range(n)]


def model_with(copies, complete=True, **extra):
    return dict(dict(sources={'Src': 'present'}, series_listed={'Src': True}, series_list_complete={'Src': complete},
                     series=[dict(dict(source='Src', precision=1.0), **c) for c in copies]), **extra)


def ev(**kw):
    return dict(dict(source='Src', item='x', windows=WINDOWS, values=None, precision=1.0), **kw)


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, set):
        return sorted(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def attempt(f):
    try:
        return plain(f())
    except AttributeError as e:                                             # a rule this version does not have
        return f'not available: {e}'
    except Exception as e:                                                  # a refusal is an outcome
        return f'refused: {e}'


def pick(r, keys=('category', 'possible', 'observed', 'sibling', 'trained_time', 'identity', 'conflicts')):
    return {k: r.get(k) for k in keys if k in r}


def cases(V):
    relaxed_ok = 'divergence_as_different' in inspect.signature(V.classify).parameters
    takes_possible = 'possible' in inspect.signature(V.shares).parameters
    out = {}
    ts = days('2020-01-01', 128)
    rng = np.random.default_rng(1)
    base = {t: float(v) for t, v in zip(ts, np.round(1000 + rng.normal(0, 30, 128).cumsum()))}
    for k in (64, 65):
        rev = dict(base)
        for t in ts[:k]:
            rev[t] += 1.0
        m = model_with([dict(item='', values=rev)])
        res = dict(equal_share=attempt(lambda: V.same_by_values(base, rev, 1.0, 1.0)[1]['equal_share']),
                   identity=attempt(lambda: V.identity(dict(item='', values=base, precision=1.0), dict(item='', values=rev, precision=1.0))),
                   main=attempt(lambda: pick(V.classify(ev(values=base), m))))
        if relaxed_ok:
            res['sensitivity_divergence_as_different'] = attempt(lambda: pick(V.classify(ev(values=base), m, divergence_as_different=True)))
        out[f'v04_review_1_revised_copy_{k}_of_128_days'] = res
    r = V.classify(ev(item='a'), model_with([dict(item='a', timestamps=days('2019-01-01', 100))], complete=False))
    sh = (V.shares([r['category']], possible=[r['possible']]) if takes_possible else V.shares([r['category']]))['by_series']
    out['v04_review_2_incomplete_list_copy_2019_only'] = dict(result=pick(r), X_share=sh['X'], E_share=sh['E'], F_share=sh['F'])
    holes = {t: (v if i < 32 else float('nan')) for i, (t, v) in enumerate(base.items())}
    out['v04_review_3a_32_valid_of_128_common'] = dict(
        same_by_values=attempt(lambda: V.same_by_values(base, holes, 1.0, 1.0)),
        identity=attempt(lambda: V.identity(dict(item='', values=base, precision=1.0), dict(item='', values=holes, precision=1.0))))
    t130 = days('2020-01-01', 130)
    b = dict(zip(t130, [float(i % 15) if i % 15 < 14 else 15.0 for i in range(130)]))
    a = dict(b)
    for s in [s for s in t130 if b[s] == 13.0][:2]:
        a[s] = 13.5
    out['v04_review_3b_order_of_the_two_series'] = dict(a_then_b=attempt(lambda: V.same_by_values(a, b, 0.5, 1.0)),
                                                         b_then_a=attempt(lambda: V.same_by_values(b, a, 1.0, 0.5)))
    rec = lambda stamps, complete: dict(coverage=dict(kind='points', timestamps=stamps, complete=complete))
    early, after = days('2019-01-01', 100), days('2021-09-01', 30)
    out['v04_review_4a_known_from_training_record_only'] = {
        'record_complete_for_the_copy': attempt(lambda: pick(V.classify(ev(item='a'), model_with([dict(item='a', training=rec(early, True))])))),
        'record_a_subset': attempt(lambda: pick(V.classify(ev(item='a'), model_with([dict(item='a', training=rec(early, False))]))))}
    out['v04_review_4b_public_earlier_training_later'] = {
        'public_record_a_subset': attempt(lambda: pick(V.classify(ev(item='a'), model_with(
            [dict(item='a', timestamps=early, complete=False, training=rec(after, False))])))),
        'public_record_complete': attempt(lambda: pick(V.classify(ev(item='a'), model_with(
            [dict(item='a', timestamps=early, complete=True, training=rec(after, False))]))))}
    sc = dict(domain='usgs', family='chronos2', policy='Z', batch='b1')
    lam = {0: (-0.02, 0.05), 1: (0.05, 0.20), 2: (0.30, 0.60)}
    evs = [dict(category='N', freq='D'), dict(category='S', freq='D', bin=0, siblings_partial=True)]
    out['v04_review_5_projection_partial_siblings'] = attempt(lambda: {k: v for k, v in V.projection(evs, lam, sc).items() if k in ('main', 'sensitivity')})
    windows = [(V._parse(s), V._parse(e)) for s, e in WINDOWS]
    if hasattr(V, 'copy_classes'):
        span = attempt(lambda: V.copy_classes(dict(coverage=dict(kind='range', start='2021-01-01', end='2021-12-31')), windows)['possible'])
    else:
        span = attempt(lambda: V.coverage_class(dict(kind='range', start='2021-01-01', end='2021-12-31'), windows))
    k_model = dict(sources={'River K': 'present'}, series_listed={'River K': True}, series_list_complete={'River K': True},
                   series=[dict(source='River K', item='', timestamps=days('2019-01-01', 100), precision=0.01)])
    l_model = dict(sources={'水文站 L': 'present'}, series_listed={'水文站 L': True}, series_list_complete={'水文站 L': True},
                   series=[dict(source='水文站 L', item='站点甲', timestamps=days('2019-01-01', 100), precision=0.01)])
    big = dict(zip(days('2020-01-01', 200), np.round(1e9 + 1000 * np.random.default_rng(11).normal(size=200).cumsum(), 2)))
    out['v03_review_regression'] = dict(
        empty_identifier=attempt(lambda: pick(V.classify(dict(source='River K', item='k2', windows=WINDOWS, values=None, precision=0.01), k_model))),
        cjk_identifiers=attempt(lambda: pick(V.classify(dict(source='水文站 L', item='站点乙', windows=WINDOWS, values=None, precision=0.01), l_model))),
        start_and_end_only_spanning_the_windows=span,
        half_unit_at_1e9_precision_001=attempt(lambda: V.same_by_values(big, {t: v + 0.5 for t, v in big.items()}, 0.01, 0.01)[0]),
        dataset_weighted_share_among_present=attempt(lambda: V.shares(['X', 'S'], datasets=['a', 'b'], siblings=['yes', 'yes'])['by_dataset'].get('sibling_among_present')))
    june2 = [('2021-06-02', '2021-06-02')]
    ev2 = lambda **kw: dict(dict(source='Src', item='a', windows=june2, values=None, precision=1.0), **kw)
    cont = lambda s, e, complete: dict(kind='continuous', start=s, end=e, complete=complete, step='D')
    points = lambda stamps, complete: dict(kind='points', timestamps=stamps, complete=complete)

    def with_share(m, e):
        r = V.classify(e, m)
        return dict(result=pick(r), X_share=V.shares([r['category']], possible=[r['possible']])['by_series']['X'])
    out['v05_review_1a_complete_points_and_a_continuous_record'] = {
        'points_1_and_3_of_june': attempt(lambda: with_share(model_with([dict(
            item='a', coverage=points(['2021-06-01', '2021-06-03'], True), training=dict(coverage=cont('2021-06-01', '2021-06-03', False)))]), ev2())),
        'points_1_2_and_3_of_june': attempt(lambda: with_share(model_with([dict(
            item='a', coverage=points(['2021-06-01', '2021-06-02', '2021-06-03'], True),
            training=dict(coverage=cont('2021-06-01', '2021-06-03', False)))]), ev2()))}
    out['v05_review_1b_reading_on_the_target_day_and_a_complete_list_of_2019'] = attempt(lambda: with_share(model_with([dict(
        item='a', values={'2021-06-02': 5.0, '2019-03-01': 4.0}, complete=False, coverage=points(days('2019-01-01', 100), True))]), ev2()))
    out['v05_review_1c_training_start_and_end_only_start_on_the_target_day'] = attempt(lambda: pick(V.classify(ev2(), model_with(
        [dict(item='a', training=dict(coverage=dict(kind='range', start='2021-06-02', end='2021-07-31')))]))))
    v = dict(zip(days('2020-01-01', 128), np.round(1000 + np.random.default_rng(2).normal(0, 30, 128).cumsum())))
    out['v05_review_2_two_canonical_stations_with_identical_readings'] = {
        'no_resolution': attempt(lambda: pick(V.classify(ev2(item='A', values=dict(v)), model_with([dict(item='B', values=dict(v))])))),
        'source_confirms_two_entities': attempt(lambda: pick(V.classify(ev2(item='A', values=dict(v)), model_with(
            [dict(item='B', values=dict(v))], distinct_entities={'Src': [['A', 'B']]}))))}
    as_string = model_with([dict(item='z', timestamps=days('2019-01-01', 10))])
    as_string['series_list_complete'] = {'Src': 'false'}
    out['v05_review_3_list_completeness_flag'] = {
        'false': attempt(lambda: pick(V.classify(ev2(), model_with([dict(item='z', timestamps=days('2019-01-01', 10))], complete=False)))),
        'string_false': attempt(lambda: pick(V.classify(ev2(), as_string)))}
    out['v05_rule_upper_bound_of_I_complete_list_candidate_dated_2019'] = attempt(lambda: with_share(
        model_with([dict(item='', timestamps=days('2019-01-01', 100))]), ev2()))
    two = [('2021-06-01', '2021-06-14'), ('2021-12-01', '2021-12-14')]
    t360 = days('2021-01-01', 360)
    a = dict(zip(t360, 50 + np.random.default_rng(12).normal(0, 5, 360).cumsum()))
    b = {d: (x if d < '2021-06-01' else 200.0 - x) for d, x in a.items()}
    out['v05_rule_origin_of_the_similarity'] = dict(
        r_at_2021_06_01=attempt(lambda: V.similarity_daily(a, b, date(2021, 6, 1), 'other')),
        r_at_2021_12_01=attempt(lambda: V.similarity_daily(a, b, date(2021, 12, 1), 'other')),
        sibling_similarity=attempt(lambda: V.sibling_similarity(dict(source='Src', item='a', windows=list(reversed(two)), values=a,
                                                                     precision=0.01), [dict(item='b', values=b)], 'other')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--earlier', help='an earlier copy of prevalence_classify_v01.py to run the same cases on')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    current = HERE / 'prevalence_classify_v01.py'
    runs = {'current': (current, load(current, 'prevalence_current'))}
    if args.earlier:
        runs['earlier'] = (Path(args.earlier), load(args.earlier, 'prevalence_earlier'))
    results = {name: cases(mod) for name, (_, mod) in runs.items()}
    rel = lambda p: Path(p).resolve().relative_to(HERE.parent).as_posix()          # paths inside the project
    doc = dict(generated_utc=datetime.now(timezone.utc).isoformat(), data='fictitious only; no corpus or benchmark list',
               scripts={name: dict(path=rel(p), sha256=sha256(p)) for name, (p, _) in runs.items()},
               case_script=dict(path=rel(__file__), sha256=sha256(__file__)),
               cases={c: {name: results[name][c] for name in results} for c in results['current']})
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for c, by in doc['cases'].items():
        print(c)
        for name, v in by.items():
            print(f'  {name}: {json.dumps(v, ensure_ascii=False)}')


if __name__ == '__main__':
    main()
