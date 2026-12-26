"""Tests of the GHCN-Daily TMAX acquisition draft (acquire_ghcn_v01) and of the station builder's GHCN adapter, offline."""
import json, sys, urllib.parse
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_ghcn_v01 as G
import prepare_station_worlds_v01 as PW

DESIGN = json.loads(G.DESIGN.read_text())
DAYS = C.dates('2024-01-01', '2026-10-31')


def tmax(seed, common=None):
    """Synthetic TMAX; with common (a seed), the series shares that day-to-day weather signal, as neighbouring stations do."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(DAYS))
    weather = np.random.default_rng(10 ** 6 + (seed if common is None else common)).normal(0, 3, len(DAYS))
    x = 20 + 10 * np.sin(2 * np.pi * t / 365.25) + weather + rng.normal(0, 1, len(DAYS))
    return {d: float(round(v, 1)) for d, v in zip(DAYS, x)}


class FakeNCEI:
    """Station and inventory files, the version file and Access Data Service CSV answers from synthetic series."""
    def __init__(self, stations, inventory, series, flags):
        self.stations, self.inventory, self.series, self.flags, self.urls = stations, inventory, series, flags, []

    def get(self, url, validate=None):
        self.urls.append(url)
        if url.endswith('ghcnd-stations.txt'):
            return '\n'.join(f'{s:<11} {la:8.4f} {lo:9.4f}   10.0    SYNTHETIC' for s, (la, lo) in self.stations.items()).encode('latin-1')
        if url.endswith('ghcnd-inventory.txt'):
            return '\n'.join(f'{s:<11} {self.stations[s][0]:8.4f} {self.stations[s][1]:9.4f} {el:<4} {a:4d} {b:4d}'
                             for s, el, a, b in self.inventory).encode('latin-1')
        if url.endswith('ghcnd-version.txt'):
            return b'GHCN Daily Version 3.35-upd-2026110517\n'
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert q['dataTypes'] == ['TMAX'] and q['format'] == ['csv'] and q['includeAttributes'] == ['true'] and q['units'] == ['metric']
        a, b = q['startDate'][0], q['endDate'][0]
        lines = ['"STATION","DATE","TMAX","TMAX_ATTRIBUTES"']
        for s in q['stations'][0].split(','):
            for d, v in sorted(self.series.get(s, {}).items()):
                if a <= d <= b and v is not None:
                    lines.append(f'"{s}","{d}","{v:.1f}",",{"X" if d in self.flags.get(s, ()) else ""},7,0700"')
        return ('\n'.join(lines) + '\n').encode()


def world(n_pairs=12, n_reserve=30):
    """Pairs 1 km apart, far from each other; reserves elsewhere; inventory lines as published."""
    rng = np.random.default_rng(1)
    stations, inventory, series = {}, [], {}
    for i in range(n_pairs):
        la, lo = -40 + 6 * (i % 10), -170 + 30 * (i // 10)
        for k in (0, 1):
            sid = f'USP{i:04d}{k:03d}'
            stations[sid] = (la, lo + 0.01 * k)
            inventory += [(sid, 'TMAX', 1990, 2026), (sid, 'PRCP', 1990, 2026)]
            series[sid] = tmax(2 * i + k + 1, common=i)
    for j in range(n_reserve):
        sid = f'USR{j:07d}'
        stations[sid] = (60 + 0.2 * j * rng.random(), -60 + 5 * j)
        inventory.append((sid, 'TMAX', 2000, 2026))
        series[sid] = tmax(1000 + j)
    return stations, inventory, series


def test_candidates_exclusions_and_pairs():
    stations, inventory, series = world()
    stations.update(XXDOUBLE001=(-40.0, -169.99), XXSHORT0001=(-40.0, -169.98))
    inventory += [('XXDOUBLE001', 'TMAX', 1990, 2010), ('XXDOUBLE001', 'TMAX', 2012, 2026), ('XXSHORT0001', 'TMAX', 1990, 2025)]
    client = FakeNCEI(stations, inventory, series, {})
    cand = G.candidate_stations(client, 2023, 2026)
    ids = {s['id'] for s in cand}
    assert 'XXDOUBLE001' not in ids and 'XXSHORT0001' not in ids and len(ids) == 24 + 30
    pairs = C.candidate_order(C.mutual_pairs(cand), DESIGN['master_seed'])
    assert sorted(tuple(p[:2]) for p in pairs) == [(f'USP{i:04d}000', f'USP{i:04d}001') for i in range(12)]
    assert all(p[3] == 1 for p in pairs)


def test_flags_count_as_missing_in_s_but_not_in_a(tmp_path):
    stations, inventory, series = world()
    flags = {'USP0000000': {'2025-03-01'},            # inside the S1 full window: member fails S1, the pair is dropped
             'USP0001000': {'2026-05-20', '2026-10-05'}}   # after the screening cutoff: S unaffected, A ignores flags
    for sid in ('USP0002000', 'USP0002001'):   # identical 0.0 values on two days in three
        series[sid] = {d: (0.0 if i % 3 != 2 else v) for i, (d, v) in enumerate(series[sid].items())}
    series['USP0003001'] = dict(series['USP0003001'], **{'2026-07-01': None})   # a missing record after the cutoff: fails A
    client = FakeNCEI(stations, inventory, series, flags)
    report, log, passed, cand = G.acquire(client, DESIGN, 'formal')
    by_pair = {tuple(r['pair']): r for r in log}
    r0 = by_pair[('USP0000000', 'USP0000001')]
    assert not r0['passed'] and r0['member_0']['S1'] is False and r0['member_0']['A'] is True
    r1 = by_pair[('USP0001000', 'USP0001001')]
    assert r1['passed'] and r1['member_0']['A'] is True
    assert by_pair[('USP0002000', 'USP0002001')]['degenerate'] is True        # identical 0.0 values count
    r3 = by_pair[('USP0003000', 'USP0003001')]
    assert not r3['passed'] and r3['member_1']['A'] is False and r3['member_1']['passed'] is True
    p1 = next(p for p in passed if p['pair'] == ['USP0001000', 'USP0001001'])
    assert p1['flagged_dates']['USP0001000'] == ['2026-05-20', '2026-10-05'] and p1['series']['USP0001000']['2026-05-20'] is not None
    assert report['passed'] == 9 and report['ghcnd_version'].startswith('GHCN Daily Version')
    assert all(q['startDate'] == ['2024-01-01'] and q['endDate'] == ['2026-10-31'] for u in client.urls if 'services/data' in u
               for q in [urllib.parse.parse_qs(urllib.parse.urlparse(u).query)])


def test_stop_rule_and_fetched_after_stop():
    stations, inventory, series = world()
    client = FakeNCEI(stations, inventory, series, {})
    report, log, passed, cand = G.acquire(client, DESIGN, 'formal', limit_pairs=3)
    assert len(passed) == 3 and [p['order'] for p in passed] == [0, 1, 2]
    assert [r.get('fetched_after_stop', False) for r in log] == [False, False, False, True, True]
    assert report['screened'] == 3


def test_feasibility_reads_only_through_the_cutoff():
    stations, inventory, series = world()
    flags = {'USR0000003': {'2025-01-10'}}              # inside the previous-year probe window: the reserve fails S1
    client = FakeNCEI(stations, inventory, series, flags)
    rep = G.acquire(client, DESIGN, 'feasibility')
    ends = {urllib.parse.parse_qs(urllib.parse.urlparse(u).query)['endDate'][0] for u in client.urls if 'services/data' in u}
    assert ends == {'2026-04-30'}
    assert rep['sampled_pairs'] == 12 and rep['pair_counts']['pair_passed'] == 12 and rep['pair_counts']['S1'] == 24
    assert rep['sampled_reserves'] == 30 and rep['reserve_counts']['passed'] == 29 and rep['reserve_counts']['S1'] == 29


def test_rehearsal_shift_uses_2020_dates():
    stations, inventory, series = world(n_pairs=2, n_reserve=2)
    shifted = {s: {C.shift_date(d, C.REHEARSAL_SHIFT_DAYS): v for d, v in x.items()} for s, x in series.items()}
    inventory = [(s, el, a, 2020 if b == 2026 else b) for s, el, a, b in inventory]
    client = FakeNCEI(stations, inventory, shifted, {})
    report, log, passed, cand = G.acquire(client, DESIGN, 'rehearsal')
    assert report['shift_days'] == C.REHEARSAL_SHIFT_DAYS and report['passed'] == 2
    q = [urllib.parse.parse_qs(urllib.parse.urlparse(u).query) for u in client.urls if 'services/data' in u]
    assert {x['startDate'][0] for x in q} == {'2018-01-01'} and {x['endDate'][0] for x in q} == {'2020-10-31'}


def builder_inputs(tmp_path, n_pairs=260, n_reserve=560, flagged_reserves=(), unit_flags=None):
    rng = np.random.default_rng(0)
    stations, series, pairs, log, passed, flags = [], {}, [], [], [], {}
    for i in range(n_pairs):
        lo, la = -120 + 50 * rng.random(), 25 + 20 * rng.random()
        a, b = f'P{i:04d}a', f'P{i:04d}b'
        for k, sid in enumerate((a, b)):
            stations.append(dict(id=sid, lon=lo + 0.01 * k, lat=la))
            series[sid] = tmax(2 * i + k + 1, common=i)
        pairs.append(dict(order=i, pair=[a, b], distance_km=1.0, tier=1))
        log.append(dict(order=i, pair=[a, b], passed=True))
        fd = {a: sorted((unit_flags or {}).get(a, [])), b: sorted((unit_flags or {}).get(b, []))}
        passed.append(dict(order=i, pair=[a, b], distance_km=1.0, tier=1, series={a: series[a], b: series[b]}, flagged_dates=fd))
    for j in range(n_reserve):
        sid = f'R{j:04d}'
        stations.append(dict(id=sid, lon=-120 + 50 * rng.random(), lat=25 + 20 * rng.random()))
        series[sid] = tmax(10000 + j)
        if j in flagged_reserves:
            flags[sid] = {'2025-01-15'}
    acq = tmp_path / 'acq'
    acq.mkdir()
    (acq / 'candidates.json').write_text(json.dumps(dict(stations=sorted(stations, key=lambda s: s['id']), pairs=pairs)))
    (acq / 'screening_log.json').write_text(json.dumps(log))
    (acq / 'passed_pairs.json').write_text(json.dumps(passed))
    return acq, FakeNCEI({}, [], series, flags), series


def test_builder_ghcn_adapter_screening_view_and_target_flags(tmp_path):
    flagged = set(range(0, 560, 9))
    acq, client, series = builder_inputs(tmp_path, flagged_reserves=flagged, unit_flags={'P0000a': ['2026-05-20']})
    built = PW.construct(DESIGN, 'formal', acq, client, 'ghcn')
    assert built['W'] == 8 and built['domain'] == 'ghcn'
    used = {r for m in built['main'] for r in m}
    assert not used & {f'R{j:04d}' for j in flagged}               # a flagged value in a reserve window counts as missing
    PW.world_files(built, 0, tmp_path / 'out')
    meta = json.loads((tmp_path / 'out/world_01/world_metadata.json').read_text())
    with np.load(tmp_path / 'out/world_01/target_flags.npz') as z:
        tf = {k: z[k] for k in z.files}
    with np.load(tmp_path / 'out/world_01/evaluation.npz') as z:
        ev = {k: z[k] for k in z.files}
    units = [u['station'] for u in meta['units']]
    assert set(tf) == {'pre_target', 'post_near_target', 'post_far_target'} and tf['post_near_target'].shape == (64, 16)
    if 'P0000a' in units:
        i = units.index('P0000a')
        day = C.dates(*built['windows']['post_near_target']).index('2026-05-20')
        assert tf['post_near_target'][i, day] and tf['post_near_target'].sum() == 1
        assert ev['post_near_target'][i, day] == np.float32(series['P0000a']['2026-05-20'])   # the published value is kept
    else:
        assert not any(v.any() for v in tf.values())
    a, b = meta['units'][0]['station'], meta['units'][1]['station']
    W = built['windows']
    x, y = np.diff(C.values_in(series[a], *W['pre_context'])), np.diff(C.values_in(series[b], *W['pre_context']))
    assert abs(meta['units'][0]['similarity'] - float(np.corrcoef(x, y)[0, 1])) < 1e-12   # raw values, no log


def test_lag_one_copy_is_dropped_before_the_cutoff_rule_runs_out():
    stations, inventory, series = world()
    days = C.dates('2025-01-01', '2025-01-31')
    for i in range(1, 21):                      # USP0004001 reads USP0004000's value of the previous day for 20 days
        series['USP0004001'][days[i]] = series['USP0004000'][days[i - 1]]
    client = FakeNCEI(stations, inventory, series, {})
    report, log, passed, cand = G.acquire(client, DESIGN, 'formal')
    r = next(r for r in log if r['pair'] == ['USP0004000', 'USP0004001'])
    assert r['copied'] is True and r['longest_lagged_identical_run'] >= 20 and r['degenerate'] is False and not r['passed']
    assert r['member_0']['passed'] and r['member_1']['passed']
    assert all(x['copied'] is False for x in log if x['pair'] != ['USP0004000', 'USP0004001'])


def test_units_removed_by_a_are_collected_and_reported(tmp_path):
    import report_a_removed_v01 as RA
    stations, inventory, series = world(n_pairs=40)
    series['USP0005001'] = dict(series['USP0005001'], **{'2026-07-01': None})          # fails A, not a reporting delay
    series['USP0006000'] = dict(series['USP0006000'], **{'2026-10-10': None, '2026-10-12': None})   # fails A after 2026-10-06
    client = FakeNCEI(stations, inventory, series, {})
    collect = {}
    report, log, passed, cand = G.acquire(client, DESIGN, 'formal', None, collect)
    removed = collect['a_removed']
    assert sorted(r['pair'][0] for r in removed) == ['USP0005000', 'USP0006000']
    by = {r['pair'][0]: r for r in removed}
    assert by['USP0005000']['missing_target_dates'] == {'USP0005000': [], 'USP0005001': ['2026-07-01']}
    assert by['USP0006000']['missing_target_dates']['USP0006000'] == ['2026-10-10', '2026-10-12']
    acq = tmp_path / 'acq'
    acq.mkdir()
    (acq / 'passed_pairs.json').write_text(json.dumps(passed))
    (acq / 'a_removed_pairs.json').write_text(json.dumps(removed))
    r = RA.report('ghcn', 'formal', acq)
    assert r['counts'] == dict(selected_units=64, removed_pairs=2, units_failing_A=2, siblings_removed_with_them=2, possibly_reporting_delay=1)
    assert r['delayed_reporting_threshold'] == '2026-10-06' and r['worlds_for_selected'] == 1
    assert r['selected']['n'] == 64 and set(r['standardized_mean_difference_failing_vs_selected']) >= {'level_mean', 'scale_lag7'}


def test_freeze_pins_the_snapshot_and_formal_mode_checks_it(tmp_path):
    import shutil
    import acquire_usgs_v01 as U
    import station_freeze_v01 as F
    root = tmp_path / 'project'
    for rel in F.CODE + F.RECORDS + ('protocol/ghcn_design_v01.json',):
        if (ROOT / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, root / rel)
    tests_log = tmp_path / 'tests.txt'
    tests_log.write_text('22 passed\n')
    stations, inventory, series = world()
    fake = FakeNCEI(stations, inventory, series, {})
    rec = F.freeze('ghcn', tests_log, root=root, opener=lambda url: (200, fake.get(url)), numpy_version='2.2.6')
    design = json.loads((root / 'protocol/ghcn_design_v01.json').read_text())
    assert design['status'] == 'frozen_before_formal_acquisition' and rec['candidate_stations'] == 54 and len(rec['snapshot']) == 2
    out_raw = tmp_path / 'formal/raw'
    F.formal_setup('ghcn', out_raw, root=root, numpy_version='2.2.6')
    run = U.Client(out_raw, opener=lambda url: (_ for _ in ()).throw(AssertionError('network used: ' + url)), sleep=lambda s: None)
    assert len(G.candidate_stations(run, 2023, 2026)) == 54                         # served from the pinned snapshot only
    F.snapshot_check('ghcn', out_raw, rec)
    with pytest.raises(RuntimeError, match='numpy'):
        F.formal_setup('ghcn', out_raw, root=root, numpy_version='2.5.3')
    (root / 'scripts/report_a_removed_v01.py').write_text('# changed\n')
    with pytest.raises(RuntimeError, match='Code differs'):
        F.formal_setup('ghcn', out_raw, root=root, numpy_version='2.2.6')


def test_freeze_resumes_after_a_time_budget_stop(tmp_path):
    import shutil
    import station_freeze_v01 as F
    root = tmp_path / 'project'
    for rel in F.CODE + F.RECORDS + ('protocol/ghcn_design_v01.json',):
        if (ROOT / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, root / rel)
    tests_log = tmp_path / 'tests.txt'
    tests_log.write_text('29 passed\n')
    stations, inventory, series = world()
    fake = FakeNCEI(stations, inventory, series, {})
    calls = []

    def stopping(url):
        calls.append(url)
        if len(calls) == 2:
            raise F.TimeBudget('stop')
        return 200, fake.get(url)
    with pytest.raises(F.TimeBudget):
        F.freeze('ghcn', tests_log, root=root, opener=stopping, numpy_version='2.2.6')
    assert not (root / 'protocol/ghcn_freeze_record_v01.json').exists()
    with pytest.raises(RuntimeError, match='snapshot exists'):
        F.freeze('ghcn', tests_log, root=root, opener=lambda url: (200, fake.get(url)), numpy_version='2.2.6')
    rec = F.freeze('ghcn', tests_log, root=root, opener=lambda url: (200, fake.get(url)), numpy_version='2.2.6', resume=True)
    assert rec['candidate_stations'] == 54 and len(rec['snapshot']) == 2
    clock = iter([0.0, 1.0, 9.0]).__next__
    op = F.budgeted(lambda url: (200, b'x'), 5, clock=clock)
    assert op('a') == (200, b'x')
    with pytest.raises(F.TimeBudget):
        op('b')
