"""Tests of the station world builder draft (prepare_station_worlds_v01) on synthetic stations and series, offline."""
import io, json, sys, urllib.parse
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import acquire_usgs_v01 as U
import prepare_station_worlds_v01 as PW

DESIGN = json.loads(U.DESIGN.read_text())
DAYS = C.dates('2024-01-01', '2026-10-31')


def series_for(seed, bad=False):
    rng = np.random.default_rng(seed)
    t = np.arange(len(DAYS))
    x = 50 + 20 * np.sin(t / 30 + seed) + rng.gamma(2.0, 3.0, len(DAYS))
    s = {d: float(round(v, 2)) for d, v in zip(DAYS, x)}
    if bad:   # fails the reserve rules: a gap in the previous-year probe window
        s['2025-01-15'] = None
    return s


class FakeClient:
    """Answers daily CSV requests from synthetic series."""
    def __init__(self, series):
        self.series, self.requests = series, 0

    def get(self, url, validate=None):
        self.requests += 1
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        ids = q['monitoring_location_id'][0].split(',')
        a, b = q['time'][0].split('/')
        lines = ['x,y,monitoring_location_id,time,value,approval_status,qualifier,time_series_id']
        for s in ids:
            for d, v in self.series[s].items():
                if a <= d <= b and v is not None:
                    lines.append(f',,{s},{d},{v},Approved,,ts_{s}')
        return ('\n'.join(lines) + '\n').encode()


def synthetic(tmp_path, n_pairs=300, n_reserve=700, bad_every=0):
    rng = np.random.default_rng(0)
    stations, series, pairs, log, passed = [], {}, [], [], []
    for i in range(n_pairs):
        lon, lat = -120 + 50 * rng.random(), 25 + 20 * rng.random()
        a, b = f'P{i:04d}a', f'P{i:04d}b'
        for k, sid in enumerate((a, b)):
            stations.append(dict(id=sid, lon=lon + 0.01 * k, lat=lat, huc8=f'{i:08d}', series_id=f'ts_{sid}'))
            series[sid] = series_for(2 * i + k + 1)
        pairs.append(dict(order=i, pair=[a, b], distance_km=1.0, tier=1))
        log.append(dict(order=i, pair=[a, b], passed=True))
        passed.append(dict(order=i, pair=[a, b], distance_km=1.0, tier=1, series={a: series[a], b: series[b]}, qualified_dates={a: [], b: []}))
    for j in range(n_reserve):
        sid = f'R{j:04d}'
        stations.append(dict(id=sid, lon=-120 + 50 * rng.random(), lat=25 + 20 * rng.random(), huc8=f'9{j:07d}', series_id=f'ts_{sid}'))
        series[sid] = series_for(10000 + j, bad=bool(bad_every) and j % bad_every == 0)
    acq = tmp_path / 'acq'; acq.mkdir()
    (acq / 'candidates.json').write_text(json.dumps(dict(stations=sorted(stations, key=lambda s: s['id']), pairs=pairs)))
    (acq / 'screening_log.json').write_text(json.dumps(log))
    (acq / 'passed_pairs.json').write_text(json.dumps(passed))
    return acq, FakeClient(series), series


def test_world_count_strata_worlds_and_reserves(tmp_path):
    acq, client, series = synthetic(tmp_path, bad_every=7)
    built = PW.construct(DESIGN, 'formal', acq, client)
    W = built['W']
    assert W == 9 and [h['filled'] for h in built['history']] == [[64] * 9]
    eval_ids = {m for wp in built['worlds'] for p in wp for m in p['pair']}
    assert len(eval_ids) == 64 * W
    for wp in built['worlds']:
        assert [p['stratum'] for p in wp] == [s for s in range(4) for _ in range(8)]
    res = built['reserves']
    units = [[res.stations[sid] for p in wp for sid in p['pair']] for wp in built['worlds']]
    for w, rs in enumerate(built['main']):
        assert len(rs) == 64 == len(set(rs)) and not set(rs) & eval_ids
        assert all(not r.startswith('R') or int(r[1:]) % 7 for r in rs)            # failing candidates are never used
        assert all(res.passes_main(r) for r in rs)
        assert all(min(C.haversine(res.stations[r]['lon'], res.stations[r]['lat'], u['lon'], u['lat']) for u in units[w]) >= PW.BRIDGE_MIN_KM for r in rs)
    for w in range(PW.BRIDGE_WORLDS):                                                   # bridge: the same stations, same-date windows
        assert built['bridge'][w] == built['main'][w] and all(res.passes_bridge(r) for r in built['main'][w])
    eligible0 = [r for r in res.sequence if res.passes_main(r) and res.passes_bridge(r) and PW.far_enough(res, r, units[0])]
    assert built['main'][0][0] == eligible0[0]                                          # turn order starts from the sequence
    first_round = [r for w in range(W) for r in built['main'][w]]
    assert max(first_round.count(r) for r in set(first_round)) == 1                     # enough reserves: no reuse needed


def test_reserve_shortage_reduces_world_count_after_reuse(tmp_path):
    acq, client, series = synthetic(tmp_path, n_pairs=300, n_reserve=250)
    built = PW.construct(DESIGN, 'formal', acq, client)
    # W = 9 needs 576 slots: 250 tier-1 stations + 24 members of unused passed pairs, each at most twice, give 548 -> W = 8
    assert built['history'][0]['W'] == 9 and min(built['history'][0]['filled']) < 64 and built['W'] == 8
    counts = {}
    for res in built['main']:
        for s in res:
            counts[s] = counts.get(s, 0) + 1
    assert max(counts.values()) <= 2 and all(len(r) == 64 for r in built['main'])
    seq = built['reserves'].sequence                                                   # tier order after W was reduced
    tier1 = [r for r in seq if r.startswith('R')]
    unused = [m for i in range(256, 300) for m in (f'P{i:04d}a', f'P{i:04d}b')]       # passed pairs beyond 32W: tier 2, screening order
    assert seq[:len(tier1)] == tier1 and seq[len(tier1):len(tier1) + len(unused)] == unused


def test_post_cutoff_values_change_only_targets_and_exposed_labels(tmp_path):
    acq, client, series = synthetic(tmp_path)
    built = PW.construct(DESIGN, 'formal', acq, client)
    blobs = PW.world_blobs(built, 0)
    rng = np.random.default_rng(9)
    pert = {s: {d: (None if v is None else (v if d <= '2026-04-30' else float(round(v * rng.uniform(0.5, 1.5) + 1, 2)))) for d, v in x.items()}
            for s, x in series.items()}
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    for p in passed:
        p['series'] = {s: pert[s] for s in p['pair']}
    acq2 = tmp_path / 'acq2'; acq2.mkdir()
    for name in ('candidates.json', 'screening_log.json'):
        (acq2 / name).write_text((acq / name).read_text())
    (acq2 / 'passed_pairs.json').write_text(json.dumps(passed))
    built2 = PW.construct(DESIGN, 'formal', acq2, FakeClient(pert))
    ids = lambda b: [[(p['pair'], p['stratum'], p['similarity']) for p in wp] for wp in b['worlds']]
    assert ids(built2) == ids(built) and built2['main'] == built['main'] and built2['bridge'] == built['bridge']
    blobs2 = PW.world_blobs(built2, 0)
    load = lambda b: np.load(io.BytesIO(b))['fragments']
    assert np.array_equal(load(blobs['world_01/C/train.npz']), load(blobs2['world_01/C/train.npz']))      # C untouched
    with np.load(io.BytesIO(blobs['world_01/assignments.npz'])) as z:
        q = z['Q'].astype(bool)
    f1, f2 = load(blobs['world_01/Q/train.npz']), load(blobs2['world_01/Q/train.npz'])
    diff_rows = np.flatnonzero((f1 != f2).any(axis=1))
    assert set(diff_rows) <= {192 + i for i in np.flatnonzero(q)}                       # only exposed probe slots differ ...
    assert np.array_equal(f1[:, :128], f2[:, :128])                                    # ... and only in their labels
    c1, c2 = load(blobs['world_01/C_sd/train.npz']), load(blobs2['world_01/C_sd/train.npz'])
    assert np.array_equal(c1[:, :128], c2[:, :128]) and np.array_equal(c1[:192], c2[:192])  # bridge: only same-date labels differ


def test_world_files_layout_and_leak_checks(tmp_path):
    acq, client, series = synthetic(tmp_path)
    built = PW.construct(DESIGN, 'formal', acq, client)
    files = PW.world_files(built, 0, tmp_path / 'out')
    d = tmp_path / 'out' / 'world_01'
    meta = json.loads((d / 'world_metadata.json').read_text())
    assert meta['bridge'] and meta['t_strata'] == list(TP.t_strata(0)) and len(meta['units']) == 64
    with np.load(d / 'evaluation.npz') as z:
        ev = {k: z[k] for k in z.files}
    W = built['windows']
    unit0 = series[meta['units'][0]['station']]
    assert np.array_equal(ev['pre_target'][0], np.array(C.values_in(unit0, *W['pre_target']), dtype=np.float32))
    with np.load(d / 'C/train.npz') as z:
        c = z['fragments']
    with np.load(d / 'C_sd/train.npz') as z:
        csd = z['fragments']
    res0 = series[meta['reserves'][0]]
    py = W['train_probe_slot_previous_year']
    assert np.array_equal(c[192], np.array(C.values_in(res0, py['context'][0], py['label'][1]), dtype=np.float32))
    assert np.array_equal(c[:192], csd[:192]) and not np.array_equal(c[192:], csd[192:])
    with np.load(d / 'assignments.npz') as z:
        q = z['Q']
    with np.load(d / 'Q/train.npz') as z:
        fq = z['fragments']
    i = int(np.flatnonzero(q)[0])
    assert np.array_equal(fq[192 + i, 128:], ev['pre_target'][i]) and np.array_equal(fq[192 + i, :128], ev['pre_context'][i])
    assert set(meta['policies']) == set(TP.POLICIES) | {'C_sd', 'Z_sd', 'Q_sd'}
    assert all(f.startswith('world_01/') for f in files)


class FailingClient(FakeClient):
    """Fails every request that includes one of the given stations (as a server error would, after its retries)."""
    def __init__(self, series, fail):
        super().__init__(series)
        self.fail = set(fail)

    def get(self, url, validate=None):
        ids = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)['monitoring_location_id'][0].split(',')
        if self.fail & set(ids):
            raise U.FetchError('HTTP 503 after retries: ' + url)
        return super().get(url, validate)


def test_reserve_fetch_failure_loses_only_that_station(tmp_path):
    acq, client, series = synthetic(tmp_path)
    log = json.loads((acq / 'screening_log.json').read_text())
    log.append(dict(order=999, pair=['R0003', 'R0004'], passed=False, fetch_error='HTTP 503 after retries'))   # evaluation fetch failure
    (acq / 'screening_log.json').write_text(json.dumps(log))
    built = PW.construct(DESIGN, 'formal', acq, FailingClient(series, {'R0001'}))
    used = {r for m in built['main'] for r in m}
    seq = built['reserves'].sequence
    assert 'R0001' not in used and built['history'][-1]['reserve_station_fetch_failures'] == ['R0001']
    assert 'R0003' not in seq and 'R0004' not in seq                                   # never requested again
    neighbours = [r for r in seq[:12] if r != 'R0001']
    assert any(r in used for r in neighbours)                                          # the rest of the failed batch stays usable


def test_failed_leak_check_writes_nothing(tmp_path):
    acq, client, series = synthetic(tmp_path)
    built = PW.construct(DESIGN, 'formal', acq, client)
    W = built['windows']
    p0 = built['worlds'][0][0]
    unit = p0['pair'][0]
    early = C.values_in(series[unit], W['train_early_history_eval']['label'][0], W['train_early_history_eval']['label'][1])
    near = C.dates(*W['post_near_target'])
    for d, v in zip(near, early):                                                      # plant an exact copy of a training window
        p0['series'][unit][d] = v
    with pytest.raises(RuntimeError, match='Leak check failed'):
        PW.world_files(built, 0, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_bridge_shortage_drops_the_bridge_not_the_world(tmp_path):
    acq, client, series = synthetic(tmp_path)
    for j in range(700):
        if j % 10:                                                                      # 9 in 10 reserves fail only the bridge rules
            series[f'R{j:04d}']['2026-01-15'] = None
    built = PW.construct(DESIGN, 'formal', acq, FakeClient(series))
    h = built['history'][-1]
    assert built['W'] == 9 and all(f == 64 for f in h['filled']) and h['bridge_dropped']
    for w in range(PW.BRIDGE_WORLDS):
        assert (built['bridge'][w] == []) == (w in h['bridge_dropped'])
        if w not in h['bridge_dropped']:
            assert built['bridge'][w] == built['main'][w]
    w = h['bridge_dropped'][0]
    meta = json.loads(PW.world_blobs(built, w)[f'world_{w + 1:02d}/world_metadata.json'])
    assert meta['bridge'] is False and 'C_sd' not in meta['policies']
