"""Tests of the station-domain drafts (tpami_domain_common_v01, acquire_usgs_v01) without network access."""
import json, math, random, sys, urllib.parse
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U


def brute_pairs(st, key):
    nn = {}
    for a in st:
        best = None
        for b in st:
            if b is a or b[key] != a[key]:
                continue
            k = (C.haversine(a['lon'], a['lat'], b['lon'], b['lat']), b['id'])
            best = k if best is None or k < best else best
        if best:
            nn[a['id']] = best
    pairs = sorted({(min(a, v[1]), max(a, v[1])) for a, v in nn.items() if nn.get(v[1], (0, None))[1] == a})
    return [(a, b, nn[a][0]) for a, b in pairs if nn[a][0] <= 100]


def test_mutual_pairs_match_brute_force_and_order_is_seeded():
    random.seed(3)
    st = [dict(id=f'S{i:04d}', lon=random.uniform(-100, -90), lat=random.uniform(30, 40), g=random.randint(0, 9)) for i in range(400)]
    st += [dict(id='T0001', lon=-95.0, lat=35.0, g=99), dict(id='T0003', lon=-95.0, lat=35.0001, g=99), dict(id='T0002', lon=-95.0, lat=35.0001, g=99)]
    pairs = C.mutual_pairs(st, 'g')
    bf = brute_pairs(st, 'g')
    assert [(p[0], p[1]) for p in pairs] == [(q[0], q[1]) for q in bf]
    assert all(abs(p[2] - q[2]) < 1e-9 for p, q in zip(pairs, bf))
    assert ('T0002', 'T0003') in [(p[0], p[1]) for p in pairs]          # co-located stations pair at distance 0
    assert C.nearest_neighbours(st, 'g')['T0001'][1] == 'T0002'          # exact tie resolved to the smaller id
    order1, order2 = C.candidate_order(pairs, 527245142), C.candidate_order(pairs, 527245142)
    assert order1 == order2 and sorted(order1) == sorted(pairs) and [p[3] for p in order1] == sorted(p[3] for p in order1)


def test_shift_keeps_window_lengths():
    w = json.loads((ROOT / 'protocol/usgs_design_v01.json').read_text())['windows']
    s = C.shift_windows(w, C.REHEARSAL_SHIFT_DAYS)
    assert s['pre_target'] == ['2020-05-01', '2020-05-16'] and s['data_range'] == ['2018-01-01', '2020-10-31']
    for k in ('pre_context', 'post_near_context', 'post_far_context'):
        assert len(C.dates(*w[k])) == len(C.dates(*s[k])) == 128


def test_screen_rules_read_only_their_windows():
    days = C.dates('2024-01-01', '2026-10-31')
    rng = np.random.default_rng(1)
    series = {d: float(10 + rng.random()) for d in days}
    W, ev, avail, deg = U.rules(json.loads(U.DESIGN.read_text()), 0)
    ok, res = C.screen(series, ev, U.s2_usgs)
    assert ok and all(res.values())
    after = dict(series); after.update({d: -1e9 for d in days if d > '2026-04-30'})
    assert C.screen(after, ev, U.s2_usgs) == (ok, res)                  # values after the cutoff are never read
    gap = dict(series); gap['2026-03-01'] = None
    assert not C.screen(gap, ev, U.s2_usgs)[0]
    zeros = dict(series); zeros.update({d: 0.0 for d in C.dates('2025-12-24', '2026-01-10')})
    assert not C.screen(zeros, ev, U.s2_usgs)[1]['S2'] and not C.screen(zeros, ev, U.s2_usgs)[1]['S4']
    assert C.available(series, *avail) and not C.available({**series, '2026-08-01': None}, *avail)


def test_degenerate_rule():
    days = C.dates('2024-01-01', '2026-04-30')
    a = {d: float(i % 5 + 1) for i, d in enumerate(days)}
    assert C.degenerate(a, dict(a), '2024-01-01', '2026-04-30')
    b = {d: v + 0.5 for d, v in a.items()}
    assert not C.degenerate(a, b, '2024-01-01', '2026-04-30')
    z = {d: 0.0 for d in days}
    assert not C.degenerate(z, dict(z), '2024-01-01', '2026-04-30', nonzero_only=True)
    assert C.degenerate(z, dict(z), '2024-01-01', '2026-04-30', nonzero_only=False)


class FakeOpener:
    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, url):
        self.calls.append(url)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return 200, json.dumps(r).encode()


def test_client_caches_pages_and_honours_rate_limits(tmp_path):
    import urllib.error, email.message
    h = email.message.Message(); h['Retry-After'] = '7'
    err = urllib.error.HTTPError('u', 429, 'too many', h, None)
    pages = [err, dict(features=[dict(id=1)], links=[dict(rel='next', href='https://x/next')]), dict(features=[dict(id=2)], links=[])]
    sleeps = []
    c = U.Client(tmp_path, opener=FakeOpener(pages), sleep=sleeps.append)
    assert [f['id'] for f in c.pages('https://x/first')] == [1, 2] and sleeps == [7.0]
    c2 = U.Client(tmp_path, opener=FakeOpener([]), sleep=sleeps.append)          # second run: everything from the cache
    assert [f['id'] for f in c2.pages('https://x/first')] == [1, 2]


def test_daily_parsing_filters_series_and_flags_duplicates(tmp_path):
    csv_body = ('x,y,monitoring_location_id,time,value,approval_status,qualifier,time_series_id\n'
                ',,A,2024-01-01,5.5,Approved,,sa\n,,A,2024-01-02,,Provisional,Ice,sa\n,,A,2024-01-01,7,Approved,,other\n'
                ',,B,2024-01-01,1,Approved,,sb\n,,B,2024-01-01,2,Approved,,sb\n')
    class Raw(FakeOpener):
        def __call__(self, url):
            self.calls.append(url); return 200, csv_body.encode()
    c = U.Client(tmp_path, opener=Raw([]), sleep=lambda s: None)
    values, dup, qual = U.daily(c, ['A', 'B'], dict(A='sa', B='sb'), '2024-01-01', '2024-01-02')
    assert values['A'] == {'2024-01-01': 5.5, '2024-01-02': None} and qual['A'] == {'2024-01-02': 'Ice'}
    assert dup == dict(A=False, B=True)


def test_copied_record_rule_detects_lagged_copies():
    days = C.dates('2024-01-01', '2024-03-31')
    rng = np.random.default_rng(3)
    a = {d: float(round(v, 1)) for d, v in zip(days, rng.normal(20, 5, len(days)))}
    b = {d: float(round(v, 1)) for d, v in zip(days, rng.normal(20, 5, len(days)))}
    assert C.longest_lagged_identical_run(a, b, days[0], days[-1]) < 3 and not C.copied_record(a, b, days[0], days[-1])
    for n, expect in ((8, True), (7, False)):
        c = dict(b)
        for i in range(30, 30 + n):            # c reads a's value of the previous day (lag 1)
            c[days[i]] = a[days[i - 1]]
        assert C.copied_record(c, a, days[0], days[-1]) is expect and C.copied_record(a, c, days[0], days[-1]) is expect
    c = dict(b, **{days[i]: a[days[i]] for i in range(40, 48)})
    c[days[44]] = None                          # a missing value breaks the run
    assert not C.copied_record(a, c, days[0], days[-1])
    z1, z2 = dict(a, **{days[i]: 0.0 for i in range(50, 70)}), dict(b, **{days[i]: 0.0 for i in range(50, 70)})
    assert C.copied_record(z1, z2, days[0], days[-1]) and not C.copied_record(z1, z2, days[0], days[-1], nonzero_only=True)


def test_client_failures_are_final_and_bodies_are_validated(tmp_path):
    import urllib.error, email.message
    calls = []

    def html(url):
        calls.append(url); return 200, b'<html>maintenance</html>'
    c = U.Client(tmp_path, opener=html, sleep=lambda s: None)
    with pytest.raises(U.FetchError):
        c.get('https://x/daily', validate=U.valid_daily_csv)
    assert len(calls) == 10 and not list(tmp_path.glob('*.bin'))                  # rejected body never cached
    again = U.Client(tmp_path, opener=html, sleep=lambda s: None)                   # restart: recorded failure, no request
    with pytest.raises(U.FetchError, match='recorded failure'):
        again.get('https://x/daily', validate=U.valid_daily_csv)
    assert len(calls) == 10
    assert not U.valid_daily_csv(b'') and not U.valid_daily_csv(b'x,y,monitoring_location_id,time,value\n') and not U.valid_daily_csv(b'{"a":1}')
    assert U.valid_daily_csv(b'x,y,monitoring_location_id,time,value\n,,A,2024-01-01,1.0\n')

    seq = [urllib.error.HTTPError('u', 599, 'odd', email.message.Message(), None), (200, b'ok')]

    def flaky(url):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    assert U.Client(tmp_path / 'b', opener=flaky, sleep=lambda s: None).get('https://x/y') == b'ok'   # every 5xx is retried

    h = email.message.Message(); h['Retry-After'] = '21600'

    def limited(url):
        raise urllib.error.HTTPError('u', 429, 'slow down', h, None)
    with pytest.raises(U.FetchError, match='rate limited'):
        U.Client(tmp_path / 'c', opener=limited, sleep=lambda s: None).get('https://x/z')
    assert U.Client.retry_after('Wed, 21 Oct 2015 07:28:00 GMT') == 0.0 and U.Client.retry_after('12') == 12.0 and U.Client.retry_after('soon') == 60.0
    past = email.message.Message(); past['Retry-After'] = 'Wed, 21 Oct 2015 07:28:00 GMT'
    sleeps = []

    def stale(url):
        raise urllib.error.HTTPError('u', 429, 'slow down', past, None)
    with pytest.raises(U.FetchError, match='rate limited'):
        U.Client(tmp_path / 'd', opener=stale, sleep=sleeps.append).get('https://x/w')
    assert set(sleeps) == {U.MIN_RATE_PAUSE} and len(sleeps) == int(6 * 3600 // U.MIN_RATE_PAUSE)   # waits, reaches the cap


def test_time_alignment_rule():
    days = C.dates('2024-01-01', '2025-12-31')
    rng = np.random.default_rng(5)
    weather = rng.normal(0, 3, len(days) + 1)
    same = {d: float(round(20 + weather[i + 1] + rng.normal(0, 0.5), 1)) for i, d in enumerate(days)}
    other = {d: float(round(20 + weather[i + 1] + rng.normal(0, 0.5), 1)) for i, d in enumerate(days)}
    lagged = {d: float(round(20 + weather[i] + rng.normal(0, 0.5), 1)) for i, d in enumerate(days)}   # reads the previous day
    lags = C.lag_correlations(same, other, days[0], days[-1])
    assert lags[0] > 0.9 and not C.time_shifted(lags)
    lags = C.lag_correlations(same, lagged, days[0], days[-1])
    assert lags[-1] > 0.9 > 0.2 > lags[0] and C.time_shifted(lags)                 # B repeats A one day later: lag -1
    assert C.time_shifted(C.lag_correlations(lagged, same, days[0], days[-1]))       # and the other order: lag +1
    noise = {d: float(v) for d, v in zip(days, rng.normal(0, 1, len(days)))}
    assert not C.time_shifted(C.lag_correlations(same, noise, days[0], days[-1]))   # unrelated at every lag: kept


class FakeUSGS:
    """Series metadata, monitoring locations and daily CSV of synthetic stations (pairs share a HUC8 and a common signal)."""
    def __init__(self, n_pairs=12):
        rng = np.random.default_rng(2)
        self.days = C.dates('2024-01-01', '2026-10-31')
        self.st, self.series = {}, {}
        for i in range(n_pairs):
            base = 50 + 20 * np.sin(np.arange(len(self.days)) / 30) + rng.gamma(2.0, 3.0, len(self.days))
            for k in (0, 1):
                sid = f'USGS-{i:04d}{k}'
                self.st[sid] = dict(lon=-120 + 3 * i + 0.01 * k, lat=40.0, huc=f'{i:08d}')
                self.series[sid] = {d: float(round(v * (1 + 0.05 * k) + rng.normal(0, 0.5), 2)) for d, v in zip(self.days, base)}
        self.urls = []

    def get(self, url, validate=None):
        self.urls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if '/time-series-metadata/' in url:
            feats = [dict(id='ts_' + s, properties=dict(monitoring_location_id=s, primary='Primary', sublocation_identifier=None, begin='1990-01-01',
                                                         end='2026-10-31', hydrologic_unit_code=v['huc'])) for s, v in self.st.items()]
            return json.dumps(dict(features=feats, links=[])).encode()
        if '/monitoring-locations/' in url:
            ids = q['id'][0].split(',')
            feats = [dict(id=s, properties=dict(site_type_code='ST', hydrologic_unit_code=self.st[s]['huc']),
                          geometry=dict(type='Point', coordinates=[self.st[s]['lon'], self.st[s]['lat']])) for s in ids if s in self.st]
            return json.dumps(dict(features=feats, links=[])).encode()
        ids = q['monitoring_location_id'][0].split(',')
        a, b = q['time'][0].split('/')
        lines = ['x,y,monitoring_location_id,time,value,approval_status,qualifier,time_series_id']
        lines += [f',,{s},{d},{v},Approved,,ts_{s}' for s in ids for d, v in self.series[s].items() if a <= d <= b]
        return ('\n'.join(lines) + '\n').encode()

    def pages(self, url):
        return U.Client.pages(self, url)


def test_usgs_stop_rule_and_fetched_after_stop():
    design = json.loads(U.DESIGN.read_text())
    fake = FakeUSGS()
    report, log, passed, cand = U.acquire(fake, design, 'formal', None, limit_pairs=3)
    assert report['candidate_pairs'] == 12 and len(passed) == 3 and [p['order'] for p in passed] == [0, 1, 2]
    assert [bool(r.get('fetched_after_stop')) for r in log] == [False, False, False, True, True] and report['screened'] == 3
    assert all(r['time_shifted'] is False and r['copied'] is False and r['degenerate'] is False for r in log[:3])
    daily = [u for u in fake.urls if '/daily/' in u]
    assert len(daily) == 1                                                              # one batch of five pairs was requested


def test_time_alignment_catches_a_recent_change_of_observation_time():
    days = C.dates('2024-01-01', '2026-04-30')
    rng = np.random.default_rng(8)
    weather = rng.normal(0, 3, len(days) + 1)
    a = {d: float(round(20 + weather[i + 1] + rng.normal(0, 0.5), 1)) for i, d in enumerate(days)}
    cut = len(days) - 200                                                               # B reads the previous day from here on
    b = {d: float(round(20 + (weather[i + 1] if i < cut else weather[i]) + rng.normal(0, 0.5), 1)) for i, d in enumerate(days)}
    full = C.lag_correlations(a, b, days[0], days[-1])
    assert not C.time_shifted(full)                                                     # averaged over 2.3 years it looks aligned
    shifted, rec = C.alignment(a, b, days[0], days[-1])
    assert shifted and float(rec['recent']['-1']) > float(rec['recent']['0']) + 0.1


def test_ghcn_download_window_persists_across_restarts(tmp_path):
    from datetime import datetime, timedelta, timezone
    import acquire_ghcn_v01 as G
    day1 = datetime(2026, 11, 20, 1, 0, tzinfo=timezone.utc)                            # 09:00 Perth on the download day
    d1 = G.formal_deadline(tmp_path, '2026-11-20', now=day1)
    d2 = G.formal_deadline(tmp_path, '2026-11-20', now=day1 + timedelta(hours=30))     # restart: same start, same deadline
    assert d1 == d2 == day1 + timedelta(hours=72)
    with pytest.raises(RuntimeError, match='starts on 2026-11-20'):
        G.formal_deadline(tmp_path / 'other', '2026-11-20', now=day1 + timedelta(days=1))
