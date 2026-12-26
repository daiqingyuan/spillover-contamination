"""Offline tests of the AEMO wind-domain drafts (acquire_wind_v01, prepare_wind_worlds_v01, wind_freeze_v01,
invariance_test_wind_v01, report_a_removed_wind_v01) with small fake AEMO files and synthetic daily series. No network."""
import csv, email.message, io, json, math, re, shutil, sys, urllib.error, zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import acquire_usgs_v01 as U
import acquire_wind_v01 as A
import prepare_wind_worlds_v01 as PW

DESIGN = json.loads(A.DESIGN.read_text())
MASTER = DESIGN['master_seed']


# ------------------------------------------------------------------------------------------------------------ fake files
def mmsdm(group, table, cols, rows, member=None):
    lines = [['C', 'SETP.WORLD', 'DVD_' + table, 'AEMO', 'PUBLIC', '2026/01/12', '08:39:34', '0', 'MONTHLY_ARCHIVE', '0'],
             ['I', group, table, '1'] + list(cols)]
    lines += [['D', group, table, '1'] + [str(x) for x in r] for r in rows]
    lines.append(['C', 'END OF REPORT', str(len(lines) + 1)])
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(lines)
    z = io.BytesIO()
    info = zipfile.ZipInfo(member or f'PUBLIC_ARCHIVE#{table}#FILE01#202512010000.CSV', date_time=(2026, 1, 12, 8, 39, 34))   # fixed: equal rows give equal bytes
    with zipfile.ZipFile(z, 'w') as f:
        f.writestr(info, buf.getvalue().encode('latin-1'), compress_type=zipfile.ZIP_DEFLATED)
    return z.getvalue()


def scada(rows):
    """rows: (SETTLEMENTDATE, DUID, SCADAVALUE string)."""
    return mmsdm('DISPATCH', 'UNIT_SCADA', ('SETTLEMENTDATE', 'DUID', 'SCADAVALUE', 'LASTCHANGED'), [(t, d, v, t) for t, d, v in rows])


def stamp(d, i):
    """SETTLEMENTDATE of interval i (0..287) of day d: the interval ending d 00:05 + 5i minutes."""
    return (datetime.combine(date.fromisoformat(d), datetime.min.time()) + timedelta(minutes=5 * (i + 1))).strftime('%Y/%m/%d %H:%M:%S')


def month_days(y, m):
    first = date(y, m, 1)
    n = ((date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)) - first).days
    return [(first + timedelta(k)).isoformat() for k in range(n)]


def month_rows(y, m, values):
    """Rows of a whole month: values maps DUID -> f(day, interval) -> value string or None (no row)."""
    return [(stamp(d, i), duid, v) for d in month_days(y, m) for i in range(288) for duid, f in values.items() for v in [f(d, i)] if v is not None]


def registration():
    dud_cols = ('DUID', 'START_DATE', 'END_DATE', 'DISPATCHTYPE', 'REGIONID', 'STATIONID', 'LASTCHANGED', 'SCHEDULE_TYPE')
    s, e0 = '2019/01/01 00:00:00', ''
    dud = [('W1', s, '2999/12/31 00:00:00', 'GENERATOR', 'SA1', 'WA', s, 'SEMI-SCHEDULED'),
           ('W2', s, e0, 'GENERATOR', 'SA1', 'WA', s, 'SEMI-SCHEDULED'),
           ('W3', '2018/01/01 00:00:00', e0, 'GENERATOR', 'NSW1', 'WB', s, 'SEMI-SCHEDULED'),
           ('W3', s, '2026/01/01 00:00:00', 'GENERATOR', 'VIC1', 'WB', s, 'SEMI-SCHEDULED'),      # later START_DATE wins
           ('W4', s, '2025/12/31 00:00:00', 'GENERATOR', 'VIC1', 'WC', s, 'SEMI-SCHEDULED'),     # ended on the snapshot day
           ('W5', '2026/01/02 00:00:00', e0, 'GENERATOR', 'NSW1', 'WD', s, 'SEMI-SCHEDULED'),  # starts after the day
           ('W6', s, e0, 'GENERATOR', 'NSW1', 'WE', s, 'NON-SCHEDULED'),
           ('W7', s, e0, 'LOAD', 'NSW1', 'WF', s, 'SEMI-SCHEDULED'),
           ('X1', s, e0, 'GENERATOR', 'QLD1', 'XS', s, 'semi-scheduled'),
           ('S1', s, e0, 'GENERATOR', 'QLD1', 'SA', s, 'SEMI-SCHEDULED'),
           ('H1', s, e0, 'GENERATOR', 'SA1', 'HY', s, 'SEMI-SCHEDULED'),
           ('H2', s, e0, 'GENERATOR', 'SA1', 'HY', s, 'SEMI-SCHEDULED')]
    alloc_cols = ('EFFECTIVEDATE', 'VERSIONNO', 'DUID', 'GENSETID', 'LASTCHANGED')
    alloc = [(s, '1', d, 'G' + d, s) for d in ('W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'S1', 'H1', 'H2')]
    alloc += [(s, '9', 'X1', 'GX_WIND', s), (s, '10', 'X1', 'GX_SOLAR', s)]           # integer VERSIONNO: 10 > 9
    gen_cols = ('GENSETID', 'LASTCHANGED', 'CO2E_ENERGY_SOURCE')
    gen = [('G' + d, '2020/01/01 00:00:00', 'Wind') for d in ('W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'H1')]
    gen += [('GS1', '2021/01/01 00:00:00', ' Solar '), ('GS1', '2020/01/01 00:00:00', 'Wind'), ('GH2', '2020/01/01 00:00:00', 'Solar'),
            ('GX_WIND', '2020/01/01 00:00:00', 'Wind'), ('GX_SOLAR', '2020/01/01 00:00:00', 'Solar')]
    reg = 'PARTICIPANT_REGISTRATION'
    return (mmsdm(reg, 'DUDETAILSUMMARY', dud_cols, dud), mmsdm(reg, 'DUALLOC', alloc_cols, alloc), mmsdm(reg, 'GENUNITS', gen_cols, gen))


class Server:
    """Fake NEMWEB: answers registered URLs, 404 otherwise; records every request."""
    def __init__(self, bodies=None):
        self.bodies, self.calls = dict(bodies or {}), []

    def __call__(self, url):
        self.calls.append(url)
        if url in self.bodies:
            return 200, self.bodies[url]
        raise urllib.error.HTTPError(url, 404, 'not found', email.message.Message(), None)


def no_network(url):
    raise AssertionError('network used: ' + url)


# ----------------------------------------------------------------------------------------------- registration and client
def test_fake_files_are_byte_reproducible():
    rows = [('2025/03/01 00:05:00', 'W1', '1')]
    assert scada(rows) == scada(rows) and A.valid_mmsdm_zip(scada(rows))                    # the freeze tests compare SHA-256 of fake files


def test_registration_sets_integer_versionno_and_solar_value():
    dud, alloc, gen = registration()
    st = A.stations_from_snapshot(dud, alloc, gen, '2025-12-31')
    assert st['wind'] == {'HY': dict(duids=['H1'], region='SA1', regions=['SA1']), 'WA': dict(duids=['W1', 'W2'], region='SA1', regions=['SA1']),
                          'WB': dict(duids=['W3'], region='VIC1', regions=['VIC1'])}
    assert sorted(st['solar']) == ['SA', 'XS'] and st['solar']['XS']['duids'] == ['X1']        # VERSIONNO 10 beats 9 as integers
    assert st['notes']['hybrid_stations_left_out_of_solar'] == ['HY']                           # HY holds a wind candidate DUID
    as_string = A.stations_from_snapshot(dud, alloc, gen, '2025-12-31', versionno_as_string=True)
    assert 'XS' in as_string['wind'] and 'XS' not in as_string['solar']                       # the count's string comparison differs
    assert "'solar'" in DESIGN['candidate_set']['solar_stations'] and A.SOLAR_SOURCE == 'solar'


def test_post_cutoff_urls_are_refused_outside_formal_mode(tmp_path):
    srv = Server({A.month_url(A.SCADA, 2026, 1): b'x'})
    c = A.WindClient(tmp_path / 'c', opener=srv, sleep=lambda s: None)
    for url in (A.month_url(A.SCADA, 2026, 1), A.listing_url(2026, 1), A.month_url('DUDETAILSUMMARY', 2026, 10),
                'https://nemweb.com.au/Reports/Current/Dispatch_SCADA/', 'https://example.org/x.zip'):
        with pytest.raises(A.PostCutoffRefused):
            c.get(url, validate=A.valid_mmsdm_zip)
    planted = c.path(A.month_url(A.SCADA, 2026, 1))
    planted.write_bytes(scada([('2026/01/01 00:05:00', 'W1', '1')]))                        # even a cached copy is never opened
    with pytest.raises(A.PostCutoffRefused):
        c.get(A.month_url(A.SCADA, 2026, 1))
    assert srv.calls == [] and A.guard(A.month_url(A.SCADA, 2025, 12), False) == (2025, 12)
    f = A.WindClient(tmp_path / 'f', formal=True, opener=Server({A.month_url(A.SCADA, 2026, 1): scada([('2026/01/01 00:05:00', 'W1', '1')])}),
                     sleep=lambda s: None)
    assert f.get(A.month_url(A.SCADA, 2026, 1), validate=A.valid_mmsdm_zip)
    with pytest.raises(A.PostCutoffRefused):
        f.get(A.month_url(A.SCADA, 2026, 11))


def oct_part(days):
    """A 2026-10 DISPATCH_UNIT_SCADA part holding rows of the given days (one DUID, every interval)."""
    return scada([(stamp(d, i), 'W1', '1') for d in days for i in range(288)])


OCT = month_days(2026, 10)
F01, F02 = (A.month_url(A.SCADA, 2026, 10, n) for n in (1, 2))
N01, N02 = ('PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202610010000.zip', 'PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE02#202610010000.zip')


def test_newest_month_gate_never_caches_the_listing_and_restarts(tmp_path):
    """Review B1: day 1 not listed -> stop without caching or recording; day 2 listed -> passes; a late FILE02: FILE01 alone does
    not cover the month -> stop without caching FILE01; once FILE02 is listed both are read; a part list that changes while
    the parts are fetched -> stop."""
    cache = tmp_path / 'raw'
    srv = Server({A.listing_url(2026, 10): listing(2026, 10, [])})                              # day 1: folder exists, no file
    with pytest.raises(A.NotYetPublished, match='names no') as e:
        A.newest_month(A.WindClient(cache, formal=True, opener=srv, sleep=lambda s: None))
    assert e.value.info['parts'] == [] and len(e.value.info['listing_sha256']) == 64
    assert not list(cache.glob('*.bin')) and not (cache / 'failures.jsonl').exists()        # the listing is never cached
    with pytest.raises(A.NotYetPublished, match='HTTP 404'):                                    # no folder yet: also not published
        A.newest_month(A.WindClient(tmp_path / 'other', formal=True, opener=Server(), sleep=lambda s: None))
    srv.bodies.update({A.listing_url(2026, 10): listing(2026, 10, [N01]), F01: oct_part(OCT)})  # day 2: listed and complete
    calls = len(srv.calls)
    gate = A.newest_month(A.WindClient(cache, formal=True, opener=srv, sleep=lambda s: None))
    assert srv.calls[calls:] == [A.listing_url(2026, 10), F01, A.listing_url(2026, 10)]                   # listing read again on this start
    assert gate['parts'] == [1] and gate['urls'] == [F01] and len(gate['listing_sha256']) == 2 and A.WindClient(cache, formal=True).path(F01).exists()
    assert A.month_parts(A.WindClient(cache, formal=True), (2026, 10), A.calendar('formal'), gate) == [F01]
    late = tmp_path / 'late'
    srv2 = Server({A.listing_url(2026, 10): listing(2026, 10, [N01]), F01: oct_part(OCT[:20])})   # FILE02 not yet uploaded
    with pytest.raises(A.NotYetPublished, match='hold no row on 2026-10-21'):
        A.newest_month(A.WindClient(late, formal=True, opener=srv2, sleep=lambda s: None))
    assert not list(late.glob('*.bin')) and not (late / 'failures.jsonl').exists()
    srv2.bodies.update({A.listing_url(2026, 10): listing(2026, 10, [N01, N02]), F02: oct_part(OCT[20:])})
    gate2 = A.newest_month(A.WindClient(late, formal=True, opener=srv2, sleep=lambda s: None))
    assert gate2['parts'] == [1, 2] and gate2['urls'] == [F01, F02] and len(list(late.glob('*.bin'))) == 2

    class Changing(Server):                                                                    # FILE02 appears between the two reads
        def __call__(self, url):
            if url == A.listing_url(2026, 10) and self.calls.count(url) == 1:
                self.bodies[url] = listing(2026, 10, [N01, N02])
            return super().__call__(url)
    srv3 = Changing({A.listing_url(2026, 10): listing(2026, 10, [N01]), F01: oct_part(OCT)})
    with pytest.raises(A.NotYetPublished, match='part list changed'):
        A.newest_month(A.WindClient(tmp_path / 'chg', formal=True, opener=srv3, sleep=lambda s: None))
    assert not list((tmp_path / 'chg').glob('*.bin'))


def test_formal_2026_requests_retry_longer_and_other_404_is_a_failure(tmp_path):
    """Review N8: a 2026 request survives 15 server errors (the frozen client's budget is 10 attempts); a 404 of a month other
    than the newest is a recorded failure, never sent again; the newest month is read only through its gate."""
    seq = [urllib.error.HTTPError('u', 503, 'busy', email.message.Message(), None)] * 15 + [(200, oct_part(month_days(2026, 9)))]
    sleeps = []

    def flaky(url):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    c = A.WindClient(tmp_path / 'a', formal=True, opener=flaky, sleep=sleeps.append)
    assert c.get(A.month_url(A.SCADA, 2026, 9), validate=A.valid_mmsdm_zip)
    assert sleeps == [min(2 ** i, A.FORMAL_MAX_PAUSE) for i in range(15)] and A.FORMAL_ATTEMPTS == 20
    b = A.WindClient(tmp_path / 'b', formal=True, opener=Server(), sleep=lambda s: None)
    with pytest.raises(U.FetchError):
        b.get(A.month_url(A.SCADA, 2026, 9), validate=A.valid_mmsdm_zip)
    assert [json.loads(l)['url'] for l in (tmp_path / 'b/failures.jsonl').read_text().splitlines()] == [A.month_url(A.SCADA, 2026, 9)]
    with pytest.raises(U.FetchError, match='recorded failure'):
        A.WindClient(tmp_path / 'b', formal=True, opener=no_network).get(A.month_url(A.SCADA, 2026, 9))
    with pytest.raises(RuntimeError, match='newest_month'):
        b.get(F01, validate=A.valid_mmsdm_zip)


def test_bodies_are_validated_and_names_follow_the_archive(tmp_path):
    calls = []

    def html(url):
        calls.append(url)
        return 200, b'<html>maintenance</html>'
    c = A.WindClient(tmp_path, opener=html, sleep=lambda s: None)
    with pytest.raises(U.FetchError):
        c.get(A.month_url(A.SCADA, 2025, 3), validate=A.valid_mmsdm_zip)
    assert len(calls) == 10 and not list(tmp_path.glob('*.bin'))
    header_only = mmsdm('DISPATCH', 'UNIT_SCADA', ('SETTLEMENTDATE', 'DUID', 'SCADAVALUE'), [])
    no_csv = io.BytesIO()
    with zipfile.ZipFile(no_csv, 'w') as z:
        z.writestr('readme.txt', 'x')
    assert not A.valid_mmsdm_zip(header_only) and not A.valid_mmsdm_zip(no_csv.getvalue()) and not A.valid_mmsdm_zip(b'PK\x03\x04junk')
    assert A.valid_mmsdm_zip(scada([('2025/03/01 00:05:00', 'W1', '1')]))
    assert A.file_name(A.SCADA, 2024, 8) == 'PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202408010000.zip'
    assert A.file_name(A.SCADA, 2024, 7) == 'PUBLIC_DVD_DISPATCH_UNIT_SCADA_202407010000.zip'
    assert A.month_url(A.SCADA, 2025, 12).endswith('PUBLIC_ARCHIVE%23DISPATCH_UNIT_SCADA%23FILE01%23202512010000.zip')


def listing(y, m, names):
    path = f'/Data_Archive/Wholesale_Electricity/MMSDM/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/'
    links = f'<A HREF="{path[:-6]}">[To Parent Directory]</A><br>'
    links += ''.join(f'<A HREF="{path}{n.replace("#", "%23")}">{n}</A><br>' for n in names)
    return f'<html><head><title>nemweb.com.au - {path}</title></head><body><pre>{links}</pre></body></html>'.encode()


def test_archive_layout_check_and_2026_parts(tmp_path):
    bodies = {A.listing_url(2024, 7): listing(2024, 7, ['PUBLIC_DVD_DISPATCH_UNIT_SCADA_202407010000.zip', 'PUBLIC_DVD_DUALLOC_202407010000.zip']),
              A.listing_url(2024, 8): listing(2024, 8, ['PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202408010000.zip',
                                                        'PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE02#202408010000.zip']),
              A.listing_url(2024, 9): listing(2024, 9, ['PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202409010000.zip'])}
    c = A.WindClient(tmp_path / 'a', opener=Server(bodies), sleep=lambda s: None)
    res = A.layout_check(c, dict(months=[(2024, 7), (2024, 8), (2024, 9)]))
    assert res['2024-07']['ok'] and not res['2024-08']['ok'] and res['2024-08']['parts'] == [1, 2] and res['2024-09']['ok']
    formal = {A.listing_url(2026, 5): listing(2026, 5, ['PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE01#202605010000.zip',
                                                        'PUBLIC_ARCHIVE#DISPATCH_UNIT_SCADA#FILE02#202605010000.zip']),
              A.listing_url(2026, 6): listing(2026, 6, ['PUBLIC_ARCHIVE#DUALLOC#FILE01#202606010000.zip']),
              A.listing_url(2026, 10): listing(2026, 10, [])}
    f = A.WindClient(tmp_path / 'f', formal=True, opener=Server(formal), sleep=lambda s: None)
    cal = A.calendar('formal')
    assert A.month_parts(f, (2026, 5), cal) == [A.month_url(A.SCADA, 2026, 5, 1), A.month_url(A.SCADA, 2026, 5, 2)]
    assert A.month_parts(f, (2025, 12), cal) == [A.month_url(A.SCADA, 2025, 12)]               # pre-cutoff: the one file, no listing
    with pytest.raises(U.FetchError):
        A.month_parts(f, (2026, 6), cal)
    with pytest.raises(RuntimeError, match='start gate'):                                     # the newest month only after its gate
        A.month_parts(f, (2026, 10), cal)


# --------------------------------------------------------------------------------------------- intervals, days, files
def test_interval_and_day_rules_duplicates_and_nonfinite(tmp_path):
    stations = [('SA_', ['A1']), ('SB_', ['B1', 'B2'])]

    def a1(d, i):
        if d == '2025-02-02' and i < 14:
            return None                                       # 274 intervals: still valid
        if d == '2025-02-04' and i == 5:
            return 'nan'
        if d == '2025-02-04' and i == 6:
            return 'abc'
        return '1.5' if d != '2025-02-06' else f'{i % 7}.25'

    def b2(d, i):
        return None if d == '2025-02-02' and i < 15 else '2.2'   # 273: invalid
    rows = month_rows(2025, 2, dict(A1=a1, B1=lambda d, i: '1.1', B2=b2))
    rows += [(stamp('2025-02-03', 0), 'A1', '1.5'), (stamp('2025-02-03', 0), 'B1', '1.2'),       # identical repeat; conflict
             ('2025/02/05 00:07:00', 'A1', '9'), ('2025/02/05 00:05:30', 'A1', '9'),             # off the 5-minute grid
             ('2025/03/01 00:05:00', 'A1', '7'), ('2025/02/10 00:05:00', 'ZZ', '5')]             # next month's day; another DUID
    p = tmp_path / 'feb.zip'
    p.write_bytes(scada(rows))
    res = A.read_month([p], (2025, 2), stations, '2025-12-31')
    cnt, mean, log = res['count'], res['mean'], res['log']
    day = {d: i for i, d in enumerate(month_days(2025, 2))}
    assert cnt.shape == (2, 28) and cnt[0, day['2025-02-01']] == 288 and mean[0, day['2025-02-01']] == np.float32(1.5)
    assert cnt[0, day['2025-02-02']] == 274 and not np.isnan(mean[0, day['2025-02-02']])
    assert cnt[1, day['2025-02-02']] == 273 and np.isnan(mean[1, day['2025-02-02']])            # station-interval needs every DUID
    assert cnt[0, day['2025-02-03']] == 288 and cnt[1, day['2025-02-03']] == 287                # conflicting rows: DUID-interval missing
    assert cnt[0, day['2025-02-04']] == 286 and log['nonfinite_duid_intervals'] == 2
    assert log['identical_repeats'] == 1 and log['conflicts'] == 1 and log['off_grid_rows'] == 2
    assert log['out_of_range'] == [['A1', A.parse_slot('2025/03/01 00:05:00'), '7']]
    assert mean[1, day['2025-02-01']] == np.float32(math.fsum([1.1, 2.2]))
    x = [float(f'{i % 7}.25') for i in range(288)]
    assert mean[0, day['2025-02-06']] == np.float32(math.fsum(x) / 288)
    assert A.slot_day(A.parse_slot('2025/03/01 00:00:00')).isoformat() == '2025-02-28'          # 00:00 belongs to the previous day
    assert A.parse_slot('2025/02/01 00:03:00') is None and A.parse_slot('garbage') is None
    assert log['days_without_rows'] == []


def test_month_coverage_and_failed_files(tmp_path):
    stations = {'wind': {'SA_': dict(duids=['A1'], region='SA1')}, 'solar': {}}
    full = scada(month_rows(2021, 9, dict(A1=lambda d, i: '3')))
    gap = scada(month_rows(2021, 10, dict(A1=lambda d, i: None if d == '2021-10-15' else '3')))
    srv = Server({A.month_url(A.SCADA, 2021, 9): full, A.month_url(A.SCADA, 2021, 10): gap})
    c = A.WindClient(tmp_path / 'c', opener=srv, sleep=lambda s: None)
    cal = dict(months=[(2021, 9), (2021, 10), (2021, 11)], cutoff='2025-12-31', stop_months=[])
    daily, rec = A.values(c, cal, stations)
    assert set(rec['failed']) == {'2021-10', '2021-11'} and 'not covered' in rec['failed']['2021-10'] and 'fetch failure' in rec['failed']['2021-11']
    s = daily.series('SA_')
    assert s['2021-09-30'] == 3.0 and s['2021-10-01'] is None and s['2021-11-01'] is None   # a failed file: its days are invalid
    with pytest.raises(A.DomainStop, match='2021-10'):
        A.values(A.WindClient(tmp_path / 'c', opener=srv), dict(cal, stop_months=[(2021, 10)]), stations)


def test_archive_wide_interval_counts_per_day(tmp_path):
    """Review S5: per day the largest number of present intervals of any candidate DUID (max) and the number of intervals in
    which any candidate DUID is present (any); a day with max below 274 is invalid for every station (no new rule)."""
    stations = {'wind': {'SA_': dict(duids=['A1'], region='SA1'), 'SB_': dict(duids=['B1'], region='SA1')}, 'solar': {}}

    def a1(d, i):
        return None if (d == '2021-09-03' and i < 2) or (d == '2021-09-05' and i < 20) else '3'

    def b1(d, i):
        return None if (d == '2021-09-03' and 2 <= i < 5) or (d == '2021-09-05' and i < 15) else '2'
    srv = Server({A.month_url(A.SCADA, 2021, 9): scada(month_rows(2021, 9, dict(A1=a1, B1=b1)))})
    daily, rec = A.values(A.WindClient(tmp_path, opener=srv, sleep=lambda s: None), dict(months=[(2021, 9)], cutoff='2025-12-31', stop_months=[]), stations)
    arch = rec['archive_intervals']
    assert arch['below_288'] == {'2021-09-03': [286, 288], '2021-09-05': [273, 273]} and arch['below_274'] == ['2021-09-05']
    assert arch['days'] == 30 and arch['days_complete'] == 28
    assert [daily.series(s)['2021-09-05'] for s in ('SA_', 'SB_')] == [None, None] and daily.series('SA_')['2021-09-03'] == 3.0


def test_cutoff_day_file_assignment_and_rows_across_files(tmp_path):
    stations = {'wind': {'SA_': dict(duids=['A1'], region='SA1')}, 'solar': {}}
    last = stamp('2024-12-31', 287)                                                             # 2025/01/01 00:00:00
    dec = month_rows(2024, 12, dict(A1=lambda d, i: None if (d, i) == ('2024-12-31', 287) else '4'))
    dec += [(stamp('2025-01-01', 0), 'A1', '8'), (stamp('2025-01-01', 1), 'A1', '8')]           # rows of a later day in the 2024-12 file
    jan = month_rows(2025, 1, dict(A1=lambda d, i: None if (d, i) == ('2025-01-01', 0) else '6'))
    jan += [(last, 'A1', '4')]                                                                  # the cutoff day's last interval, 2025-01 file only
    srv = Server({A.month_url(A.SCADA, 2024, 12): scada(dec), A.month_url(A.SCADA, 2025, 1): scada(jan)})
    c = A.WindClient(tmp_path, opener=srv, sleep=lambda s: None)
    daily, rec = A.values(c, dict(months=[(2024, 12), (2025, 1)], cutoff='2024-12-31', stop_months=[]), stations)
    assert daily.counts('SA_', '2024-12-31', '2024-12-31') == [287]                           # not filled from the post-cutoff file
    assert daily.counts('SA_', '2025-01-01', '2025-01-01') == [287]                           # interval 0 from 2024-12; interval 1 conflicts
    assert rec['issues']['out_of_range_rows'] == 3 and rec['issues']['out_of_range_rows_used'] == 2
    v = daily.series('SA_')['2025-01-01']
    assert v == float(np.float32(math.fsum([8.0] + [6.0] * 286) / 287))


def test_parts_of_a_month_are_read_together(tmp_path):
    rows = month_rows(2025, 2, dict(A1=lambda d, i: '2'))
    p1, p2 = tmp_path / 'p1.zip', tmp_path / 'p2.zip'
    p1.write_bytes(scada(rows[:4000]))
    p2.write_bytes(scada(rows[4000:] + [rows[0], (rows[1][0], 'A1', '3')]))                 # repeated and conflicting rows across parts
    res = A.read_month([p1, p2], (2025, 2), [('SA_', ['A1'])], '2025-12-31')
    assert res['count'][0, 0] == 287 and res['count'][0, 1:].tolist() == [288] * 27
    assert res['log']['identical_repeats'] == 1 and res['log']['conflicts'] == 1 and res['log']['days_without_rows'] == []


def test_perturbation_keeps_presence_and_drop_makes_a_day_invalid(tmp_path):
    stations = [('SA_', ['A1'])]
    rows = month_rows(2025, 1, dict(A1=lambda d, i: 'nan' if (d, i) == ('2025-01-03', 0) else f'{(i % 9) + 0.5}'))
    rows += [(stamp('2025-01-02', 0), 'A1', '0.5'), (stamp('2025-01-02', 1), 'A1', '99')]     # identical repeat; conflict
    p = tmp_path / 'jan.zip'
    p.write_bytes(scada(rows))
    base = A.read_month([p], (2025, 1), stations, '2024-12-31')
    pert = A.read_month([p], (2025, 1), stations, '2024-12-31', perturb=b'k' * 32)
    assert np.array_equal(base['count'], pert['count']) and not np.array_equal(base['mean'], pert['mean'])
    assert pert['log']['identical_repeats'] == 1 and pert['log']['conflicts'] == 1 and pert['log']['nonfinite_duid_intervals'] == 1
    same = A.read_month([p], (2025, 1), stations, '2025-12-31', perturb=b'k' * 32)          # every row on or before the cutoff: unchanged
    assert np.array_equal(same['mean'], base['mean'], equal_nan=True) and same['log']['perturbed_rows'] == 0
    neg = A.read_month([p], (2025, 1), stations, '2025-12-31', drop=({'A1'}, date(2025, 1, 5)))
    assert neg['count'][0, 4] == 0 and np.isnan(neg['mean'][0, 4]) and neg['log']['dropped_rows'] == 288
    bump = A.read_month([p], (2025, 1), stations, '2025-12-31', bump=({'A1'}, date(2025, 1, 5), b'v' * 32))   # review S3: values, not presence
    assert np.array_equal(bump['count'], base['count']) and bump['log']['bumped_rows'] == 288 and bump['log']['dropped_rows'] == 0
    assert [j for j in range(31) if bump['mean'][0, j] != base['mean'][0, j] and not np.isnan(base['mean'][0, j])] == [4]


# ------------------------------------------------------------------------------------------------- screening and pairs
def series_over(days, f):
    return {d: f(i, d) for i, d in enumerate(days)}


def test_s1_to_s4_on_their_windows():
    cal = A.calendar('formal')
    days = C.dates('2024-10-01', '2026-10-31')
    rng = np.random.default_rng(1)
    base = series_over(days, lambda i, d: float(np.float32(5 + rng.gamma(2, 20))))
    ok, res, st = A.screen_station(base, cal)
    assert ok and all(res.values()) and st['days'] == 128 and st['positive_days'] == 128 and st['lag7_mae'] > 0
    assert A.screen_station(dict(base, **{d: -1e9 for d in days if d > '2025-12-31'}), cal) == (ok, res, st)   # nothing after the cutoff is read
    assert A.screen_station(dict(base, **{'2025-07-20': None}), cal)[0]                       # between the two S1 windows
    assert not A.screen_station(dict(base, **{'2024-11-01': None}), cal)[1]['S1']
    ctx = C.dates(*cal['shared_window'])
    s115 = dict(base, **{d: 0.0 if i < 13 else base[d] for i, d in enumerate(ctx)})           # 115 positive days
    s116 = dict(base, **{d: -0.5 if i < 12 else base[d] for i, d in enumerate(ctx)})          # 116 positive days
    assert not A.screen_station(s115, cal)[1]['S2'] and A.screen_station(s116, cal)[1]['S2']
    periodic = dict(base, **{d: float(i % 7 + 1) for i, d in enumerate(ctx)})
    assert A.screen_station(periodic, cal)[1] == dict(S1=True, S2=True, S3=False, S4=True)
    run10 = dict(base, **{d: 7.25 for d in ctx[40:50]})
    run9 = dict(base, **{d: 7.25 for d in ctx[40:49]})
    assert not A.screen_station(run10, cal)[1]['S4'] and A.screen_station(run9, cal)[1]['S4']


def test_pair_correlation_is_pure_python_and_greedy_ties():
    rng = np.random.default_rng(4)
    x = [float(np.float32(v)) for v in rng.normal(50, 10, 128)]
    y = [float(np.float32(v)) for v in rng.normal(50, 10, 128)]
    assert abs(A.diff_corr(x, y) - float(np.corrcoef(np.diff(x), np.diff(y))[0, 1])) < 1e-12 and A.diff_corr(x, [3.0] * 128) == 0.0
    r = {('a', 'b'): 0.5, ('a', 'c'): 0.9, ('a', 'd'): 0.2, ('b', 'c'): 0.9, ('b', 'd'): 0.9, ('c', 'd'): 0.1}
    pairs, left = A.greedy(['a', 'b', 'c', 'd'], r)
    assert pairs == [('a', 'c', 0.9), ('b', 'd', 0.9)] and left == []                          # ties by (smaller id, larger id)
    pairs, left = A.greedy(['a', 'b', 'c', 'd'], r, excluded={('a', 'c')})
    assert pairs == [('b', 'c', 0.9), ('a', 'd', 0.2)]
    pairs, left = A.greedy(['a', 'b', 'c'], {('a', 'b'): 0.1, ('a', 'c'): 0.3, ('b', 'c'): 0.2})
    assert pairs == [('a', 'c', 0.3)] and left == ['b']                                         # odd remainder


def synthetic(n_pairs=40, n_reserve=16, n_solar=40, mode='rehearsal', late=(), invalid=(), copies=(), seed=0, edit=None):
    """Acquisition record of synthetic stations: n_pairs pairs sharing a day-to-day signal (similarity rising with the pair
    index), reserve stations that fail S1 (one invalid day in the shared window) and solar stations. late: reserve stations
    without data before 2023-06-01; invalid: (station, day) pairs made invalid; copies: (a, b, lag, start, n) copies b's
    values of a lag days later for n days from start."""
    cal = A.calendar(mode)
    first = date(*cal['months'][0], 1)
    ly, lm = cal['months'][-1]
    days = C.dates(first.isoformat(), ((date(ly + 1, 1, 1) if lm == 12 else date(ly, lm + 1, 1)) - timedelta(1)).isoformat())
    rng = np.random.default_rng(seed)
    vals, wind, solar = {}, {}, {}
    for i in range(n_pairs):
        common = rng.gamma(2.0, 30.0, len(days))
        mix = 0.5 + 0.45 * i / max(1, n_pairs - 1)                                             # first-difference r from 0.5 to 0.997
        for j, tag in enumerate('ab'):
            sid = f'P{i:02d}{tag}'
            vals[sid] = 1.0 + mix * common + (1 - mix) * rng.gamma(2.0, 30.0, len(days))
            wind[sid] = dict(duids=[sid + '1'], region=('SA1', 'VIC1', 'NSW1')[i % 3], regions=[])
    for j in range(n_reserve):
        sid = f'R{j:02d}'
        vals[sid] = 1.0 + rng.gamma(2.0, 30.0, len(days))
        wind[sid] = dict(duids=[sid + '1'], region='QLD1', regions=[])
    for j in range(n_solar):
        sid = f'S{j:02d}'
        vals[sid] = 5.0 + rng.gamma(4.0, 10.0, len(days))
        solar[sid] = dict(duids=[sid + '1'], region='QLD1', regions=[])
    stations = sorted(wind) + sorted(solar)
    col = {d: i for i, d in enumerate(days)}
    mean = np.array([vals[s] for s in stations], dtype=np.float32)
    for a, b, lag, start, n in copies:
        ia, ib, k = stations.index(a), stations.index(b), col[start]
        mean[ib, k:k + n] = mean[ia, k - lag:k - lag + n]
    count = np.full(mean.shape, 288, dtype=np.int16)
    for j in range(n_reserve):
        count[stations.index(f'R{j:02d}'), col[cal['shared_window'][0]] + 3] = 0
    for s in late:
        count[stations.index(s), :col['2023-06-01']] = 0
    for s, d in invalid:
        count[stations.index(s), col[d]] = 0
    if edit:
        edit(stations, col, mean, count)
    mean[count < A.VALID_MIN] = np.nan
    daily = A.Daily(stations, days[0], count, mean)
    cand = dict(wind=wind, solar=solar, notes={}, snapshot={})
    return A.finish(DESIGN, mode, cal, cand, daily, dict(files={}, failed={}, month_logs={}, issues={}), None, 'test')


def test_degenerate_pairs_are_removed_before_the_matching():
    cal = A.calendar('rehearsal')
    acq = synthetic(n_pairs=6, n_reserve=0, n_solar=0, copies=[('P05a', 'P02b', 1, '2024-03-01', 8), ('P04a', 'P03b', 0, '2024-05-01', 7)])
    deg = {tuple(d['pair']): d for d in acq['log']['degenerate_pairs']}
    assert ('P02b', 'P05a') in deg and deg[('P02b', 'P05a')]['longest_lagged_identical_run'] >= 8
    assert ('P03b', 'P04a') not in deg                                                         # 7 identical days: kept
    formed = [tuple(p['pair']) for p in acq['log']['formed_pairs']]
    assert ('P02b', 'P05a') not in formed and len(formed) == 6
    assert all(p['identical_nonzero_share'] is not None and 'full' in p['lag_correlations'] and 'recent' in p['lag_correlations'] for p in acq['log']['formed_pairs'])
    ident = synthetic(n_pairs=3, n_reserve=0, n_solar=0, edit=lambda st, col, m, c: m.__setitem__(st.index('P01a'), m[st.index('P00b')]))
    assert ('P00b', 'P01a') in {tuple(d['pair']) for d in ident['log']['degenerate_pairs']}
    assert cal['pair_rule_period'] == ['2023-10-27', '2024-12-31']


def test_rule_a_drops_pairs_whole_and_strata_ascend():
    acq = synthetic(n_pairs=36, invalid=[('P07a', '2025-06-01'), ('P20b', '2025-10-08')])
    removed = {tuple(p['pair']) for p in acq['a_removed']}
    assert removed == {('P07a', 'P07b'), ('P20a', 'P20b')} and len(acq['passed']) == 34
    rp = next(p for p in acq['a_removed'] if p['pair'][0] == 'P07a')
    assert rp['missing_target_dates'] == {'P07a': ['2025-06-01'], 'P07b': []}
    st = PW.strata(acq['passed'])
    assert [len(s) for s in st] == [8, 9, 8, 9]                                                # floor(s * 34 / 4) boundaries
    flat = [p['r'] for s in st for p in s]
    assert flat == sorted(flat) and st[0][0]['r'] <= st[3][-1]['r']
    tie = [dict(order=2, r=0.5, pair=['a', 'b']), dict(order=1, r=0.5, pair=['c', 'd']), dict(order=0, r=0.9, pair=['e', 'f']), dict(order=3, r=0.1, pair=['g', 'h'])]
    assert [p['order'] for s in PW.strata(tie) for p in s] == [3, 1, 2, 0]


def test_key_draws():
    st = [[dict(order=10 * s + i, r=0.1 * s, pair=[f'a{s}{i}', f'b{s}{i}']) for i in range(9 + (s == 3))] for s in range(4)]
    worlds = PW.world_pairs(st, MASTER, 8)
    for w in (0, 5):
        for s in range(4):
            perm = np.random.default_rng(np.random.SeedSequence([MASTER, 3, s, w])).permutation(len(st[s]))
            assert [worlds[w][8 * s + k]['order'] for k in range(8)] == [st[s][int(perm[k])]['order'] for k in range(8)]
    ids = [f'ST{i:03d}' for i in range(30)]
    assert PW.sequence(MASTER, 6, ids[::-1]) == [ids[int(i)] for i in np.random.default_rng(np.random.SeedSequence([MASTER, 6])).permutation(30)]
    assert PW.sequence(MASTER, 8, ids) == [ids[int(i)] for i in np.random.default_rng(np.random.SeedSequence([MASTER, 8])).permutation(30)]
    assert PW.sequence(MASTER, 6, ids) != PW.sequence(MASTER, 8, ids)
    a = np.random.default_rng(np.random.SeedSequence([MASTER, 3, 2, 0])).permutation(9)
    b = np.random.default_rng(np.random.SeedSequence([MASTER, 3, 2])).permutation(9)
    assert np.array_equal(a, b)                                                                 # trailing zeros are ignored (design note)
    lay24 = PW.world_pairs(st, MASTER, 6)
    assert all(lay24[w][8 * s + k] is None for w in range(8) for s in range(4) for k in (6, 7))
    assert all(lay24[w][8 * s + k]['order'] == worlds[w][8 * s + k]['order'] for w in range(8) for s in range(4) for k in range(6))


# ----------------------------------------------------------------------------------------------------- reserves, worlds
def no_shared_station_day(rows):
    seen = set()
    for f in rows.values():
        d = PW.Fragments.days(f['station'], f)
        if d & seen:
            return False
        seen |= d
    return True


def test_probe_first_fill_shared_station_day_rule_and_solar_labels():
    acq = synthetic(n_pairs=32, n_reserve=13, late=('R00', 'R01', 'R02', 'R03'))
    built = PW.construct(DESIGN, acq)
    assert built['layout'] == 'pairs_32' and built['P'] == 32
    for w, fill in enumerate(built['fills']):
        rows = fill['rows']
        assert sorted(rows) == list(range(64)) + list(range(192, 256)) and no_shared_station_day(rows)
        probe = [rows[192 + i] for i in fill['probe_slot_order']]                             # in the order the slots are filled
        wind = [f for f in probe if f['cls'] == 'wind']
        assert len(wind) == 9 * 4 + 4 and probe[len(wind)]['cls'] == 'solar'                  # wind k = 1..4 first, then solar
        assert [f['k'] for f in wind] == sorted(f['k'] for f in wind) and all(f['cls'] == 'solar' for f in probe[len(wind):])
        assert not {f['station'] for f in rows.values()} & {m for e in built['worlds'][w] for m in e['pair']}
        late = [f for f in wind if f['station'] in ('R00', 'R01', 'R02', 'R03')]
        assert all(f['k'] == 1 for f in late)                                                  # their earlier windows are invalid
        assert all(f['k'] == 1 for f in probe if f['cls'] == 'solar')
        took = {(f['station'], f['k']) for f in probe}
        for f in (rows[i] for i in range(64)):
            if f['cls'] == 'wind':
                assert (f['station'], f['k'] + 2) not in took                                   # overlapping probe window not accepted
    blobs = PW.world_blobs(built, 0)
    meta = json.loads(blobs['world_01/world_metadata.json'])
    solar = [f for f in meta['fragments'] if f['cls'] == 'solar']
    assert solar and all(f['label_text'] == PW.SOLAR_LABEL for f in solar)
    assert meta['fragment_counts']['probe']['wind'] + meta['fragment_counts']['probe']['solar'] == 64
    seq = built['wind_sequence']
    ev = {m for e in built['worlds'][0] for m in e['pair']}
    first_wind = [f['station'] for f in (built['fills'][0]['rows'][192 + i] for i in built['fills'][0]['probe_slot_order']) if f['k'] == 1][:5]
    assert first_wind == [s for s in seq if s not in ev][:5]                                    # sequence order within k


def test_probe_slot_order_uses_key_9_w_and_balances_strata():
    for w in (0, 3, 7):
        perm = [int(s) for s in np.random.default_rng(np.random.SeedSequence([MASTER, 9, w])).permutation(4)]
        order, so = PW.probe_slot_order(MASTER, w, 'pairs_32')
        assert so == perm and order == [16 * s + 2 * k + j for k in range(8) for s in perm for j in (0, 1)] and sorted(order) == list(range(64))
        o24, so24 = PW.probe_slot_order(MASTER, w, 'layout_24_pairs')                         # real units first, then vacated slots
        assert so24 == perm and o24[:48] == [16 * s + 2 * k + j for k in range(6) for s in perm for j in (0, 1)]
        assert o24[48:] == [16 * s + j for s in range(4) for j in range(12, 16)]
    assert PW.probe_slot_order(MASTER, 0, 'pairs_32')[1] == [int(s) for s in np.random.default_rng(np.random.SeedSequence([MASTER, 9])).permutation(4)]
    assert len({tuple(PW.probe_slot_order(MASTER, w, 'pairs_32')[1]) for w in range(8)}) > 1   # one permutation per world
    order = PW.probe_slot_order(MASTER, 5, 'pairs_32')[0]
    for n_wind in range(65):                                                                   # wind candidates come first in the probe sequence
        rows = {192 + slot: dict(cls='wind' if pos < n_wind else 'solar', k=1) for pos, slot in enumerate(order)}
        t = PW.class_table(rows, range(64))
        wind_units = [x['wind_units'] for x in t]
        assert sum(wind_units) == n_wind and max(wind_units) - min(wind_units) <= 2               # strata differ by at most one pair
        assert sum(x['mixed_pairs'] for x in t) == n_wind % 2   # an odd count would leave one mixed pair: the fill releases a wind fragment (N4)


def test_new_fill_order_spreads_wind_controls_and_keeps_pairs_together():
    """Strata differ by at most one pair; with an odd wind count the last accepted wind fragment is released (review N4), its
    slot takes the next solar candidate and its station-days are freed, so both members of every pair share the class."""
    for late, accepted, used in ((('R00', 'R01', 'R02', 'R03'), 40, 40), (('R00', 'R01', 'R02'), 43, 42)):
        built = PW.construct(DESIGN, synthetic(n_pairs=32, n_reserve=13, late=late))
        for fill in built['fills']:
            order = fill['probe_slot_order']
            assert [fill['rows'][192 + i]['cls'] for i in order] == ['wind'] * used + ['solar'] * (64 - used)
            t = fill['control_class_by_stratum']
            assert max(x['wind_units'] for x in t) - min(x['wind_units'] for x in t) <= 2 and sum(x['mixed_pairs'] for x in t) == 0
            assert all(fill['rows'][192 + 2 * p]['cls'] == fill['rows'][192 + 2 * p + 1]['cls'] for p in range(32))
            rel = fill['released_wind_fragment']
            assert (rel is None) == (accepted == used)
            if rel is not None:                                                               # the last wind candidate of the probe walk
                assert rel['cls'] == 'wind' and rel['k'] == 4 and (rel['station'], rel['k']) not in {(f['station'], f['k']) for f in fill['rows'].values()}
                assert no_shared_station_day(fill['rows'])
    meta = json.loads(PW.world_blobs(built, 2)['world_03/world_metadata.json'])
    assert meta['probe_control_class'] == [built['fills'][2]['rows'][192 + i]['cls'] for i in range(64)]
    assert meta['control_class_by_stratum'] == built['fills'][2]['control_class_by_stratum'] and meta['probe_slot_order'] == built['fills'][2]['probe_slot_order']
    assert meta['released_wind_fragment'] == built['fills'][2]['released_wind_fragment'] is not None


def test_layout_24_fills_real_units_first():
    built = PW.construct(DESIGN, synthetic(n_pairs=28, n_reserve=0))
    assert built['layout'] == 'layout_24_pairs'
    for fill in built['fills']:
        order = fill['probe_slot_order']
        assert set(order[:48]) == set(fill['real_units']) and order[48:] == fill['vacated_units']
        assert fill['probe']['wind'] == 32 and [fill['rows'][192 + i]['cls'] for i in order] == ['wind'] * 32 + ['solar'] * 32
        assert all(fill['rows'][192 + i]['cls'] == 'solar' for i in fill['vacated_units'])
        t = fill['control_class_by_stratum']
        assert sum(x['wind_units'] for x in t) == 32 and max(x['wind_units'] for x in t) - min(x['wind_units'] for x in t) <= 2


def flagged_and_zero_days(st, col, m, c):
    c[st.index('P10a'), col['2025-01-05']] = 280
    for i, s in enumerate(st):                                                                # 8 days at 0 MW in world 1's early-history fragment only
        if s.startswith('P'):
            m[i, col['2023-10-28']:col['2023-10-28'] + 8] = 0.0


def test_world_files_arrays_policies_and_flags(tmp_path):
    acq = synthetic(edit=flagged_and_zero_days)
    built = PW.construct(DESIGN, acq)
    blobs = {}
    for w in range(2):
        blobs.update(PW.world_blobs(built, w))
    files = PW.write_blobs(blobs, tmp_path / 'out')
    assert all(f.startswith(('world_01/', 'world_02/')) for f in files)
    d = tmp_path / 'out' / 'world_01'
    meta = json.loads((d / 'world_metadata.json').read_text())
    with np.load(d / 'evaluation.npz') as z:
        ev = {k: z[k] for k in z.files}
    cal = acq['calendar']
    u0 = meta['units'][0]['station']
    s0 = acq['daily'].series(u0)
    assert np.array_equal(ev['pre_target'][0], np.array(C.values_in(s0, *cal['worlds'][0]['pre_target']), dtype=np.float32))
    shared = np.array(C.values_in(s0, *cal['shared_window']), np.float64)
    assert ev['scale_lag7_fixed_pre_context'][0] == np.float32(np.mean(np.abs(shared[7:] - shared[:-7])))
    assert ev['scale_lag1_fixed_pre_context'][0] == np.float32(np.mean(np.abs(np.diff(shared))))
    with np.load(d / 'target_flags.npz') as z:
        flags = {k: z[k] for k in z.files}
    units = [u['station'] for u in meta['units']]
    if 'P10a' in units:
        i = units.index('P10a')
        j = C.dates(*cal['worlds'][0]['pre_target']).index('2025-01-05')
        assert flags['pre_target'][i, j] and flags['pre_target'].sum() == 1
    with np.load(d / 'assignments.npz') as z:
        masks = {k: z[k] for k in z.files}
    assert all(np.array_equal(masks[p], TP.masks(MASTER, 0)[p]) for p in TP.POLICIES)
    with np.load(d / 'Q/train.npz') as z:
        fq = z['fragments']
    with np.load(d / 'C/train.npz') as z:
        fc = z['fragments']
    q = np.flatnonzero(masks['Q'])
    assert np.array_equal(fq[192 + q[0], 128:], ev['pre_target'][q[0]]) and np.array_equal(fq[:192], fc[:192])
    early = cal['worlds'][0]['train_early_history_eval']
    assert np.array_equal(fc[64], np.array(C.values_in(s0, early['context'][0], early['label'][1]), dtype=np.float32))
    assert meta['layout'] == 'pairs_32' and meta['non_blind_label'] == 'non-blind supplementary domain' and meta['scale_window'] == cal['shared_window']
    sched = json.loads((d / 'Q/schedule.json').read_text())
    assert sched['probe_slot_exposed'] == masks['Q'].tolist() and meta['training_seed'] == int(np.random.SeedSequence([MASTER, 10, 0]).generate_state(1)[0])
    again = PW.world_blobs(PW.construct(DESIGN, synthetic(edit=flagged_and_zero_days)), 1)
    assert again == {k: v for k, v in blobs.items() if k.startswith('world_02/')}              # world files are byte-reproducible
    assert 0 < meta['probe_label_max_abs_diff_corr'] <= 1 and all(u['similarity_weekday_removed'] is not None for u in meta['units'])
    assert early['context'][0] == '2023-10-27' and cal['worlds'][1]['train_early_history_eval']['context'][0] == '2023-11-12'   # review N2
    assert all(u['zero_day_share'] == dict(train_early_history_eval=8 / 144, train_internal_pre_context_eval=0.0) for u in meta['units'])
    meta2 = json.loads((tmp_path / 'out/world_02/world_metadata.json').read_text())
    assert all(u['zero_day_share']['train_early_history_eval'] == 0.0 for u in meta2['units'])   # world 2's fragment starts 16 days later


def test_layout_24_pairs_when_p_is_below_32():
    acq = synthetic(n_pairs=28)
    built = PW.construct(DESIGN, acq)
    assert built['layout'] == 'layout_24_pairs' and [h['layout'] for h in built['history']] == ['layout_24_pairs']
    fill = built['fills'][0]
    vac = [16 * s + j for s in range(4) for j in range(12, 16)]
    assert fill['vacated_units'] == vac and len(fill['real_units']) == 48
    assert sorted(fill['rows']) == list(range(64)) + [64 + i for i in vac] + [128 + i for i in vac] + list(range(192, 256))
    assert no_shared_station_day(fill['rows']) and fill['wind_reserve_stations'] == 56 + 16 - 48
    blobs = PW.world_blobs(built, 0)
    with np.load(io.BytesIO(blobs['world_01/evaluation.npz'])) as z:
        assert z['pre_target'].shape == (48, 16) and z['unit_positions'].tolist() == fill['real_units']
    with np.load(io.BytesIO(blobs['world_01/assignments.npz'])) as z:
        masks = {k: z[k] for k in z.files}
    assert np.array_equal(masks['Z'], TP.masks(MASTER, 0)['Z']) and masks['real_units'].sum() == 48
    with np.load(io.BytesIO(blobs['world_01/Z/train.npz'])) as z:
        fz = z['fragments']
    with np.load(io.BytesIO(blobs['world_01/C/train.npz'])) as z:
        fc = z['fragments']
    for i in vac:                                                                               # an exposure on a vacated position has no effect
        assert np.array_equal(fz[192 + i], fc[192 + i]) and np.array_equal(fz[64 + i], fc[64 + i])
    meta = json.loads(blobs['world_01/world_metadata.json'])
    assert meta['realised_saturation']['Z'] == float((masks['Z'] * masks['real_units']).sum()) / 48


def test_fallback_from_32_pairs_and_stop_conditions():
    acq = synthetic(n_pairs=32, n_reserve=2, n_solar=30)
    built = PW.construct(DESIGN, acq)
    assert [h['layout'] for h in built['history']] == ['pairs_32', 'layout_24_pairs'] and not built['history'][0]['accepted']
    assert built['layout'] == 'layout_24_pairs'
    with pytest.raises(A.DomainStop, match='layout_24_pairs'):
        PW.construct(DESIGN, synthetic(n_pairs=32, n_reserve=2, n_solar=3))
    with pytest.raises(A.DomainStop, match='P < 24'):
        PW.construct(DESIGN, synthetic(n_pairs=23))


def test_leak_checks_stop_without_writing_and_low_information_windows(tmp_path):
    acq = synthetic()
    built = PW.construct(DESIGN, acq)
    W = acq['calendar']['worlds'][0]
    e = built['worlds'][0][5]
    unit = e['pair'][0]
    s = acq['daily'].series(unit)
    early = C.values_in(s, *W['train_early_history_eval']['label'])
    for d, v in zip(C.dates(*W['post_near_target']), early):                                  # plant a copy of a training window
        s[d] = v
    with pytest.raises(RuntimeError, match='Leak check failed'):
        PW.world_blobs(built, 0)
    acq2 = synthetic()
    built2 = PW.construct(DESIGN, acq2)
    unit2 = built2['worlds'][0][9]['pair'][1]
    s2 = acq2['daily'].series(unit2)
    for d in C.dates(W['pre_target'][0], W['post_near_target'][1]):                           # 0 MW for 32 days: low information
        s2[d] = 0.0
    meta = json.loads(PW.world_blobs(built2, 0)['world_01/world_metadata.json'])
    i = [u['station'] for u in meta['units']].index(unit2)
    exposing = [p for p in TP.POLICIES if TP.masks(MASTER, 0)[p][i]]
    assert exposing and all(meta['leak_checks'][p]['post_hits_low_information'] > 0 for p in exposing)
    assert meta['low_information_target_windows'] >= 2
    assert {(x['station'], x['period']) for x in meta['low_information_targets']} >= {(unit2, 'pre'), (unit2, 'post_near')}   # analysis (ii)


def test_post_cutoff_values_change_only_allowed_fragments():
    import invariance_test_wind_v01 as INV
    acq = synthetic()
    built = PW.construct(DESIGN, acq)
    base = dict(built=built, blobs={k: v for w in range(8) for k, v in PW.world_blobs(built, w).items()})

    def perturb(stations, col, mean, count):                                                   # every value after the cutoff, before screening
        k = col['2025-01-01']
        mean[:, k:] = np.random.default_rng(3).uniform(0, 500, mean[:, k:].shape)
    acq2 = synthetic(edit=perturb)
    built2 = PW.construct(DESIGN, acq2)
    assert INV.selection(acq, built) == INV.selection(acq2, built2)
    pert = dict(built=built2, blobs={k: v for w in range(8) for k, v in PW.world_blobs(built2, w).items()})
    ok, rec = INV.fragment_level(base, pert)
    assert ok and rec[1]['policies']['C']['changed_internal_context'] > 0 and rec[0]['policies']['C']['changed_rows'] == 0
    assert rec[0]['policies']['Z']['changed_exposed_probe'] == 32 and rec[0]['evaluation_arrays_changed']


def test_invariance_compares_the_statistics_and_the_value_control_changes_r(monkeypatch):
    """Review S3: a planted leak that lets the lag-7 MAE behind S3 read 8 days after the cutoff leaves every decision unchanged
    but changes the statistics, so verdict() reports it; changing the values of one shared-window day of one station (presence
    kept) changes its first-difference r."""
    import invariance_test_wind_v01 as INV

    def post(stations, col, mean, count):
        k = col['2025-01-01']
        mean[:, k:] = np.random.default_rng(3).uniform(1, 500, mean[:, k:].shape)

    def rec(acq):
        return dict(selection=INV.selection(acq, None), statistics=INV.statistics(acq, None, {}))
    kw = dict(n_pairs=6, n_reserve=2, n_solar=1)
    base, pert = rec(synthetic(**kw)), rec(synthetic(edit=post, **kw))
    assert INV.verdict(base, pert)[2] and base['statistics']['stations']['P00a']['positive_days'] == 128
    orig = A.screen_station

    def leaky(series, cal):
        ok, res, st = orig(series, cal)
        late = C.values_in(series, C.shift_date(cal['shared_window'][0], -8), C.shift_date(cal['shared_window'][1], -8))
        if st is not None and all(v is not None for v in late):
            st = dict(st, lag7_mae=float(C.lag7_mae(late)))
        return ok, res, st
    monkeypatch.setattr(A, 'screen_station', leaky)
    same, stats, invariant = INV.verdict(rec(synthetic(**kw)), rec(synthetic(edit=post, **kw)))
    assert all(same.values()) and not stats['stations'] and not invariant                     # decisions alone would miss it
    monkeypatch.undo()
    cal = A.calendar('rehearsal')

    def bump(stations, col, mean, count):
        mean[stations.index('P00a'), col[C.shift_date(cal['shared_window'][0], -9)]] += 37.0
    neg = rec(synthetic(edit=bump, **kw))
    changed = [k for k, v in base['statistics']['pair_statistics'].items() if 'P00a' in k.split('|') and neg['statistics']['pair_statistics'][k][0] != v[0]]
    assert len(changed) == len([k for k in base['statistics']['pair_statistics'] if 'P00a' in k.split('|')]) > 0 and not INV.verdict(base, neg)[2]


def test_invariance_report_and_the_freeze_check_on_synthetic_runs(tmp_path, monkeypatch):
    """The whole invariance script (main) with the acquisition step replaced by synthetic records that apply the perturbation,
    the presence control and the value control to the daily values: the report passes, its base equals the stored rehearsal
    (selection, statistics with the stored scales, daily values, world files) and wind_freeze_v01.invariance_passed accepts it;
    a changed stored scale is detected (review S3)."""
    import invariance_test_wind_v01 as INV
    import wind_freeze_v01 as F
    kw = dict(n_pairs=24, n_reserve=8, n_solar=40)

    def fake_acquire(client, design, mode, workers=1, cache_dir=None, budget=None, perturb=None, drop=None, bump=None, **k):
        issues = dict(perturbed_rows=0, dropped_rows=0, bumped_rows=0)

        def edit(stations, col, mean, count):
            if perturb is not None:
                j = col['2025-01-01']
                mean[:, j:] = np.random.default_rng(int.from_bytes(perturb[:4], 'big')).uniform(1, 500, mean[:, j:].shape)
                issues['perturbed_rows'] = int(mean[:, j:].size)
            if drop is not None:
                for duid in drop[0]:
                    count[stations.index(duid[:-1]), col[drop[1].isoformat()]] = 0
                    issues['dropped_rows'] += 288
            if bump is not None:
                for duid in bump[0]:
                    mean[stations.index(duid[:-1]), col[bump[1].isoformat()]] += 37.0
                    issues['bumped_rows'] += 288
        acq = synthetic(edit=edit, **kw)
        acq['report']['data_issues'] = issues
        return acq
    A.write(synthetic(**kw), tmp_path / 'acq')
    PW.main(['--mode', 'rehearsal', '--acq', str(tmp_path / 'acq'), '--out', str(tmp_path / 'worlds')])
    monkeypatch.setattr(A, 'acquire', fake_acquire)
    args = ['--acq', str(tmp_path / 'acq'), '--worlds', str(tmp_path / 'worlds'), '--cache', str(tmp_path / 'cache'), '--work', str(tmp_path / 'work')]
    INV.main(args + ['--out', str(tmp_path / 'inv.json')])
    rep = json.loads((tmp_path / 'inv.json').read_text())
    assert rep['invariant'] and all(rep['statistics_identical'].values()) and all(rep['base_matches_stored_rehearsal'].values())
    assert rep['fragment_level']['only_allowed_changes'] and rep['negative_control']['selection_changed']
    v = rep['value_negative_control']
    assert v['r_changed'] and v['pairs_with_station'] == v['pairs_with_changed_r'] == 47 and v['bumped_rows'] == 288 and not v['statistics_identical']['pair_statistics']
    assert F.invariance_passed(rep) and not F.invariance_passed(dict(rep, value_negative_control=dict(v, r_changed=False)))
    ev = tmp_path / 'worlds/world_03/evaluation.npz'
    with np.load(ev) as z:
        arrays = {k: z[k] for k in z.files}
    arrays['scale_lag1_fixed_pre_context'][5] += 1
    ev.write_bytes(PW.npz(**arrays))
    INV.main(args + ['--out', str(tmp_path / 'inv2.json')])
    rep2 = json.loads((tmp_path / 'inv2.json').read_text())
    assert rep2['invariant'] and not rep2['base_matches_stored_rehearsal']['statistics'] and not F.invariance_passed(rep2)


def test_rule_a_report(tmp_path):
    import report_a_removed_wind_v01 as RA
    acq = synthetic(n_pairs=34, invalid=[('P03b', '2025-02-01'), ('P03b', '2025-02-02')])
    A.write(acq, tmp_path / 'acq')
    r = RA.report('rehearsal', tmp_path / 'acq')
    assert r['counts'] == dict(formed_pairs=len(acq['log']['formed_pairs']), selected_pairs=33, selected_units=66, removed_pairs=1,
                               units_failing_A=1, siblings_removed_with_them=1)
    assert r['units_failing_A'][0]['station'] == 'P03b' and r['units_failing_A'][0]['invalid_A_days'] == 2
    assert set(r['standardized_mean_difference_failing_vs_selected']) >= {'level_mean', 'scale_lag7'}
    back = A.load(tmp_path / 'acq', 'rehearsal')
    assert back['passed'] == json.loads(json.dumps(acq['passed'])) and np.array_equal(back['daily'].count, acq['daily'].count)


# --------------------------------------------------------------------------------------------------- freeze and formal
def project_copy(tmp_path):
    import wind_freeze_v01 as F
    root = tmp_path / 'project'
    for rel in F.CODE + F.RECORDS + ('protocol/wind_design_v01.json',):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    return root


def pinned_bodies():
    import wind_freeze_v01 as F
    dud, alloc, gen = registration()
    bodies = {}
    for u in F.pinned_urls():
        if 'DUDETAILSUMMARY' in u:
            bodies[u] = dud
        elif 'DUALLOC' in u:
            bodies[u] = alloc
        elif 'GENUNITS' in u:
            bodies[u] = gen
        else:
            y, m = A.archive_month(u)
            bodies[u] = scada([(f'{y}/{m:02d}/01 00:05:00', 'W1', '1')])
    return bodies


def freeze_inputs(tmp_path, root, name='src', bodies=None):
    """A recount response cache holding every pin, and the mandatory freeze inputs (review S4): recount and rehearsal
    acquisitions written by A.write (the recount report's snapshot and files are those of the cache), and stand-ins for the
    capacity report, the worlds manifest, the rule-A report, a passed invariance report and the review record."""
    import wind_freeze_v01 as F
    src = tmp_path / name
    c = A.WindClient(src, opener=Server(bodies or pinned_bodies()), sleep=lambda s: None)
    for u in F.pinned_urls():
        c.get(u, validate=A.valid_mmsdm_zip)
    if not (root / F.RECOUNT / 'acquisition').exists():
        log = F.source_log(src)
        rc = synthetic(n_pairs=4, n_reserve=0, n_solar=2, mode='recount')
        cal = A.calendar('recount')
        rc['report']['snapshot'] = {t: dict(url=u, sha256=log[u]['sha256'], bytes=log[u]['bytes']) for t, u in A.snapshot_urls(cal).items()}
        rc['report']['files'] = {A.month_key(ym): [dict(url=u, file=log[u]['file'], sha256=log[u]['sha256'])] for ym in cal['months']
                                 for u in [A.month_url(A.SCADA, *ym)]}
        A.write(rc, root / F.RECOUNT / 'acquisition')
        A.write(synthetic(n_pairs=4, n_reserve=0, n_solar=2), root / F.REHEARSAL / 'acquisition')
        stand_ins = {f'{F.RECOUNT}/capacity/capacity_report.json': {}, f'{F.REHEARSAL}/worlds/manifest.json': {}, f'{F.REHEARSAL}/a_removed_report.json': {},
                     F.REVIEW: dict(record_id='stand-in review record'),
                     f'{F.REHEARSAL}/invariance_report.json': dict(invariant=True, fragment_level=dict(only_allowed_changes=True),
                                                                   negative_control=dict(selection_changed=True), value_negative_control=dict(r_changed=True),
                                                                   base_matches_stored_rehearsal=dict(selection=True, statistics=True, world_files=True))}
        for rel, v in stand_ins.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(json.dumps(v))
    return src


def test_freeze_pins_from_the_recount_cache_and_formal_mode_checks_them(tmp_path):
    import wind_freeze_v01 as F
    root = project_copy(tmp_path)
    src = freeze_inputs(tmp_path, root)
    tests_log = tmp_path / 'tests.txt'
    tests_log.write_text('passed\n')
    with pytest.raises(RuntimeError, match='numpy'):
        F.freeze(tests_log, src, root=root, numpy_version='2.5.3')
    rec = F.freeze(tests_log, src, root=root, numpy_version='2.2.6')
    design = json.loads((root / 'protocol/wind_design_v01.json').read_text())
    assert design['status'] == 'frozen_before_formal_acquisition' and len(rec['snapshot']) == 3 + 53 and rec['wind_stations'] == 3
    assert set(rec['code_files']) == set(F.CODE) and all(not A.archive_month(u) > (2025, 12) for u in rec['snapshot'])
    log = F.source_log(src)
    assert all(e['sha256'] == log[u]['sha256'] for u, e in rec['snapshot'].items())                # every pin equals the recount cache
    seeded = [json.loads(l) for l in (root / 'data/domains_snapshot_v01/wind/raw/requests.jsonl').read_text().splitlines()]
    assert len(seeded) == 56 and all(e.get('from_source_cache') for e in seeded)
    assert rec['review'] == dict(path=F.REVIEW, sha256=F.sha(root / F.REVIEW)) and rec['runs_amendment'] == design['runs_amendment_at_freezing'] == F.RUNS_AMENDMENT
    for rel in (f'{F.RECOUNT}/acquisition/daily.npz', f'{F.RECOUNT}/acquisition/acquisition_manifest.json', f'{F.REHEARSAL}/invariance_report.json', F.REVIEW):
        assert rec['records'][rel] == F.sha(root / rel)
    assert F.recount_from_record(rec, root)['manifest_sha256'] == rec['recount']['manifest_sha256']
    out_raw = tmp_path / 'formal/raw'
    F.formal_setup(out_raw, root=root, numpy_version='2.2.6')
    run = A.WindClient(out_raw, formal=True, opener=no_network)
    st = A.candidates(run, A.calendar('formal'))                                               # served from the pins only
    assert sorted(st['wind']) == ['HY', 'WA', 'WB']
    assert run.get(A.month_url(A.SCADA, 2021, 8))                                              # a pre-cutoff file from its pin
    F.snapshot_check(out_raw, rec)
    with open(out_raw / 'requests.jsonl', 'a') as f:                                           # a pinned URL answered by the network
        f.write(json.dumps(dict(url=A.month_url(A.SCADA, 2022, 1), file='x.bin')) + '\n')
    with pytest.raises(RuntimeError, match='Pinned requests answered from the network'):
        F.snapshot_check(out_raw, rec)
    with pytest.raises(RuntimeError, match='numpy'):
        F.formal_setup(tmp_path / 'other', root=root, numpy_version='2.5.3')
    daily = root / F.RECOUNT / 'acquisition/daily.npz'
    body = daily.read_bytes()
    daily.write_bytes(body + b'x')
    with pytest.raises(RuntimeError, match='differ from their manifest: daily.npz'):              # the recount is pinned by its manifest
        F.recount_from_record(rec, root)
    daily.write_bytes(body)
    (root / 'scripts/tpami_domain_common_v01.py').write_text('# changed\n')
    with pytest.raises(RuntimeError, match='Code differs'):
        F.formal_setup(tmp_path / 'other', root=root, numpy_version='2.2.6')
    with pytest.raises(RuntimeError, match='not a draft'):
        F.freeze(tests_log, src, root=root, numpy_version='2.2.6')


def test_freeze_refuses_without_mandatory_records_or_with_pins_unlike_the_recount(tmp_path):
    """Review S4 and N9: every refusal leaves the design a draft, writes no record and copies no pin."""
    import wind_freeze_v01 as F
    root = project_copy(tmp_path)
    src = freeze_inputs(tmp_path, root)
    tests_log = tmp_path / 'tests.txt'
    tests_log.write_text('passed\n')
    design = root / 'protocol/wind_design_v01.json'
    text = design.read_text()

    def refused(match, source=src):
        before = design.read_text()
        with pytest.raises(RuntimeError, match=match):
            F.freeze(tests_log, source, root=root, numpy_version='2.2.6')
        assert design.read_text() == before and not (root / 'protocol/wind_freeze_record_v01.json').exists()
        assert not (root / 'data/domains_snapshot_v01').exists()

    def swap(rel, new, match):
        path = root / rel
        old = path.read_bytes()
        if new is None:
            path.unlink()
        else:
            path.write_bytes(new)
        refused(match)
        path.write_bytes(old)
    swap(F.REVIEW, None, 'Missing files: ' + F.REVIEW)
    for rel in (f'{F.RECOUNT}/acquisition/acquisition_manifest.json', f'{F.RECOUNT}/capacity/capacity_report.json',
                f'{F.REHEARSAL}/worlds/manifest.json', f'{F.REHEARSAL}/invariance_report.json'):
        swap(rel, None, 'Missing files')
    inv = json.loads((root / F.REHEARSAL / 'invariance_report.json').read_text())
    swap(f'{F.REHEARSAL}/invariance_report.json', json.dumps(dict(inv, value_negative_control=dict(r_changed=False))).encode(), 'invariance record')
    swap(f'{F.REHEARSAL}/invariance_report.json', json.dumps(dict(inv, invariant=False)).encode(), 'invariance record')
    swap(f'{F.RECOUNT}/acquisition/daily.npz', b'not the recount', 'differ from their manifest')
    d = json.loads(text)
    d['windows']['by_world'][3]['pre_target'][0] = '2026-02-19'
    swap('protocol/wind_design_v01.json', json.dumps(d).encode(), 'Calendar: windows.by_world')
    d = json.loads(text)
    d['windows']['shared_screening_window'][0] = '2025-08-25'
    swap('protocol/wind_design_v01.json', json.dumps(d).encode(), 'Calendar: windows.shared_screening_window')
    other = dict(pinned_bodies())
    u = A.month_url(A.SCADA, 2024, 2)
    other[u] = scada([('2024/02/01 00:05:00', 'W1', '2')])                                    # republished: other bytes than the recount read
    refused('Pins differ from the recount report: ' + re.escape(u), freeze_inputs(tmp_path, root, 'src2', other))
    partial = tmp_path / 'src3'
    partial.mkdir()
    lines = (src / 'requests.jsonl').read_text().splitlines()
    (partial / 'requests.jsonl').write_text('\n'.join(lines[:-1]) + '\n')
    for e in map(json.loads, lines[:-1]):
        shutil.copyfile(src / e['file'], partial / e['file'])
    refused('Pins missing from the source cache', partial)
    rec = F.freeze(tests_log, src, root=root, numpy_version='2.2.6')                              # the unchanged inputs still freeze
    assert rec['recount']['manifest_sha256'] == F.sha(root / F.RECOUNT / 'acquisition/acquisition_manifest.json')


def test_formal_start_gate_restart_in_the_formal_run(tmp_path, monkeypatch):
    """Review B1 and N8 at the level of the formal run (main): not listed -> exit 4, a start line with the listing SHA-256 and
    part list, nothing of 2026-10 cached, no failure recorded; started again once listed -> the gate passes and its record
    is logged; here the run then stops (the fake pins hold one row per month) with a stop report, exit 5."""
    import wind_freeze_v01 as F
    root = project_copy(tmp_path)
    src = freeze_inputs(tmp_path, root)
    tests_log = tmp_path / 'tests.txt'
    tests_log.write_text('passed\n')
    rec = F.freeze(tests_log, src, root=root, numpy_version='2.2.6')
    setup, recount = F.formal_setup, F.recount_from_record
    monkeypatch.setattr(F, 'formal_setup', lambda raw: setup(raw, root=root, numpy_version='2.2.6'))
    monkeypatch.setattr(F, 'recount_from_record', lambda r: recount(r, root))
    monkeypatch.setattr(A, 'DESIGN', root / 'protocol/wind_design_v01.json')
    srv = Server({A.listing_url(2026, 10): listing(2026, 10, [])})

    class Fake(A.WindClient):
        def __init__(self, cache, formal=False, **kw):
            super().__init__(cache, formal=formal, opener=srv, sleep=lambda s: None)
    monkeypatch.setattr(A, 'WindClient', Fake)
    out = tmp_path / 'formal'
    with pytest.raises(SystemExit) as e:
        A.main(['--mode', 'formal', '--out', str(out)])
    assert e.value.code == 4 and srv.calls == [A.listing_url(2026, 10)]
    starts = [json.loads(l) for l in (out / 'starts.jsonl').read_text().splitlines()]
    assert starts[0]['status'] == 'not_yet_published' and starts[0]['parts'] == [] and len(starts[0]['listing_sha256']) == 64
    raw = out / 'raw'
    assert not (raw / 'failures.jsonl').exists() and not Fake(raw, formal=True).path(F01).exists()
    assert len(list(raw.glob('*.bin'))) == len(rec['snapshot'])                                   # only the pins
    srv.bodies.update({A.listing_url(2026, 10): listing(2026, 10, [N01]), F01: oct_part(OCT)})
    with pytest.raises(SystemExit) as e:
        A.main(['--mode', 'formal', '--out', str(out)])
    assert e.value.code == 5
    starts = [json.loads(l) for l in (out / 'starts.jsonl').read_text().splitlines()]
    assert [s['status'] for s in starts] == ['not_yet_published', 'gate_passed'] and starts[1]['gate']['parts'] == [1]
    assert srv.calls[1:4] == [A.listing_url(2026, 10), F01, A.listing_url(2026, 10)]              # the listing is read again on this start
    stop = json.loads((out / 'stop_report.json').read_text())
    assert stop['kind'] == 'DomainStop' and 'failed files in the stop range' in stop['reason']
    failed = [json.loads(l)['url'] for l in (raw / 'failures.jsonl').read_text().splitlines()]
    assert failed and all(A.archive_month(u) < (2026, 10) for u in failed)                     # never the newest month


def test_rehearsal_run_writes_a_stop_report_on_a_failed_request(tmp_path, monkeypatch):
    """Review N8: a request that fails for good outside values() (here the registration snapshot) gives a stop report, exit 5."""
    srv = Server()

    class Fake(A.WindClient):
        def __init__(self, cache, formal=False, **kw):
            super().__init__(cache, formal=formal, opener=srv, sleep=lambda s: None)
    monkeypatch.setattr(A, 'WindClient', Fake)
    with pytest.raises(SystemExit) as e:
        A.main(['--mode', 'rehearsal', '--out', str(tmp_path / 'r')])
    stop = json.loads((tmp_path / 'r/stop_report.json').read_text())
    assert e.value.code == 5 and stop['kind'] == 'FetchError' and 'DUDETAILSUMMARY' in stop['reason'] and len(srv.calls) == 1


def test_pin_check_runs_after_the_candidate_stage_before_any_monthly_request(tmp_path):
    """Review N8: acquire() calls after_candidates right after the registration snapshot, before any monthly request."""
    dud, alloc, gen = registration()
    urls = A.snapshot_urls(A.calendar('rehearsal'))
    srv = Server({urls['DUDETAILSUMMARY']: dud, urls['DUALLOC']: alloc, urls['GENUNITS']: gen})
    seen = []

    def hook(cand):
        seen.append((sorted(cand['wind']), list(srv.calls)))
        raise A.DomainStop('pin check')
    with pytest.raises(A.DomainStop, match='pin check'):
        A.acquire(A.WindClient(tmp_path, opener=srv, sleep=lambda s: None), DESIGN, 'rehearsal', after_candidates=hook)
    assert seen and seen[0][1] == list(urls.values()) and srv.calls == list(urls.values())


def test_pre_cutoff_stage_must_equal_the_recount_before_any_later_month_is_parsed(tmp_path, monkeypatch):
    """Review S4: values() parses the months up to the cutoff month, calls the hook with their daily values and only then
    parses later months; pre_cutoff_check stops unless candidates, daily values and the screening log equal the recount."""
    stations = {'wind': {'SA_': dict(duids=['A1'], region='SA1')}, 'solar': {}}
    srv = Server({A.month_url(A.SCADA, y, m): scada(month_rows(y, m, dict(A1=lambda d, i: '3'))) for y, m in ((2025, 10), (2025, 11), (2025, 12))})
    parsed, seen = [], {}
    orig = A.read_month
    monkeypatch.setattr(A, 'read_month', lambda paths, month, *a, **k: parsed.append(tuple(month)) or orig(paths, month, *a, **k))

    def hook(daily_pre):
        seen.update(parsed=list(parsed), days=(daily_pre.days[0], daily_pre.days[-1]))
        raise A.DomainStop('differs from the recount')
    cal = dict(months=[(2025, 10), (2025, 11), (2025, 12)], cutoff='2025-11-30', stop_months=[])
    with pytest.raises(A.DomainStop, match='differs from the recount'):
        A.values(A.WindClient(tmp_path, opener=srv, sleep=lambda s: None), cal, stations, before_post_cutoff=hook)
    assert seen == dict(parsed=[(2025, 10), (2025, 11)], days=('2025-10-01', '2025-11-30')) and parsed == [(2025, 10), (2025, 11)]
    monkeypatch.undo()
    acq = synthetic(n_pairs=6, n_reserve=1, n_solar=1, mode='recount')
    recount = json.loads(json.dumps(dict(candidates=acq['candidates'], log=acq['log'])))
    check = A.pre_cutoff_check(dict(recount, daily=acq['daily']))
    cal = A.calendar('formal')
    check(acq['daily'], acq['candidates'], cal)                                                  # equal: passes
    d = acq['daily']
    changed = A.Daily(d.stations, d.first_day, d.count.copy(), d.mean.copy())
    changed.mean[changed.row['P00a'], changed.col[C.shift_date(cal['shared_window'][0], -9)]] += 1.0
    with pytest.raises(A.DomainStop, match='daily values up to the cutoff, pre-cutoff selection'):
        check(changed, acq['candidates'], cal)
    early = A.Daily(d.stations, d.first_day, d.count.copy(), d.mean.copy())
    early.mean[early.row['P00a'], 0] += 1.0                                                     # a day before every window
    with pytest.raises(A.DomainStop, match='differs from the recount: daily values up to the cutoff$'):
        check(early, acq['candidates'], cal)
    fewer = dict(acq['candidates'], solar={})
    with pytest.raises(A.DomainStop, match='candidate stations'):
        check(acq['daily'], fewer, cal)


def test_acquisition_outputs_are_checked_against_their_manifest(tmp_path):
    """Review S4: load() refuses outputs whose SHA-256 differ from acquisition_manifest.json or that have none; the formal
    world builder also requires the frozen acquisition code, the frozen design and the start-gate record."""
    acq = synthetic(n_pairs=4, n_reserve=0, n_solar=2)
    man = A.write(acq, tmp_path / 'acq')
    back = A.load(tmp_path / 'acq', 'rehearsal')
    assert back['manifest'] == man and set(man['files']) == set(A.OUTPUTS) and back['manifest_sha256'] == A.sha((tmp_path / 'acq/acquisition_manifest.json').read_bytes())
    for name in A.OUTPUTS:
        path = tmp_path / 'acq' / name
        body = path.read_bytes()
        path.write_bytes(body + b' ')
        with pytest.raises(RuntimeError, match='differ from their manifest: ' + name):
            A.load(tmp_path / 'acq')
        path.write_bytes(body)
    (tmp_path / 'acq/acquisition_manifest.json').unlink()
    with pytest.raises(RuntimeError, match='No acquisition_manifest.json'):
        A.load(tmp_path / 'acq')
    rec = dict(code_files={'scripts/acquire_wind_v01.py': A.CODE_SHA}, design=dict(sha256=acq['report']['design_sha256']))
    formal = dict(manifest=dict(man, mode='formal'), report=dict(acq['report'], mode='formal', newest_month_gate=dict(parts=[1])))
    PW.formal_acquisition_check(formal, rec)
    for bad, match in ((dict(formal, report=dict(formal['report'], newest_month_gate=None)), 'start-gate'),
                       (dict(formal, manifest=dict(formal['manifest'], code_sha256='0' * 64)), 'acquisition code'),
                       (dict(formal, manifest=dict(formal['manifest'], design_sha256='0' * 64)), 'acquisition design'),
                       (dict(formal, manifest=man), 'not a formal run')):
        with pytest.raises(RuntimeError, match=match):
            PW.formal_acquisition_check(bad, rec)


def test_calendar_of_the_code_must_equal_the_design():
    """Review N9."""
    cal = A.check_calendar(DESIGN)
    assert cal['shared_window'] == DESIGN['windows']['shared_screening_window'] and len(cal['worlds']) == 8
    for path, value in (((('by_world', 7, 'post_far_target', 1)), '2026-10-09'), (('s1_union', 0, 0), '2024-03-01'),
                        (('availability_range', 1), '2026-10-09'), (('pair_rule_period', 0), '2024-10-27'), (('evaluation_data_range', 0), '2024-10-25')):
        d = json.loads(json.dumps(DESIGN))
        x = d['windows']
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
        with pytest.raises(RuntimeError, match='Calendar: windows.' + path[0]):
            A.check_calendar(d)
