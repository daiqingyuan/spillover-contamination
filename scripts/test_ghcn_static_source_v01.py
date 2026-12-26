"""Tests of the static-file source of GHCN-Daily TMAX (ghcn_static_source_v01) on small synthetic by_year files, offline."""
import gzip, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import ghcn_static_source_v01 as S
import acquire_ghcn_v01 as G
import acquire_usgs_v01 as U

A, B, C3 = 'USC00000001', 'CAN00000002', 'GME00000003'
LINES_2020 = [   # station A: TMAX and PRCP; station B: only PRCP on the 2nd; an unwanted station; a late line out of date order
    f'{A},20200101,TMAX,184,,,7,0700', f'{A},20200101,PRCP,0,,,7,0700', f'{B},20200101,TMAX,-5,,S,C,',
    'XXX00000009,20200101,TMAX,999,,,S,', f'{A},20200102,PRCP,12,,,7,0700', f'{A},20200102,TMAX,-150,,,7,0700',
    f'{B},20200102,PRCP,3,,,C,', f'{A},20200103,TMAX,0,,,7,', f'{B},20200101,TMIN,-60,,,C,', f'{B},20200103,SNOW,5,,,C,']
LINES_2021 = [f'{A},20210101,TMAX,200,H,,7,', f'{B},20210101,TMAX,5,,,C,']


def index(tmp_path, years=((2020, LINES_2020), (2021, LINES_2021)), stations=(A, B, C3)):
    counts = []
    tmp_path.mkdir(parents=True, exist_ok=True)
    for y, lines in years:
        p = tmp_path / f'{y}.csv.gz'
        with gzip.open(p, 'wb') as f:
            f.write(('\n'.join(lines) + '\n').encode())
        counts.append(S.extract_year(p, stations, tmp_path / 'work'))
    return counts, S.finish_index(tmp_path / 'work', tmp_path / 'index'), S.StaticValues(tmp_path / 'index')


def test_the_answer_has_the_form_of_the_service(tmp_path):
    counts, done, V = index(tmp_path)
    assert counts[0] == dict(lines=10, wanted_lines=9, tmax=4, date_steps_back=1) and done == dict(stations=2, records=8, tmax=6, bytes=done['bytes'])
    body = V.response([B, A, C3], '2020-01-01', '2020-12-31')            # the order of the request; a station without data gives no row
    assert body == (b'"STATION","DATE","TMAX","TMAX_ATTRIBUTES"\n'
                    b'"CAN00000002","2020-01-01","-0.5",",S,C"\n'
                    b'"CAN00000002","2020-01-02",,\n'                       # a date with another element and no TMAX
                    b'"CAN00000002","2020-01-03",,\n'
                    b'"USC00000001","2020-01-01","18.4",",,7"\n'            # the observation time is not part of the answer
                    b'"USC00000001","2020-01-02","-15.0",",,7"\n'
                    b'"USC00000001","2020-01-03","0.0",",,7"\n')
    assert V.response([A], '2020-01-02', '2021-01-01').count(b'\n') == 4 and b'"20.0","H,,7"' in V.response([A], '2021-01-01', '2021-01-01')
    assert [S.degrees(x) for x in (b'-5', b'5', b'0', b'-150', b'1000', b'-9')] == [b'-0.5', b'0.5', b'0.0', b'-15.0', b'100.0', b'-0.9']


def test_the_frozen_parser_reads_the_answer_as_it_reads_the_service(tmp_path):
    _, _, V = index(tmp_path)
    client = S.StaticClient(V, files=None, fetch_error=U.FetchError)
    values, flagged, dup = G.daily(client, [A, B], '2020-01-01', '2020-01-03')
    assert values[A] == {'2020-01-01': 18.4, '2020-01-02': -15.0, '2020-01-03': 0.0}
    assert values[B] == {'2020-01-01': -0.5, '2020-01-02': None, '2020-01-03': None}
    assert flagged == {A: set(), B: {'2020-01-01'}} and dup == {A: False, B: False} and client.answered == 1


def test_an_answer_without_rows_is_a_fetch_error_as_with_the_service(tmp_path):
    _, _, V = index(tmp_path)
    client = S.StaticClient(V, files=None, fetch_error=U.FetchError)
    with pytest.raises(U.FetchError):
        G.daily(client, [C3], '2020-01-01', '2020-01-03')                # the frozen validation rejects a header-only body


def test_two_tmax_lines_for_one_station_and_date_stop_the_index(tmp_path):
    with pytest.raises(RuntimeError, match='Two TMAX lines'):
        index(tmp_path, years=((2020, LINES_2020 + [f'{A},20200103,TMAX,1,,,7,']),))


def test_an_unexpected_line_stops_the_extraction(tmp_path):
    with pytest.raises(RuntimeError, match='unexpected TMAX line'):
        index(tmp_path, years=((2020, [f'{A},20200101,TMAX,-9999,,,7,']),))
    with pytest.raises(RuntimeError, match='unexpected line'):
        index(tmp_path / 'b', years=((2020, [f'{A};20200101;TMAX;1']),))


def test_only_values_requests_of_the_frozen_form_are_answered(tmp_path):
    _, _, V = index(tmp_path)

    class Files:
        def get(self, url, validate=None):
            return b'from the snapshot'
    client = S.StaticClient(V, Files(), U.FetchError)
    assert client.get(G.FILES + 'ghcnd-version.txt') == b'from the snapshot' and client.answered == 0
    with pytest.raises(RuntimeError, match='another form'):
        client.get(S.VALUES_PREFIX + 'dataset=daily-summaries&stations=' + A + '&startDate=2020-01-01&endDate=2020-01-03&dataTypes=TMIN&includeAttributes=true&units=metric&format=csv')
    assert S.VALUES_PREFIX == G.VALUES
