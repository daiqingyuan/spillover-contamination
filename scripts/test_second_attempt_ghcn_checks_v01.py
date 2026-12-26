"""Tests of three checks on the GHCN path of the second attempt (branch S), in temporary project roots:
the comparison of the cached service responses of the first attempt with the answers of the static index
(acquire_ghcn_v02.compare) on fabricated responses; the invariance test in its formal mode
(invariance_test_station_v02) on a small synthetic snapshot, where two pairs pass and no world can be filled; and the
stop record that the formal world build writes for that snapshot. The construction of worlds on the path of branch S is
exercised at full size by the rehearsal (evidence/station_second_attempt_v01/branch_s_rehearsal/)."""
import csv, gzip, hashlib, io, json, sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_ghcn_v02 as A
import ghcn_static_source_v01 as S
import invariance_test_station_v01 as I1
import invariance_test_station_v02 as I2
import prepare_station_worlds_v02 as V
import station_second_attempt_v01 as SA
import second_attempt_start_v01 as START
from test_second_attempt_usgs_path_v01 import make_root, T0

sha = lambda b: hashlib.sha256(b).hexdigest()


def url(stations, start, end):
    return (S.VALUES_PREFIX + 'dataset=daily-summaries&dataTypes=TMAX&stations=' + ','.join(stations) + f'&startDate={start}&endDate={end}'
            '&units=metric&includeAttributes=true&format=csv')


def test_compare_lists_every_difference_from_the_cached_service_responses(tmp_path):
    root = tmp_path / 'root'
    ids = ['USC00000001', 'USC00000002', 'USC00000003', 'USC00000004']
    days = C.dates('2024-01-01', '2024-01-10')
    lines = [f"{s},{d.replace('-', '')},TMAX,{100 + 7 * i + k},,,S," for i, s in enumerate(ids) for k, d in enumerate(days)]
    lines += [f"{ids[0]},20240111,PRCP,0,,,S,"]                                    # a date with another element only
    (tmp_path / '2024.csv.gz').write_bytes(gzip.compress(('\n'.join(lines) + '\n').encode()))
    index = root / SA.SPEC['ghcn']['index']
    S.extract_year(tmp_path / '2024.csv.gz', ids, tmp_path / 'work')
    S.finish_index(tmp_path / 'work', index)
    (index / 'INDEX_RECORD.json').write_text(json.dumps(dict(values_sha256=SA.file_sha(index / 'values.txt'), index_sha256=SA.file_sha(index / 'index.json'))))
    values = S.StaticValues(index)
    raw = root / 'data/domains_v01/ghcn/acquisition/raw'; raw.mkdir(parents=True)
    rows = [dict(url='https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt', file='stations.bin', sha256='0' * 64, bytes=1)]   # not a values request

    def cached(name, stations, change=lambda body: body):
        u = url(stations, '2024-01-01', '2024-01-31')
        body = change(values.response(stations, '2024-01-01', '2024-01-31'))
        (raw / name).write_bytes(body)
        rows.append(dict(url=u, file=name, sha256=sha(body), bytes=len(body)))

    cached('same.bin', ids[:2])
    cached('value.bin', [ids[2]], lambda b: b.replace(b'"2024-01-03","11.6"', b'"2024-01-03","11.9"'))
    cached('extra.bin', [ids[3]], lambda b: b + b'"USC00000004","2024-01-12","5.0",",,S"\n')
    cached('fewer.bin', [ids[0]], lambda b: b.replace(b'"USC00000001","2024-01-11",,\n', b''))
    (raw / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert b'"2024-01-03","11.6"' in values.response([ids[2]], '2024-01-01', '2024-01-31') and values.response([ids[0]], '2024-01-11', '2024-01-11').endswith(b'"USC00000001","2024-01-11",,\n')
    out = A.compare(root)
    assert (out['requests'], out['identical'], out['different']) == (4, 1, 3) and out['index_record_sha256'] == SA.file_sha(index / 'INDEX_RECORD.json')
    d = {x['file']: x for x in out['differences']}
    assert sorted(d) == ['extra.bin', 'fewer.bin', 'value.bin']
    # a row with another value counts once on each side; a row of one side only is counted there
    assert (d['value.bin']['rows_differing'], d['value.bin']['rows_only_static'], d['value.bin']['rows_only_service'], d['value.bin']['stations']) == (2, 0, 0, {ids[2]: 2})
    assert (d['extra.bin']['rows_differing'], d['extra.bin']['rows_only_static'], d['extra.bin']['rows_only_service'], d['extra.bin']['stations']) == (1, 0, 1, {ids[3]: 1})
    assert (d['fewer.bin']['rows_differing'], d['fewer.bin']['rows_only_static'], d['fewer.bin']['rows_only_service'], d['fewer.bin']['stations']) == (1, 1, 0, {ids[0]: 1})
    assert (d['value.bin']['rows_static'], d['value.bin']['rows_service']) == (11, 11) and (d['extra.bin']['rows_static'], d['extra.bin']['rows_service']) == (11, 12)
    written = root / SA.SPEC['ghcn']['acquisition'] / 'first_attempt_channel_check.json'
    assert json.loads(written.read_text()) == out
    with pytest.raises(FileExistsError):                                            # written once
        A.compare(root)


@pytest.fixture()
def screened(tmp_path, monkeypatch):
    """A temporary project after the start record, with a synthetic snapshot of the stations of the first ten candidate
    pairs indexed and screened in formal mode (two pairs pass)."""
    pinned = tuple(p for p in SA.PINNED if (ROOT / p).is_file())
    monkeypatch.setattr(SA, 'PINNED', pinned)
    root = make_root(tmp_path, pinned)
    (root / 'data/domains_v01/ghcn').mkdir(parents=True)
    (root / 'data/domains_v01/ghcn/acquisition').symlink_to(ROOT / 'data/domains_v01/ghcn/acquisition')
    START.start_record(root, now=T0 + timedelta(hours=4))
    spec = SA.SPEC['ghcn']
    static = root / spec['static']; static.mkdir(parents=True)
    _, cand = A.candidates_of_first_attempt(root)
    pairs = [(p['pair'][0], p['pair'][1], p['distance_km'], p['tier']) for p in cand['pairs']]
    stations = sorted({s for p in pairs[:10] for s in p[:2]})
    rng = np.random.default_rng(7)
    days = C.dates('2023-01-01', '2026-12-31')
    lines = {y: [] for y in A.YEARS}
    for i, s in enumerate(stations):
        x = 150 + 100 * np.sin(np.arange(len(days)) / 58.0 + i // 2) + rng.normal(0, 15, len(days))
        for d, v in zip(days, x):
            if rng.random() > 0.002:
                lines[int(d[:4])].append(f"{s},{d.replace('-', '')},TMAX,{int(round(v))},,,S,")
            lines[int(d[:4])].append(f"{s},{d.replace('-', '')},PRCP,0,,,S,")
    files = []
    for y in A.YEARS:
        (static / f'{y}.csv.gz').write_bytes(gzip.compress(('\n'.join(lines[y]) + '\n').encode()))
        files.append(dict(file=f'{y}.csv.gz', bytes=(static / f'{y}.csv.gz').stat().st_size, sha256=SA.file_sha(static / f'{y}.csv.gz')))
    (static / 'ACCEPTED.json').write_text(json.dumps(dict(version_before='v', version_after='v', files=files, download_day_perth='2026-12-01')))
    with pytest.raises(RuntimeError, match='has not been written'):                 # the test follows the formal screening
        I2.formal_part('base', root)
    for y in A.YEARS:
        A.index(root, year=y)
    A.index(root, finish=True)
    with pytest.raises(RuntimeError, match='has not been written'):
        I2.formal_part('base', root)
    report = A.screen(root)
    return root, report, pairs


def table(body):
    return [r for r in csv.reader(io.StringIO(body.decode()))][1:]


def test_invariance_test_in_formal_mode_on_a_small_snapshot(screened):
    root, report, pairs = screened
    spec = SA.SPEC['ghcn']
    acq = root / spec['acquisition']
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    assert report['passed'] == len(passed) == 2
    base = I2.formal_part('base', root)
    assert base['W'] == 0 and base['worlds'] == [] and [p[0] for p in base['passed']] == [p['order'] for p in passed]
    assert base['screening_log_sha256'] == report['outputs']['screening_log.json'] and base['passed_pairs_sha256'] == report['outputs']['passed_pairs.json']
    with pytest.raises(RuntimeError, match='exists in the work folder'):
        I2.formal_part('base', root)
    pert, neg = I2.formal_part('perturbed', root), I2.formal_part('negative', root)
    assert neg['dropped_record'] == [passed[0]['pair'][0], '2025-01-01'] and base['requests'] == pert['requests'] == neg['requests']
    # what the perturbation does to an answer: values up to the cutoff stay, values after it and flags change, no row appears or disappears
    design = json.loads((root / spec['design']).read_text())
    u = url(passed[0]['pair'], '2025-10-01', '2026-08-31')
    plain = I2.Transformed(root / spec['index']).get(u)
    moved = I2.Transformed(root / spec['index'], I1.ghcn_transform('2026-02-28', C.rng(design['master_seed'], I1.PERTURB_KEY, 1))).get(u)
    a, b = table(plain), table(moved)
    assert len(a) == len(b) > 600 and [r[:2] for r in a] == [r[:2] for r in b] and [r[2] == '' for r in a] == [r[2] == '' for r in b]
    early = [(x[2], y[2]) for x, y in zip(a, b) if x[1] <= '2026-02-28']
    late = [(x[2], y[2]) for x, y in zip(a, b) if x[1] > '2026-02-28' and x[2] != '']
    assert all(x == y for x, y in early) and sum(x != y for x, y in late) > 0.9 * len(late) and any(x[3] != y[3] for x, y in zip(a, b))
    rep = I2.formal_finish(root)
    assert rep['invariant'] is True and all(rep['identical'].values()) and rep['negative_control']['selection_changed'] is True
    assert rep['negative_control']['identical']['decisions'] is False and rep['negative_control']['identical']['passed'] is False
    assert rep['baseline_equals_the_formal_screening'] is True and (rep['cutoff'], rep['shift_days'], rep['worlds'], rep['passed_pairs']) == ('2026-02-28', 61, 0, 2)
    assert rep['script_sha256'] == SA.file_sha(ROOT / 'scripts/invariance_test_station_v02.py') and rep['record_id'] == 'ghcn_invariance_v02'
    assert rep['acquisition_report_sha256'] == SA.file_sha(acq / 'acquisition_report.json') and rep['start_record_sha256'] == SA.file_sha(root / SA.START_RECORD)
    assert json.loads((root / spec['invariance']).read_text()) == rep
    with pytest.raises(FileExistsError):                                            # written once
        I2.formal_finish(root)
    with pytest.raises(RuntimeError, match='invariance report of branch S exists'):
        I2.formal_part('base', root)
    before = V.acquisition_digest(acq)                                              # the test leaves the acquisition folder as it was
    assert sorted(before['files']) == ['a_removed_pairs.json', 'acquisition_report.json', 'candidates.json', 'passed_pairs.json', 'screening_log.json']


def test_a_baseline_that_differs_from_the_formal_screening_is_refused(screened):
    root, report, pairs = screened
    for name in I2.PARTS:
        I2.formal_part(name, root)
    work = root / I2.FORMAL_WORK / 'base.json'
    base = json.loads(work.read_text())
    work.write_text(json.dumps(dict(base, screening_log_sha256='0' * 64)) + '\n')
    with pytest.raises(RuntimeError, match='differs from the formal screening outputs'):
        I2.formal_finish(root)
    assert not (root / SA.SPEC['ghcn']['invariance']).exists()
    work.write_text(json.dumps(base) + '\n')
    assert I2.formal_finish(root)['invariant'] is True


def test_the_formal_build_of_a_snapshot_with_two_pairs_writes_the_stop_record(screened):
    root, report, pairs = screened
    spec = SA.SPEC['ghcn']
    assert SA.decisions(root) == dict(usgs=None, ghcn=None)
    with pytest.raises(RuntimeError, match='Fewer than 8 worlds can be filled'):
        V.formal('ghcn', root, now=T0 + timedelta(hours=5))
    stop = SA.stopped('ghcn', root)
    assert (stop['stop_rule'], stop['stop_branch'], stop['passed_pairs'], stop['values'], stop['shift_days']) == ('fewer_than_8_worlds', 'construction', 2, 'static files', 61)
    assert stop['acquisition']['files']['acquisition_report.json'] == SA.file_sha(root / spec['acquisition'] / 'acquisition_report.json')
    assert not (root / spec['worlds']).exists() and not (root / spec['build_record']).exists() and SA.decisions(root) == dict(usgs=None, ghcn='stopped')
    with pytest.raises(RuntimeError, match='has stopped in the second attempt'):
        V.formal('ghcn', root, now=T0 + timedelta(hours=6))
    with pytest.raises(RuntimeError, match='has stopped in the second attempt'):
        SA.admission('ghcn', root)
