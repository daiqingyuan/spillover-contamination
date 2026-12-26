"""Tests of the GHCN acquisition of the second attempt (acquire_ghcn_v02): the screening loop against the frozen source;
the download against a local HTTP server (segments, resumption, a file changed between segments, the version file changed
during a try); index and screening on a small synthetic snapshot in a temporary project root."""
import gzip, hashlib, inspect, json, sys, threading, time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G
import acquire_ghcn_v02 as A
import station_second_attempt_v01 as SA
import second_attempt_start_v01 as START
from test_second_attempt_usgs_path_v01 import make_root, T0


def loop(src):
    i = src.index('    while k < len(pairs) and len(passed) < target:'); end = '        k += len(batch)\n'
    return src[i:src.rindex(end) + len(end)]


def test_the_screening_loop_is_the_frozen_loop():
    assert loop(inspect.getsource(G.acquire)) == loop(inspect.getsource(A.screen_pairs)) and len(loop(inspect.getsource(G.acquire)).splitlines()) == 24
    assert (A.TARGET_PAIRS, A.BATCH_STATIONS, A.BASE) == (512, 10, G.FILES)


@pytest.fixture()
def root(tmp_path, monkeypatch):
    pinned = tuple(p for p in SA.PINNED if (ROOT / p).is_file())
    monkeypatch.setattr(SA, 'PINNED', pinned)
    r = make_root(tmp_path, pinned)
    (r / 'data/domains_v01/ghcn').mkdir(parents=True)
    (r / 'data/domains_v01/ghcn/acquisition').symlink_to(ROOT / 'data/domains_v01/ghcn/acquisition')
    START.start_record(r, now=T0 + timedelta(hours=4))
    return r


class Site:
    """A small static site with ETag, Range and If-Range; bodies are sent slowly so that a short segment ends mid-file."""
    def __init__(self):
        self.files, self.delay = {}, 0.0
        site = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_HEAD(self): self.answer(False)
            def do_GET(self): self.answer(True)
            def answer(self, body):
                data = site.files.get(self.path)
                if data is None:
                    self.send_response(404); self.end_headers(); return
                etag = '"' + hashlib.sha256(data).hexdigest()[:16] + '"'
                start, rng = 0, self.headers.get('Range')
                if rng and self.headers.get('If-Range', etag) == etag:
                    start = int(rng[6:].split('-')[0]); self.send_response(206)
                else:
                    self.send_response(200)
                out = data[start:]
                self.send_header('ETag', etag); self.send_header('Last-Modified', 'x'); self.send_header('Content-Length', str(len(out) if body else len(data))); self.end_headers()
                if body:
                    try:
                        for i in range(0, len(out), 4096):
                            self.wfile.write(out[i:i + 4096]); self.wfile.flush(); time.sleep(site.delay)
                    except OSError:
                        pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f'http://127.0.0.1:{self.server.server_address[1]}/'

    def put(self, name, data): self.files['/' + name] = data


@pytest.fixture()
def site():
    s = Site()
    rng = np.random.default_rng(1)
    for y in A.YEARS:
        s.put(f'by_year/{y}.csv.gz', gzip.compress(rng.bytes(1_200_000)))
    s.put('ghcnd-version.txt', b'The current version of GHCN Daily is 3.35-upd-TEST1\n')
    yield s
    s.server.shutdown()


def test_download_in_segments_then_one_accepted_snapshot(root, site):
    static = root / SA.SPEC['ghcn']['static']
    site.delay = 0.005
    assert A.download(root, seconds=0.3, session=requests.Session(), base=site.base) is None            # every file cut mid-way
    parts = sorted(p.stat().st_size for p in static.glob('*.part'))
    assert len(parts) == 4 and 0 < parts[0] and parts[-1] < len(site.files['/by_year/2023.csv.gz'])
    site.delay = 0.0
    acc = A.download(root, seconds=30, session=requests.Session(), base=site.base)
    assert acc['n'] == 1 and acc['version_before'] == acc['version_after'] == 'The current version of GHCN Daily is 3.35-upd-TEST1'
    for f in acc['files']:
        data = site.files['/by_year/' + f['file']]
        assert (static / f['file']).read_bytes() == data and f['sha256'] == hashlib.sha256(data).hexdigest() and f['bytes'] == len(data) and f['segments'] == 2
    assert A.download(root, seconds=1, session=None, base='http://127.0.0.1:1/') == acc and not list(static.glob('*.part'))   # accepted: no request is sent
    assert acc['download_day_perth'] == A.perth_day(A.datetime.fromisoformat(acc['started_utc']))


def test_a_file_changed_between_segments_starts_again(root, site):
    static = root / SA.SPEC['ghcn']['static']
    site.delay = 0.005
    assert A.download(root, seconds=0.3, session=requests.Session(), base=site.base) is None
    new = gzip.compress(np.random.default_rng(2).bytes(900_000))
    site.put('by_year/2024.csv.gz', new); site.delay = 0.0
    acc = A.download(root, seconds=30, session=requests.Session(), base=site.base)
    assert (static / '2024.csv.gz').read_bytes() == new and [f['sha256'] for f in acc['files'] if f['file'] == '2024.csv.gz'] == [hashlib.sha256(new).hexdigest()]
    assert len(list(static.glob('2024.csv.gz.part.set_aside_*'))) == 1                                  # the partial file of the old version is kept aside


def test_a_version_change_during_a_try_sets_the_try_aside(root, site):
    static = root / SA.SPEC['ghcn']['static']
    site.delay = 0.005
    assert A.download(root, seconds=0.3, session=requests.Session(), base=site.base) is None
    site.put('ghcnd-version.txt', b'The current version of GHCN Daily is 3.35-upd-TEST2\n'); site.delay = 0.0
    assert A.download(root, seconds=30, session=requests.Session(), base=site.base) is None            # complete, but the archive moved on
    assert (static / 'superseded_try_1' / '2023.csv.gz').is_file() and not (static / 'ACCEPTED.json').exists() and not list(static.glob('*.csv.gz'))
    acc = A.download(root, seconds=30, session=requests.Session(), base=site.base)
    assert acc['n'] == 2 and acc['version_after'].endswith('TEST2')
    tries = [json.loads(l) for l in (static / 'TRIES.jsonl').read_text().splitlines()]
    assert [t['outcome'][:10] for t in tries] == ['superseded', 'accepted']


def test_index_and_screening_on_a_small_snapshot(root):
    spec = SA.SPEC['ghcn']
    static = root / spec['static']; static.mkdir(parents=True)
    _, cand = A.candidates_of_first_attempt(root)
    pairs = [(p['pair'][0], p['pair'][1], p['distance_km'], p['tier']) for p in cand['pairs']]
    stations = sorted({s for p in pairs[:10] for s in p[:2]})                                          # the first two logical batches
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
    for y in A.YEARS:
        assert A.index(root, year=y)['tmax'] > 0
    with pytest.raises(RuntimeError, match='already in the work files'):
        A.index(root, year=2023)
    rec = A.index(root, finish=True)
    assert rec['stations'] == len(stations) and rec['records'] == len(stations) * len(days)
    report = A.screen(root)
    acq = root / spec['acquisition']
    log = json.loads((acq / 'screening_log.json').read_text())
    assert report['screened'] == len(pairs) == len(log) and report['shift_days'] == 61 and report['mode'] == 'formal' and report['attempt'] == 2
    assert report['availability_window'] == ['2026-03-01', '2026-08-16'] and report['download_day_perth'] == '2026-12-01' and report['requests_answered'] == 585
    assert (acq / 'candidates.json').read_bytes() == (ROOT / 'data/domains_v01/ghcn/acquisition/candidates.json').read_bytes()
    design = json.loads(G.DESIGN.read_text())
    W, ev, avail, deg = U.rules(design, 61)
    client, _ = A.static_client(root)
    values, flagged, dup = G.daily(client, stations[:0] or sorted({s for p in pairs[:5] for s in p[:2]}), *W['data_range'])
    for j, p in enumerate(pairs[:5]):                                                                  # the records are those of the frozen function
        direct = json.loads(json.dumps(dict(G.screen_pair(p, values, flagged, dup, ev, avail, deg), order=j)))
        assert log[j] == direct and 'member_0' in log[j]
    assert all('fetch_error' in r for r in log[10:]) and report['passed'] == sum(bool(r.get('passed')) for r in log[:10])
    assert report['outputs']['screening_log.json'] == SA.file_sha(acq / 'screening_log.json')
    with pytest.raises(RuntimeError, match='exists'):
        A.screen(root)
