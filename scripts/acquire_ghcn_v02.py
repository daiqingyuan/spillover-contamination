"""GHCN-Daily TMAX acquisition and screening of the second attempt, branch S (protocol/station_second_attempt_v01.json,
ghcn.branch_S): draft, not frozen.

Steps, each after the start record of the second attempt and each resumable:
  download   the four by_year files 2023-2026 and ghcnd-version.txt read before and after; a file is resumed with a byte
             range bound to its ETag; when all four are complete and the version file is unchanged the snapshot is
             accepted (static/ACCEPTED.json, written once); otherwise the try is set aside and a new one starts
  index      the local index of scripts/ghcn_static_source_v01.py for every candidate station (one year per call, then
             --finish)
  screen     the candidate pairs of the first attempt (candidates.json, fixed by its SHA-256, not recomputed) screened in
             their order by the frozen functions with every date moved back by the shift of the rules, the values
             answered from the index; writes the acquisition outputs once
  compare    the cached service responses of the first attempt against the answers of the index (a check of the channel
             on the formal years; every difference listed)
The screening loop is the loop of the frozen acquire() (scripts/acquire_ghcn_v01.py), compared with its source in a test.
Usage: python3 acquire_ghcn_v02.py download [--seconds N] | index --year YYYY | index --finish | screen | compare
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse, hashlib, json, os, sys, threading, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G
import ghcn_static_source_v01 as S
import station_second_attempt_v01 as SA

BASE = G.FILES                       # https://www.ncei.noaa.gov/pub/data/ghcn/daily/
YEARS = (2023, 2024, 2025, 2026)
TARGET_PAIRS, BATCH_STATIONS = G.TARGET_PAIRS, G.BATCH_STATIONS
require, file_sha = SA.require, SA.file_sha
now = lambda: datetime.now(timezone.utc)
perth_day = lambda t: (t + timedelta(hours=8)).date().isoformat()


def write_once(path, obj):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(obj, indent=1) + '\n')


def append(path, obj):
    with open(path, 'a') as f:
        f.write(json.dumps(obj) + '\n')


# ---------------------------------------------------------------- download

def read_version(session, base):
    r = session.get(base + 'ghcnd-version.txt', timeout=60)
    r.raise_for_status()
    return dict(utc=now().isoformat(), sha256=hashlib.sha256(r.content).hexdigest(), text=r.content.decode('latin-1').strip().splitlines()[0],
                last_modified=r.headers.get('Last-Modified'))


def fetch(session, url, dest, deadline, log):
    """One file, resumed from the bytes of dest.part with Range and If-Range; a changed remote file (other ETag, size or
    Last-Modified) sets the partial file aside and starts again. Returns the record of the complete file or None."""
    part, meta = dest.with_name(dest.name + '.part'), dest.with_name(dest.name + '.head.json')
    try:
        h = session.head(url, timeout=45, allow_redirects=True); h.raise_for_status()
        head = dict(etag=h.headers.get('ETag'), last_modified=h.headers.get('Last-Modified'), length=int(h.headers['Content-Length']))
        known = json.loads(meta.read_text()) if meta.exists() else None
        if known is None or known['head'] != head or not part.exists():
            if part.exists() and part.stat().st_size:
                part.rename(part.with_name(f'{part.name}.set_aside_{int(time.time())}'))
            part.write_bytes(b'')
            known = dict(head=head, started_utc=now().isoformat(), segments=0)
        known['segments'] += 1; meta.write_text(json.dumps(known))
        have = part.stat().st_size
        if have < head['length']:
            headers = {'Range': f'bytes={have}-'}
            if head['etag'] and not head['etag'].startswith('W/'):
                headers['If-Range'] = head['etag']
            with session.get(url, headers=headers, stream=True, timeout=(30, 60)) as r:
                require(r.status_code == 206 or (r.status_code == 200 and have == 0), f'HTTP {r.status_code} for a range request')
                with open(part, 'ab') as f:
                    for chunk in r.iter_content(1 << 18):
                        f.write(chunk)
                        if time.time() > deadline:
                            break
        have = part.stat().st_size
        require(have <= head['length'], 'More bytes than Content-Length')
        if have < head['length']:
            log.append(f'{dest.name}: {have:,} of {head["length"]:,} bytes')
            return None
        rec = dict(file=dest.name, url=url, bytes=have, sha256=file_sha(part), etag=head['etag'], last_modified=head['last_modified'],
                   started_utc=known['started_utc'], finished_utc=now().isoformat(), segments=known['segments'])
        part.rename(dest)
        meta.write_text(json.dumps(dict(known, complete=rec)))
        log.append(f'{dest.name}: complete, {have:,} bytes')
        return rec
    except Exception as e:           # a cut connection or a refused request ends this segment for the file; the next call resumes
        log.append(f'{dest.name}: {type(e).__name__}: {e}')
        return None


def download(root=ROOT, seconds=140, session=None, base=BASE):
    """One segment of the download. Returns the accepted snapshot (dict) or None when more segments are needed."""
    root = Path(root)
    SA.start_state(root)
    static = root / SA.SPEC['ghcn']['static']; static.mkdir(parents=True, exist_ok=True)
    if (static / 'ACCEPTED.json').exists():
        return json.loads((static / 'ACCEPTED.json').read_text())
    if session is None:
        import requests
        session = requests.Session(); session.headers['User-Agent'] = 'research-acquisition (pretraining exposure audit; four files per try)'
    tries = static / 'TRIES.jsonl'
    cur = static / 'try.json'
    if not cur.exists():
        n = sum(1 for _ in open(tries)) + 1 if tries.exists() else 1
        cur.write_text(json.dumps(dict(n=n, version_before=read_version(session, base), started_utc=now().isoformat())))
    t = json.loads(cur.read_text())
    deadline, log, done = time.time() + seconds, [], {}

    def work(y):
        dest = static / f'{y}.csv.gz'
        meta = dest.with_name(dest.name + '.head.json')
        if dest.exists() and meta.exists() and 'complete' in json.loads(meta.read_text()):
            done[y] = json.loads(meta.read_text())['complete']
        else:
            rec = fetch(session, f'{base}by_year/{y}.csv.gz', dest, deadline, log)
            if rec:
                done[y] = rec
    threads = [threading.Thread(target=work, args=(y,)) for y in YEARS]
    [x.start() for x in threads]; [x.join() for x in threads]
    print('\n'.join(sorted(log)))
    if len(done) < len(YEARS):
        return None
    after = read_version(session, base)
    files = [done[y] for y in YEARS]
    if after['sha256'] != t['version_before']['sha256']:      # the archive changed during the try: set it aside, start again
        aside = static / f'superseded_try_{t["n"]}'; aside.mkdir()
        for p in list(static.glob('*.csv.gz')) + list(static.glob('*.head.json')) + [cur]:
            p.rename(aside / p.name)
        append(tries, dict(n=t['n'], outcome='superseded: the version file changed during the downloads', version_before=t['version_before'], version_after=after, files=files))
        print(f'try {t["n"]} set aside: the version file changed; run the download again')
        return None
    acc = dict(record_id='ghcn_static_snapshot_v02', n=t['n'], version_before=t['version_before']['text'], version_after=after['text'],
               version_reads=[t['version_before'], after], files=files, started_utc=t['started_utc'], accepted_utc=after['utc'],
               download_day_perth=perth_day(datetime.fromisoformat(t['started_utc'])), source=base + 'by_year/')
    append(tries, dict(n=t['n'], outcome='accepted', accepted_utc=after['utc']))
    write_once(static / 'ACCEPTED.json', acc)
    return acc


# ---------------------------------------------------------------- index

def accepted(root):
    static = Path(root) / SA.SPEC['ghcn']['static']
    require((static / 'ACCEPTED.json').is_file(), 'The static files are not accepted yet (download)')
    acc = json.loads((static / 'ACCEPTED.json').read_text())
    return static, acc


def candidates_of_first_attempt(root):
    """The fixed candidate file of the first attempt (SHA-256 as the rules name it)."""
    root = Path(root)
    rules = json.loads((root / SA.RULES).read_text())
    path = root / 'data/domains_v01/ghcn/acquisition/candidates.json'
    require(file_sha(path) == rules['first_attempt']['ghcn']['files']['candidates.json'], 'candidates.json of the first attempt differs from the SHA-256 the rules name')
    return path, json.loads(path.read_text())


def index(root=ROOT, year=None, finish=False):
    root = Path(root)
    SA.start_state(root)
    static, acc = accepted(root)
    out = root / SA.SPEC['ghcn']['index']; work = out.with_name(out.name + '_work'); state = work / 'years.json'
    require(not (out / 'INDEX_RECORD.json').exists(), 'The index exists')
    work.mkdir(parents=True, exist_ok=True)
    years = json.loads(state.read_text()) if state.exists() else {}
    if not finish:
        require(year in YEARS and str(year) not in years, 'This year is not one of the four, or is already in the work files')
        rec = next(f for f in acc['files'] if f['file'] == f'{year}.csv.gz')
        require(file_sha(static / rec['file']) == rec['sha256'], 'The static file differs from the accepted snapshot')
        _, cand = candidates_of_first_attempt(root)
        years[str(year)] = S.extract_year(static / rec['file'], [s['id'] for s in cand['stations']], work)   # reads the whole gzip stream: its integrity is checked here
        state.write_text(json.dumps(years))
        return years[str(year)]
    require(sorted(years) == [str(y) for y in YEARS], 'Not every year is extracted')
    done = S.finish_index(work, out)
    for p in work.glob('bucket_*.txt'):
        p.write_bytes(b'')                    # deletion may be disabled in the data folder: the work files are emptied
    rec = dict(record_id='ghcn_static_index_v02', created_utc=now().isoformat(), static_accepted_sha256=file_sha(static / 'ACCEPTED.json'), years=years, **done,
               values_sha256=file_sha(out / 'values.txt'), index_sha256=file_sha(out / 'index.json'), source_script_sha256=file_sha(Path(S.__file__)))
    write_once(out / 'INDEX_RECORD.json', rec)
    return rec


def static_client(root):
    root = Path(root)
    out = root / SA.SPEC['ghcn']['index']
    rec = json.loads((out / 'INDEX_RECORD.json').read_text())
    require(file_sha(out / 'values.txt') == rec['values_sha256'] and file_sha(out / 'index.json') == rec['index_sha256'], 'The index differs from its record')
    return S.StaticClient(S.StaticValues(out), files=None, fetch_error=U.FetchError), rec


# ---------------------------------------------------------------- screening

def screen_pairs(client, pairs, W, ev, avail, deg_window, target=TARGET_PAIRS):
    """The screening loop of the frozen acquire(), on a given list of candidate pairs."""
    daily, screen_pair, screening_view = G.daily, G.screen_pair, G.screening_view
    collect = {}
    log, passed, k = [], [], 0
    while k < len(pairs) and len(passed) < target:
        batch = pairs[k:k + BATCH_STATIONS // 2]
        ids = sorted({p[0] for p in batch} | {p[1] for p in batch})
        try:
            values, flagged, dup = daily(client, ids, *W['data_range'])
        except U.FetchError as e:
            log += [dict(pair=[p[0], p[1]], passed=False, fetch_error=str(e), order=k + j) for j, p in enumerate(batch)]
            k += len(batch)
            continue
        for j, p in enumerate(batch):
            if len(passed) >= target:
                log += [dict(pair=[q[0], q[1]], fetched_after_stop=True) for q in batch[j:]]
                break
            rec = screen_pair(p, values, flagged, dup, ev, avail, deg_window)
            rec['order'] = k + j
            log.append(rec)
            if rec['passed']:
                passed.append(dict(order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3], series={s: values[s] for s in p[:2]},
                                   flagged_dates={s: sorted(flagged[s]) for s in p[:2]}))
            elif collect is not None and U.removed_by_a_only(rec):
                collect.setdefault('a_removed', []).append(dict(
                    order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3], series={s: values[s] for s in p[:2]},
                    flagged_dates={s: sorted(flagged[s]) for s in p[:2]}, missing_target_dates={s: C.missing_dates(values[s], *avail) for s in p[:2]}))
        k += len(batch)
    return log, passed, collect.get('a_removed', [])


def screen(root=ROOT):
    root = Path(root)
    SA.start_state(root)
    spec = SA.SPEC['ghcn']
    static, acc = accepted(root)
    client, index_record = static_client(root)
    require(index_record['static_accepted_sha256'] == file_sha(static / 'ACCEPTED.json'), 'The index was built from another snapshot')
    acq = root / spec['acquisition']
    require(not (acq / 'acquisition_report.json').exists(), 'The acquisition of the second attempt exists')
    acq.mkdir(parents=True, exist_ok=True)
    cpath, cand = candidates_of_first_attempt(root)
    design = json.loads((root / spec['design']).read_text())
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    import station_freeze_v01 as F
    F.check_record('ghcn', root)                    # design, frozen code and numpy as at the freeze of the station designs
    W, ev, avail, deg_window = U.rules(design, spec['shift'])
    pairs = [(p['pair'][0], p['pair'][1], p['distance_km'], p['tier']) for p in cand['pairs']]
    require([p['order'] for p in cand['pairs']] == list(range(len(pairs))), 'The candidate pairs are not in their order')
    started = now()
    log, passed, removed = screen_pairs(client, pairs, W, ev, avail, deg_window)
    report = dict(mode='formal', attempt=2, shift_days=spec['shift'], started_utc=started.isoformat(), ghcnd_version=acc['version_after'], stations=len(cand['stations']),
                  candidate_pairs=len(pairs), tier_counts={t: sum(p[3] == t for p in pairs) for t in (1, 2)},
                  screened=sum(1 for r in log if 'fetched_after_stop' not in r), passed=len(passed), finished_utc=now().isoformat(), exhausted=len(passed) < TARGET_PAIRS,
                  values='static files', download_day_perth=acc['download_day_perth'], static_accepted_sha256=file_sha(static / 'ACCEPTED.json'),
                  index_record_sha256=file_sha(root / spec['index'] / 'INDEX_RECORD.json'), candidates_sha256=file_sha(cpath), requests_answered=client.answered,
                  availability_window=list(avail), environment=SA.environment(), start_record_sha256=file_sha(root / SA.START_RECORD))
    for name, value in (('candidates.json', None), ('screening_log.json', log), ('passed_pairs.json', passed), ('a_removed_pairs.json', removed)):
        if value is None:
            (acq / name).write_bytes(cpath.read_bytes())       # the fixed file, byte for byte
        else:
            (acq / name).write_text(json.dumps(value) + '\n')
    report['outputs'] = {n: file_sha(acq / n) for n in ('candidates.json', 'screening_log.json', 'passed_pairs.json', 'a_removed_pairs.json')}
    write_once(acq / 'acquisition_report.json', report)
    return report


# ---------------------------------------------------------------- check against the first attempt

def compare(root=ROOT):
    """Every cached service response of the first attempt against the answer of the index."""
    root = Path(root)
    client, index_record = static_client(root)
    raw = root / 'data/domains_v01/ghcn/acquisition/raw'
    rows = [json.loads(l) for l in (raw / 'requests.jsonl').read_text().splitlines() if l.strip()]
    val = [r for r in rows if r['url'].startswith(S.VALUES_PREFIX)]
    same, diff = 0, []
    for r in val:
        stations, a, b = S.parse_request(r['url'])
        body = client.values.response(stations, a, b)
        if hashlib.sha256(body).hexdigest() == r['sha256']:
            same += 1
            continue
        x, y = body.splitlines(), (raw / r['file']).read_bytes().splitlines()
        kx, ky = {l[:27] for l in x}, {l[:27] for l in y}
        changed = [l[1:12].decode() for l in set(x) ^ set(y)]
        diff.append(dict(file=r['file'], rows_static=len(x), rows_service=len(y), rows_only_static=len(kx - ky), rows_only_service=len(ky - kx),
                         rows_differing=len(set(x) ^ set(y)), stations={s: changed.count(s) for s in sorted(set(changed))}))
    out = dict(created_utc=now().isoformat(), requests=len(val), identical=same, different=len(diff), index_record_sha256=file_sha(root / SA.SPEC['ghcn']['index'] / 'INDEX_RECORD.json'),
               differences=diff)
    (root / SA.SPEC['ghcn']['acquisition']).mkdir(parents=True, exist_ok=True)
    write_once(root / SA.SPEC['ghcn']['acquisition'] / 'first_attempt_channel_check.json', out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('download', 'index', 'screen', 'compare'))
    ap.add_argument('--seconds', type=float, default=140)
    ap.add_argument('--year', type=int)
    ap.add_argument('--finish', action='store_true')
    a = ap.parse_args(argv)
    if a.step == 'download':
        acc = download(seconds=a.seconds)
        print('accepted: ' + json.dumps({k: acc[k] for k in ('n', 'version_after', 'download_day_perth', 'accepted_utc')}) if acc else 'not complete: run the download again')
    elif a.step == 'index':
        print(json.dumps(index(year=a.year, finish=a.finish)))
    elif a.step == 'screen':
        r = screen()
        print(json.dumps({k: r[k] for k in ('screened', 'passed', 'exhausted', 'candidate_pairs', 'shift_days', 'ghcnd_version')}, indent=1))
    else:
        r = compare()
        print(json.dumps({k: r[k] for k in ('requests', 'identical', 'different')}))


if __name__ == '__main__':
    main()
