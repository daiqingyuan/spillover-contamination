"""Freeze of a station domain (USGS or GHCN) and the formal-mode checks that use it: draft for review.

freeze(): run only after the rehearsal, the invariance test, the feasibility trial and an independent review. It fetches
the candidate snapshot (GHCN: ghcnd-stations.txt and ghcnd-inventory.txt; the version file is fetched and recorded by every run; USGS: the series metadata pages
and the monitoring-location batches of the candidate series) into data/domains_snapshot_v01/<domain>/raw with the cached
client, records every snapshot response (URL, file, SHA-256), the SHA-256 of the code files, of design v03 and of the
rehearsal and review records, the numpy version (it must equal the design's), marks the design frozen, and writes the
freeze record protocol/<domain>_freeze_record_v01.json with the SHA-256 of the frozen design.

formal_setup(): called by the acquisition in formal mode before anything is requested. It refuses unless the design, the
code files and numpy match the freeze record, then copies the pinned snapshot responses into the run's cache (each copy
checked against its SHA-256) so the candidate stage reads exactly the frozen snapshot; snapshot_check() afterwards refuses
if any candidate-stage request was answered from the network instead of the snapshot.
Usage: python3 station_freeze_v01.py --domain {usgs,ghcn} --tests-log PATH [--max-seconds S] [--resume]
--max-seconds stops cleanly before the next snapshot request once S seconds are used (exit code 3, no record written);
--resume continues such an interrupted freeze from its cached responses (refused if any cached response is not logged or
any request failed).
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, shutil, sys, time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G
import tpami_domain_common_v01 as C

CODE = ('scripts/acquire_usgs_v01.py', 'scripts/acquire_ghcn_v01.py', 'scripts/tpami_domain_common_v01.py', 'scripts/prepare_station_worlds_v01.py',
        'scripts/invariance_test_station_v01.py', 'scripts/report_a_removed_v01.py', 'scripts/station_freeze_v01.py',
        'scripts/test_station_domains_v01.py', 'scripts/test_prepare_station_worlds_v01.py', 'scripts/test_acquire_ghcn_v01.py',
        'scripts/tpami_policies_v01.py', 'scripts/tpami_wiki_worlds_v01.py', 'scripts/prepare_real_exposure_v01.py', 'scripts/acquire_real_exposure_v01.py')
RECORDS = ('protocol/TPAMI_DOMAIN_DESIGN_DRAFT_v03.md', 'protocol/TPAMI_DOMAIN_REHEARSAL_2020_REPORT_v01.md', 'protocol/TPAMI_DOMAIN_REVIEW_v01.md')
SNAPSHOT_MARKERS = dict(ghcn=('ghcnd-stations.txt', 'ghcnd-inventory.txt'),   # the version file is fetched fresh and recorded by every run
                        usgs=('/collections/time-series-metadata/', '/collections/monitoring-locations/'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paths(domain, root=ROOT):
    return dict(design=root / f'protocol/{domain}_design_v01.json', record=root / f'protocol/{domain}_freeze_record_v01.json',
                snapshot=root / f'data/domains_snapshot_v01/{domain}')


def candidate_stage(domain, client, design):
    """The candidate stage of the formal acquisition (no values): returns the number of candidate stations."""
    if domain == 'ghcn':
        return len(G.candidate_stations(client, 2023, 2026))
    series = U.candidate_series(U.series_metadata(client), '2023-12-31', '2026-04-30')
    return len(U.candidate_stations(series, U.locations(client, series)))


def is_snapshot_url(domain, url):
    return any(m in url for m in SNAPSHOT_MARKERS[domain])


class TimeBudget(Exception):
    """Raised before a new snapshot request once the time budget of this call is used; nothing is half-written."""


def budgeted(open_url, seconds, clock=time.monotonic):
    stop = clock() + seconds

    def opener(url):
        if clock() > stop:
            raise TimeBudget('time budget used before ' + url)
        return open_url(url)
    return opener


def freeze(domain, tests_log, root=ROOT, opener=None, numpy_version=None, resume=False, max_seconds=None):
    P = paths(domain, root)
    design = json.loads(P['design'].read_text())
    C_require = U.require
    C_require(design['status'] == 'draft_not_frozen', 'The design is not a draft: ' + design['status'])
    C_require(not P['record'].exists(), 'A freeze record exists')
    C_require(resume or not P['snapshot'].exists(), 'A snapshot exists; an interrupted freeze continues only with resume')
    if P['snapshot'].exists():
        raw = P['snapshot'] / 'raw'
        req = raw / 'requests.jsonl'
        logged = {json.loads(l)['file'] for l in req.read_text().splitlines() if l.strip()} if req.exists() else set()
        C_require({f.name for f in raw.glob('*.bin')} <= logged and not (raw / 'failures.jsonl').exists(),
                  'The interrupted snapshot has an unlogged response or a failed request')
    C_require((numpy_version or np.__version__) == design['numpy_version'], f"numpy {np.__version__} differs from the design's {design['numpy_version']}")
    client = U.Client(P['snapshot'] / 'raw', opener=opener) if opener else U.Client(P['snapshot'] / 'raw')
    if max_seconds is not None:
        client.opener = budgeted(client.opener, max_seconds)
    n = candidate_stage(domain, client, design)
    log = [json.loads(l) for l in (P['snapshot'] / 'raw/requests.jsonl').read_text().splitlines() if l.strip()]
    snapshot = {e['url']: dict(file=e['file'], sha256=e['sha256'], bytes=e['bytes'], utc=e['utc']) for e in log}
    C_require(snapshot and all(is_snapshot_url(domain, u) for u in snapshot), 'Unexpected snapshot requests')
    frozen_utc = datetime.now(timezone.utc).isoformat()
    design['status'] = 'frozen_before_formal_acquisition'
    design['frozen_utc'] = frozen_utc
    design['code_files'] = {p: sha(root / p) for p in CODE if (root / p).exists()}
    design['records_at_freezing'] = {p: sha(root / p) for p in RECORDS if (root / p).exists()}
    design['candidate_snapshot'] = dict(folder=str(P['snapshot'].relative_to(root)), responses=len(snapshot), candidate_stations=n)
    P['design'].write_text(json.dumps(design, indent=1) + '\n')
    record = dict(record_id=f'{domain}_freeze_record_v01', created_utc=frozen_utc, design=dict(path=str(P['design'].relative_to(root)), sha256=sha(P['design'])),
                  code_files=design['code_files'], records=design['records_at_freezing'], numpy_version=numpy_version or np.__version__,
                  tests_log=dict(path=str(Path(tests_log)), sha256=sha(tests_log)), snapshot=snapshot, candidate_stations=n,
                  note='Formal mode refuses unless the design, the code files and numpy match this record, and reads the candidate stage only '
                       'from the snapshot responses listed here.')
    P['record'].write_text(json.dumps(record, indent=1) + '\n')
    return record


def check_record(domain, root=ROOT, numpy_version=None):
    """Formal acquisition and world building: the design, every code file and numpy must match the freeze record."""
    P = paths(domain, root)
    U.require(P['record'].exists(), 'No freeze record: formal runs need a frozen design')
    rec = json.loads(P['record'].read_text())
    U.require(sha(P['design']) == rec['design']['sha256'], 'The design differs from the freeze record')
    bad = [p for p, h in rec['code_files'].items() if sha(root / p) != h]
    U.require(not bad, 'Code differs from the freeze record: ' + ', '.join(bad))
    U.require((numpy_version or np.__version__) == rec['numpy_version'], 'numpy differs from the freeze record')
    return rec


def formal_setup(domain, out_raw, root=ROOT, numpy_version=None):
    """Checks against the freeze record and seeds the run's cache with the pinned snapshot; returns the record."""
    P = paths(domain, root)
    rec = check_record(domain, root, numpy_version)
    out_raw = Path(out_raw)
    out_raw.mkdir(parents=True, exist_ok=True)
    with open(out_raw / 'requests.jsonl', 'a') as log:
        for url, e in rec['snapshot'].items():
            src, dst = P['snapshot'] / 'raw' / e['file'], out_raw / e['file']
            U.require(sha(src) == e['sha256'], 'Snapshot file differs from the freeze record: ' + e['file'])
            if not dst.exists():
                shutil.copyfile(src, dst)
                log.write(json.dumps(dict(url=url, file=e['file'], utc=e['utc'], bytes=e['bytes'], sha256=e['sha256'], from_snapshot=True)) + '\n')
            U.require(sha(dst) == e['sha256'], 'Cached snapshot copy differs: ' + e['file'])
    return rec


def snapshot_check(domain, out_raw, rec):
    """Refuses if any candidate-stage request of the run was answered from the network instead of the snapshot."""
    log = [json.loads(l) for l in (Path(out_raw) / 'requests.jsonl').read_text().splitlines() if l.strip()]
    fresh = [e['url'] for e in log if is_snapshot_url(domain, e['url']) and not e.get('from_snapshot')]
    U.require(not fresh, 'Candidate-stage requests outside the frozen snapshot: ' + ', '.join(fresh[:3]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    ap.add_argument('--tests-log', type=Path, required=True)
    ap.add_argument('--max-seconds', type=float)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(argv)
    try:
        rec = freeze(a.domain, a.tests_log, resume=a.resume, max_seconds=a.max_seconds)
    except TimeBudget as e:
        raw = paths(a.domain)['snapshot'] / 'raw'
        print(json.dumps(dict(status='interrupted_by_time_budget', cached_responses=len(list(raw.glob('*.bin'))), note=str(e))))
        sys.exit(3)
    print(json.dumps({k: rec[k] for k in ('record_id', 'created_utc', 'design', 'numpy_version', 'candidate_stations')}, indent=1))


if __name__ == '__main__':
    main()
