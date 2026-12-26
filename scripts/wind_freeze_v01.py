"""Freeze of the AEMO wind domain and the formal-mode checks that use it (design 'formal_mode', decisions
'pre_cutoff_files_pinning'; review S4): draft for review.

freeze(): run only after the recount, the rehearsal with its invariance test, the independent review and the prior-contact
check (pre_freeze_tasks). It pins the registration snapshot (DUDETAILSUMMARY, DUALLOC, GENUNITS of the 2025-12 archive) and
every pre-cutoff monthly DISPATCH_UNIT_SCADA file 2021-08..2025-12 in data/domains_snapshot_v01/wind/raw by copying them from
the recount's response cache (never from the network), each copy checked against the cache's request log, and requires the
SHA-256 of every pin to equal the recount report's files and snapshot. The recount (acquisition outputs with their manifest,
capacity report), the rehearsal (acquisition, worlds manifest, invariance report, rehearsal report) and the review record are
mandatory inputs; the invariance record must show the test passed. It records the SHA-256 of the code files (the wind
scripts and the frozen Block-1 and station helpers they import), of design v03 and every record, checks numpy, the master
seed and the calendar (review N9), marks the design frozen and writes protocol/wind_freeze_record_v01.json with the SHA-256
of the frozen design and the statement on the wind runs amendment (review S6).

formal_setup(): called by the formal acquisition before any request; refuses unless the design, every code file, numpy and the
calendar match the record (check_record), then copies every pinned response into the run's cache (each copy checked by
SHA-256) and logs it as from_snapshot. snapshot_check() refuses if any pinned URL was answered from the network instead of the
pin. recount_from_record() loads the pinned recount (outputs checked against their manifest) for the formal pre-cutoff check.
Usage: python3 wind_freeze_v01.py --tests-log PATH --source-cache DIR [--recount DIR] [--rehearsal DIR] [--review PATH]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, shutil, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import acquire_wind_v01 as A

CODE = ('scripts/acquire_wind_v01.py', 'scripts/prepare_wind_worlds_v01.py', 'scripts/wind_freeze_v01.py', 'scripts/invariance_test_wind_v01.py',
        'scripts/report_a_removed_wind_v01.py', 'scripts/test_wind_domain_v01.py',
        'scripts/acquire_usgs_v01.py', 'scripts/tpami_domain_common_v01.py', 'scripts/tpami_policies_v01.py', 'scripts/tpami_wiki_worlds_v01.py',
        'scripts/prepare_real_exposure_v01.py', 'scripts/acquire_real_exposure_v01.py')
RECORDS = ('protocol/TPAMI_DOMAIN_DESIGN_DRAFT_v03.md', 'protocol/WIND_DESIGN_DRAFT_NOTES_v01.md',
           'data/domains_feasibility_v01/wind_count_2025/wind_count_report.json', 'protocol/TPAMI_WIND_REHEARSAL_2025_REPORT_v01.md')
RECOUNT = 'data/domains_feasibility_v01/wind_recount_2025'
REHEARSAL = 'data/domains_rehearsal_v01/wind_2025'
REVIEW = 'protocol/TPAMI_WIND_REVIEW_v01.json'
RUNS_AMENDMENT = ('Wind runs amendment (review S6): a wind runs design and a wind analysis plan (protocol/wind_runs_design_v01.json and '
                  'protocol/wind_analysis_plan_v01.json), written like protocol/tpami_domain_runs_design_v01.json and '
                  'protocol/tpami_domain_analysis_plan_v01.json of the station domains, are frozen after the formal wind worlds exist and '
                  'before any wind prediction is generated; no wind training or evaluation job runs before that freeze. Wind results '
                  'are a non-blind supplementary domain and enter no confirmatory claim of the paper.')
require = A.require


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paths(root=ROOT):
    return dict(design=root / 'protocol/wind_design_v01.json', record=root / 'protocol/wind_freeze_record_v01.json',
                snapshot=root / 'data/domains_snapshot_v01/wind')


def pinned_urls():
    """Registration snapshot of the 2025-12 archive and the monthly files 2021-08..2025-12 of the formal calendar."""
    cal = A.calendar('formal')
    urls = list(A.snapshot_urls(cal).values())
    urls += [A.month_url(A.SCADA, y, m) for (y, m) in cal['months'] if (y, m) <= A.LAST_PRE_FREEZE_MONTH]
    return urls


def recount_expected(rc):
    """URL -> SHA-256 of every file the recount read (registration snapshot and monthly files)."""
    out = {e['url']: e['sha256'] for e in rc['report']['snapshot'].values()}
    for recs in rc['report']['files'].values():
        for f in recs:
            out[f['url']] = f['sha256']
    return out


def source_log(source):
    log = {}
    for line in (Path(source) / 'requests.jsonl').read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            log[e['url']] = e
    return log


def seed_from(source, raw, urls, expected):
    """Copies pinned responses from the recount's response cache (same client, file name from the URL). Nothing is copied
    unless every URL is in that cache's request log with the SHA-256 the recount report gives (expected) and every cached
    file has that SHA-256; the original UTC time is kept."""
    log = source_log(source)
    missing = [u for u in urls if u not in log]
    require(not missing, 'Pins missing from the source cache: ' + ', '.join(missing[:3]))
    bad = [u for u in urls if log[u]['sha256'] != expected[u] or not (Path(source) / log[u]['file']).exists()
           or sha(Path(source) / log[u]['file']) != log[u]['sha256']]
    require(not bad, 'Pins differ from the recount report: ' + ', '.join(bad[:3]))
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / 'requests.jsonl', 'a') as out:
        for u in urls:
            e = log[u]
            if (raw / e['file']).exists():
                continue
            shutil.copyfile(Path(source) / e['file'], raw / e['file'])
            out.write(json.dumps(dict(url=u, file=e['file'], utc=e['utc'], bytes=e['bytes'], sha256=e['sha256'], from_source_cache=True)) + '\n')


def no_network(url):
    raise RuntimeError('the freeze reads pins only from the recount cache: ' + url)


def invariance_passed(inv):
    """The invariance record shows a passed test: decisions and statistics identical, only allowed fragment rows changed, the base
    run equal to the stored rehearsal, the presence control changed the selection and the value control changed r (review S3)."""
    return (inv.get('invariant') is True and inv.get('fragment_level', {}).get('only_allowed_changes') is True
            and inv.get('negative_control', {}).get('selection_changed') is True and inv.get('value_negative_control', {}).get('r_changed') is True
            and bool(inv.get('base_matches_stored_rehearsal')) and all(v is True for v in inv['base_matches_stored_rehearsal'].values()))


def freeze(tests_log, source_cache, root=ROOT, numpy_version=None, recount=RECOUNT, rehearsal=REHEARSAL, review=REVIEW):
    P = paths(root)
    design = json.loads(P['design'].read_text())
    require(design['status'] == 'draft_not_frozen', 'The design is not a draft: ' + design['status'])
    require(not P['record'].exists(), 'A freeze record exists')
    require((numpy_version or np.__version__) == design['numpy_version'], f"numpy {numpy_version or np.__version__} differs from the design's {design['numpy_version']}")
    A.master_seed(design)
    A.check_calendar(design)
    mandatory = [f'{recount}/acquisition/acquisition_manifest.json', f'{recount}/capacity/capacity_report.json',
                 f'{rehearsal}/acquisition/acquisition_manifest.json', f'{rehearsal}/worlds/manifest.json', f'{rehearsal}/invariance_report.json',
                 f'{rehearsal}/a_removed_report.json', review]
    missing = [p for p in CODE + RECORDS + tuple(mandatory) if not (root / p).exists()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    rc = A.load(root / recount / 'acquisition', 'recount')   # every output checked against its manifest
    rh = A.load(root / rehearsal / 'acquisition', 'rehearsal')
    require(rc['report']['mode'] == 'recount' and rh['report']['mode'] == 'rehearsal', 'Recount or rehearsal folder holds another mode')
    require(invariance_passed(json.loads((root / rehearsal / 'invariance_report.json').read_text())), 'The invariance record does not show a passed test')
    expected = recount_expected(rc)
    urls = pinned_urls()
    require(set(urls) == set(expected), 'The pins differ from the files the recount read')
    raw = P['snapshot'] / 'raw'
    seed_from(source_cache, raw, urls, expected)
    client = A.WindClient(raw, opener=no_network)
    for u in urls:
        client.get(u, validate=A.valid_mmsdm_zip)
    log = {}
    for line in (raw / 'requests.jsonl').read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            log[e['url']] = e
    snapshot = {u: dict(file=log[u]['file'], sha256=log[u]['sha256'], bytes=log[u]['bytes'], utc=log[u]['utc']) for u in urls}
    bad = [u for u, e in snapshot.items() if sha(raw / e['file']) != e['sha256'] or e['sha256'] != expected[u]]
    require(not bad, 'Pins differ from the recount report: ' + ', '.join(bad[:3]))
    cand = A.candidates(client, A.calendar('formal'))
    frozen_utc = datetime.now(timezone.utc).isoformat()
    code = {p: sha(root / p) for p in CODE}
    out_files = [f'{recount}/acquisition/{n}' for n in A.OUTPUTS + ('acquisition_manifest.json',)] + [f'{recount}/capacity/capacity_report.json']
    out_files += [f'{rehearsal}/acquisition/{n}' for n in A.OUTPUTS + ('acquisition_manifest.json',)]
    out_files += [f'{rehearsal}/worlds/manifest.json', f'{rehearsal}/invariance_report.json', f'{rehearsal}/a_removed_report.json', review]
    recs = {p: sha(root / p) for p in RECORDS + tuple(out_files)}
    design['status'] = 'frozen_before_formal_acquisition'
    design['frozen_utc'] = frozen_utc
    design['code_files'] = dict(design['code_files'], status='listed at freezing', sha256=code)
    design['records_at_freezing'] = recs
    design['pinned_snapshot'] = dict(folder=str(P['snapshot'].relative_to(root)), responses=len(snapshot), wind_stations=len(cand['wind']),
                                     solar_stations=len(cand['solar']), equal_to_recount=True)
    design['runs_amendment_at_freezing'] = RUNS_AMENDMENT
    P['design'].write_text(json.dumps(design, indent=1) + '\n')
    record = dict(record_id='wind_freeze_record_v01', created_utc=frozen_utc, design=dict(path=str(P['design'].relative_to(root)), sha256=sha(P['design'])),
                  code_files=code, records=recs, numpy_version=numpy_version or np.__version__,
                  tests_log=dict(path=str(Path(tests_log)), sha256=sha(tests_log)), snapshot=snapshot, wind_stations=len(cand['wind']),
                  solar_stations=len(cand['solar']),
                  recount=dict(folder=recount, manifest_sha256=rc['manifest_sha256']), rehearsal=dict(folder=rehearsal, manifest_sha256=rh['manifest_sha256']),
                  review=dict(path=review, sha256=sha(root / review)), runs_amendment=RUNS_AMENDMENT,
                  note='Formal mode refuses unless the design, the code files, numpy and the calendar match this record; it reads the '
                       'registration snapshot and every pre-cutoff monthly file only from the responses pinned here (equal to the recount), '
                       'and stops unless its candidates, daily values and selection up to the cutoff equal the pinned recount.')
    P['record'].write_text(json.dumps(record, indent=1) + '\n')
    return record


def check_record(root=ROOT, numpy_version=None):
    """Formal acquisition and world building: the design, every code file, numpy, the master seed and the calendar must match."""
    P = paths(root)
    require(P['record'].exists(), 'No freeze record: formal runs need a frozen design')
    rec = json.loads(P['record'].read_text())
    require(sha(P['design']) == rec['design']['sha256'], 'The design differs from the freeze record')
    bad = [p for p, h in rec['code_files'].items() if not (root / p).exists() or sha(root / p) != h]
    require(not bad, 'Code differs from the freeze record: ' + ', '.join(bad))
    require((numpy_version or np.__version__) == rec['numpy_version'], 'numpy differs from the freeze record')
    design = json.loads(P['design'].read_text())
    A.master_seed(design)
    A.check_calendar(design)
    return rec


def recount_from_record(rec, root=ROOT):
    """The pinned recount acquisition (outputs checked against their manifest, manifest equal to the record's)."""
    acq = A.load(root / rec['recount']['folder'] / 'acquisition', 'recount')
    require(acq['manifest_sha256'] == rec['recount']['manifest_sha256'], 'The recount differs from the freeze record')
    return acq


def formal_setup(out_raw, root=ROOT, numpy_version=None):
    """Checks against the freeze record and seeds the run's cache with every pinned response; returns the record."""
    P = paths(root)
    rec = check_record(root, numpy_version)
    out_raw = Path(out_raw)
    out_raw.mkdir(parents=True, exist_ok=True)
    with open(out_raw / 'requests.jsonl', 'a') as log:
        for url, e in rec['snapshot'].items():
            src, dst = P['snapshot'] / 'raw' / e['file'], out_raw / e['file']
            require(src.exists() and sha(src) == e['sha256'], 'Pinned file differs from the freeze record: ' + e['file'])
            if not dst.exists():
                shutil.copyfile(src, dst)
                log.write(json.dumps(dict(url=url, file=e['file'], utc=e['utc'], bytes=e['bytes'], sha256=e['sha256'], from_snapshot=True)) + '\n')
            require(sha(dst) == e['sha256'], 'Cached copy of a pinned file differs: ' + e['file'])
    return rec


def snapshot_check(out_raw, rec):
    """Refuses if any pinned URL of the run was answered from the network instead of the pin."""
    log = [json.loads(l) for l in (Path(out_raw) / 'requests.jsonl').read_text().splitlines() if l.strip()]
    fresh = [e['url'] for e in log if e['url'] in rec['snapshot'] and not e.get('from_snapshot')]
    require(not fresh, 'Pinned requests answered from the network: ' + ', '.join(fresh[:3]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tests-log', type=Path, required=True)
    ap.add_argument('--source-cache', type=Path, required=True, help='the response cache of the recount')
    ap.add_argument('--recount', default=RECOUNT)
    ap.add_argument('--rehearsal', default=REHEARSAL)
    ap.add_argument('--review', default=REVIEW)
    a = ap.parse_args(argv)
    rec = freeze(a.tests_log, a.source_cache, recount=a.recount, rehearsal=a.rehearsal, review=a.review)
    print(json.dumps({k: rec[k] for k in ('record_id', 'created_utc', 'design', 'numpy_version', 'wind_stations', 'solar_stations')}, indent=1))


if __name__ == '__main__':
    main()
