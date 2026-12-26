"""Admission of a station domain to the later steps of the second attempt (protocol/station_second_attempt_v01.json,
progress_by_domain.admission_record): draft, not frozen.

Without --write the checks run and their findings are printed; nothing is decided or written. With --write, run once per
domain, the admission record is created exclusively when every check passes; a written record stands.
Checks: the start record (and through it the frozen, registered rules and the gate record of the first attempt); the
acquisition complete and as the rules name it (GHCN: the accepted snapshot of the static files and the invariance test of
the selection on the formal index passed); the worlds of the second attempt (built by the pinned builder from the
frozen design, every file equal to its SHA-256, folders equal to the keys, at least 8 worlds); the build record (numpy as
pinned by the station freeze, acquisition unchanged since the build); the A report of these worlds; no output of a later
step of the domain and no stop record of the domain.
Usage: python3 second_attempt_admit_v01.py --domain {usgs,ghcn} [--write]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA

require, file_sha = SA.require, SA.file_sha


def cache_complete(raw):
    """Every request record with its cached response (SHA-256 and size), every cached response with its record, no .part."""
    raw = Path(raw)
    rows = [json.loads(l) for l in (raw / 'requests.jsonl').read_text().splitlines() if l.strip()]
    names = {r['file'] for r in rows}
    bad = [r['file'] for r in rows if not (raw / r['file']).is_file() or (raw / r['file']).stat().st_size != r['bytes'] or file_sha(raw / r['file']) != r['sha256']]
    on_disk = {p.name for p in raw.glob('*.bin')}
    require(not bad and names == on_disk and not list(raw.glob('*.part')) and len(names) == len(rows),
            f'The request cache is not complete and consistent: {len(bad)} responses differ, {len(names ^ on_disk)} without a counterpart')
    return len(rows)


def check(domain, root=ROOT):
    """Every check of the admission; returns what the record holds apart from its time. Raises on the first failure."""
    import station_freeze_v01 as F
    import prepare_station_worlds_v02 as V
    root = Path(root)
    start = SA.start_state(root)
    fr, reg = SA.rules_state(root)
    rules = json.loads((root / SA.RULES).read_text())
    spec = SA.SPEC[domain]
    later = SA.later_outputs(root, domain)
    require(not later, 'Outputs of later steps of this domain exist: ' + ', '.join(later))
    require(SA.stopped(domain, root) is None, 'The domain has stopped in the second attempt: ' + spec['stop_record'])
    station_record = F.check_record(domain, root)
    acq, wdir = root / spec['acquisition'], root / spec['worlds']
    report = json.loads((acq / 'acquisition_report.json').read_text())
    require(report['mode'] == 'formal' and report.get('shift_days', 0) == spec['shift'] and report.get('finished_utc'), 'The acquisition is not a finished formal acquisition of this calendar')
    evidence = {}
    if domain == 'usgs':        # the acquisition of the first attempt, file for file as the rules name it
        named = rules['first_attempt']['usgs']['files']
        changed = sorted(p for p, h in named.items() if file_sha(acq / p) != h)
        require(not changed, 'The USGS acquisition differs from the files the rules name: ' + ', '.join(changed))
        requests = cache_complete(acq / 'raw')
        evidence.update({f"{spec['acquisition']}/{p}": h for p, h in named.items()})
        evidence[f"{spec['acquisition']}/raw/requests.jsonl"] = file_sha(acq / 'raw/requests.jsonl')
    else:                       # branch S: the pinned candidate file and the verified static files
        require(file_sha(acq / 'candidates.json') == rules['first_attempt']['ghcn']['files']['candidates.json'], 'The candidate file is not the one of the first attempt')
        static = json.loads((root / spec['static'] / 'ACCEPTED.json').read_text())
        require(static['version_before'] == static['version_after'] and len(static['files']) == 4, 'The static files were not accepted as one snapshot of four files')
        for f in static['files']:
            p = root / spec['static'] / f['file']
            require(p.is_file() and p.stat().st_size == f['bytes'] and file_sha(p) == f['sha256'], 'A static file differs from its record: ' + f['file'])
        require(report.get('static_accepted_sha256') == file_sha(root / spec['static'] / 'ACCEPTED.json'), 'The acquisition report names another snapshot of the static files')
        requests = 0
        evidence[f"{spec['static']}/ACCEPTED.json"] = file_sha(root / spec['static'] / 'ACCEPTED.json')
        require((root / spec['invariance']).is_file(), 'The invariance test of branch S has not been run on the formal index: ' + spec['invariance'])
        inv = json.loads((root / spec['invariance']).read_text())       # the selection does not depend on any value after the screening cutoff
        require(inv.get('script_sha256') == fr['files']['scripts/invariance_test_station_v02.py'] and inv.get('shift_days') == spec['shift']
                and inv.get('acquisition_report_sha256') == file_sha(acq / 'acquisition_report.json') and inv.get('start_record_sha256') == file_sha(root / SA.START_RECORD),
                'The invariance report was not written by the pinned test for this acquisition')
        require(inv.get('invariant') is True and all(inv['identical'].values()) and inv.get('baseline_equals_the_formal_screening') is True
                and inv['negative_control'].get('selection_changed') is True,
                'The invariance test of branch S did not pass (selection invariant, baseline equal to the formal screening, negative control changing it)')
        evidence[spec['invariance']] = file_sha(root / spec['invariance'])
        for p in ('acquisition_report.json', 'candidates.json', 'screening_log.json', 'passed_pairs.json', 'a_removed_pairs.json'):
            evidence[f"{spec['acquisition']}/{p}"] = file_sha(acq / p)
    man = json.loads((wdir / 'manifest.json').read_text())
    require(man.get('status') == 'built' and man.get('attempt') == 2 and man['domain'] == domain and man['mode'] == 'formal' and man['shift_days'] == spec['shift'],
            'The worlds manifest is not that of a formal build of this domain in the second attempt')
    require(man['design_sha256'] == file_sha(root / spec['design']) and man['builder_sha256'] == fr['files'][SA.BUILDER] == file_sha(root / SA.BUILDER)
            and man['frozen_builder_sha256'] == file_sha(root / SA.FROZEN_BUILDER), 'The worlds were built from another design or by another builder')
    keys = man['world_keys']
    require(man['worlds'] == len(keys) >= SA.MIN_WORLDS and keys == sorted(set(keys)), 'Fewer than 8 worlds, or the list of worlds is not in order')
    left = [e['world_key'] for e in man['excluded_worlds']]
    require(not set(keys) & set(left) and len(keys) + len(left) == man['worlds_constructed'], 'Worlds kept and left out do not add up to the worlds constructed')
    folders = sorted(p.name for p in wdir.iterdir() if p.is_dir())
    require(folders == keys, f'The world folders differ from the manifest: {folders}')
    on_disk = sorted(str(p.relative_to(wdir)) for p in wdir.rglob('*') if p.is_file() and p.name != 'manifest.json')
    require(on_disk == sorted(man['files']), 'The files of the worlds folder differ from the manifest')
    changed = sorted(rel for rel, h in man['files'].items() if file_sha(wdir / rel) != h)
    require(not changed, 'World files differ from the manifest: ' + ', '.join(changed[:5]))
    build = json.loads((root / spec['build_record']).read_text())
    require(build['worlds']['manifest_sha256'] == file_sha(wdir / 'manifest.json') and build['start_record_sha256'] == file_sha(root / SA.START_RECORD),
            'The build record belongs to another manifest or start record')
    require(build['environment']['numpy'] == station_record['numpy_version'], 'The worlds were built with another numpy than the station freeze pins')
    now_digest = V.acquisition_digest(acq)
    require({k: build['acquisition'][k] for k in now_digest} == now_digest, 'The acquisition folder changed since the build')
    a_report = json.loads((root / spec['a_report']).read_text())
    require(a_report['domain'] == domain and a_report['worlds_manifest_sha256'] == file_sha(wdir / 'manifest.json') and a_report['world_keys'] == keys
            and a_report['script_sha256'] == fr['files'][SA.A_REPORT_SCRIPT], 'The A report does not belong to these worlds or was written by another script')
    evidence.update({spec['worlds'] + '/manifest.json': file_sha(wdir / 'manifest.json'), spec['build_record']: file_sha(root / spec['build_record']),
                     spec['a_report']: file_sha(root / spec['a_report'])})
    return dict(record_id=SA.ADMISSION_ID.format(domain=domain), domain=domain, world_keys=keys, worlds_left_out=left, worlds_constructed=man['worlds_constructed'],
                shift_days=spec['shift'], request_records_checked=requests, build_environment=build['environment'], evidence=evidence,
                start_record_sha256=file_sha(root / SA.START_RECORD), registration_sha256=file_sha(root / SA.REGISTRATION),
                rules_freeze_record_sha256=file_sha(root / SA.FREEZE_RECORD), gate_record_sha256=start['gate_record']['sha256'],
                admit_script_sha256=file_sha(root / SA.ADMIT_SCRIPT), environment=SA.environment())


def admit(domain, root=ROOT, now=None):
    root = Path(root)
    path = root / SA.ADMISSION.format(domain=domain)
    require(not path.exists(), 'The admission record exists; it stands and is not written again')
    rec = dict(check(domain, root), created_utc=(now or datetime.now(timezone.utc)).isoformat())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(rec, indent=1) + '\n')
    SA.admission(domain, root)      # the record as every later step will read it
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=SA.DOMAINS)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args(argv)
    rec = admit(a.domain) if a.write else check(a.domain)
    print(json.dumps({k: rec[k] for k in ('domain', 'world_keys', 'worlds_left_out', 'worlds_constructed', 'shift_days')}, indent=1))
    print('Admission record written.' if a.write else 'Checks passed; nothing was written. Run with --write once.')


if __name__ == '__main__':
    main()
