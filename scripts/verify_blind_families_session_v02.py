"""Reassemble, extract and verify one exported session of the station blind test (engineering checks only; no score).

The checks of scripts/verify_tpami_domain_session_v01.py for the runner and bundles of the blind test: the export parts
against the index, the joined archive against its hash, extraction with the tarfile 'data' filter into DEST/<run_id>/
(out/ and evidence/), run identity and bundle ZIP hash against the bundle manifest, the files of the bundle against the
project's files, the bound GPU (one admitted model, the same in every job record), the job list equal to the list of the
frozen design, the completion record and the nonfinite list, the supervised stages, and every job record (identity,
session, design, code hashes, status, gate, prediction file hash; for a formal session the pinned worlds manifest, formal
worlds and the selection record). The repeat job is compared with its original: status, loss at every step, final state
and, when both passed, predictions; a non-finite original must repeat as non-finite with the same losses and final state.

Pilot session: a failed job ends the jobs of its family; the verification record lists such families (stopped), and the
jobs after the failed one must not have run. Formal session: every job passed, or is a training recorded as nonfinite.
Every job of a session must have started after the registration of the design: the time is read from the registration
record (protocol/blind_families_registration_record_v02.json, written when the registration has been read back; its
registered_utc is the registration time that the registry reports).

The archive is extracted into a holding folder (.../unverified/<run_id>) and moved to the run copies only when every
check passed, so that the run copies hold verified sessions only. When a check fails nothing is recorded and the holding
copy is set aside under a name with the time of the attempt. A session that will not be verified (no export, or a failure
that stands) is left out of the analysis by a dated record written with --leave-out REASON --kind KIND (no_export or
failed_check; the reason names the failed check and passes the word check of registered files); the analysis requires, for
every session of the selected families, either the record of a passed verification or such a record.
Test mode (TPAMI_PILOT_TEST=1): a test-mode run is verified against the local draft design; the record is not a result.
Usage: python3 -I -B scripts/verify_blind_families_session_v02.py --session SESSION --export DIR
       [--dest evidence/blind_families_v02/run_copies] [--record evidence/blind_families_v02/sessions/SESSION_verification.json]
       python3 -I -B scripts/verify_blind_families_session_v02.py --session SESSION --leave-out REASON --kind no_export|failed_check
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys, tarfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_blind_families_v02 as RB
import run_tpami_lr_pilot_v01b as X
import run_tpami_domain_v01 as D

DEST = ROOT / 'evidence/blind_families_v02/run_copies'
RECORDS = ROOT / 'evidence/blind_families_v02/sessions'
MANIFESTS = {'pilot': 'dist/blind_families_pilot_bundle_manifest_v02.json', 'usgs': 'dist/blind_families_usgs_bundle_manifest_v02.json',
             'ghcn': 'dist/blind_families_ghcn_bundle_manifest_v02.json'}
RUN_PREFIX = 'blind_families_'
REGISTRATION = ROOT / 'protocol/blind_families_registration_record_v02.json'
TEST_STATUS = 'test_mode_session_export_verification_not_a_result'
require = X.require


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def reassemble(export):
    export = Path(export)
    idx = json.loads((export / 'export_index.json').read_text())
    data = b''
    for part in idx['parts']:
        b = (export / part['name']).read_bytes()
        require(len(b) == part['bytes'] and sha_bytes(b) == part['sha256'], 'Export part differs from the index: ' + part['name'])
        data += b
    require(len(data) == idx['archive_bytes'] and sha_bytes(data) == idx['archive_sha256'], 'Joined archive differs from the index')
    return idx, data


def extract(data, idx, dest):
    target = Path(dest).resolve() / idx['run_id']
    require(not target.exists(), 'Destination exists: ' + str(target))
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as t:
        members = t.getmembers()
        require(all(m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/')
                    and m.name.split('/')[0] in ('out', 'evidence') for m in members), 'Unexpected archive member')
        target.mkdir(parents=True)
        t.extractall(target, filter='data')
    return target, len(members)


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def verify(session, run, manifest_path, worlds_dir=None):
    run = Path(run)
    d = RB.design()
    require(RB.DESIGN_SHA is not None or X.TEST_MODE, 'The design of the blind test is not frozen')
    family, domain, _ = RB.sessions(d)[session]
    pilot = session == RB.PILOT_SESSION
    manifest = json.loads(Path(manifest_path).read_text())
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith(RUN_PREFIX + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    require(manifest['design_sha256'] == RB.DESIGN_SHA and session in manifest['sessions'], 'Bundle built from another design or for other sessions')
    local = {p: X.file_sha(ROOT / p) for p in manifest['files'] if (ROOT / p).is_file()}
    differs = sorted(p for p, s in manifest['files'].items() if local.get(p) != s)
    require(not differs, 'Bundle files differ from the project files: ' + ', '.join(differs[:5]))
    gpu = json.loads((run / 'evidence/gpu.json').read_text())
    require(X.TEST_MODE or (gpu['name'] in d['gpus'] and gpu.get('bound_for_all_jobs') is True), 'GPU differs')
    jobs = RB.job_list(d, session, worlds_dir)
    require(json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'Job list differs from the list of the design')
    done = json.loads((run / 'evidence/jobs_completed.json').read_text())
    require(done['session'] == session, 'Completion record belongs to another session')
    stopped = {x['family']: x for x in done.get('stopped_families', [])}
    require(pilot or not stopped, 'A formal session cannot stop a family')
    stages = {s['stage']: s for s in json.loads((run / 'evidence/stages.json').read_text())}
    code = dict(design_sha256=RB.DESIGN_SHA, design_file_sha256=X.file_sha(RB.DESIGN), runner_sha256=X.file_sha(ROOT / 'scripts/run_blind_families_v02.py'),
                execution_core_sha256=X.file_sha(ROOT / 'scripts/run_tpami_lr_pilot_v01b.py'), domain_runner_sha256=X.file_sha(ROOT / 'scripts/run_tpami_domain_v01.py'),
                adapters_sha256=X.file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), blind_adapters_sha256=X.file_sha(RB.ADAPTERS))
    if not pilot:
        pins = None if X.TEST_MODE else D.design()['input_pins'][domain]
        code.update(selection_sha256=X.file_sha(RB.SELECTION), domain_design_sha256=D.DESIGN_SHA,
                    worlds_manifest_sha256=X.file_sha(D.STATE['worlds_dir'] / 'manifest.json'), worlds_mode='rehearsal' if X.TEST_MODE else 'formal')
        require(X.TEST_MODE or code['worlds_manifest_sha256'] == pins['manifest_sha256'], 'The local worlds are not the pinned worlds')
    registered = None
    if not X.TEST_MODE:
        require(REGISTRATION.is_file(), 'No registration record: a session is verified after the registration has been read back')
        reg = json.loads(REGISTRATION.read_text())
        require(reg.get('design_sha256') == RB.DESIGN_SHA, 'The registration record names another design')
        require(reg.get('record_id') == 'blind_families_registration_record_v02' and isinstance(reg.get('registration_url'), str) and bool(reg['registration_url'])
                and str(reg.get('registered_utc')).endswith('+00:00'),
                'The registration record needs record_id blind_families_registration_record_v02, registration_url and registered_utc ending in +00:00')
        registered = datetime.fromisoformat(reg['registered_utc'])
    nonfinite, statuses, ran = [], {}, 0
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        r = read(dd / 'result.json')
        halted = stopped.get(j['family'])
        at_stop = halted is not None and halted['job'] == j['id']
        if r is None:
            require(halted is not None, 'Job record missing: ' + j['id'])
            statuses['not_run'] = statuses.get('not_run', 0) + 1
            continue
        ran += j['kind'] != 'gate'
        require(r['job'] == j and r['session'] == session and all(r.get(k) == v for k, v in code.items()), 'Job record differs: ' + j['id'])
        require(X.TEST_MODE or not r.get('environment') or r['environment'].get('gpu') == gpu['name'], 'Job ran on another GPU than the session: ' + j['id'])
        require(r.get('test_mode', X.TEST_MODE) is X.TEST_MODE, 'Test-mode flag differs: ' + j['id'])
        require(registered is None or datetime.fromisoformat(r['started_utc']) > registered, 'Job started before the registration: ' + j['id'])
        passed = r['status'] == 'passed' and (j['kind'] != 'gate' or r.get('gate_passed') is True)
        ok_nonfinite = r['status'] == 'nonfinite' and j['kind'] == 'train'
        require((passed or ok_nonfinite) != at_stop, f"{j['id']}: status {r['status']}" + (' at the stop of its family' if at_stop else ''))
        require(j['id'] in stages and (stages[j['id']]['returncode'] == 0) != at_stop, 'Stage record differs: ' + j['id'])
        if r['status'] == 'nonfinite':
            nonfinite.append(j['id'])
        if passed and j['kind'] != 'gate':
            require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'], 'Prediction file differs: ' + j['id'])
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    for f, halted in stopped.items():
        mine = [j['id'] for j in jobs if j['family'] == f]
        require(halted['job'] in mine, 'A family stopped at a job of another family: ' + f)
        after = mine[mine.index(halted['job']) + 1:]
        require(not any((run / 'out/jobs' / k).exists() for k in after), 'Jobs ran after the stop of their family: ' + f)
    require(done['count'] == ran, 'Completion record differs from the job records')
    require(sorted(x['job'] for x in done['nonfinite_jobs']) == sorted(nonfinite), 'Nonfinite list differs from the job records')
    other = [s for name, s in stages.items() if name not in {j['id'] for j in jobs}]
    require(all(s['returncode'] == 0 for s in other), 'A supervised stage of the set-up failed')
    repeats = {}
    for j in jobs:
        if 'repeat_of' in j:
            r1, r2 = read(run / 'out/jobs' / j['repeat_of'] / 'result.json'), read(run / 'out/jobs' / j['id'] / 'result.json')
            if r1 is None or r2 is None:
                continue
            rep = dict(status_identical=r1['status'] == r2['status'], final_state_identical=r1.get('final_state_sha256') == r2.get('final_state_sha256'),
                       losses_identical=r1.get('losses') == r2.get('losses'))
            if r1['status'] == r2['status'] == 'passed':
                rep['predictions_identical'] = r1['predictions']['median_array_hash'] == r2['predictions']['median_array_hash']
            rep['identical'] = all(rep.values())
            repeats[j['id']] = rep
    require(pilot or all(r['identical'] for r in repeats.values()), 'The repeat of a formal session differs from its original')
    return dict(session=session, family=family, domain=domain, run_id=run.name, bundle_zip_sha256=info['zip_sha256'], gpu=gpu['name'], driver=gpu.get('driver'),
                jobs_completed_utc=done['finished_utc'], jobs=len(jobs), jobs_run=ran, statuses=statuses, nonfinite_jobs=nonfinite,
                stopped_families=sorted(stopped), repeats=repeats, stages=len(stages), design_sha256=RB.DESIGN_SHA,
                registered_utc=None if registered is None else registered.isoformat(),
                worlds_manifest_sha256=code.get('worlds_manifest_sha256'), selection_sha256=code.get('selection_sha256'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--leave-out', metavar='REASON', help='write the record that leaves a formal session out of the analysis')
    ap.add_argument('--kind', choices=['no_export', 'failed_check'], help='with --leave-out: there is no export, or a check of the verification failed and stands')
    ap.add_argument('--dest', type=Path, default=DEST)
    ap.add_argument('--record', type=Path)
    ap.add_argument('--manifest', type=Path, help='test mode only: the manifest of a test bundle')
    ap.add_argument('--worlds', type=Path, help='test mode only: the rehearsal worlds of the session domain')
    a = ap.parse_args(argv)
    d = RB.design()
    require(a.session in RB.sessions(d), 'Unknown session')
    require(X.TEST_MODE or (a.manifest is None and a.worlds is None), '--manifest and --worlds are for the test mode')
    require((a.export is None) != (a.leave_out is None), 'Give --export DIR or --leave-out REASON')
    if not X.TEST_MODE:
        RB.check_frozen_files()
    family, domain, _ = RB.sessions(d)[a.session]
    manifest = a.manifest or ROOT / MANIFESTS['pilot' if domain is None else domain]
    record = a.record or RECORDS / f'{a.session}_verification.json'
    left = record.with_name(f'{a.session}_left_out.json')
    require(not record.exists() and not left.exists(), 'The session has a verification record or a record that leaves it out')
    if a.leave_out is not None:
        reason = a.leave_out.strip()
        require(domain is not None and reason and a.kind is not None, 'Only a formal session is left out, with --kind and a reason that names the failed check or the missing export')
        checker = ROOT / 'release/check_registered_words_v02.py'      # the reason enters the sealed stage-1 file, which is registered
        require(checker.is_file() or X.TEST_MODE, 'The internal word check is missing: release/check_registered_words_v02.py')
        if checker.is_file():
            import importlib.util
            spec = importlib.util.spec_from_file_location('check_registered_words_v02', checker)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            require(mod.first_hit(reason) is None and '\u2014' not in reason, 'The reason holds a word that a registered file must not hold')
        left.parent.mkdir(parents=True, exist_ok=True)
        left.write_text(json.dumps(dict(session=a.session, family=family, domain=domain, status='left_out_of_the_analysis', kind=a.kind, reason=reason,
                                        recorded_utc=datetime.now(timezone.utc).isoformat(), design_sha256=RB.DESIGN_SHA), indent=1, ensure_ascii=False) + '\n')
        print(left.read_text())
        return
    idx, data = reassemble(a.export)
    hold = a.dest.resolve().parent / 'unverified'
    held, n = extract(data, idx, hold)
    try:
        out = verify(a.session, held, manifest, a.worlds)
    except BaseException:
        held.rename(held.with_name(held.name + '__failed_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
        raise
    run = a.dest.resolve() / held.name
    require(not run.exists(), 'Destination exists: ' + str(run))
    run.parent.mkdir(parents=True, exist_ok=True)
    held.rename(run)
    root = ROOT.resolve()
    out.update(status=TEST_STATUS if X.TEST_MODE else 'passed_session_export_verification', created_utc=datetime.now(timezone.utc).isoformat(),
               archive_sha256=idx['archive_sha256'], archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n,
               run_copy=str(run.relative_to(root)) if run.is_relative_to(root) else str(run), verifier_sha256=X.file_sha(Path(__file__)))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
