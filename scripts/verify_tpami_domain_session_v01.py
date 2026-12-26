"""Reassemble, extract and verify one exported TPAMI station-domain session (engineering checks only; decodes no prediction).

The checks of scripts/verify_tpami_main_wiki_session_v01.py, for the domain runner and bundle: the export parts against
the index, the joined archive against its hash, extraction with the tarfile 'data' filter into DEST/<run_id>/ (out/ and
evidence/), run identity and bundle ZIP hash, the bound GPU (one of the two models of
protocol/tpami_domains_gpu_amendment_v01.json, and the same model in every job record), the job list equal to the frozen list, the completion record
and the nonfinite list, every supervised stage returned 0, the Chronos-2 two-update gate, and every job record (identity,
status, prediction file hash, the pinned domain worlds manifest, formal worlds). Unlike the main-grid verifier, the
archive is extracted from memory, so no temporary file is written or removed in the destination.
Second attempt of the station domains (protocol/station_second_attempt_v01.json; started when its start record exists):
a session is verified against the training bundle of its own domain (verify_in_second_attempt: the bundle manifest
carries the domain in its name, scripts/station_domains_v02.name), after the checks of the domain's admission and input
pins (station_domains_v02.among); the pins of a domain admitted after the freeze of the domain-run design are those of
its record of input pins (the runner's design() returns them), which the bundle must hold as it is. verify itself is
unchanged. After the independent review of 2026-11-20 (protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_RESPONSE_v01.md)
these checks come before the export is read (prepare_second_attempt), and the bundle is read itself (bundle_on_disk):
the ZIP beside the manifest must have the SHA-256 the manifest gives and hold exactly the files the manifest lists, each
with the listed SHA-256; the freeze record of the domain runs, the domain's record of input pins if it has one and the
registration record of the domain's prediction archive, as the bundle holds them, must be those of the project.
Test mode (TPAMI_PILOT_TEST=1 only): the rehearsal export of scripts/build_tpami_domain_colab_rehearsal_v01.py is verified
instead (verify_rehearsal): rehearsal names, bundle and worlds, the draft design, job records of the runner's test mode;
every other check is the same, and the record carries the status test_mode_session_export_verification_not_a_result.
Usage: python3 verify_tpami_domain_session_v01.py --session SESSION --export DIR --dest evidence/tpami_domain_v01/run_copies
       --record evidence/tpami_domain_v01/sessions/SESSION_verification.json
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys, tarfile, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_domain_v01 as M
import run_tpami_lr_pilot_v01b as X
import station_domains_v02 as AM

MANIFEST = ROOT / 'dist/tpami_domain_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/tpami_domain_runs_freeze_record_v01.json'
BUNDLED_FROZEN = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
                  'scripts/smoke_real_exposure_cuda_v01.py')
REHEARSAL_MANIFEST = ROOT / 'dist_rehearsal/tpami_domain_rehearsal_bundle_manifest_v01.json'   # test mode only
REHEARSAL_PREFIX = 'tpami_domain_rehearsal_'
TEST_STATUS = 'test_mode_session_export_verification_not_a_result'
BUNDLE_PREFIX = 'Pretraining_Exposure_Audit/'                                  # folder of the bundle's members (the builders' PREFIX)
PREDICTION_REGISTRATION = 'protocol/gradpred_osf_registration_v01.json'       # second attempt: with the domain in its name


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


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


def verify(session, run):
    if X.TEST_MODE:
        return verify_rehearsal(session, run)
    run = Path(run)
    d = M.design()
    require(M.DESIGN_SHA is not None, 'Domain-run design is not frozen')
    family, domain, _ = M.sessions()[session]
    pins = d['input_pins'][domain]
    require(pins is not None, f'The {domain} worlds are not pinned')
    manifest = json.loads(MANIFEST.read_text())
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith('tpami_domain_' + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(manifest['design_sha256'] == M.DESIGN_SHA == fr['design']['sha256'], 'Bundle built from another design')
    require(manifest['files']['scripts/run_tpami_domain_v01.py'] == fr['runner_sha256']
            and all(manifest['files'][p] == fr['files'][p] for p in BUNDLED_FROZEN), 'Bundle holds files that differ from the freeze record')
    require(manifest['files'][d['domains'][domain]['worlds'] + '/manifest.json'] == pins['manifest_sha256'], 'Bundle holds other worlds')
    gpu = json.loads((run / 'evidence/gpu.json').read_text())
    require(gpu['name'] in M.ALLOWED_GPUS and gpu.get('bound_for_all_jobs') is True, 'GPU differs')
    jobs = M.job_list(session, d)
    require(json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'Job list differs from the frozen list')
    done = json.loads((run / 'evidence/jobs_completed.json').read_text())
    runs = [j for j in jobs if j['kind'] != 'gate']
    require(done['count'] == len(runs) and done['session'] == session, 'Completion record differs')
    stages = json.loads((run / 'evidence/stages.json').read_text())
    require(all(s['returncode'] == 0 for s in stages), 'A supervised stage failed')
    names = [s['stage'] for s in stages]
    require(all(j['id'] in names for j in jobs) and 'gate_chronos2_two_updates' in names, 'Stages missing')
    gate = json.loads((run / 'evidence/chronos2_gate/result.json').read_text())
    require(gate['status'] == 'passed' and gate['actual_verified_optimizer_updates'] == 2 and gate['base_all_state_unchanged'] is True
            and gate['base_initial_state_sha256'] == gate['base_final_state_sha256'] == X.CHRONOS['base_sha']
            and gate['clone_parameters_changed'] is True, 'Chronos-2 two-update gate differs')
    nonfinite, statuses = [], {}
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == M.DESIGN_SHA, 'Job record differs: ' + j['id'])
        require(r['worlds_manifest_sha256'] == pins['manifest_sha256'] and r['worlds_mode'] == 'formal', 'Job ran other worlds: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == gpu['name'], 'Job ran on another GPU than the session: ' + j['id'])
        ok_nonfinite = r['status'] == 'nonfinite' and j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or ok_nonfinite, f"{j['id']}: status {r['status']}")
        if r['status'] == 'nonfinite':
            nonfinite.append(j['id'])
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True, 'Adapter gate failed: ' + j['id'])
        elif r['status'] == 'passed':
            require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'], 'Prediction file differs: ' + j['id'])
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    require(sorted(x['job'] for x in done['nonfinite_jobs']) == sorted(nonfinite), 'Nonfinite list differs from the job records')
    return dict(session=session, domain=domain, run_id=run.name, bundle_zip_sha256=info['zip_sha256'], gpu=gpu['name'], driver=gpu['driver'],
                jobs_completed_utc=done['finished_utc'], jobs=len(jobs), statuses=statuses, nonfinite_jobs=nonfinite, stages=len(stages),
                chronos2_gate=dict(status=gate['status'], clone_final_state_sha256=gate['clone_final_state_sha256']),
                design_sha256=M.DESIGN_SHA, worlds_manifest_sha256=pins['manifest_sha256'])


def verify_rehearsal(session, run):
    """Test mode only (TPAMI_PILOT_TEST=1): the rehearsal export (scripts/build_tpami_domain_colab_rehearsal_v01.py).
    The checks of verify, in the same order, with these replacements: the rehearsal bundle manifest naming this session;
    the run named tpami_domain_rehearsal_<session>_...; the bundle's design equal to the local design and to DESIGN_SHA
    (None before the freeze) instead of the freeze record; the bundled runner, execution core, adapters, CUDA runtime and
    Chronos-2 gate script equal to the local files instead of the freeze record; the unpinned rehearsal worlds named by
    the bundle (mode rehearsal, manifest equal to the bundled one) instead of the pinned formal worlds, also in every job
    record, and every job record from the runner's test mode. Every other check is unchanged: GPU, job list and order,
    completion record, stages, Chronos-2 two-update gate, job identity (repeat included) and status, nonfinite handling,
    prediction file hashes."""
    run = Path(run)
    d = M.design()
    family, domain, _ = M.sessions()[session]
    manifest = json.loads(REHEARSAL_MANIFEST.read_text())
    reh = manifest.get('rehearsal') or {}
    require(session in manifest.get('sessions', []) and 'rehearsal' in manifest['zip_name'] and reh.get('worlds'),
            'Not the rehearsal bundle of this session')
    wdir = ROOT / reh['worlds']
    worlds_sha = X.file_sha(wdir / 'manifest.json')
    wman = json.loads((wdir / 'manifest.json').read_text())
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith(REHEARSAL_PREFIX + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    require(manifest['design_sha256'] == M.DESIGN_SHA and manifest['files'].get('protocol/tpami_domain_runs_design_v01.json') == X.file_sha(M.DESIGN),
            'Bundle built from another design')
    require(all(manifest['files'].get(p) == X.file_sha(ROOT / p) for p in ('scripts/run_tpami_domain_v01.py',) + BUNDLED_FROZEN),
            'Bundle holds files that differ from the local copy')
    require(manifest['files'].get(reh['worlds'] + '/manifest.json') == worlds_sha == reh.get('worlds_manifest_sha256')
            and wman['domain'] == domain and wman['mode'] == 'rehearsal', 'Bundle holds other worlds')
    gpu = json.loads((run / 'evidence/gpu.json').read_text())
    require(gpu['name'] in M.ALLOWED_GPUS and gpu.get('bound_for_all_jobs') is True, 'GPU differs')
    jobs = M.job_list(session, d, wdir)
    require(json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'Job list differs from the frozen list')
    done = json.loads((run / 'evidence/jobs_completed.json').read_text())
    runs = [j for j in jobs if j['kind'] != 'gate']
    require(done['count'] == len(runs) and done['session'] == session, 'Completion record differs')
    stages = json.loads((run / 'evidence/stages.json').read_text())
    require(all(s['returncode'] == 0 for s in stages), 'A supervised stage failed')
    names = [s['stage'] for s in stages]
    require(all(j['id'] in names for j in jobs) and 'gate_chronos2_two_updates' in names, 'Stages missing')
    gate = json.loads((run / 'evidence/chronos2_gate/result.json').read_text())
    require(gate['status'] == 'passed' and gate['actual_verified_optimizer_updates'] == 2 and gate['base_all_state_unchanged'] is True
            and gate['base_initial_state_sha256'] == gate['base_final_state_sha256'] == X.CHRONOS['base_sha']
            and gate['clone_parameters_changed'] is True, 'Chronos-2 two-update gate differs')
    nonfinite, statuses = [], {}
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == M.DESIGN_SHA, 'Job record differs: ' + j['id'])
        require(r['worlds_manifest_sha256'] == worlds_sha and r['worlds_mode'] == 'rehearsal', 'Job ran other worlds: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == gpu['name'], 'Job ran on another GPU than the session: ' + j['id'])
        require(r.get('test_mode') is True, 'Job record not from the runner test mode: ' + j['id'])
        ok_nonfinite = r['status'] == 'nonfinite' and j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or ok_nonfinite, f"{j['id']}: status {r['status']}")
        if r['status'] == 'nonfinite':
            nonfinite.append(j['id'])
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True, 'Adapter gate failed: ' + j['id'])
        elif r['status'] == 'passed':
            require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'], 'Prediction file differs: ' + j['id'])
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    require(sorted(x['job'] for x in done['nonfinite_jobs']) == sorted(nonfinite), 'Nonfinite list differs from the job records')
    return dict(session=session, domain=domain, run_id=run.name, bundle_zip_sha256=info['zip_sha256'], gpu=gpu['name'], driver=gpu['driver'],
                jobs_completed_utc=done['finished_utc'], jobs=len(jobs), statuses=statuses, nonfinite_jobs=nonfinite, stages=len(stages),
                chronos2_gate=dict(status=gate['status'], clone_final_state_sha256=gate['clone_final_state_sha256']),
                design_sha256=M.DESIGN_SHA, worlds_manifest_sha256=worlds_sha, test_mode=True, worlds=reh['worlds'])


def bundle_on_disk(manifest_path):
    """Second attempt: the training bundle of a domain as it is on disk, read against its manifest. The ZIP beside the
    manifest has the SHA-256 the manifest gives; its members are the files the manifest lists and SOURCE_CHECKSUMS.json,
    nothing else, each with the listed SHA-256. What verify takes from the manifest is thereby what the bundle holds.
    Returns the manifest."""
    manifest = json.loads(Path(manifest_path).read_text())
    path = Path(manifest_path).parent / manifest['zip_name']
    require(path.is_file() and X.file_sha(path) == manifest['zip_sha256'], 'The training bundle on disk differs from its manifest: ' + path.name)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        held = {n: sha_bytes(z.read(n)) for n in names}
    sums = held.pop(BUNDLE_PREFIX + 'SOURCE_CHECKSUMS.json', None)
    require(sums is not None and len(names) == len(set(names)) and held == {BUNDLE_PREFIX + p: h for p, h in manifest['files'].items()},
            'The members of the training bundle differ from the files its manifest lists')
    return manifest


def prepare_second_attempt(session):
    """Second attempt of the station domains, before the export of a session is read: the session's domain is selected
    (it must be admitted, and the pins the runner reads must be those its admission names); the bundle of the domain is
    on disk as its manifest describes it (bundle_on_disk) and holds, as they are in the project, the freeze record of the
    domain runs, the domain's record of input pins if it was admitted after that freeze, and the registration record of
    the domain's prediction archive, which the manifest names (prediction_registration). Returns the path of the bundle
    manifest of the domain; None outside the second attempt and in the test mode."""
    if X.TEST_MODE or not AM.started(ROOT):
        return None
    domain = M.sessions()[session][1]
    AM.select(domain, ROOT)
    require(AM.among(M.DOMAINS, ROOT) == (domain,), 'The session belongs to another station domain than the one selected')
    pins, source = AM.input_pins(domain, ROOT)
    require(M.design()['input_pins'][domain] == pins, f'The pins of {domain} read by the runner differ from those its admission names')
    own = Path(AM.name(MANIFEST))
    manifest = bundle_on_disk(own)
    same = lambda p: manifest['files'].get(p) == X.file_sha(ROOT / p)
    require(source == AM.RUN_DESIGN or same(source), 'Bundle holds another record of input pins')
    require(same(AM.RUN_RECORD), 'Bundle holds another freeze record of the domain runs')
    registration = AM.name(PREDICTION_REGISTRATION)
    bound = manifest.get('prediction_registration') or {}
    require((ROOT / registration).is_file() and same(registration) and bound.get('path') == registration
            and bound.get('sha256') == manifest['files'][registration],
            'Bundle holds another registration record of the prediction archive than the project')
    return own


def verify_in_second_attempt(session, run, own=None):
    """verify for a session of the second attempt of the station domains, after prepare_second_attempt (own: its result,
    when main has run it before reading the export): the bundle manifest read by verify is the one of the session's
    domain. Outside the second attempt, and in the test mode: verify."""
    global MANIFEST
    own = own or prepare_second_attempt(session)
    if own is None:
        return verify(session, run)
    saved = MANIFEST
    MANIFEST = own
    try:
        return verify(session, run)
    finally:
        MANIFEST = saved


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True, choices=sorted(M.sessions()))
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--dest', type=Path, required=True)
    ap.add_argument('--record', type=Path, required=True)
    a = ap.parse_args(argv)
    require(not a.record.exists(), 'Verification record exists')
    own = prepare_second_attempt(a.session)              # second attempt: admission, pins, bundle and registration before the export is read
    idx, data = reassemble(a.export)
    require(not X.TEST_MODE or all(REHEARSAL_PREFIX in p['name'] for p in idx['parts']), 'Export parts are not named rehearsal')
    run, n = extract(data, idx, a.dest)
    out = verify_in_second_attempt(a.session, run, own)
    root = ROOT.resolve()
    out.update(status=TEST_STATUS if X.TEST_MODE else 'passed_session_export_verification', created_utc=datetime.now(timezone.utc).isoformat(),
               archive_sha256=idx['archive_sha256'], archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n,
               run_copy=str(run.relative_to(root)) if run.is_relative_to(root) else str(run), verifier_sha256=X.file_sha(Path(__file__)))
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
