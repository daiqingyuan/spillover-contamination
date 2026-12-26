"""Reassemble, extract and verify one exported wind-domain session (engineering checks only; decodes no prediction).

The checks of the station verifier (scripts/verify_tpami_domain_session_v01.py, formal path, from which reassemble,
extract and verify are copied), for the wind runner and bundle: the export parts against the index, the joined archive
against its hash, extraction with the tarfile 'data' filter into DEST/<run_id>/ (out/ and evidence/), run identity and
bundle ZIP hash, the bound GPU (one of the two models of protocol/tpami_domains_gpu_amendment_v01.json, and the same
model in every job record), the job list equal to the frozen list, the completion record and the nonfinite list, every
supervised stage returned 0, the Chronos-2 two-update gate, and every job record (identity, status, prediction file
hash, the pinned wind worlds manifest, formal worlds). The archive is extracted from memory, so no temporary file is
written or removed in the destination. The record carries the label of the domain.
There is no test mode: no GPU rehearsal of the wind sessions is planned (protocol/wind_runs_design_v01.json dry_run),
and with TPAMI_PILOT_TEST=1 the verifier refuses.
Usage: python3 verify_tpami_wind_session_v01.py --session SESSION --export DIR --dest evidence/tpami_domain_v01/run_copies
       --record evidence/tpami_domain_v01/sessions/SESSION_verification.json
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys, tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_wind_v01 as M
import run_tpami_lr_pilot_v01b as X

MANIFEST = ROOT / 'dist/tpami_wind_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/wind_runs_freeze_record_v01.json'
BUNDLED_FROZEN = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
                  'scripts/smoke_real_exposure_cuda_v01.py')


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
    require(not X.TEST_MODE, 'The wind verifier has no test mode')
    run = Path(run)
    d = M.design()
    require(M.DESIGN_SHA is not None, 'Wind-run design is not frozen')
    family, domain, _ = M.sessions()[session]
    pins = d['input_pins'][domain]
    require(pins is not None, f'The {domain} worlds are not pinned')
    manifest = json.loads(MANIFEST.read_text())
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith('tpami_wind_' + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(manifest['design_sha256'] == M.DESIGN_SHA == fr['design']['sha256'], 'Bundle built from another design')
    require(manifest['files']['scripts/run_tpami_wind_v01.py'] == fr['runner_sha256']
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True, choices=sorted(M.sessions()))
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--dest', type=Path, required=True)
    ap.add_argument('--record', type=Path, required=True)
    a = ap.parse_args(argv)
    require(not X.TEST_MODE, 'The wind verifier has no test mode')
    require(not a.record.exists(), 'Verification record exists')
    idx, data = reassemble(a.export)
    run, n = extract(data, idx, a.dest)
    out = verify(a.session, run)
    root = ROOT.resolve()
    out.update(status='passed_session_export_verification', label=M.LABEL, created_utc=datetime.now(timezone.utc).isoformat(),
               archive_sha256=idx['archive_sha256'], archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n,
               run_copy=str(run.relative_to(root)) if run.is_relative_to(root) else str(run), verifier_sha256=X.file_sha(Path(__file__)))
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
