"""Reassemble, extract and verify one exported session of the same-date control in every station world (E2). Engineering checks
only: no prediction is decoded and no score is computed.

The checks of the verifier of the domain sessions (scripts/verify_tpami_domain_session_v01.py, whose functions for the export
parts, the extraction and the bundle on disk are used unchanged), for the runner and the bundle of this study: the export parts
against the index, the joined archive against its hash, extraction into DEST/<run_id>/ (out/ and evidence/), run identity and
bundle ZIP hash, the bundle on disk against its manifest and the freeze record, the bound GPU, the job list equal to the frozen
list, the completion record and the non-finite list, every supervised stage returned 0, the Chronos-2 two-update gate, and
every job record (identity, design, inputs, sources, status, prediction file hash, order, GPU). Every job must have started
after the time at which the registration of the design took effect (--registered-utc, from the registration record).
Recorded, without a gate: whether the reproduction job, the base forecasts F and the repeat give the array hashes of their
reference job records (the registered domain sessions for the first two; the first training job of a new world for the
repeat). The reproduction job must have run the inputs of the registered job (seed, intended batches, initial state).
Usage: python3 scripts/verify_station_same_date_session_v01.py --session SESSION --export DIR --registered-utc TIME
       [--dest evidence/station_same_date_v01/run_copies] [--record evidence/station_same_date_v01/sessions/SESSION_verification.json]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_station_same_date_v01 as R
import verify_tpami_domain_session_v01 as VD

RD, X = R.RD, R.P
MANIFEST = ROOT / 'dist/station_same_date_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/station_same_date_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/station_same_date_v01'
REGISTERED_SESSIONS = ROOT / 'evidence/tpami_domain_v01/sessions'
STATUS = 'passed_session_export_verification'
SOURCES = dict(runner_sha256='scripts/run_station_same_date_v01.py', domain_runner_sha256='scripts/run_tpami_domain_v01.py',
               execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py', adapters_sha256='scripts/tpami_model_adapters_v01.py')
require = VD.require


def utc(text):
    t = datetime.fromisoformat(text.replace('Z', '+00:00'))
    require(t.tzinfo is not None, 'Time without a zone: ' + text)
    return t.astimezone(timezone.utc)


def registered_record(family, domain, job_id):
    """(job record, verification record of its session) of a job of the registered domain sessions, from their verified run copies."""
    for group in RD.GROUPS:
        path = REGISTERED_SESSIONS / f'{family}_{domain}_{group}_verification.json'
        if not path.is_file():
            continue
        ver = json.loads(path.read_text())
        require(ver['status'] == STATUS and ver['session'] == f'{family}_{domain}_{group}', 'Not a passed verification record: ' + path.name)
        run = Path(ver['run_copy'])
        rec = (run if run.is_absolute() else ROOT / run) / 'out/jobs' / job_id / 'result.json'
        if rec.is_file():
            return json.loads(rec.read_text()), ver
    raise RuntimeError('No registered job record: ' + job_id)


def array_hash(r):
    return (r.get('predictions') or {}).get('median_array_hash')


def verify(session, run, registered_utc):
    run = Path(run)
    d = R.design()
    require(R.DESIGN_SHA is not None and all(R.INPUTS_SHA.values()), 'The design of the same-date control is not frozen')
    family, domain = R.sessions()[session]
    manifest = VD.bundle_on_disk(MANIFEST)
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith('station_same_date_' + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(manifest['design_sha256'] == R.DESIGN_SHA == fr['design']['sha256'] and manifest['draft'] is False, 'Bundle built from another design')
    sources = {k: X.file_sha(ROOT / p) for k, p in SOURCES.items()}
    require(all(manifest['files'][p] == sources[k] == fr['files'][p] for k, p in SOURCES.items()), 'Bundle or project holds code that differs from the freeze record')
    require(manifest['inputs_manifest_sha256'] == dict(R.INPUTS_SHA) == fr['inputs_manifest_sha256'], 'Bundle holds other same-date inputs')
    gpu = json.loads((run / 'evidence/gpu.json').read_text())
    require(gpu['name'] in R.ALLOWED_GPUS and gpu.get('bound_for_all_jobs') is True, 'GPU differs')
    jobs = R.job_list(session, d)
    require(json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'Job list differs from the frozen list')
    found = sorted(p.name for p in (run / 'out/jobs').iterdir() if not p.name.startswith('.'))
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen job list')
    done = json.loads((run / 'evidence/jobs_completed.json').read_text())
    require(done['count'] == sum(j['kind'] != 'gate' for j in jobs) and done['session'] == session, 'Completion record differs')
    stages = json.loads((run / 'evidence/stages.json').read_text())
    require(all(s['returncode'] == 0 for s in stages), 'A supervised stage failed')
    names = [s['stage'] for s in stages]
    require(all(j['id'] in names for j in jobs) and 'gate_chronos2_two_updates' in names, 'Stages missing')
    gate = json.loads((run / 'evidence/chronos2_gate/result.json').read_text())
    require(gate['status'] == 'passed' and gate['actual_verified_optimizer_updates'] == 2 and gate['base_all_state_unchanged'] is True
            and gate['base_initial_state_sha256'] == gate['base_final_state_sha256'] == X.CHRONOS['base_sha']
            and gate['clone_parameters_changed'] is True, 'Chronos-2 two-update gate differs')
    formal_sha = d['domains'][domain]['formal_worlds']['manifest_sha256']
    registered, frozen, completed = utc(registered_utc), utc(fr['created_utc']), utc(done['finished_utc'])
    require(frozen < registered, 'The registration is not later than the freeze')
    recs, nonfinite, statuses, previous = {}, [], {}, None
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == R.DESIGN_SHA and r.get('test_mode') is False,
                'Job record differs: ' + j['id'])
        require(r['inputs_manifest_sha256'] == R.INPUTS_SHA[domain] and r['worlds_manifest_sha256'] == formal_sha
                and r['domain_runs_design_sha256'] == RD.DESIGN_SHA, 'Job ran other inputs: ' + j['id'])
        require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == gpu['name'], 'Job ran on another GPU than the session: ' + j['id'])
        start, finish = utc(r['started_utc']), utc(r['finished_utc'])
        require(registered < start < finish <= completed and (previous is None or previous <= start),
                'Job before the registration, after the completion, overlapping or out of order: ' + j['id'])
        previous = finish
        ok_nonfinite = r['status'] == 'nonfinite' and j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or ok_nonfinite, f"{j['id']}: status {r['status']}")
        if r['status'] == 'nonfinite':
            nonfinite.append(j['id'])
            require(not (dd / 'predictions.npz').exists(), 'Predictions of a non-finite job: ' + j['id'])
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True, 'Adapter gate failed: ' + j['id'])
        elif r['status'] == 'passed':
            require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'] and isinstance(array_hash(r), str),
                    'Prediction file differs: ' + j['id'])
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
        recs[j['id']] = r
    require(sorted(x['job'] for x in done['nonfinite_jobs']) == sorted(nonfinite), 'Non-finite list differs from the job records')
    compared = {}
    for j in jobs:
        ref_id = j.get('reproduces') or (j['id'] if j['kind'] == 'base_eval' else None)
        if ref_id is None:
            continue
        ref, ver = registered_record(family, domain, ref_id)
        r = recs[j['id']]
        require(r['training_seed'] == ref['training_seed'] and r['initial_state_sha256'] == ref['initial_state_sha256']
                and r.get('intended_batches') == ref.get('intended_batches'), 'A job ran other inputs than its registered job: ' + j['id'])
        compared[j['id']] = dict(registered_job=ref_id, registered_run=ver['run_id'], registered_gpu=ver['gpu'], status=r['status'],
                                 registered_status=ref['status'], identical=array_hash(r) is not None and array_hash(r) == array_hash(ref),
                                 final_state_identical=r.get('final_state_sha256') == ref.get('final_state_sha256'))
    rep = jobs[-1]
    require('repeat_of' in rep, 'The last job is not the repeat')
    repeat = dict(job=rep['id'], of=rep['repeat_of'], statuses=[recs[rep['id']]['status'], recs[rep['repeat_of']]['status']],
                  identical=array_hash(recs[rep['id']]) is not None and array_hash(recs[rep['id']]) == array_hash(recs[rep['repeat_of']]))
    return dict(session=session, family=family, domain=domain, run_id=run.name, bundle_zip_sha256=info['zip_sha256'], gpu=gpu['name'],
                driver=gpu.get('driver'), registered_utc=registered.isoformat(), first_job_started_utc=recs[jobs[0]['id']]['started_utc'],
                jobs_completed_utc=done['finished_utc'], jobs=len(jobs), statuses=statuses, nonfinite_jobs=nonfinite, stages=len(stages),
                chronos2_gate=dict(status=gate['status'], clone_final_state_sha256=gate.get('clone_final_state_sha256')),
                design_sha256=R.DESIGN_SHA, inputs_manifest_sha256=R.INPUTS_SHA[domain], worlds_manifest_sha256=formal_sha,
                comparison_with_registered_sessions=compared, repeat=repeat)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True, choices=sorted(R.sessions()))
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--registered-utc', required=True)
    ap.add_argument('--dest', type=Path, default=EVIDENCE / 'run_copies')
    ap.add_argument('--record', type=Path)
    a = ap.parse_args(argv)
    record = a.record or EVIDENCE / 'sessions' / f'{a.session}_verification.json'
    require(not X.TEST_MODE, 'A session of the study is not verified in the test mode')
    require(not record.exists(), 'Verification record exists')
    utc(a.registered_utc)
    idx, data = VD.reassemble(a.export)
    run, n = VD.extract(data, idx, a.dest)
    out = verify(a.session, run, a.registered_utc)
    root = ROOT.resolve()
    out.update(status=STATUS, created_utc=datetime.now(timezone.utc).isoformat(), archive_sha256=idx['archive_sha256'],
               archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n,
               run_copy=str(run.relative_to(root)) if run.is_relative_to(root) else str(run), verifier_sha256=X.file_sha(Path(__file__)))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'comparison_with_registered_sessions'}, indent=1))
    print('identical to the registered sessions:', {k: v['identical'] for k, v in out['comparison_with_registered_sessions'].items()})


if __name__ == '__main__':
    main()
