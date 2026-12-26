# E4 copy of scripts/verify_llm_module_formal_session_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/verify_llm_module_formal_session_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Local verification of one exported run of the formal language-model module (an emulation or a training session, or the
continuation of an interrupted one). Draft; frozen with the formal design.

--session S [--part K] --export DIR --dest DIR --record FILE
The export is checked against its index and unpacked into --dest/<run id> (unpack of the pilot verifier); every job is then
checked against the frozen formal design, the runners, the emulation module, the bundle manifest of the kind of session and
the pinned formal worlds:
  run        bundle of the manifest; an allowed GPU; the job list of the frozen runner (with the continuation arguments that
             the job records carry); the job folders are a first part of that list, each job run once
  every job  SHA-256 of runner, design, pilot runner, emulation module and worlds manifest; not a test run; one GPU; the
             pinned model revision; the same released weights (initial state)
  gate       passed as in the pilot
  work jobs  (emu or train) the learning rate of the design for the family; 96 steps; finite losses and gradient norms;
             learning rates lr * (96 - s) / 96; batches and seed of the world; the state differs from the released weights;
             status passed or nonfinite; an emulation job states that the parameters were unchanged by the emulation
  evaluation file and array hashes; token offsets and target starts of the world; the three unit losses recomputed
  repeats    <first>_again identical to the first run of this run; in part b the job of part a identical to part a when
             the two sessions used the same GPU model, otherwise reported
  continuation  every earlier part of the session is verified and incomplete, started from the same released weights and
             used the same GPU model; --resume-after is the resume point of the part before; a resumed first job is
             identical to the first run of that job in an earlier part
A run that ended before its last job is recorded as incomplete with its resume point (the last completed job of the job
list of the session; for a continuation that completed none of them, its own --resume-after); a continuation covers the rest.
sessions_jobs() gives, for a session, every job of its job list once, from the verified parts.
"""
from pathlib import Path
import argparse, json, math

import numpy as np

import run_llm_module_strength_v01 as X
import run_llm_module_pilot_v01 as R
import verify_llm_module_pilot_session_v01 as V

ROOT = R.ROOT
MANIFESTS = dict(emu=ROOT / 'dist/llm_strength_emulation_bundle_manifest_v01.json', train=ROOT / 'dist/llm_strength_training_bundle_manifest_v01.json')
FREEZE_RECORD = ROOT / 'protocol/llm_module_strength_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/llm_strength_v01'
RUNNER, DESIGN = 'scripts/run_llm_module_strength_v01.py', 'protocol/llm_module_strength_design_v01.json'
PILOT_RUNNER, EMULATION = 'scripts/run_llm_module_pilot_v01.py', 'scripts/llm_module_emulation_v01.py'
require = R.require


def run_name(session, part=None):
    return session if part is None else f'{session}_r{part}'


def record_path(session, part=None, evidence=None):
    return Path(evidence or EVIDENCE) / 'sessions' / f'{run_name(session, part)}_verification.json'


def same_job(a, b):
    """Two records of the same computation: final state, step losses, gradient norms and evaluation arrays."""
    return bool(a['status'] == b['status'] == 'passed' and a['final_state_sha256'] == b['final_state_sha256'] and a['losses'] == b['losses']
                and a['grad_norms_before_clipping'] == b['grad_norms_before_clipping'] and a['evaluation']['arrays'] == b['evaluation']['arrays'])


def earlier_job(record, copies, job_id):
    """The job record of an earlier verified run, which must be the verified file."""
    path = Path(copies) / record['run_id'] / 'out/jobs' / job_id / 'result.json'
    require(job_id in record['result_sha256'] and R.file_sha(path) == record['result_sha256'][job_id], 'A job record of an earlier run is missing or differs from its verification record: ' + job_id)
    return json.loads(path.read_text())


def part_records(session, evidence, before=None):
    """The verification records of the parts of a session in order (the session, then its continuations 1, 2, ...): the parts
    before `before`, which must all exist, or every part that has a record."""
    out, k = [], None
    while before is None or k is None or k < before:
        path = record_path(session, k, evidence)
        if not path.is_file():
            require(before is None, f'No verification record of {run_name(session, k)}')
            break
        out.append(json.loads(path.read_text()))
        k = 1 if k is None else k + 1
    return out


def verify(session, part, folder, d, bundle, pin, evidence=None, copies=None):
    """All checks of one unpacked run; returns the verification record (raises on the first failed check)."""
    c = V.Checks()
    evidence, copies = Path(evidence or EVIDENCE), Path(copies or EVIDENCE / 'run_copies')
    man = R.STATE['manifest']
    family, kind, half = session.rsplit('_', 2)
    name = run_name(session, part)
    run = json.loads((folder / 'evidence/run.json').read_text())
    gpu = json.loads((folder / 'evidence/gpu.json').read_text())
    listed = json.loads((folder / 'evidence/job_list.json').read_text())
    c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name and run['run_id'].startswith(f'llm_strength_{name}_v01_'),
         'The run did not use the bundle of the manifest, or is a run of another session')
    c.ok(gpu['name'] in R.ALLOWED_GPUS and bundle['mode'] == kind, 'The GPU is not an allowed model, or the bundle is of the other kind of session')
    sha = {k: bundle['files'][k] for k in (RUNNER, DESIGN, PILOT_RUNNER, EMULATION)}
    c.ok(sha[RUNNER] == R.file_sha(X.__file__) and sha[DESIGN] == R.file_sha(X.DESIGN) == X.DESIGN_SHA and sha[PILOT_RUNNER] == R.file_sha(R.__file__)
         and sha[EMULATION] == R.file_sha(X.E.__file__) and bundle['worlds_manifest_sha256'] == pin['worlds_manifest_sha256'], 'The bundle does not hold the frozen files and the pinned worlds')
    present = sorted(p.name for p in (folder / 'out/jobs').iterdir())
    c.ok(len(present) >= 1 and list(listed) == [session], 'The run has no job, or lists another session')
    gate = R.read_result(folder / 'out', listed[session][0]['id'])
    resume_after = gate['resume_after']
    c.ok(gate['part'] == part and (resume_after is None) == (part is None), 'The part of the run differs from the part asked for')
    jobs = X.job_list(session, d, man, resume_after, part)
    c.ok(listed[session] == jobs, 'The job list of the run differs from the frozen runner')
    ids = [j['id'] for j in jobs]
    c.ok(present == sorted(ids[:len(present)]), 'The job folders are not a first part of the job list')
    done = ids[:len(present)]
    complete = len(done) == len(ids)
    completed = json.loads((folder / 'evidence/jobs_completed.json').read_text()) if (folder / 'evidence/jobs_completed.json').is_file() else None
    c.ok(not complete or (completed is not None and completed['count'] == len(ids) - 1 and completed['ended'] == 'all jobs'), 'The run holds all jobs but did not record their completion')
    reports, worlds, initial, nonfinite = {}, {}, set(), []
    for job in jobs[:len(done)]:
        rep = R.read_result(folder / 'out', job['id'])
        if job['id'] == done[-1] and not complete and (rep is None or rep['status'] in ('running', 'failed')):
            continue                                           # the job at which an interrupted run stopped; the continuation runs it
        reports[job['id']] = rep
        c.ok(rep['job'] == job and rep['session'] == session and rep['part'] == part and rep['resume_after'] == resume_after, 'Job record of another job or part: ' + job['id'])
        c.ok(rep['runner_sha256'] == sha[RUNNER] and rep['design_sha256'] == sha[DESIGN] and rep['pilot_runner_sha256'] == sha[PILOT_RUNNER] and rep['emulation_sha256'] == sha[EMULATION]
             and rep['design_frozen'] is True and rep['rehearsal'] is False and rep['formal_rehearsal'] is False and rep['worlds_manifest_sha256'] == pin['worlds_manifest_sha256'], 'Runner, design or worlds of a job differ: ' + job['id'])
        c.ok(rep['environment']['gpu'] == gpu['name'] and rep['test_mode'] is False and rep['device'] == 'cuda:0', 'GPU or mode of a job differs: ' + job['id'])
        c.ok(rep['model'] == dict(repo=d['families'][family]['repo'], revision=d['families'][family]['revision']), 'Model of a job differs: ' + job['id'])
        initial.add(rep['initial_state_sha256'])
        if job['kind'] == 'gate':
            g = rep['gate']
            c.ok(rep['status'] == 'passed' and rep['gate_passed'] is True and g['bitwise_repeat'] and g['parameters_changed'] and g['restored_state_sha256'] == rep['initial_state_sha256']
                 and g['differences']['batch_loss_relative'] <= R.GATE_LOSS_TOL and g['differences']['token_absolute'] <= R.GATE_TOKEN_TOL
                 and g['weight_files_sha256'] == d['families'][family]['weights'], 'The gate did not pass as designed')
            continue
        if job['world'] not in worlds:
            worlds[job['world']] = R.load_world(job['world'])
        meta, arrays = worlds[job['world']]
        c.ok(rep['world_arrays_sha256'] == meta['arrays_sha256'], 'World arrays of a job differ: ' + job['id'])
        if job['kind'] in X.KINDS:
            c.ok(job['kind'] == kind and job['lr'] == d['families'][family]['learning_rate'] and rep['status'] in ('passed', 'nonfinite'), f"Kind, learning rate or status of {job['id']}")
            frag = R.policy_fragments(arrays, family, job['policy'])
            c.ok(rep['intended_batches'] == R.intended_batches(frag, arrays['schedule']) and rep['training_seed'] == meta['training_seed'], 'Batches or seed differ from the world: ' + job['id'])
            n = rep['steps_completed']
            c.ok(len(rep['losses']) == len(rep['grad_norms_before_clipping']) == len(rep['learning_rates']) == n
                 and all(math.isfinite(v) for v in rep['losses'] + rep['grad_norms_before_clipping'])
                 and rep['learning_rates'] == [job['lr'] * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(n)], 'Log of a job malformed: ' + job['id'])
            if rep['status'] == 'nonfinite':
                nonfinite.append(job['id'])
                c.ok('nonfinite' in rep and 'evaluation' not in rep or rep['nonfinite']['stage'] == 'evaluation', 'Nonfinite job malformed: ' + job['id'])
                continue
            steps = R.TEST_STEPS if R.TEST_MODE else R.STEPS          # the test mode of the runner runs a few steps (tests of this script only)
            c.ok(n == steps and rep['final_state_sha256'] != rep['initial_state_sha256'], 'Job incomplete or without effect: ' + job['id'])
            c.ok(kind != 'emu' or (rep['parameters_unchanged_by_emulation'] is True and rep['displacement_norm'] > 0), 'Emulation record malformed: ' + job['id'])
        else:
            c.ok(rep['status'] == 'passed', 'F evaluation did not pass: ' + job['id'])
        ev = V.load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation not finite: ' + job['id'])
        V.check_evaluation(ev, meta, arrays, family, job['id'], c)
    c.ok(len(initial) == 1, 'The jobs did not start from the same weights')
    earlier = []
    if part is not None:
        earlier = part_records(session, evidence, before=part)
        c.ok(all(r['status'] == 'passed' and r['complete'] is False and r['initial_state_sha256'] == next(iter(initial)) for r in earlier) and earlier[-1]['resume_point'] == resume_after,
             'The run does not continue the verified interrupted parts of the session')
        c.ok(all(r['gpu'] == gpu['name'] for r in earlier), 'The run does not continue the verified interrupted part on the same GPU model')
    repeats = {}
    for job in jobs:
        rep = reports.get(job['id'])
        if rep is None:
            continue
        if job.get('same_as') is not None:
            first = reports[job['same_as']]
            c.ok(first['status'] == rep['status'] and first['losses'] == rep['losses'] and (rep['status'] != 'passed' or (rep.get('repeat') == dict(of=job['same_as'], identical=True)
                 and same_job(first, rep))), 'The repeat within the run differs from the first run')
            repeats['within_run'] = dict(job=job['id'], of=job['same_as'], identical=True)
        if 'resumed_job' in job:
            holder = next((r for r in earlier if job['resumed_job'] in r['result_sha256']), None)
            c.ok(holder is not None, 'No earlier part of the session holds the first run of the resumed job')
            c.ok(same_job(earlier_job(holder, copies, job['resumed_job']), rep), 'The resumed first job differs from the interrupted part')
            repeats['resumed'] = dict(job=job['id'], of=job['resumed_job'], run_id=holder['run_id'], identical=True)
        if 'as_job' in job:
            other = next((r for r in part_records(job['as_in_session'], evidence) if r['status'] == 'passed' and job['as_job'] in r['result_sha256']), None)
            c.ok(other is not None, 'Part a is not verified, or does not hold the job that part b repeats')
            identical = same_job(earlier_job(other, copies, job['as_job']), rep)
            same_gpu = other['gpu'] == gpu['name']
            c.ok(identical or not same_gpu, 'The job of part a differs in part b although both sessions used the same GPU model')
            repeats['across_sessions'] = dict(job=job['id'], of=job['as_job'], session=job['as_in_session'], run_id=other['run_id'], same_gpu_model=same_gpu, identical=identical)
    finished = [i for i in done if i in reports]
    base = {j['id'] for j in X.base_jobs(session, d, man)}
    base_finished = [i for i in finished if i in base]
    seconds = [v[k] for v in reports.values() for k in ('train_seconds', 'emulation_seconds') if k in v]
    return dict(session=session, part=part, run=name, family=family, kind=kind, half=half, run_id=run['run_id'], status='passed', checks=c.n, complete=complete and len(finished) == len(ids),
                resume_after=resume_after, jobs_expected=len(ids), jobs_finished=len(finished), last_completed_job=finished[-1] if finished else None,
                resume_point=base_finished[-1] if base_finished else resume_after, nonfinite_jobs=nonfinite, repeats=repeats,
                gpu=gpu['name'], initial_state_sha256=next(iter(initial)), bundle_zip_sha256=bundle['zip_sha256'], runner_sha256=sha[RUNNER], design_sha256=sha[DESIGN],
                worlds_manifest_sha256=pin['worlds_manifest_sha256'], work_seconds_median=float(np.median(seconds)) if seconds else None,
                peak_cuda_allocated_bytes_max=max((v.get('peak_cuda_allocated_bytes') or 0) for v in reports.values()),
                result_sha256={k: R.file_sha(folder / 'out/jobs' / k / 'result.json') for k in finished}, verifier_sha256=R.file_sha(__file__))


def session_jobs(session, d, man, evidence=None, copies=None):
    """{job id: (folder of the run, job record)} for every job of the job list of the session, each from the verified part that
    finished it; the parts must be passed records that continue one another and cover the list. Repeats of continuations are left out."""
    evidence, copies = Path(evidence or EVIDENCE), Path(copies or EVIDENCE / 'run_copies')
    wanted = [j['id'] for j in X.job_list(session, d, man)]
    out, part, records = {}, None, []
    while True:
        path = record_path(session, part, evidence)
        require(path.is_file(), f'No verification record of {run_name(session, part)}')
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed' and rec['design_sha256'] == X.DESIGN_SHA and rec['verifier_sha256'] == R.file_sha(__file__), 'A record is not a passed record of the frozen design and verifier')
        records.append(rec)
        for job_id in rec['result_sha256']:
            if job_id in wanted and job_id not in out:
                out[job_id] = (copies / rec['run_id'], earlier_job(rec, copies, job_id))
        if rec['complete']:
            break
        part = 1 if part is None else part + 1
    require(sorted(out) == sorted(wanted), 'The verified parts do not cover the job list of the session')
    return out, records


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--part', type=int)
    ap.add_argument('--export', required=True)
    ap.add_argument('--dest', default=str(EVIDENCE / 'run_copies'))
    ap.add_argument('--record')
    a = ap.parse_args(argv)
    require(not R.TEST_MODE and not R.REHEARSAL and not X.REHEARSAL, 'The verifier has no test mode and verifies no rehearsal')
    record = Path(a.record) if a.record else record_path(a.session, a.part)
    require(not record.exists(), 'The verification record exists')
    d = X.design()
    X.open_worlds(d)
    require(a.session in X.sessions(d), 'Unknown session')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['runner_sha256'] == R.file_sha(X.__file__) and fr['verifier_sha256'] == R.file_sha(__file__),
            'Design, runner or verifier differ from the freeze record')
    kind = a.session.rsplit('_', 2)[1]
    bundle = json.loads(MANIFESTS[kind].read_text())
    require(bundle['design_sha256'] == X.DESIGN_SHA, 'The bundle manifest is not the one of the frozen formal design')
    pin = json.loads((ROOT / d['worlds']['pin']).read_text())
    folder, index = V.unpack(a.export, a.dest)
    rec = verify(a.session, a.part, folder, d, bundle, pin)
    rec.update(export=dict(archive_sha256=index['archive_sha256'], parts=len(index['parts'])), created_utc=R.now())
    record.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(record, rec)
    print(json.dumps({k: rec[k] for k in ('run', 'status', 'checks', 'complete', 'jobs_finished', 'jobs_expected', 'last_completed_job', 'nonfinite_jobs', 'repeats')}, indent=1))


if __name__ == '__main__':
    main()
