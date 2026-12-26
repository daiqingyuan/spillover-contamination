"""Local verification of one exported session of the calculation without training of the language-model variants study
(E9; protocol/llm_variants_precheck_design_v01.json). Draft; frozen with that design.

--session S --export DIR [--dest DIR] [--record FILE]
The export is checked against its index and unpacked into --dest/<run id> (unpack of the pilot verifier); every job is then
checked against the frozen design, the runner, the pilot runner, the emulation module, the bundle manifest and the pinned
worlds:
  run         the bundle of the manifest; an allowed GPU; the job list of the frozen runner; every job of the list present,
              each run once; the run recorded that all jobs ended
  every job   SHA-256 of runner, design, pilot runner, emulation module and worlds manifest; not a test run; one GPU; the
              pinned model revision; the same released weights (initial state)
  gate        passed as in the pilot
  emulation   the learning rate of the family (SCALE times it in the comparison job); finite losses and gradient norms;
              learning rates lr * (96 - s) / 96; batches and seed of the world; status passed or nonfinite; a passed job
              ran 96 steps, left the parameters unchanged, has a displacement that is not zero and three different states
              (released weights, weights + displacement, weights + SCALE * displacement)
  evaluation  file and array hashes; token offsets and target starts of the world; the three unit losses recomputed from
              the token losses; for evaluation.npz and, where its losses are finite, evaluation_x10.npz
  repeat      <first emulation job>_again identical to the first run (states, step losses, gradient norms, both evaluations)
  comparison  the record of the job at SCALE times the learning rate recomputed from the two evaluation files
A run of the CPU test mode of the runner (tests and the rehearsal of this chain; not evidence) is checked by verify() with
bundle=None: the checks of the bundle, the GPU, the frozen files and the model revision are left out. main() has no test
mode. An interrupted session is started again from the beginning as a new run; only a run with all jobs is verified.
"""
from pathlib import Path
import argparse, json, math

import numpy as np

import run_llm_variants_precheck_v01 as X
import verify_llm_module_pilot_session_v01 as V

R, E = X.R, X.E
ROOT = R.ROOT
MANIFEST = ROOT / 'dist/llm_variants_precheck_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/llm_variants_precheck_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/llm_variants_v01/precheck'
RUNNER, DESIGN = 'scripts/run_llm_variants_precheck_v01.py', 'protocol/llm_variants_precheck_design_v01.json'
PILOT_RUNNER, EMULATION = 'scripts/run_llm_module_pilot_v01.py', 'scripts/llm_module_emulation_v01.py'
require = R.require


def run_prefix(session):
    return f'llm_variants_{session}_v01_'


def record_path(session, evidence=None):
    return Path(evidence or EVIDENCE) / 'sessions' / f'{session}_verification.json'


def load_scaled(folder, job_id, rep, c):
    path = folder / 'out/jobs' / job_id / X.SCALED_FILE
    c.ok(rep['evaluation_scaled']['file'] == X.SCALED_FILE and R.file_sha(path) == rep['evaluation_scaled']['sha256'], 'Scaled evaluation file differs from its report: ' + job_id)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k].copy() for k in z.files}
    c.ok({k: R.array_hash(v) for k, v in ev.items()} == rep['evaluation_scaled']['arrays']
         and rep['evaluation_scaled']['finite'] == bool(all(np.isfinite(v).all() for v in ev.values())), 'Scaled evaluation arrays differ from their report: ' + job_id)
    return ev


def close(a, b):
    return a is None and b is None or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))


def verify(session, folder, d, bundle=None, pin=None):
    """All checks of one unpacked run; returns the verification record (raises on the first failed check)."""
    c = V.Checks()
    folder, man, real = Path(folder), R.STATE['manifest'], bundle is not None
    require(real or R.TEST_MODE, 'Without a bundle manifest only a run of the test mode is checked')
    family = session[:-len(X.SUFFIX)]
    jobs = X.job_list(session, d, man)
    ids = [j['id'] for j in jobs]
    run = json.loads((folder / 'evidence/run.json').read_text())
    gpu = json.loads((folder / 'evidence/gpu.json').read_text())
    listed = json.loads((folder / 'evidence/job_list.json').read_text())
    completed = json.loads((folder / 'evidence/jobs_completed.json').read_text()) if (folder / 'evidence/jobs_completed.json').is_file() else None
    c.ok(listed == {session: jobs}, 'The job list of the run differs from the frozen runner')
    c.ok(sorted(p.name for p in (folder / 'out/jobs').iterdir()) == sorted(ids) and completed is not None and completed['count'] == len(ids) - 1 and completed['ended'] == 'all jobs',
         'The run does not hold every job of the list once, or did not record that all jobs ended')
    sha = {RUNNER: R.file_sha(X.__file__), DESIGN: R.file_sha(X.DESIGN), PILOT_RUNNER: R.file_sha(R.__file__), EMULATION: R.file_sha(E.__file__)}
    worlds_sha = R.file_sha(R.STATE['worlds_dir'] / 'manifest.json')
    if real:
        c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name and run['run_id'].startswith(run_prefix(session)),
             'The run did not use the bundle of the manifest, or is a run of another session')
        c.ok(gpu['name'] in R.ALLOWED_GPUS, 'The GPU is not an allowed model')
        c.ok(all(bundle['files'][k] == v for k, v in sha.items()) and sha[DESIGN] == X.DESIGN_SHA and bundle['worlds_manifest_sha256'] == pin['worlds_manifest_sha256'] == worlds_sha,
             'The bundle does not hold the frozen files and the pinned worlds')
    steps, lr = (R.STEPS if real else R.TEST_STEPS), d['families'][family]['learning_rate']
    reports, worlds, initial, nonfinite, scaled_nonfinite = {}, {}, set(), [], []
    for job in jobs:
        rep = reports[job['id']] = R.read_result(folder / 'out', job['id'])
        c.ok(rep['job'] == job and rep['session'] == session, 'Job record of another job: ' + job['id'])
        c.ok(rep['runner_sha256'] == sha[RUNNER] and rep['design_sha256'] == sha[DESIGN] and rep['pilot_runner_sha256'] == sha[PILOT_RUNNER] and rep['emulation_sha256'] == sha[EMULATION]
             and rep['rehearsal'] is False and rep['worlds_manifest_sha256'] == worlds_sha, 'Runner, design or worlds of a job differ: ' + job['id'])
        if real:
            c.ok(rep['design_frozen'] is True and rep['environment']['gpu'] == gpu['name'] and rep['test_mode'] is False and rep['device'] == 'cuda:0', 'GPU or mode of a job differs: ' + job['id'])
            c.ok(rep['model'] == dict(repo=d['families'][family]['repo'], revision=d['families'][family]['revision']), 'Model of a job differs: ' + job['id'])
        initial.add(rep['initial_state_sha256'])
        if job['kind'] == 'gate':
            g = rep['gate']
            c.ok(rep['status'] == 'passed' and rep['gate_passed'] is True and g['bitwise_repeat'] and g['parameters_changed'] and g['restored_state_sha256'] == rep['initial_state_sha256']
                 and g['differences']['batch_loss_relative'] <= R.GATE_LOSS_TOL and g['differences']['token_absolute'] <= R.GATE_TOKEN_TOL
                 and (not real or g['weight_files_sha256'] == d['families'][family]['weights']), 'The gate did not pass as designed')
            continue
        if job['world'] not in worlds:
            worlds[job['world']] = R.load_world(job['world'])
        meta, arrays = worlds[job['world']]
        c.ok(rep['world_arrays_sha256'] == meta['arrays_sha256'], 'World arrays of a job differ: ' + job['id'])
        if job['kind'] in ('emu', 'emu10'):
            c.ok(job['lr'] == (X.SCALE * lr if job['kind'] == 'emu10' else lr) and rep['status'] in ('passed', 'nonfinite'), f"Learning rate or status of {job['id']}")
            frag = R.policy_fragments(arrays, family, job['policy'])
            c.ok(rep['intended_batches'] == R.intended_batches(frag, arrays['schedule']) and rep['training_seed'] == meta['training_seed'], 'Batches or seed differ from the world: ' + job['id'])
            n = rep['steps_completed']
            c.ok(len(rep['losses']) == len(rep['grad_norms_before_clipping']) == len(rep['learning_rates']) == n
                 and all(math.isfinite(v) for v in rep['losses'] + rep['grad_norms_before_clipping'])
                 and rep['learning_rates'] == [job['lr'] * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(n)], 'Log of a job malformed: ' + job['id'])
            if rep['status'] == 'nonfinite':
                nonfinite.append(job['id'])
                c.ok('nonfinite' in rep, 'Nonfinite job malformed: ' + job['id'])
                continue
            c.ok(n == steps and rep['parameters_unchanged_by_emulation'] is True and rep['displacement_norm'] > 0 and rep['final_state_sha256'] != rep['initial_state_sha256'],
                 'Emulation incomplete, or without a displacement: ' + job['id'])
        else:
            c.ok(rep['status'] == 'passed', 'F evaluation did not pass: ' + job['id'])
        ev = V.load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation not finite: ' + job['id'])
        V.check_evaluation(ev, meta, arrays, family, job['id'], c)
        if job['kind'] == 'emu':
            c.ok(rep['displacement_scale'] == X.SCALE and len({rep['initial_state_sha256'], rep['final_state_sha256'], rep['scaled_state_sha256']}) == 3, 'Scaled state of a job malformed: ' + job['id'])
            scaled = load_scaled(folder, job['id'], rep, c)
            if rep['evaluation_scaled']['finite']:
                V.check_evaluation(scaled, meta, arrays, family, job['id'] + ' (scaled)', c)
            else:
                scaled_nonfinite.append(job['id'])
    c.ok(len(initial) == 1, 'The jobs did not start from the same weights')
    repeats, comparison = {}, None
    for job in jobs:
        rep = reports[job['id']]
        if job.get('same_as') is not None:
            first = reports[job['same_as']]
            same = first['status'] == rep['status'] and first['losses'] == rep['losses'] and first['grad_norms_before_clipping'] == rep['grad_norms_before_clipping']
            if rep['status'] == 'passed':
                same = (same and rep.get('repeat') == dict(of=job['same_as'], identical=True) and first['final_state_sha256'] == rep['final_state_sha256']
                        and first['evaluation']['arrays'] == rep['evaluation']['arrays'] and first['scaled_state_sha256'] == rep['scaled_state_sha256']
                        and first['evaluation_scaled']['arrays'] == rep['evaluation_scaled']['arrays'])
            c.ok(same, 'The repeat within the run differs from the first run')
            repeats = dict(job=job['id'], of=job['same_as'], identical=True)
        if job['kind'] == 'emu10' and rep['status'] == 'passed':
            with np.load(folder / 'out/jobs' / job['id'] / 'evaluation.npz', allow_pickle=False) as z:
                again = X.scaled_comparison(folder / 'out', job['scaled_job'], z['loss_target'], rep['displacement_norm'])
            comparison = rep['scaled_comparison']
            c.ok((again is None) == (comparison is None) and (again is None or (again['of'] == comparison['of'] and all(close(again[k], comparison[k]) for k in again if k != 'of'))),
                 'The comparison at ten times the learning rate differs from its recomputation')
    seconds = [v['emulation_seconds'] for v in reports.values() if 'emulation_seconds' in v]
    return dict(session=session, family=family, run_id=run['run_id'], status='passed', checks=c.n, complete=True, test_mode=not real, jobs=len(ids), nonfinite_jobs=nonfinite,
                scaled_nonfinite_jobs=scaled_nonfinite, repeat=repeats, scaled_comparison=comparison, gpu=gpu['name'], initial_state_sha256=next(iter(initial)),
                bundle_zip_sha256=bundle['zip_sha256'] if real else None, runner_sha256=sha[RUNNER], design_sha256=sha[DESIGN], worlds_manifest_sha256=worlds_sha,
                emulation_seconds_median=float(np.median(seconds)) if seconds else None, peak_cuda_allocated_bytes_max=max((v.get('peak_cuda_allocated_bytes') or 0) for v in reports.values()),
                result_sha256={k: R.file_sha(folder / 'out/jobs' / k / 'result.json') for k in ids}, verifier_sha256=R.file_sha(__file__))


def verified_runs(d, evidence=None, copies=None):
    """{family: folder with jobs/ of its verified run}: the verification records of the three sessions, which must be passed
    records of the frozen design and of this verifier, with every job record unchanged."""
    evidence, copies = Path(evidence or EVIDENCE), Path(copies or EVIDENCE / 'run_copies')
    out = {}
    for family in d['families']:
        path = record_path(family + X.SUFFIX, evidence)
        require(path.is_file(), 'No verification record of ' + family + X.SUFFIX)
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed' and rec['complete'] is True and rec['test_mode'] is False and rec['design_sha256'] == X.DESIGN_SHA and rec['verifier_sha256'] == R.file_sha(__file__),
                'A record is not a passed record of the frozen design and verifier: ' + family)
        folder = copies / rec['run_id'] / 'out'
        require(all(R.file_sha(folder / 'jobs' / k / 'result.json') == v for k, v in rec['result_sha256'].items()), 'A job record differs from its verification record: ' + family)
        out[family] = folder
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--export', required=True)
    ap.add_argument('--dest', default=str(EVIDENCE / 'run_copies'))
    ap.add_argument('--record')
    a = ap.parse_args(argv)
    require(not R.TEST_MODE and not R.REHEARSAL, 'The verifier has no test mode')
    record = Path(a.record) if a.record else record_path(a.session)
    require(not record.exists(), 'The verification record exists')
    d = X.design()
    X.open_worlds(d)
    require(a.session in X.sessions(d), 'Unknown session')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['files'][RUNNER] == R.file_sha(X.__file__) and fr['files']['scripts/verify_llm_variants_precheck_session_v01.py'] == R.file_sha(__file__),
            'Design, runner or verifier differ from the freeze record')
    bundle = json.loads(MANIFEST.read_text())
    require(bundle['design_sha256'] == X.DESIGN_SHA, 'The bundle manifest is not the one of the frozen design')
    pin = json.loads(X.PIN.read_text())
    folder, index = V.unpack(a.export, a.dest)
    rec = verify(a.session, folder, d, bundle, pin)
    rec.update(export=dict(archive_sha256=index['archive_sha256'], parts=len(index['parts'])), created_utc=R.now())
    record.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(record, rec)
    print(json.dumps({k: rec[k] for k in ('session', 'run_id', 'status', 'checks', 'jobs', 'nonfinite_jobs', 'scaled_nonfinite_jobs', 'repeat', 'scaled_comparison', 'gpu',
                                          'emulation_seconds_median', 'peak_cuda_allocated_bytes_max')}, indent=1))


if __name__ == '__main__':
    main()
