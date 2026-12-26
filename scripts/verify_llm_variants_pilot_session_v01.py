"""Local verification of one exported session of the pilot with training of the language-model variants study (E9;
protocol/llm_variants_pilot_design_v01.json). Draft; frozen with that design.

--session S --export DIR [--dest DIR] [--record FILE]
The export is checked against its index and unpacked into --dest/<run id> (unpack of the verifier of the pilot of the
module); every job is then checked against the frozen design, the runner, the pilot runner of the module, the answers
module, the token-piece table, the bundle manifest and the pinned worlds:
  run             the bundle of the manifest; an allowed GPU; the job list of the frozen runner; every job of the list present,
                  each run once; the run recorded that all jobs ended
  every job       SHA-256 of runner, design, pilot runner, answers module and worlds manifest; not a test run; one GPU; the
                  pinned model revision; the same released weights (initial state), which are those of the calculation
                  without training
  gate            passed as in the pilot of the module
  training        the learning rate of the grid; finite losses and gradient norms; learning rates lr * (96 - s) / 96;
                  batches and seed of the world; status passed or nonfinite; a passed job ran 96 steps and changed the state
  evaluation      file and array hashes; token offsets and target starts of the world; the three unit losses recomputed from
                  the token losses
  teacher forced  file and array hashes; one token id per predicted token; offsets and target starts of the evaluation
  generation      file and array hashes; the contexts are the tokens before the targets; replaying the stop rule on the
                  generated tokens stops every unit exactly where the job stopped it and for the recorded reason; the counts
                  of the record; the agreement with the teacher-forced pass recomputed. The number of generation steps with
                  a non-finite logit is recorded without a requirement
  repeat          <first training job>_again identical to the first run (state, step losses, gradient norms, the three
                  evaluations)
Recorded without a requirement: the token losses of the released weights against those of the same world in the verified
run of the calculation without training (identical or not, largest difference, the two GPU models).
A run of the CPU test mode of the runner (tests and the rehearsal of this chain; not evidence) is checked by verify() with
bundle=None: the checks of the bundle, the GPU, the frozen files and the model revision are left out. main() has no test
mode. An interrupted session is started again from the beginning as a new run; only a run with all jobs is verified, and
the first run with all jobs is the one that is used.
"""
from pathlib import Path
import argparse, json, math, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_pilot_v01 as X
import verify_llm_module_pilot_session_v01 as V

R, A = X.R, X.A
ROOT = R.ROOT
MANIFEST = ROOT / 'dist/llm_variants_pilot_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/llm_variants_pilot_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/llm_variants_v01/pilot'
RUNNER, DESIGN = 'scripts/run_llm_variants_pilot_v01.py', 'protocol/llm_variants_pilot_design_v01.json'
PILOT_RUNNER, ANSWERS, VERIFIER = 'scripts/run_llm_module_pilot_v01.py', 'scripts/llm_variants_answers_v01.py', 'scripts/verify_llm_variants_pilot_session_v01.py'
require = R.require


def run_prefix(session):
    return f'llm_{session}_v01_'


def record_path(session, evidence=None):
    return Path(evidence or EVIDENCE) / 'sessions' / f'{session}_verification.json'


def load_named(folder, job_id, rep, key, c):
    spec = rep[key]
    path = folder / 'out/jobs' / job_id / X.FILES[key]
    c.ok(spec['file'] == X.FILES[key] and R.file_sha(path) == spec['sha256'], f'File of {key} differs from its report: {job_id}')
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    c.ok({k: R.array_hash(v) for k, v in arrays.items()} == spec['arrays'], f'Arrays of {key} differ from their report: {job_id}')
    return arrays


def check_generation(gen, rep, units, starts, top, token_offsets, cell, pieces, eos, limit, job_id, c):
    """The arrays of generation.npz against the world, the stop rule and the job record."""
    off, ids, reason = gen['gen_offsets'], gen['gen_ids'], gen['stop_reason']
    c.ok(off.shape == (R.UNITS + 1,) and off[0] == 0 and (np.diff(off) >= 1).all() and len(ids) == off[-1] and ids.dtype == np.int32 and (ids >= 0).all()
         and reason.shape == (R.UNITS,) and np.isin(reason, range(len(A.REASONS))).all() and np.array_equal(gen['context_tokens'], starts), 'Generation arrays malformed: ' + job_id)
    stops = [A.replay(cell, pieces, ids[off[i]:off[i + 1]], eos, limit) for i in range(R.UNITS)]
    c.ok(all(stops[i] == (int(off[i + 1] - off[i]), A.REASONS[int(reason[i])]) for i in range(R.UNITS)), 'A generation did not stop where the stop rule stops it: ' + job_id)
    g, new = rep['generation'], np.diff(off)
    c.ok(g['limit'] == limit and g['new_tokens'] == int(new.sum()) and g['new_tokens_max'] == int(new.max()) and g['nonfinite_steps'] >= 0
         and g['stop_reasons'] == {r: int((reason == k).sum()) for k, r in enumerate(A.REASONS)}, 'Counts of the generation differ from its record: ' + job_id)
    c.ok(g['agreement_with_teacher_forced'] == X.agreement(units, starts, top, token_offsets, gen), 'The agreement with the teacher-forced pass differs from its recomputation: ' + job_id)


def compare_released(folder, family, worlds, precheck_out, precheck_gpu, gpu):
    """The token losses of the released weights in this run and in the verified run of the calculation without training."""
    out = {}
    for w in worlds:
        with np.load(folder / 'out/jobs' / f'f_eval_{family}_{w}' / 'evaluation.npz', allow_pickle=False) as z:
            mine = z['token_nll'].copy()
        with np.load(Path(precheck_out) / 'jobs' / f'f_eval_{family}_{w}' / 'evaluation.npz', allow_pickle=False) as z:
            other = z['token_nll'].copy()
        same_shape = mine.shape == other.shape
        out[w] = dict(identical=bool(same_shape and np.array_equal(mine, other)), max_abs_difference=float(np.max(np.abs(mine.astype(np.float64) - other))) if same_shape else None)
    return dict(worlds=out, gpu=gpu, gpu_of_the_calculation_without_training=precheck_gpu, same_gpu_model=gpu == precheck_gpu,
                identical_in_every_world=bool(all(v['identical'] for v in out.values())))


def verify(session, folder, d, bundle=None, pieces_dir=None):
    """All checks of one unpacked run; returns the verification record (raises on the first failed check)."""
    c = V.Checks()
    folder, man, real = Path(folder), R.STATE['manifest'], bundle is not None
    require(real or R.TEST_MODE, 'Without a bundle manifest only a run of the test mode is checked')
    family, cell = X.parts(session)
    jobs = X.job_list(session, d, man)
    ids = [j['id'] for j in jobs]
    run = json.loads((folder / 'evidence/run.json').read_text())
    gpu = json.loads((folder / 'evidence/gpu.json').read_text())
    listed = json.loads((folder / 'evidence/job_list.json').read_text())
    completed = json.loads((folder / 'evidence/jobs_completed.json').read_text()) if (folder / 'evidence/jobs_completed.json').is_file() else None
    c.ok(listed == {session: jobs}, 'The job list of the run differs from the frozen runner')
    c.ok(sorted(p.name for p in (folder / 'out/jobs').iterdir()) == sorted(ids) and completed is not None and completed['count'] == len(ids) - 1 and completed['ended'] == 'all jobs',
         'The run does not hold every job of the list once, or did not record that all jobs ended')
    sha = {RUNNER: R.file_sha(X.__file__), DESIGN: R.file_sha(X.DESIGN), PILOT_RUNNER: R.file_sha(R.__file__), ANSWERS: R.file_sha(A.__file__)}
    worlds_sha = R.file_sha(R.STATE['worlds_dir'] / 'manifest.json')
    pieces, eos, pieces_sha = X.open_pieces(d, family, pieces_dir)
    if real:
        table = f"{d['generation']['pieces']['folder']}/{d['generation']['pieces']['files'][family]['file']}"
        c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name and run['run_id'].startswith(run_prefix(session)),
             'The run did not use the bundle of the manifest, or is a run of another session')
        c.ok(gpu['name'] in R.ALLOWED_GPUS, 'The GPU is not an allowed model')
        c.ok(all(bundle['files'][k] == v for k, v in sha.items()) and sha[DESIGN] == X.DESIGN_SHA and bundle['files'][table] == pieces_sha
             and bundle['worlds_manifest_sha256'] == d['worlds']['manifest_sha256'] == worlds_sha, 'The bundle does not hold the frozen files, the pinned table and the pinned worlds')
    steps, limit, rates = (R.STEPS if real else R.TEST_STEPS), X.limit_of(d, cell), d['learning_rates'][family]
    reports, worlds, initial, nonfinite = {}, {}, set(), []
    totals = dict(positions=0, different=0, new_tokens=0, nonfinite_steps=0, stop_reasons={r: 0 for r in A.REASONS})
    for job in jobs:
        rep = reports[job['id']] = R.read_result(folder / 'out', job['id'])
        c.ok(rep['job'] == job and rep['session'] == session, 'Job record of another job: ' + job['id'])
        c.ok(rep['runner_sha256'] == sha[RUNNER] and rep['design_sha256'] == sha[DESIGN] and rep['pilot_runner_sha256'] == sha[PILOT_RUNNER] and rep['answers_sha256'] == sha[ANSWERS]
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
            meta, arrays = R.load_world(job['world'])
            worlds[job['world']] = (meta, arrays, R.sequences(arrays, family, 'unit'))
        meta, arrays, units = worlds[job['world']]
        c.ok(rep['world_arrays_sha256'] == meta['arrays_sha256'] and meta['cell'] == cell and rep['pieces_sha256'] == pieces_sha and rep['eos_token_ids'] == sorted(eos),
             'World, token-piece table or end-of-sequence ids of a job differ: ' + job['id'])
        if job['kind'] == 'train':
            c.ok(job['lr'] == rates[job['lr_index']] and rep['status'] in ('passed', 'nonfinite'), f"Learning rate or status of {job['id']}")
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
            c.ok(n == steps and rep['final_state_sha256'] != rep['initial_state_sha256'], 'Training incomplete, or the state did not change: ' + job['id'])
        else:
            c.ok(rep['status'] == 'passed' and rep['final_state_sha256'] == rep['initial_state_sha256'], 'F evaluation did not pass: ' + job['id'])
        ev = V.load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation not finite: ' + job['id'])
        V.check_evaluation(ev, meta, arrays, family, job['id'], c)
        forced = load_named(folder, job['id'], rep, 'teacher_forced', c)
        top = forced['token_argmax']
        c.ok(top.dtype == np.int32 and top.shape == ev['token_nll'].shape and (top >= 0).all() and np.array_equal(forced['token_offsets'], ev['token_offsets'])
             and np.array_equal(forced['target_start'], ev['target_start']), 'Teacher-forced arrays malformed: ' + job['id'])
        gen = load_named(folder, job['id'], rep, 'generation', c)
        check_generation(gen, rep, units, ev['target_start'], top, ev['token_offsets'], cell, pieces, eos, limit, job['id'], c)
        g = rep['generation']
        for k in ('positions', 'different'):
            totals[k] += g['agreement_with_teacher_forced'][k]
        totals['new_tokens'] += g['new_tokens']
        totals['nonfinite_steps'] += g['nonfinite_steps']
        for r in A.REASONS:
            totals['stop_reasons'][r] += g['stop_reasons'][r]
    c.ok(len(initial) == 1, 'The jobs did not start from the same weights')
    if real:
        c.ok(next(iter(initial)) == d['released_weights']['state_sha256'][family], 'The released weights are not those of the calculation without training')
    repeat = None
    for job in jobs:
        if job.get('same_as') is None:
            continue
        first, rep = reports[job['same_as']], reports[job['id']]
        same = first['status'] == rep['status'] and first['losses'] == rep['losses'] and first['grad_norms_before_clipping'] == rep['grad_norms_before_clipping']
        if rep['status'] == 'passed':
            same = same and rep.get('repeat') == dict(of=job['same_as'], identical=True) and X.same_run(first, rep)
        c.ok(same, 'The repeat within the run differs from the first run')
        repeat = dict(job=job['id'], of=job['same_as'], identical=True, status=rep['status'])
    median = lambda key: (lambda v: float(np.median(v)) if v else None)([r[key] for r in reports.values() if key in r])
    return dict(session=session, family=family, cell=cell, run_id=run['run_id'], status='passed', checks=c.n, complete=True, test_mode=not real, jobs=len(ids), nonfinite_jobs=nonfinite,
                repeat=repeat, gpu=gpu['name'], initial_state_sha256=next(iter(initial)), bundle_zip_sha256=bundle['zip_sha256'] if real else None, runner_sha256=sha[RUNNER],
                design_sha256=sha[DESIGN], worlds_manifest_sha256=worlds_sha, pieces_sha256=pieces_sha, generation=dict(totals, limit=limit),
                train_seconds_median=median('train_seconds'), generation_seconds_median=median('generation_seconds'), elapsed_seconds_total=float(sum(r['elapsed_seconds'] for r in reports.values())),
                peak_cuda_allocated_bytes_max=max((v.get('peak_cuda_allocated_bytes') or 0) for v in reports.values()),
                result_sha256={k: R.file_sha(folder / 'out/jobs' / k / 'result.json') for k in ids}, verifier_sha256=R.file_sha(__file__))


def verified_runs(d, evidence=None, copies=None):
    """{session: folder with jobs/ of its verified run} for the six sessions: the verification records, which must be passed
    records of the frozen design and of this verifier, with every job record unchanged."""
    evidence, copies = Path(evidence or EVIDENCE), Path(copies or EVIDENCE / 'run_copies')
    out = {}
    for session in X.sessions(d):
        path = record_path(session, evidence)
        require(path.is_file(), 'No verification record of ' + session)
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed' and rec['complete'] is True and rec['test_mode'] is False and rec['design_sha256'] == X.DESIGN_SHA and rec['verifier_sha256'] == R.file_sha(__file__),
                'A record is not a passed record of the frozen design and verifier: ' + session)
        folder = copies / rec['run_id'] / 'out'
        require(all(R.file_sha(folder / 'jobs' / k / 'result.json') == v for k, v in rec['result_sha256'].items()), 'A job record differs from its verification record: ' + session)
        out[session] = folder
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
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['files'][RUNNER] == R.file_sha(X.__file__) and fr['files'][VERIFIER] == R.file_sha(__file__),
            'Design, runner or verifier differ from the freeze record')
    bundle = json.loads(MANIFEST.read_text())
    require(bundle['design_sha256'] == X.DESIGN_SHA, 'The bundle manifest is not the one of the frozen design')
    import run_llm_variants_precheck_v01 as PX
    import verify_llm_variants_precheck_session_v01 as PY
    family, cell = X.parts(a.session)
    before = PY.verified_runs(PX.design())[family]
    before_gpu = json.loads(PY.record_path(family + PX.SUFFIX).read_text())['gpu']
    folder, index = V.unpack(a.export, a.dest)
    rec = verify(a.session, folder, d, bundle)
    rec.update(released_weights_against_the_calculation_without_training=compare_released(folder, family, d['worlds']['cells'][cell], before, before_gpu, rec['gpu']),
               export=dict(archive_sha256=index['archive_sha256'], parts=len(index['parts'])), created_utc=R.now())
    record.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(record, rec)
    print(json.dumps({k: rec[k] for k in ('session', 'run_id', 'status', 'checks', 'jobs', 'nonfinite_jobs', 'repeat', 'gpu', 'generation', 'train_seconds_median',
                                          'generation_seconds_median', 'elapsed_seconds_total', 'peak_cuda_allocated_bytes_max', 'released_weights_against_the_calculation_without_training')}, indent=1))


if __name__ == '__main__':
    main()
