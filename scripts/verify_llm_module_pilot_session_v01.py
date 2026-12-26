"""Local verification of one exported session of the pilot of the language-model module.

Input: the folder with the export of a session (export_index.json and the parts of the archive, as written to Drive).
The parts are checked against the index, joined and unpacked into --dest/<run id>; then every job is checked against the
frozen design, the frozen runner, the bundle manifest and the pinned worlds:
  run        bundle SHA-256 of the notebook = the bundle manifest; one allowed GPU for every job; jobs = the job list of the
             frozen runner, in order, each run once
  every job  status; runner, design and worlds-manifest SHA-256; not a test or rehearsal run; the same released weights
             (initial state SHA-256) in every model job
  gate       passed, differences within the tolerances, bit-for-bit repeat
  training   96 steps; finite losses and gradient norms; learning rates lr * (96 - s) / 96; the batches are the batches of
             the world files; the training seed of the world; the state changed; nonfinite only in stage A
  evaluation the file and array hashes; token offsets and target starts equal the world files; the three unit losses
             recomputed from the token losses
  selection  recomputed from the stage-A files with the rule of the design; stage B used the selected learning rate; the
             repeats of the stage-A controls are identical (state, losses, evaluation arrays)
The record is written once to --record. Usage:
  python3 scripts/verify_llm_module_pilot_session_v01.py --session S --export DIR --dest evidence/llm_module_v01/pilot/run_copies
         --record evidence/llm_module_v01/pilot/sessions/S_verification.json
"""
from pathlib import Path
import argparse, hashlib, io, json, math, tarfile

import numpy as np

import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
MANIFEST = ROOT / 'dist/llm_pilot_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/llm_module_pilot_freeze_record_v01.json'
require = R.require


class Checks:
    def __init__(self):
        self.n = 0

    def ok(self, condition, message):
        require(bool(condition), message)
        self.n += 1


def unpack(export, dest):
    """Check the parts against the index, join them and unpack the archive into dest/<run id>; returns (folder, index)."""
    export, dest = Path(export), Path(dest)
    index = json.loads((export / 'export_index.json').read_text())
    data = b''
    for part in index['parts']:
        blob = (export / part['name']).read_bytes()
        require(len(blob) == part['bytes'] and hashlib.sha256(blob).hexdigest() == part['sha256'], 'An export part differs from the index: ' + part['name'])
        data += blob
    require(len(data) == index['archive_bytes'] and hashlib.sha256(data).hexdigest() == index['archive_sha256'], 'The joined archive differs from the index')
    folder = dest / index['run_id']
    require(not folder.exists(), 'The run was unpacked before: ' + str(folder))
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:
        names = tar.getnames()
        require(all(n.startswith(('out/', 'evidence/')) and '..' not in Path(n).parts for n in names), 'Unexpected path in the archive')
        folder.mkdir(parents=True)
        tar.extractall(folder)
    return folder, index


def load_evaluation(folder, job_id, report, c):
    path = folder / 'out/jobs' / job_id / 'evaluation.npz'
    c.ok(R.file_sha(path) == report['evaluation']['sha256'], 'Evaluation file differs from its report: ' + job_id)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k].copy() for k in z.files}
    c.ok({k: R.array_hash(v) for k, v in ev.items()} == report['evaluation']['arrays'], 'Evaluation arrays differ from their report: ' + job_id)
    return ev


def check_evaluation(ev, meta, arrays, family, job_id, c):
    """The token offsets and target starts are those of the world; the unit losses follow from the token losses."""
    lengths = np.diff(arrays[f'{family}__unit_offsets'])
    starts = arrays[f'{family}__unit_target_start']
    c.ok(np.array_equal(ev['token_offsets'], np.concatenate([[0], np.cumsum(lengths - 1)])) and np.array_equal(ev['target_start'], starts),
         'Token offsets or target starts differ from the world: ' + job_id)
    c.ok(ev['token_nll'].dtype == np.float32 and np.isfinite(ev['token_nll']).all() and len(ev['token_nll']) == ev['token_offsets'][-1], 'Token losses malformed: ' + job_id)
    flat, off = ev['token_nll'], ev['token_offsets']
    chars = [u['bounds'][1] - u['bounds'][0] for u in meta['units']]
    target = [flat[off[i] + int(starts[i]) - 1:off[i + 1]].astype(np.float64) for i in range(R.UNITS)]
    c.ok(np.array_equal(ev['loss_target'], np.array([t.mean() for t in target]))
         and np.array_equal(ev['loss_all'], np.array([flat[off[i]:off[i + 1]].astype(np.float64).mean() for i in range(R.UNITS)]))
         and np.array_equal(ev['loss_target_per_char'], np.array([t.sum() / n for t, n in zip(target, chars)])), 'Unit losses differ from the token losses: ' + job_id)


def verify(session, folder, d, bundle):
    """All checks of one unpacked session; returns the verification record (raises on the first failed check)."""
    c = Checks()
    man = R.STATE['manifest']
    family = session[:-len('_pilot')]
    jobs = R.job_list(session, d, man)
    run = json.loads((folder / 'evidence/run.json').read_text())
    gpu = json.loads((folder / 'evidence/gpu.json').read_text())
    c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name and run['run_id'].startswith(f'llm_pilot_{session}_v01_'),
         'The run did not use the bundle of the manifest, or is a run of another session')
    c.ok(gpu['name'] in R.ALLOWED_GPUS, 'The GPU is not an allowed model')
    c.ok(json.loads((folder / 'evidence/job_list.json').read_text()) == {session: jobs}, 'The job list of the run differs from the frozen runner')
    completed = json.loads((folder / 'evidence/jobs_completed.json').read_text())
    runner_sha, design_sha = bundle['files']['scripts/run_llm_module_pilot_v01.py'], bundle['files']['protocol/llm_module_pilot_design_v01.json']
    c.ok(runner_sha == R.file_sha(R.__file__) and design_sha == R.file_sha(R.DESIGN) == R.DESIGN_SHA, 'The bundle does not hold the frozen runner and design')
    reports, worlds, initial = {}, {}, set()
    for job in jobs:
        rep = R.read_result(folder / 'out', job['id'])
        if rep is None:
            continue
        reports[job['id']] = rep
        c.ok(rep['job'] == job and rep['session'] == session, 'Job record of another job: ' + job['id'])
        c.ok(rep['runner_sha256'] == runner_sha and rep['design_sha256'] == design_sha and rep['design_frozen'] is True and rep['rehearsal'] is False
             and rep['worlds_manifest_sha256'] == d['input_pins']['worlds_manifest_sha256'], 'Runner, design or worlds of a job differ: ' + job['id'])
        if job['kind'] != 'select':
            c.ok(rep['environment']['gpu'] == gpu['name'] and rep['test_mode'] is False and rep['device'] == 'cuda:0', 'GPU or mode of a job differs: ' + job['id'])
            c.ok(rep['model'] == dict(repo=d['families'][family]['repo'], revision=d['families'][family]['revision']), 'Model of a job differs: ' + job['id'])
            initial.add(rep['initial_state_sha256'])
    present = [j['id'] for j in jobs if j['id'] in reports]
    c.ok(sorted(p.name for p in (folder / 'out/jobs').iterdir()) == sorted(present) and present == [j['id'] for j in jobs][:len(present)],
         'The job folders are not a first part of the job list')
    c.ok(len(initial) == 1, 'The jobs did not start from the same weights')
    gate = reports[jobs[0]['id']]
    g = gate['gate']
    c.ok(gate['status'] == 'passed' and gate['gate_passed'] is True and g['bitwise_repeat'] and g['parameters_changed'] and g['restored_state_sha256'] == gate['initial_state_sha256']
         and g['differences']['batch_loss_relative'] <= R.GATE_LOSS_TOL and g['differences']['token_absolute'] <= R.GATE_TOKEN_TOL
         and g['weight_files_sha256'] == d['families'][family]['weights'], 'The gate did not pass as designed')
    nonfinite = []
    for job in jobs[1:]:
        rep = reports.get(job['id'])
        if rep is None or job['kind'] == 'select':
            continue
        if job['world'] not in worlds:
            worlds[job['world']] = R.load_world(job['world'])
        meta, arrays = worlds[job['world']]
        c.ok(rep['world_arrays_sha256'] == meta['arrays_sha256'], 'World arrays of a job differ: ' + job['id'])
        if job['kind'] == 'train':
            allowed = ('passed', 'nonfinite') if job['stage'] == 'A' else ('passed',)
            c.ok(rep['status'] in allowed, f"Status {rep['status']} of {job['id']}")
            lr = job['lr'] if job['stage'] == 'A' else rep['lr']
            frag = R.policy_fragments(arrays, family, job['policy'])
            c.ok(rep['intended_batches'] == R.intended_batches(frag, arrays['schedule']) and rep['training_seed'] == meta['training_seed'],
                 'Batches or seed differ from the world: ' + job['id'])
            n = rep['steps_completed']
            c.ok(len(rep['losses']) == len(rep['grad_norms_before_clipping']) == len(rep['learning_rates']) == n
                 and all(math.isfinite(x) for x in rep['losses'] + rep['grad_norms_before_clipping'])
                 and rep['learning_rates'] == [lr * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(n)], 'Training log malformed: ' + job['id'])
            if rep['status'] == 'nonfinite':
                nonfinite.append(job['id'])
                c.ok('nonfinite' in rep and 'evaluation' not in rep or rep['nonfinite']['stage'] == 'evaluation', 'Nonfinite job malformed: ' + job['id'])
                continue
            steps = R.TEST_STEPS if R.TEST_MODE else R.STEPS          # the test mode of the runner trains a few steps (tests of this script only)
            c.ok(n == steps and rep['final_state_sha256'] != rep['initial_state_sha256'], 'Training incomplete or without effect: ' + job['id'])
        else:
            c.ok(rep['status'] == 'passed', 'F evaluation did not pass: ' + job['id'])
        ev = load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation not finite: ' + job['id'])
        check_evaluation(ev, meta, arrays, family, job['id'], c)
    selection, sel_id = None, f'select_{family}'
    if sel_id in reports:
        rep = reports[sel_id]
        again = R.select_learning_rate(R.stage_a_rows(folder / 'out', family, d), R.rule_of(d))
        c.ok(rep['status'] == 'passed' and rep['selection'] == json.loads(json.dumps(again)) and rep['rule'] == R.rule_of(d) and rep['grid'] == d['learning_rate_rule']['grid'],
             'The selection of the learning rate differs from its recomputation')
        selection = rep['selection']
        stage_b = [j for j in jobs if j.get('stage') == 'B']
        done_b = [j for j in stage_b if j['id'] in reports]
        if selection['selected_lr'] is None:
            c.ok(not done_b and completed['ended'].startswith('no admissible'), 'Stage B ran without an admissible learning rate')
        else:
            c.ok(len(done_b) == len(stage_b) and completed['ended'] == 'all jobs', 'Stage B is not complete')
            for job in stage_b:
                rep = reports[job['id']]
                c.ok(rep['lr'] == selection['selected_lr'] and rep['lr_index'] == selection['selected_index'], 'Stage B did not use the selected learning rate: ' + job['id'])
                if 'repeat_of' in job:
                    first = reports[f"train_{family}_{job['world']}_C_lr{selection['selected_index']}"]
                    c.ok(rep['repeat'] == dict(of=first['job']['id'], identical=True) and first['final_state_sha256'] == rep['final_state_sha256']
                         and first['losses'] == rep['losses'] and first['evaluation']['arrays'] == rep['evaluation']['arrays'], 'A repeat differs from stage A: ' + job['id'])
    c.ok(completed['count'] == len(present) - 1, 'The count of completed jobs differs')
    seconds = {k: v.get('train_seconds') for k, v in reports.items() if 'train_seconds' in v}
    return dict(session=session, family=family, run_id=run['run_id'], status='passed', checks=c.n, jobs_expected=len(jobs), jobs_present=len(present),
                nonfinite_jobs=nonfinite, selection=selection, gpu=gpu['name'], initial_state_sha256=next(iter(initial)), bundle_zip_sha256=bundle['zip_sha256'],
                runner_sha256=runner_sha, design_sha256=design_sha, worlds_manifest_sha256=d['input_pins']['worlds_manifest_sha256'],
                train_seconds_median=float(np.median(list(seconds.values()))) if seconds else None,
                peak_cuda_allocated_bytes_max=max((v.get('peak_cuda_allocated_bytes') or 0) for v in reports.values()),
                result_sha256={k: R.file_sha(folder / 'out/jobs' / k / 'result.json') for k in present}, verifier_sha256=R.file_sha(__file__))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--export', required=True)
    ap.add_argument('--dest', required=True)
    ap.add_argument('--record', required=True)
    a = ap.parse_args(argv)
    require(not R.TEST_MODE and not R.REHEARSAL, 'The verifier has no test mode')
    record_path = Path(a.record)
    require(not record_path.exists(), 'The verification record exists')
    d = R.design()
    R.open_worlds(d)
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == R.DESIGN_SHA and fr['runner_sha256'] == R.file_sha(R.__file__) and fr['verifier_sha256'] == R.file_sha(__file__),
            'Design, runner or verifier differ from the freeze record')
    bundle = json.loads(MANIFEST.read_text())
    require(bundle['mode'] == 'pilot' and bundle['design_sha256'] == R.DESIGN_SHA, 'The bundle manifest is not the one of the frozen pilot')
    folder, index = unpack(a.export, a.dest)
    record = verify(a.session, folder, d, bundle)
    record.update(export=dict(archive_sha256=index['archive_sha256'], parts=len(index['parts'])), created_utc=R.now())
    record_path.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(record_path, record)
    print(json.dumps({k: record[k] for k in ('session', 'status', 'checks', 'jobs_present', 'nonfinite_jobs', 'selection')}, indent=1))


if __name__ == '__main__':
    main()
