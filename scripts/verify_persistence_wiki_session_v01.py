"""Local verification of one exported session of the persistence study, Wikipedia domain (design
protocol/persistence_wiki_design_v01.json). Engineering checks only: no prediction is scored here. The checks of the
verifier of the exposure-strength study (scripts/verify_intensity_wiki_session_v01.py), with the two phases and the four
checkpoints of a training job of this study.

Usage: python3 scripts/verify_persistence_wiki_session_v01.py --session SESSION --export DIR --registered-utc TIME
           [--dest evidence/persistence_wiki_v01/run_copies --record evidence/persistence_wiki_v01/sessions/SESSION_verification.json]
DIR holds export_index.json and the parts of the session. TIME is the time at which the registration of the design took
effect, as OSF shows it (ISO 8601 with a time zone).

The export is checked against its index and unpacked into --dest/<run id> by the functions of the frozen main-grid verifier
(scripts/verify_tpami_main_wiki_session_v01.py: reassemble, extract). Then:
  frozen state   the first freeze record (design, runner, inputs, base files) and the second freeze record (this file, the
                 analysis script) describe the files that are here
  run            the formal bundle of dist/persistence_wiki_bundle_manifest_v01.json, built from the frozen design, runner and
                 inputs; the run id of the session; one allowed GPU model, bound for all jobs; the job list of the frozen
                 runner; one folder per job and no other; the completion record; every supervised stage returned 0; the
                 Chronos-2 two-update gate; the registration is later than the first freeze and the run started after it
  every job      the record carries the job of the frozen list, the session, the frozen design, the manifest of the inputs,
                 the frozen sources; not a rehearsal and not a test run; the GPU of the session; the jobs ran in the frozen
                 order, one after the other, after the registration and before the completion record; status passed, or
                 nonfinite for a training job
  F and training the training seed of the world; one initial state for the whole session
  training       exposure phase: 96 steps, the intended batches recomputed from input set B of the policy, finite losses and
                 gradient norms, the state changed, the learning rates (when recorded) decay linearly from the learning rate
                 to zero over 96 steps, the Chronos-2 audit ledger passed; background phase: it starts from the exposure
                 weights, 384 steps, the intended batches recomputed from input set P, finite losses and gradient norms, the
                 state changed, the learning rates (when recorded) decay linearly over 384 steps, the Chronos-2 audit ledger
                 passed; checkpoints: k000 is the exposure state, k128 and k256 the states copied or saved after 128 and 256
                 background steps, k384 the final state, the four states pairwise different; when nonfinite: the record of
                 the failure, no background phase unless the exposure state was evaluated, and only the checkpoints evaluated
                 before the failure, each with the state of its phase
  predictions    for F the file of the job, for a training job the file of each checkpoint: the file hash of the record; one
                 float32 array 'median' of 3 x 64 x 16 finite values with the recorded array hash
  session        the non-finite jobs equal the list of the completion record; the exposure states and the final states of
                 the trainings of a world are pairwise different
Reported, not required: whether the repeat of the session's first training job is identical to it bit for bit.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, math, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_persistence_wiki_v01 as R
import verify_tpami_main_wiki_session_v01 as V0   # frozen: reassemble and extract of an export

X = R.P                                            # frozen execution code: hashes, intended batches, constants
MANIFEST = ROOT / 'dist/persistence_wiki_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/persistence_wiki_freeze_record_v01.json'
ANALYSIS_FREEZE_RECORD = ROOT / 'protocol/persistence_wiki_analysis_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/persistence_wiki_v01'
SELF = 'scripts/verify_persistence_wiki_session_v01.py'
SOURCES = dict(runner_sha256='scripts/run_persistence_wiki_v01.py', execution_core_sha256='scripts/run_tpami_lr_pilot_v01b.py',
               main_runner_sha256='scripts/run_tpami_main_wiki_v01.py', adapters_sha256='scripts/tpami_model_adapters_v01.py',
               runtime_sha256='scripts/controlled_training_cuda_runtime.py')
SHAPE = (3, 64, X.H_LEN)
LR_TOL = 1e-6
require, file_sha = R.require, R.file_sha
_BATCHES = {}


def utc(text):
    t = datetime.fromisoformat(text)
    require(t.tzinfo is not None, 'Timestamp without time zone: ' + text)
    return t


def record_path(session):
    return EVIDENCE / 'sessions' / f'{session}_verification.json'


def frozen():
    """The two freeze records; both must describe the files that are here."""
    first = json.loads(FREEZE_RECORD.read_text())
    require(first['design']['sha256'] == R.DESIGN_SHA == file_sha(R.DESIGN) and first['runner']['sha256'] == file_sha(Path(R.__file__))
            and first['inputs']['manifest_sha256'] == R.INPUTS_SHA, 'Design, runner or inputs differ from the first freeze record')
    changed = [p for p, h in first['base_files'].items() if file_sha(ROOT / p) != h]
    require(not changed, 'Base files of the first freeze record changed: ' + ', '.join(changed))
    require(ANALYSIS_FREEZE_RECORD.is_file(), 'The verifier and the analysis script are not frozen (second freeze record missing)')
    second = json.loads(ANALYSIS_FREEZE_RECORD.read_text())
    require(second['first_freeze_record_sha256'] == file_sha(FREEZE_RECORD), 'The second freeze record belongs to another first record')
    changed = [p for p, h in second['files'].items() if file_sha(ROOT / p) != h]
    require(SELF in second['files'] and not changed, 'Files of the second freeze record changed: ' + ', '.join(changed))
    return first, second


def intended(man, world, input_set, policy, steps):
    """The intended batches of one phase, recomputed from the pinned inputs."""
    key = (world, input_set, policy)
    if key not in _BATCHES:
        directory = R.INPUTS / world / input_set / policy
        for name in ('train.npz', 'schedule.json'):
            require(file_sha(directory / name) == man['files']['/'.join(key) + '/' + name], '/'.join(key) + '/' + name + ' changed')
        with np.load(directory / 'train.npz', allow_pickle=False) as z:
            frag = z['fragments'].astype(np.float32)
        sched = json.loads((directory / 'schedule.json').read_text())
        _BATCHES[key] = X.intended_batches(frag, [list(map(int, b['fragment_ids'])) for b in sched['batches']])
    require(len(_BATCHES[key]) == steps, 'The inputs do not have the steps of the phase: ' + '/'.join(key))
    return _BATCHES[key]


def load_predictions(run, job_id, record, checkpoint=None):
    """The native median of a passed F job, or of one checkpoint of a training job, checked against the hashes of its record."""
    folder = Path(run) / 'out/jobs' / job_id
    rec = record['predictions'] if checkpoint is None else record['checkpoints'][checkpoint]['predictions']
    path = folder / 'predictions.npz' if checkpoint is None else folder / checkpoint / 'predictions.npz'
    name = job_id if checkpoint is None else job_id + '/' + checkpoint
    require(file_sha(path) == rec['file_sha256'], 'Prediction file differs from its record: ' + name)
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'median'}, 'Unexpected prediction fields: ' + name)
        median = z['median'].copy()
    require(median.dtype == np.float32 and median.shape == SHAPE and np.isfinite(median).all()
            and X.array_hash(median) == rec['median_array_hash'], 'Saved native predictions malformed: ' + name)
    return median


def finite_list(values, n):
    return isinstance(values, list) and len(values) == n and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def check_phase(rec, n, lr, start_sha, name, job_id, ledger):
    """A completed phase: n steps, finite losses and gradient norms, the state changed, the learning rates (when recorded)
    decay linearly from lr to zero over n steps, the Chronos-2 audit ledger (when given) passed."""
    norms = rec.get('grad_norms_before_clipping', rec.get('grad_norms_after_native_clipping'))   # TimesFM 2.5; Chronos-2
    require(rec.get('steps_completed') == n and finite_list(rec.get('losses'), n) and finite_list(norms, n)
            and isinstance(rec.get('final_state_sha256'), str) and rec['final_state_sha256'] != start_sha,
            f'{name} phase incomplete, non-finite or without effect: {job_id}')
    if 'learning_rates' in rec:
        lrs = rec['learning_rates']
        require(finite_list(lrs, n) and all(abs(lrs[s] / (lr * (n - s) / n) - 1) < LR_TOL for s in range(n)),
                f'Learning rates of the {name} phase do not decay linearly to zero: {job_id}')
    if ledger is not None:
        require(ledger.is_file() and json.loads(ledger.read_text()).get('status') == 'passed', f'Chronos-2 audit of the {name} phase missing or not passed: {job_id}')


def check_training(j, r, dd, man, family):
    """The two phases and the checkpoints of one training job; returns the checkpoints that have predictions, in order."""
    exp, bg, ck = r.get('exposure') or {}, r.get('background'), r.get('checkpoints') or {}
    require(r['steps_of_execution_code'] == R.STEPS_EXPOSURE and exp.get('intended_batches') == intended(man, j['world'], 'B', j['policy'], R.STEPS_EXPOSURE),
            'Exposure phase: steps or intended batches differ from the frozen inputs: ' + j['id'])
    present = [k for k in R.CHECKPOINTS if k in ck]
    require(len(present) == len(ck), 'Unknown checkpoint in the record: ' + j['id'])
    require(not (dd / 'predictions.npz').exists() and all((dd / k / 'predictions.npz').exists() == (k in ck) for k in R.CHECKPOINTS),
            'Prediction files differ from the checkpoints of the record: ' + j['id'])
    if r['status'] == 'nonfinite':
        require(isinstance(r.get('nonfinite'), dict), 'Non-finite job without its record of the failure: ' + j['id'])
    if bg is None:          # the background phase starts only after a finite evaluation of the exposure state
        require(r['status'] == 'nonfinite' and not ck, 'Training without its background phase: ' + j['id'])
        return present
    audit = (lambda name: dd / f'audit_{name}.json') if family == 'chronos2' else (lambda name: None)
    check_phase(exp, R.STEPS_EXPOSURE, j['lr'], r['initial_state_sha256'], 'exposure', j['id'], audit('exposure'))
    require(bg.get('initial_state_sha256') == exp['final_state_sha256'], 'The background phase does not start from the exposure weights: ' + j['id'])
    require(bg.get('intended_batches') == intended(man, j['world'], 'P', 'background', R.STEPS_BACKGROUND),
            'Background phase: intended batches differ from the frozen inputs: ' + j['id'])
    kept = bg.get('kept_state_sha256', bg.get('saved_state_sha256')) or {}
    require(set(kept) <= {str(s) for s in R.KEEP}, 'Unknown kept state: ' + j['id'])
    states = dict(k000=exp['final_state_sha256'], **{f'k{int(s):03d}': h for s, h in kept.items()})
    if r['status'] == 'passed':
        check_phase(bg, R.STEPS_BACKGROUND, j['lr'], exp['final_state_sha256'], 'background', j['id'], audit('background'))
        require(sorted(kept) == sorted(str(s) for s in R.KEEP), 'States after 128 and 256 background steps missing: ' + j['id'])
        states['k384'] = bg['final_state_sha256']
        require(present == list(R.CHECKPOINTS) and len(set(states.values())) == 4,
                'A passed job without its four checkpoints, or two checkpoints with the same state: ' + j['id'])
    elif bg.get('steps_completed') == R.STEPS_BACKGROUND and isinstance(bg.get('final_state_sha256'), str):
        states['k384'] = bg['final_state_sha256']          # finite background phase, a non-finite prediction afterwards
    require('k000' in present and all(k in states and ck[k].get('state_sha256') == states[k] for k in present),
            'Checkpoints differ from the states of the phases: ' + j['id'])
    return present


def verify(session, run, registered_utc):
    run = Path(run)
    first, second = frozen()
    d = R.design()
    require(not R.REHEARSAL, 'The rehearsal is not verified here')
    family = R.sessions()[session][0]
    man, man_sha = R.inputs_manifest()
    manifest = json.loads(MANIFEST.read_text())
    require(manifest['kind'] == 'formal' and manifest['design_sha256'] == R.DESIGN_SHA and manifest['inputs_manifest_sha256'] == R.INPUTS_SHA
            and manifest['builder_sha256'] == first['bundle_builder']['sha256'], 'The bundle manifest is not that of the frozen study')
    require(manifest['files']['scripts/run_persistence_wiki_v01.py'] == first['runner']['sha256']
            and manifest['files']['protocol/persistence_wiki_design_v01.json'] == R.DESIGN_SHA
            and all(manifest['files'][p] == h for p, h in first['base_files'].items() if p in manifest['files'])
            and all(p in manifest['files'] for p in SOURCES.values()), 'The bundle holds files that differ from the first freeze record')
    info = json.loads((run / 'evidence/run.json').read_text())
    require(info['run_id'] == run.name and info['run_id'].startswith('persistence_wiki_' + session + '_'), 'Run identity differs')
    require(info['zip_name'] == manifest['zip_name'] and info['zip_sha256'] == manifest['zip_sha256'], 'Session ran another bundle')
    gpu = json.loads((run / 'evidence/gpu.json').read_text())
    require(gpu['name'] in R.ALLOWED_GPUS and gpu.get('bound_for_all_jobs') is True, 'GPU differs')
    jobs = R.job_list(session, d)
    require(json.loads((run / 'evidence/job_list.json').read_text()) == jobs, 'Job list differs from the frozen list')
    found = sorted(p.name for p in (run / 'out/jobs').iterdir() if not p.name.startswith('.'))
    require(found == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen job list')
    done = json.loads((run / 'evidence/jobs_completed.json').read_text())
    require(done['count'] == len([j for j in jobs if j['kind'] != 'gate']) and done['session'] == session, 'Completion record differs')
    stages = json.loads((run / 'evidence/stages.json').read_text())
    names = [s['stage'] for s in stages]
    require(all(s['returncode'] == 0 for s in stages), 'A supervised stage failed')
    require(all(j['id'] in names for j in jobs) and 'gate_chronos2_two_updates' in names, 'Stages missing')
    gate = json.loads((run / 'evidence/chronos2_gate/result.json').read_text())
    require(gate['status'] == 'passed' and gate['actual_verified_optimizer_updates'] == 2 and gate['base_all_state_unchanged'] is True
            and gate['base_initial_state_sha256'] == gate['base_final_state_sha256'] == X.CHRONOS['base_sha']
            and gate['clone_parameters_changed'] is True, 'Chronos-2 two-update gate differs')
    registered, completed = utc(registered_utc), utc(done['finished_utc'])
    require(utc(first['created_utc']) < registered < utc(info['started_utc']), 'The run did not start after the registration of the frozen design')
    sources = dict(first['base_files'], **{first['runner']['path']: first['runner']['sha256']})
    recs, nonfinite, statuses, initial, previous, checkpoints = {}, [], {}, set(), None, {}
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == R.DESIGN_SHA and r['inputs_manifest_sha256'] == man_sha,
                'Job record not bound to the frozen design and inputs: ' + j['id'])
        require(all(r[k] == sources[p] for k, p in SOURCES.items()), 'Job ran other sources: ' + j['id'])
        require(r['rehearsal'] is False and r.get('test_mode') in (None, False), 'Rehearsal or test record: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == gpu['name'], 'GPU differs: ' + j['id'])
        start, finish = utc(r['started_utc']), utc(r['finished_utc'])
        require(start < finish and (previous is None or previous <= start), 'Jobs not in the frozen order or overlapping: ' + j['id'])
        require(registered < start and finish <= completed, 'Job outside the verified run: ' + j['id'])
        previous = finish
        require(r['status'] == 'passed' or (j['kind'] == 'train' and r['status'] == 'nonfinite'), f"{j['id']}: status {r['status']}")
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True and isinstance(r.get('selftest'), dict), 'Adapter gate did not pass: ' + j['id'])
        else:
            require(r['training_seed'] == man['worlds'][j['world']]['training_seed'], 'Training seed differs: ' + j['id'])
            require(isinstance(r.get('initial_state_sha256'), str), 'Initial state missing: ' + j['id'])
            initial.add(r['initial_state_sha256'])
        if j['kind'] == 'train':
            present = check_training(j, r, dd, man, family)
            checkpoints[j['id']] = present
            for k in present:
                load_predictions(run, j['id'], r, k)
            if r['status'] == 'nonfinite':
                nonfinite.append(j['id'])
        elif j['kind'] == 'base_eval':
            load_predictions(run, j['id'], r)
        recs[j['id']] = r
    require(len(initial) == 1, 'The jobs of the session did not start from one initial state')
    listed = sorted(x['job'] if isinstance(x, dict) else x for x in done['nonfinite_jobs'])
    require(listed == sorted(nonfinite), 'Non-finite list differs from the job records')
    for world in R.sessions()[session][1]:
        done_jobs = [j['id'] for j in jobs if j['kind'] == 'train' and j['world'] == world and 'repeat_of' not in j and recs[j['id']]['status'] == 'passed']
        for phase in ('exposure', 'background'):
            states = [recs[i][phase]['final_state_sha256'] for i in done_jobs]
            require(len(states) == len(set(states)), f'Two trainings of {world} ended the {phase} phase in the same state')
    rep = next(j for j in jobs if 'repeat_of' in j)
    a, b = recs[rep['id']], recs[rep['repeat_of']]
    both = a['status'] == b['status'] == 'passed'
    outcome = lambda x: ({k: (v['state_sha256'], v['predictions']) for k, v in x['checkpoints'].items()},
                         x['exposure']['losses'], x['background']['losses'])
    repeat = dict(job=rep['id'], of=rep['repeat_of'], both_passed=both, identical=bool(both and outcome(a) == outcome(b)))
    seconds = [float(recs[j['id']]['elapsed_seconds']) for j in jobs if j['kind'] == 'train' and recs[j['id']]['status'] == 'passed']
    return dict(session=session, family=family, run_id=run.name, bundle_zip_sha256=info['zip_sha256'], gpu=gpu['name'], driver=gpu.get('driver'),
                registered_utc=registered.isoformat(), run_started_utc=info['started_utc'], jobs_completed_utc=done['finished_utc'],
                jobs=len(jobs), statuses=statuses, nonfinite_jobs=nonfinite, checkpoints_of_nonfinite_jobs={i: checkpoints[i] for i in nonfinite},
                stages=len(stages), repeat=repeat, initial_state_sha256=sorted(initial)[0],
                median_training_job_seconds=float(np.median(seconds)) if seconds else None,
                chronos2_gate=dict(status=gate['status'], clone_final_state_sha256=gate['clone_final_state_sha256']),
                design_sha256=R.DESIGN_SHA, inputs_manifest_sha256=man_sha, second_freeze_record_sha256=file_sha(ANALYSIS_FREEZE_RECORD))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True, choices=sorted(R.sessions()))
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--registered-utc', required=True)
    ap.add_argument('--dest', type=Path, default=EVIDENCE / 'run_copies')
    ap.add_argument('--record', type=Path)
    a = ap.parse_args(argv)
    record = a.record or record_path(a.session)
    require(not record.exists(), 'Verification record exists')
    frozen()
    utc(a.registered_utc)
    idx, data = V0.reassemble(a.export)
    run, n = V0.extract(data, idx, a.dest)
    out = verify(a.session, run, a.registered_utc)
    out.update(status='passed_session_export_verification', created_utc=datetime.now(timezone.utc).isoformat(),
               archive_sha256=idx['archive_sha256'], archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n,
               run_copy=str(run.relative_to(ROOT)) if run.absolute().is_relative_to(ROOT) else str(run),
               verifier_sha256=file_sha(Path(__file__)))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
