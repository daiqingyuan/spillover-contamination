"""Local verification of the sessions of the learning-rate extension of the language-model pilot, and the selection of the
learning rate of every family over the seven learning rates.

--session S --export DIR --dest DIR --record FILE
  The parts of the export are checked against the index, joined and unpacked into --dest/<run id> (unpack of the pilot
  verifier); then every job is checked against the frozen extension design, the two runners, the bundle manifest and the
  pinned pilot worlds:
    run        bundle SHA-256 of the notebook = the bundle manifest; an allowed GPU; all jobs of the job list, each run once
    every job  runner, design, pilot runner, pilot design and worlds-manifest SHA-256; not a test run; one GPU; the pinned
               model revision; the same released weights (initial state SHA-256) in every job
    gate       passed as in the pilot (tolerances, bit-for-bit repeat, pinned weight files)
    training   96 steps; finite losses and gradient norms; learning rates lr * (96 - s) / 96; batches and seed of the
               world files; the state changed; status passed or nonfinite
    evaluation file and array hashes; token offsets and target starts of the world; the three unit losses recomputed
    repeat     the repeated first training is identical to the first run (state, losses, evaluation arrays)
  From the verified files: tau_rel and control_ratio of the two learning rates (the statistic of the pilot design), and
  the bit-for-bit comparison with the verified pilot session of the family (reported, not required).
--select
  For every family the seven rows (two of the extension record, five of the selection table of the pilot verification
  record pinned in the design) go through select_learning_rate of the frozen pilot runner. Written once to
  evidence/llm_module_v01/lr_extension/SELECTION.json.
"""
from pathlib import Path
import argparse, json, math

import numpy as np

import run_llm_module_lr_extension_v01 as X
import run_llm_module_pilot_v01 as R
import verify_llm_module_pilot_session_v01 as V

ROOT = R.ROOT
MANIFEST = ROOT / 'dist/llm_lr_extension_bundle_manifest_v01.json'
FREEZE_RECORD = ROOT / 'protocol/llm_module_lr_extension_freeze_record_v01.json'
EVIDENCE = ROOT / 'evidence/llm_module_v01/lr_extension'
PILOT_COPIES = ROOT / 'evidence/llm_module_v01/pilot/run_copies'
RUNNER, DESIGN = 'scripts/run_llm_module_lr_extension_v01.py', 'protocol/llm_module_lr_extension_design_v01.json'
PILOT_RUNNER, PILOT_DESIGN = 'scripts/run_llm_module_pilot_v01.py', 'protocol/llm_module_pilot_design_v01.json'
require = R.require


def pilot_record(family, x, root=ROOT):
    """The verification record of the pilot session of the family; it must be the file pinned in the extension design."""
    pin = x['pilot_sessions'][family]
    path = Path(root) / pin['verification_record']
    require(R.file_sha(path) == pin['verification_record_sha256'], 'The pilot verification record differs from the pin of the design: ' + family)
    rec = json.loads(path.read_text())
    require(rec['status'] == 'passed' and rec['family'] == family and rec['run_id'] == pin['run_id'] and rec['selection']['selected_lr'] == pin['selected_lr'],
            'The pilot verification record is not the record of the pinned session: ' + family)
    return rec


def extension_rows(folder, family, x, reports):
    """tau_rel and control_ratio of the learning rates of the extension, as stage_a_rows of the pilot runner computes them."""
    out = folder / 'out'
    f_loss = [R.read_losses(out, f'f_eval_{family}_{w}', reports[f'f_eval_{family}_{w}']) for w in x['worlds']]
    masks = [R.load_world(w)[1]['mask_Z'].astype(bool) for w in x['worlds']]
    rows = []
    for i, lr in enumerate(x['grid_extension']):
        reps = {(w, p): reports[f'train_{family}_{w}_{p}_x{i}'] for w in x['worlds'] for p in x['policies']}
        complete = all(r['status'] == 'passed' for r in reps.values())
        row = dict(lr=lr, complete=complete, statuses={f'{w}_{p}': r['status'] for (w, p), r in reps.items()}, tau_rel=None, control_ratio=None)
        if complete:
            c = [R.read_losses(out, f'train_{family}_{w}_C_x{i}', reps[(w, 'C')]) for w in x['worlds']]
            z = [R.read_losses(out, f'train_{family}_{w}_Z_x{i}', reps[(w, 'Z')]) for w in x['worlds']]
            row.update(tau_rel=R.tau_rel(c, z, masks), control_ratio=float(np.mean(np.concatenate(c)) / np.mean(np.concatenate(f_loss))))
        rows.append(row)
    return rows


def across_sessions(folder, family, x, reports, pilot, pilot_copies=PILOT_COPIES):
    """Bit-for-bit comparison of the F evaluations and of the training at the smallest pilot learning rate with the verified
    pilot session. Reported, not required."""
    pout = Path(pilot_copies) / pilot['run_id'] / 'out'

    def compare(job_id, pilot_id, training):
        require(R.file_sha(pout / 'jobs' / pilot_id / 'result.json') == pilot['result_sha256'][pilot_id], 'A pilot job record differs from its verification record: ' + pilot_id)
        p, r = R.read_result(pout, pilot_id), reports[job_id]
        res = dict(job=job_id, pilot_job=pilot_id, statuses=[r['status'], p['status']])
        if r['status'] != 'passed' or p['status'] != 'passed':
            return res
        a, b = R.read_losses(folder / 'out', job_id, r), R.read_losses(pout, pilot_id, p)
        res.update(evaluation_identical=r['evaluation']['arrays'] == p['evaluation']['arrays'], largest_unit_loss_difference=float(np.max(np.abs(a - b))))
        if training:
            res.update(final_state_identical=r['final_state_sha256'] == p['final_state_sha256'], step_losses_identical=r['losses'] == p['losses'],
                       batches_identical=r['intended_batches'] == p['intended_batches'])
        return res

    first = x['worlds'][0]
    gate = reports[f'gate_{family}']
    return dict(pilot_run_id=pilot['run_id'], pilot_gpu=pilot['gpu'], initial_state_identical=gate['initial_state_sha256'] == pilot['initial_state_sha256'],
                f_eval=[compare(f'f_eval_{family}_{w}', f'f_eval_{family}_{w}', False) for w in x['worlds']],
                training=compare(f'train_{family}_{first}_C_pilot_lr0', f'train_{family}_{first}_C_lr0', True))


def verify(session, folder, x, d, bundle, pilot, pilot_copies=PILOT_COPIES):
    """All checks of one unpacked session; returns the verification record (raises on the first failed check)."""
    c = V.Checks()
    family = session[:-len(X.SUFFIX)]
    jobs = X.job_list(session, x, d)
    run = json.loads((folder / 'evidence/run.json').read_text())
    gpu = json.loads((folder / 'evidence/gpu.json').read_text())
    c.ok(run['zip_sha256'] == bundle['zip_sha256'] and run['run_id'] == folder.name and run['run_id'].startswith(f'llm_lrx_{session}_v01_'),
         'The run did not use the bundle of the manifest, or is a run of another session')
    c.ok(gpu['name'] in R.ALLOWED_GPUS, 'The GPU is not an allowed model')
    c.ok(json.loads((folder / 'evidence/job_list.json').read_text()) == {session: jobs}, 'The job list of the run differs from the frozen runner')
    completed = json.loads((folder / 'evidence/jobs_completed.json').read_text())
    sha = {k: bundle['files'][k] for k in (RUNNER, DESIGN, PILOT_RUNNER, PILOT_DESIGN)}
    c.ok(sha[RUNNER] == R.file_sha(X.__file__) and sha[DESIGN] == R.file_sha(X.DESIGN) == X.DESIGN_SHA and sha[PILOT_RUNNER] == R.file_sha(R.__file__)
         and sha[PILOT_DESIGN] == R.file_sha(R.DESIGN) == R.DESIGN_SHA, 'The bundle does not hold the frozen runners and designs')
    c.ok(sorted(p.name for p in (folder / 'out/jobs').iterdir()) == sorted(j['id'] for j in jobs), 'The job folders are not the jobs of the job list')
    c.ok(completed['count'] == len(jobs) - 1 and completed['ended'] == 'all jobs', 'The session did not complete all jobs')
    reports, worlds, initial = {}, {}, set()
    for job in jobs:
        rep = R.read_result(folder / 'out', job['id'])
        reports[job['id']] = rep
        c.ok(rep['job'] == job and rep['session'] == session, 'Job record of another job: ' + job['id'])
        c.ok(rep['runner_sha256'] == sha[RUNNER] and rep['design_sha256'] == sha[DESIGN] and rep['pilot_runner_sha256'] == sha[PILOT_RUNNER]
             and rep['pilot_design_sha256'] == sha[PILOT_DESIGN] and rep['design_frozen'] is True and rep['rehearsal'] is False
             and rep['worlds_manifest_sha256'] == d['input_pins']['worlds_manifest_sha256'], 'Runner, design or worlds of a job differ: ' + job['id'])
        c.ok(rep['environment']['gpu'] == gpu['name'] and rep['test_mode'] is False and rep['device'] == 'cuda:0', 'GPU or mode of a job differs: ' + job['id'])
        c.ok(rep['model'] == dict(repo=d['families'][family]['repo'], revision=d['families'][family]['revision']), 'Model of a job differs: ' + job['id'])
        initial.add(rep['initial_state_sha256'])
    c.ok(len(initial) == 1, 'The jobs did not start from the same weights')
    gate = reports[jobs[0]['id']]
    g = gate['gate']
    c.ok(gate['status'] == 'passed' and gate['gate_passed'] is True and g['bitwise_repeat'] and g['parameters_changed'] and g['restored_state_sha256'] == gate['initial_state_sha256']
         and g['differences']['batch_loss_relative'] <= R.GATE_LOSS_TOL and g['differences']['token_absolute'] <= R.GATE_TOKEN_TOL
         and g['weight_files_sha256'] == d['families'][family]['weights'], 'The gate did not pass as designed')
    nonfinite = []
    for job in jobs[1:]:
        rep = reports[job['id']]
        if job['world'] not in worlds:
            worlds[job['world']] = R.load_world(job['world'])
        meta, arrays = worlds[job['world']]
        c.ok(rep['world_arrays_sha256'] == meta['arrays_sha256'], 'World arrays of a job differ: ' + job['id'])
        if job['kind'] == 'train':
            c.ok(rep['status'] in ('passed', 'nonfinite'), f"Status {rep['status']} of {job['id']}")
            frag = R.policy_fragments(arrays, family, job['policy'])
            c.ok(rep['intended_batches'] == R.intended_batches(frag, arrays['schedule']) and rep['training_seed'] == meta['training_seed'],
                 'Batches or seed differ from the world: ' + job['id'])
            n = rep['steps_completed']
            c.ok(len(rep['losses']) == len(rep['grad_norms_before_clipping']) == len(rep['learning_rates']) == n
                 and all(math.isfinite(v) for v in rep['losses'] + rep['grad_norms_before_clipping'])
                 and rep['learning_rates'] == [job['lr'] * max(0.0, (R.STEPS - s) / R.STEPS) for s in range(n)], 'Training log malformed: ' + job['id'])
            if rep['status'] == 'nonfinite':
                nonfinite.append(job['id'])
                c.ok('nonfinite' in rep and 'evaluation' not in rep or rep['nonfinite']['stage'] == 'evaluation', 'Nonfinite job malformed: ' + job['id'])
                continue
            steps = R.TEST_STEPS if R.TEST_MODE else R.STEPS          # the test mode of the runner trains a few steps (tests of this script only)
            c.ok(n == steps and rep['final_state_sha256'] != rep['initial_state_sha256'], 'Training incomplete or without effect: ' + job['id'])
        else:
            c.ok(rep['status'] == 'passed', 'F evaluation did not pass: ' + job['id'])
        ev = V.load_evaluation(folder, job['id'], rep, c)
        c.ok(rep['evaluation']['finite'] is True, 'Evaluation not finite: ' + job['id'])
        V.check_evaluation(ev, meta, arrays, family, job['id'], c)
    again = next(j for j in jobs if 'same_as' in j)
    a, b = reports[again['same_as']], reports[again['id']]
    c.ok(a['status'] == b['status'] and a['losses'] == b['losses'] and a['grad_norms_before_clipping'] == b['grad_norms_before_clipping']
         and (a['status'] != 'passed' or (b.get('repeat') == dict(of=again['same_as'], identical=True) and a['final_state_sha256'] == b['final_state_sha256']
                                          and a['evaluation']['arrays'] == b['evaluation']['arrays'])), 'The repeat within the session differs from the first run')
    seconds = [v['train_seconds'] for v in reports.values() if 'train_seconds' in v]
    return dict(session=session, family=family, run_id=run['run_id'], status='passed', checks=c.n, jobs_expected=len(jobs), jobs_present=len(reports),
                nonfinite_jobs=nonfinite, rows=extension_rows(folder, family, x, reports), across_sessions=across_sessions(folder, family, x, reports, pilot, pilot_copies),
                gpu=gpu['name'], initial_state_sha256=next(iter(initial)), bundle_zip_sha256=bundle['zip_sha256'], runner_sha256=sha[RUNNER], design_sha256=sha[DESIGN],
                pilot_runner_sha256=sha[PILOT_RUNNER], pilot_design_sha256=sha[PILOT_DESIGN], worlds_manifest_sha256=d['input_pins']['worlds_manifest_sha256'],
                train_seconds_median=float(np.median(seconds)) if seconds else None,
                peak_cuda_allocated_bytes_max=max((v.get('peak_cuda_allocated_bytes') or 0) for v in reports.values()),
                result_sha256={k: R.file_sha(folder / 'out/jobs' / k / 'result.json') for k in reports}, verifier_sha256=R.file_sha(__file__))


def union_rows(x, extension, pilot):
    """The seven rows of a family in ascending learning rate; lr_index counts over the seven."""
    rows = [dict(lr=r['lr'], complete=r['complete'], tau_rel=r['tau_rel'], control_ratio=r['control_ratio'], source=extension['session']) for r in extension['rows']]
    rows += [dict(lr=r['lr'], complete=r['complete'], tau_rel=r['tau_rel'], control_ratio=r['control_ratio'], source=pilot['session']) for r in pilot['selection']['table']]
    rows.sort(key=lambda r: r['lr'])
    require([r['lr'] for r in rows] == x['grid_union'], 'The rows are not the seven learning rates of the design')
    return [dict(r, lr_index=i) for i, r in enumerate(rows)]


def select(x, d, records, pilots):
    """records, pilots: per family the verification record of the extension session and of the pilot session."""
    families = {}
    for family in d['families']:
        ext, pil = records[family], pilots[family]
        require(ext['status'] == 'passed' and ext['family'] == family and ext['session'] == family + X.SUFFIX, 'Not a passed extension record: ' + family)
        decision = R.select_learning_rate(union_rows(x, ext, pil), R.rule_of(d))
        families[family] = dict(decision, on_lower_edge=decision['selected_index'] == 0, pilot_selected_lr=pil['selection']['selected_lr'],
                                differs_from_pilot=decision['selected_lr'] != pil['selection']['selected_lr'],
                                extension_run_id=ext['run_id'], pilot_run_id=pil['run_id'])
    return dict(result_id='llm_module_lr_extension_selection_v01', status='exploratory', rule=R.rule_of(d), grid=x['grid_union'], families=families)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session')
    ap.add_argument('--export')
    ap.add_argument('--dest')
    ap.add_argument('--record')
    ap.add_argument('--select', action='store_true')
    a = ap.parse_args(argv)
    require(not R.TEST_MODE and not R.REHEARSAL, 'The verifier has no test mode')
    x, d = X.design()
    R.open_worlds(d)
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['runner_sha256'] == R.file_sha(X.__file__) and fr['verifier_sha256'] == R.file_sha(__file__),
            'Design, runner or verifier differ from the freeze record')
    if a.select:
        require(not (EVIDENCE / 'SELECTION.json').exists(), 'The selection exists')
        paths = {f: EVIDENCE / 'sessions' / f'{f}{X.SUFFIX}_verification.json' for f in d['families']}
        records = {f: json.loads(p.read_text()) for f, p in paths.items()}
        require(all(r['design_sha256'] == X.DESIGN_SHA and r['verifier_sha256'] == R.file_sha(__file__) for r in records.values()), 'A record is not a record of the frozen design and verifier')
        result = select(x, d, records, {f: pilot_record(f, x) for f in d['families']})
        result.update(design_sha256=X.DESIGN_SHA, verifier_sha256=R.file_sha(__file__),
                      record_sha256={f: R.file_sha(p) for f, p in paths.items()},
                      pilot_record_sha256={f: x['pilot_sessions'][f]['verification_record_sha256'] for f in d['families']}, created_utc=R.now())
        R.write_json(EVIDENCE / 'SELECTION.json', result)
        print(json.dumps({f: {k: v[k] for k in ('selected_lr', 'selected_index', 'flag', 'on_lower_edge', 'differs_from_pilot')} for f, v in result['families'].items()}, indent=1))
        return
    require(None not in (a.session, a.export, a.dest, a.record), '--session, --export, --dest and --record are required')
    record_path = Path(a.record)
    require(not record_path.exists(), 'The verification record exists')
    bundle = json.loads(MANIFEST.read_text())
    require(bundle['design_sha256'] == X.DESIGN_SHA, 'The bundle manifest is not the one of the frozen extension design')
    require(a.session in X.sessions(d), 'Unknown session')
    pilot = pilot_record(a.session[:-len(X.SUFFIX)], x)
    folder, index = V.unpack(a.export, a.dest)
    record = verify(a.session, folder, x, d, bundle, pilot)
    record.update(export=dict(archive_sha256=index['archive_sha256'], parts=len(index['parts'])), created_utc=R.now())
    record_path.parent.mkdir(parents=True, exist_ok=True)
    R.write_json(record_path, record)
    print(json.dumps({k: record[k] for k in ('session', 'status', 'checks', 'jobs_present', 'nonfinite_jobs', 'rows', 'across_sessions')}, indent=1))


if __name__ == '__main__':
    main()
