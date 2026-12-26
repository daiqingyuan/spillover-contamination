"""Exposure-intensity and dilution study, Wikipedia: one job per invocation (design protocol/intensity_wiki_design_v01.json).

A session is one model family on a group of worlds and holds every condition of these worlds. Training and evaluation use
the frozen execution code of the main grid unchanged (scripts/run_tpami_lr_pilot_v01b.py: the native Chronos-2 path, the
TimesFM 2.5 adapter, the non-finite rule of amendment A). This runner supplies what differs between conditions:
  - the input loader (data/controlled/intensity_wiki_v01/<world>/<input set>/<policy>, every file checked against the
    manifest of the inputs);
  - the number of steps: the execution code reads its module constant STEPS when a job runs, and every job is a separate
    process, so main sets that constant to the steps of the job's condition (its file is unchanged);
  - the learning rate of the condition (the job's lr);
  - the GPU: one of ALLOWED_GPUS, set as in the runner of the station domains.
Evaluation arrays and training seeds come through the frozen main-grid runner (scripts/run_tpami_main_wiki_v01.py).
A Chronos-2 training whose loss, gradient or state is non-finite raises in the execution code; it is recorded here with
status nonfinite (design, failure_policy). No scores are computed here.

Rehearsal (INTENSITY_REHEARSAL=1, not evidence): world pilot_01 of the learning-rate pilot, control policy, input sets B,
A9 and D from data/controlled/intensity_wiki_rehearsal_v01.
Usage: python3 run_intensity_wiki_v01.py --session SESSION --list
       python3 run_intensity_wiki_v01.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, os, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as P
import run_tpami_main_wiki_v01 as M

DESIGN = ROOT / 'protocol/intensity_wiki_design_v01.json'
DESIGN_SHA = '254d0563b1e9162e20338e25b237d830b0d722f6c0705220bafd0399658f94df'   # frozen design (protocol/intensity_wiki_freeze_record_v01.json)
INPUTS = ROOT / 'data/controlled/intensity_wiki_v01'
INPUTS_SHA = '707925c8fed3ae5d889a90d6e2b095f90e66b837531aa377833c5f92f2047ffe'   # manifest of the formal inputs (protocol/intensity_wiki_freeze_record_v01.json)
REHEARSAL = os.environ.get('INTENSITY_REHEARSAL') == '1'
REHEARSAL_INPUTS = ROOT / 'data/controlled/intensity_wiki_rehearsal_v01'
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
FAMILIES = ('chronos2', 'timesfm25')
CONDITIONS = ('B', 'A1', 'A9', 'D', 'D1', 'LP', 'LM')
POLICIES = ('C', 'Z', 'Z_complement')
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))
PILOT_LOAD_WORLD = P.load_world   # the loader of the learning-rate pilot worlds (rehearsal)
STATE = {}
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    require(DESIGN_SHA is None or file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    require(tuple(d['families']) == FAMILIES and tuple(d['conditions']) == CONDITIONS, 'Families or conditions of the design differ from the runner')
    return d


def sessions():
    if REHEARSAL:
        return {f'{f}_int_rehearsal': (f, ('pilot_01',)) for f in FAMILIES}
    s = {f'chronos2_int_{g}': ('chronos2', WORLDS[4 * i:4 * i + 4]) for i, g in enumerate('abcd')}
    s.update(timesfm25_int_a=('timesfm25', WORLDS[:8]), timesfm25_int_b=('timesfm25', WORLDS[8:]))
    return s


def learning_rate(d, condition, family):
    lr, c = d['learning_rates'][condition][family], d['conditions'][condition]
    require(isinstance(lr, float) and lr > 0 and abs(lr / (d['learning_rate_base'][family] * c['learning_rate_factor']) - 1) < 1e-9,
            f'Learning rate of {condition}/{family} does not follow the design')
    return lr


def job_list(session, d=None):
    """Order inside a session: the adapter gate (TimesFM 2.5; the notebook runs the Chronos-2 gate separately), F for every
    world, then per world the conditions in the order of the design with the policies C, Z, Z_complement, then one repeat of
    the first training job. The rehearsal trains the control of B, A9 and D only."""
    require(session in sessions(), 'Unknown session')
    family, worlds = sessions()[session]
    d = d or design()
    gates = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    jobs = gates + [dict(id=f'F_{family}_{w}', kind='base_eval', family=family, world=w) for w in worlds]
    for w in worlds:
        for name in (('B', 'A9', 'D') if REHEARSAL else CONDITIONS):
            c = d['conditions'][name]
            for pol in (('C',) if REHEARSAL else POLICIES):
                if pol in c['trained']:
                    jobs.append(dict(id=f'train_{family}_{w}_{name}_{pol}', kind='train', family=family, world=w, condition=name,
                                     input_set=c['input_set'], policy=pol, steps=int(c['steps']), lr=learning_rate(d, name, family)))
    first = next(j for j in jobs if j['kind'] == 'train')
    jobs.append(dict(first, id='repeat_' + first['id'], repeat_of=first['id']))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def inputs_dir():
    return REHEARSAL_INPUTS if REHEARSAL else INPUTS


def inputs_manifest():
    path = inputs_dir() / 'manifest.json'
    digest = file_sha(path)
    man = json.loads(path.read_text())
    if REHEARSAL:
        require(man['status'] == 'rehearsal_inputs_not_evidence', 'Not the rehearsal inputs')
    else:
        require(man['status'] == 'prepared_intensity_inputs_no_model_results', 'Not the inputs of the study')
        require(INPUTS_SHA is None or digest == INPUTS_SHA, 'The manifest of the inputs differs from its pin')
        require(DESIGN_SHA is None or man['design_sha256'] == DESIGN_SHA, 'The inputs were built under another design')
    return man, digest


def load_world(world):
    """Training seed, evaluation SHA-256 and the 192 evaluation contexts of a world, through the frozen loaders."""
    man = STATE.get('manifest') or inputs_manifest()[0]
    if REHEARSAL:
        meta, contexts = PILOT_LOAD_WORLD(world)
        seed, digest = int(meta['training_seed']), meta['evaluation_sha256']
    else:
        meta, contexts = M.load_world(world)
        seed, digest = int(meta['training_seed']), meta['evaluation_sha256']
    rec = man['worlds'][world]
    require(rec['training_seed'] == seed and rec['evaluation_sha256'] == digest, f'{world}: the inputs were built from another world')
    return dict(training_seed=seed, evaluation_sha256=digest, manifest=man), contexts


def load_policy(world, meta, policy, input_set=None, steps=None):
    """Fragments and batches of one input set and policy. The execution code calls this with (world, meta, policy); the
    input set and the steps are those of the job that main is running."""
    input_set = input_set or STATE['job']['input_set']
    steps = steps or STATE['job']['steps']
    man, directory = meta['manifest'], inputs_dir() / world / input_set / policy
    for name in ('train.npz', 'schedule.json'):
        require(file_sha(directory / name) == man['files'][f'{world}/{input_set}/{policy}/{name}'], f'{world}/{input_set}/{policy}/{name} changed')
    with np.load(directory / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    sched = json.loads((directory / 'schedule.json').read_text())
    require(sched['policy'] == policy and sched.get('input_set', 'B') == input_set, 'Schedule belongs to another policy or input set')
    batches = [list(map(int, b['fragment_ids'])) for b in sched['batches']]
    require(frag.ndim == 2 and frag.shape[1] == P.C_LEN + P.H_LEN and len(frag) == sched['fragments'] and np.isfinite(frag).all(), 'Fragments malformed')
    require(len(batches) == steps == P.STEPS and all(len(b) == P.BATCH and len(set(b)) == P.BATCH and min(b) >= 0 and max(b) < len(frag) for b in batches),
            'Schedule malformed or not the steps of the condition')
    return frag, batches


def session_gpu():
    """The GPU of this job's process; one of ALLOWED_GPUS. A session uses one model: the notebook checks it once and stops
    when a job record names another one."""
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    name = torch.cuda.get_device_name(0)
    require(name in ALLOWED_GPUS, 'A session of this study runs on one of: ' + ', '.join(ALLOWED_GPUS) + '; got ' + name)
    return name


def nonfinite_chronos(exc):
    """The execution code has no non-finite rule for Chronos-2: it raises RuntimeError('Nonfinite ...')."""
    return isinstance(exc, RuntimeError) and str(exc).startswith(('Nonfinite', 'No finite nonzero gradient'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    require(REHEARSAL or P.TEST_MODE or (DESIGN_SHA is not None and INPUTS_SHA is not None and d['status'].startswith('frozen')), 'The design of the study is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    man, man_sha = inputs_manifest()
    STATE.update(job=job, manifest=man)
    P.load_world, P.load_policy = load_world, load_policy   # the execution code reads these module globals
    if job['kind'] == 'train':
        P.STEPS = job['steps']                               # read by the execution code when the job runs
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), main_runner_sha256=file_sha(Path(M.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), design_sha256=DESIGN_SHA,
                  inputs_manifest_sha256=man_sha, rehearsal=REHEARSAL, steps_of_execution_code=int(P.STEPS))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if not P.TEST_MODE:
            P.REQUIRED_GPU = session_gpu()                   # as the runner of the station domains: the session's GPU, after the check
        (P.run_chronos_job if job['family'] == 'chronos2' else P.run_adapter_job)(job, out, report)
        report['status'] = 'passed'
    except P.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        if job['kind'] == 'train' and job['family'] == 'chronos2' and nonfinite_chronos(exc):
            report.update(status='nonfinite', nonfinite_message=str(exc), nonfinite=dict(stage='chronos2_execution_code', message=str(exc)))
        else:
            report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
            raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
