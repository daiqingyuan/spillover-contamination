"""Training-mode emulation of Chronos-2 under the conditions B and LM of the exposure-strength study (diagnostic E1b): one job
per invocation.

Design: protocol/gradpred_trainmode_design_v01.json. Jobs of a session:
  reproduce  the first world of the session under B in evaluation mode, with the core of E1 called unchanged
             (scripts/gradpred_core_v01a.emulate_world_direct): the job of E1 once more, for the record
  emulate    one world and condition in training mode (scripts/gradpred_core_v01b.emulate_world_direct_train), the dropout masks
             seeded with the training seed of the world and shared by all batches of a step
Every job, as a job of E1: the inputs of the condition (scripts/run_gradpred_intensity_v01.condition_inputs, called unchanged:
the frozen inputs of the intensity study, every file checked against its manifest, and the main-grid world), the released
state of Chronos-2, the equivalence of the differentiable path with the official forecast (required). Before the replay the
loss of the first control batch at the released parameters is taken in evaluation mode and, with the generators seeded with
the training seed, in training mode, and both are compared with the loss that the control training job of the condition logged
at step 0 (alignment of the forward pass and of the dropout masks; recorded). The median forecasts of F, C, Z and
Z_complement are saved; no score is computed here. The notebook runs the Chronos-2 two-update gate.
Usage: python3 run_gradpred_trainmode_v01.py --session SESSION --list
       python3 run_gradpred_trainmode_v01.py --session SESSION --check-inputs
       python3 run_gradpred_trainmode_v01.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, math, os, random, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_intensity_v01 as RI       # frozen runner of E1: condition inputs, GPU rule, step-0 reference, JSON helper
import gradpred_intensity_inputs_v01 as GI

R, I, P, M = RI.R, RI.I, RI.P, RI.M
DESIGN = ROOT / 'protocol/gradpred_trainmode_design_v01.json'
DESIGN_SHA = '0971e7392c2202ceae96f740806d5076af1d3f77ab758eb57ad84454616d7e8c'  # frozen design (protocol/gradpred_trainmode_freeze_record_v01.json)
FAMILY, CONDITIONS, POLICIES, WORLDS = 'chronos2', ('B', 'LM'), RI.POLICIES, RI.WORLDS
SESSIONS = dict(chronos2_tm_a=WORLDS[:8], chronos2_tm_b=WORLDS[8:])
ALLOWED_GPUS, UNITS = RI.ALLOWED_GPUS, RI.UNITS
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    changed = [k for k, v in d['base'].items() if 'path' in v and file_sha(ROOT / v['path']) != v['sha256']]
    changed += [f'e1_exports/{s}' for s, v in d['base']['e1_exports'].items() if file_sha(ROOT / v['path']) != v['sha256']]
    require(not changed, 'Files pinned by the design changed: ' + ', '.join(changed))
    e1 = RI.design()
    require(d['families'] == [FAMILY] and tuple(d['conditions']) == CONDITIONS and tuple(d['worlds']) == WORLDS and tuple(d['policies']) == POLICIES,
            'Family, conditions, worlds or policies differ from the runner')
    require(all(d['conditions'][c] == e1['conditions'][c] and d['learning_rates'][c][FAMILY] == e1['learning_rates'][c][FAMILY] for c in CONDITIONS)
            and d['base_state_sha256'][FAMILY] == e1['base_state_sha256'][FAMILY], 'Conditions, learning rates or base state differ from E1')
    return d


def job_list(session, d=None):
    require(session in SESSIONS, 'Unknown session')
    d = d or design()
    worlds = SESSIONS[session]
    common = lambda w, c: dict(family=FAMILY, world=w, condition=c, control_input_set=GI.CONTROL_SET[c], input_set=GI.OWN_SET[c],
                               steps=GI.STEPS[GI.OWN_SET[c]], lr=d['learning_rates'][c][FAMILY])
    jobs = [dict(id=f'repro_{FAMILY}_{worlds[0]}_B', kind='reproduce', mode='eval', **common(worlds[0], 'B'))]
    for w in worlds:
        for c in CONDITIONS:
            jobs.append(dict(id=f'emutrain_{FAMILY}_{w}_{c}', kind='emulate', mode='train', **common(w, c)))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def check_inputs(session):
    out = {}
    for j in job_list(session):
        X = RI.condition_inputs(j['world'], j['condition'])
        out[j['id']] = dict(first_probe=X['ren']['first_probe'], rounds=X['ren']['rounds'], steps=len(X['ren']['batches']),
                            fragments=int(X['ren']['frag'].shape[0]), steps_checked=X['steps_checked'],
                            exposed_units={z: int(m.sum()) for z, m in X['masks'].items()},
                            renumbered_batches_sha256=X['renumbered_batches_sha256'], renumbered_fragments_sha256=X['renumbered_fragments_sha256'])
    return out


def step0(adapter, G, torch, frag, ids, seed, ref, tolerance):
    """The loss and gradient norm of the first control batch at the released parameters, in evaluation mode and, with the
    generators seeded with the training seed, in training mode; against the values the control training job logged at step 0."""
    loss_eval, norm_eval = G.batch_loss_and_gradient_norm(adapter, frag, ids, P.C_LEN)
    torch.manual_seed(seed)
    adapter.module.train()
    try:
        loss_train, norm_train = G.batch_loss_and_gradient_norm(adapter, frag, ids, P.C_LEN)
    finally:
        adapter.module.eval()
    require(all(math.isfinite(x) for x in (loss_eval, norm_eval, loss_train, norm_train)), 'Non-finite loss or gradient at step 0')
    ratio = loss_train / ref['loss']
    return dict(reference_job=ref['job'], loss_logged=ref['loss'], loss_eval=loss_eval, loss_train=loss_train, loss_ratio_eval=loss_eval / ref['loss'],
                loss_ratio_train=ratio, grad_norm_logged=ref['grad_norm'], grad_norm_eval=norm_eval, grad_norm_train=norm_train,
                tolerance=tolerance, aligned=bool(abs(ratio - 1) <= tolerance), gated=False)


def run_job(job, out, report):
    import torch
    import gradpred_core_v01 as G
    import gradpred_core_v01a as GA
    import gradpred_core_v01b as GB
    d, world, condition = design(), job['world'], job['condition']
    report['gpu'] = RI.gpu_name(torch)
    report['environment'] = P.environment(torch)
    X = RI.condition_inputs(world, condition)
    ren = X['ren']
    report.update(inputs=dict(first_probe=ren['first_probe'], rounds=ren['rounds'], steps=len(ren['batches']), fragments=int(ren['frag'].shape[0]),
                              steps_checked=X['steps_checked'], renumbered_batches_sha256=X['renumbered_batches_sha256'],
                              renumbered_fragments_sha256=X['renumbered_fragments_sha256']))
    seed = X['training_seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    import controlled_training_cuda_runtime as rt
    report['versions'] = rt.verify_source_pins()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    adapter = R.Chronos2GradAdapter(P.chronos_snapshot(), eval_batch=P.BATCH)
    state = lambda: rt.state_snapshot(adapter.module)['sha256']
    torch.cuda.reset_peak_memory_stats(0)
    initial = state()
    require(initial == d['base_state_sha256'][FAMILY], 'Base state differs from the released model')
    require(not adapter.module.training, 'The model is not in evaluation mode before the job')
    report.update(training_seed=seed, evaluation_sha256=X['evaluation_sha256'], exposed_units={z: int(m.sum()) for z, m in X['masks'].items()},
                  load_seconds=time.monotonic() - t0, initial_state_sha256=initial, parameter_count=sum(p.numel() for p in adapter.parameters()))
    eq = R.equivalence(adapter, X['contexts'], torch)
    report['equivalence'] = eq
    require(eq['max_rel'] <= d['emulation']['equivalence']['tolerance'], 'Differentiable path differs from the official forecast')
    key = GI.CONTROL_SET[condition] if condition not in ('LP', 'LM') else condition
    ref = RI.step0_reference()['values'][FAMILY][world][key]
    report['step0'] = step0(adapter, G, torch, ren['frag'], ren['batches'][0], seed, ref, d['emulation']['step0_alignment']['tolerance'])
    require(state() == initial and not adapter.module.training, 'Step 0 changed the base state or the mode')
    kw = dict(c_len=P.C_LEN, first_probe=ren['first_probe'], rounds=ren['rounds'], state_bytes=d['emulation']['replay_state_bytes'],
              progress=lambda msg: print(json.dumps(dict(job=job['id'], progress=msg)), flush=True))
    if job['mode'] == 'eval':
        arrays, info = GA.emulate_world_direct(adapter, job['lr'], ren['frag'], ren['batches'], X['true_frag'], X['masks'], X['contexts'], **kw)
    else:
        arrays, info = GB.emulate_world_direct_train(adapter, job['lr'], ren['frag'], ren['batches'], X['true_frag'], X['masks'], X['contexts'], seed, **kw)
        require(info['rng_consumption_equal'] is True and info['dropout_rate_config'] == 0.1, 'Dropout or the generator of the replay differ from the design')
    torch.cuda.synchronize()
    require(state() == initial and not adapter.module.training, 'The emulation changed the base state or the mode')
    require(set(arrays) == {'F', 'C', *POLICIES}, 'Unexpected emulation arrays')
    for k, v in arrays.items():
        require(v.shape == (3, UNITS, P.H_LEN) and v.dtype == np.float32 and np.isfinite(v).all(), 'Emulation array malformed: ' + k)
    tmp = out / 'emulation.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'emulation.npz')
    nulls = [0]
    info = RI.finite_json(info, nulls)
    report['nonfinite_diagnostics_written_as_null'] = nulls[0]
    write_json(out / 'emulation_info.json', info)
    report.update(emulation=dict(file_sha256=file_sha(out / 'emulation.npz'), info_sha256=file_sha(out / 'emulation_info.json'),
                                 array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                  mode=info['mode'], seconds=info['seconds'], composition=info['composition'], row_independence=info['row_independence'],
                  replay_passes=info['replay_passes'], backward_calls=info['backward_calls'],
                  displacement_norm={z: info['policies'][z]['displacement_norm'] for z in info['policies']}, first_step=info['control_steps'][0],
                  dropout=dict(rates=info.get('dropout_rates'), config=info.get('dropout_rate_config'), rng_consumption_equal=info.get('rng_consumption_equal')),
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    if a.check_inputs:
        print(json.dumps(check_inputs(a.session)))
        return
    require((DESIGN_SHA is not None and d['status'].startswith('frozen')) or P.TEST_MODE, 'The design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), test_mode=P.TEST_MODE, runner_sha256=file_sha(Path(__file__)),
                  e1_runner_sha256=file_sha(Path(RI.__file__)), inputs_module_sha256=file_sha(ROOT / 'scripts/gradpred_intensity_inputs_v01.py'),
                  core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01b.py'), e1_core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01a.py'),
                  frozen_core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01.py'), wiki_runner_sha256=file_sha(Path(R.__file__)),
                  intensity_runner_sha256=file_sha(Path(I.__file__)), main_runner_sha256=file_sha(Path(M.__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), design_sha256=DESIGN_SHA, e1_design_sha256=RI.DESIGN_SHA,
                  step0_reference_sha256=RI.STEP0_SHA)
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        run_job(job, out, report)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        nulls = [0]
        report = RI.finite_json(report, nulls)
        report['nonfinite_record_values_written_as_null'] = nulls[0]
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
