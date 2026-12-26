"""Amendment A of the frozen-gradient emulation, TiRex: one job per invocation.

Amendment: protocol/gradpred_wiki_design_v01_amendment_a.json to protocol/gradpred_wiki_design_v01.json. The sessions
tirex_a1 (world_09..16) and tirex_a2 (world_01..08) replace the session 'tirex' of the frozen runner, which stopped
at its third world on the additivity rule. A job differs from a job of the frozen runner
(scripts/run_gradpred_wiki_v01.py) in one respect: the gradient of every policy batch is taken directly
(scripts/gradpred_core_v01a.emulate_world_direct) instead of being composed from one-series gradients, and the
composition is recorded, not required. The world input checks, the base-state rule, the equivalence record, the step-0
gate, the forecasts and the saved arrays are those of the frozen runner, imported or repeated unchanged.
Usage: python3 run_gradpred_wiki_v01a.py --session SESSION --list
       python3 run_gradpred_wiki_v01a.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from pathlib import Path
import argparse, json, random, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_wiki_v01 as R

M, P = R.M, R.P
AMENDMENT = ROOT / 'protocol/gradpred_wiki_design_v01_amendment_a.json'
AMENDMENT_SHA = '3da85dd5a17654c107c747940fe0149deb328225f682a6fe4c801bbd679a824a'  # frozen amendment (protocol/gradpred_wiki_amendment_a_freeze_record_v01.json)
SESSIONS = dict(tirex_a1=('tirex', M.NEW), tirex_a2=('tirex', M.OLD))
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def amendment():
    a = json.loads(AMENDMENT.read_text())
    if AMENDMENT_SHA is not None:
        require(file_sha(AMENDMENT) == AMENDMENT_SHA, 'Frozen amendment changed')
    require(a['design_sha256'] == R.DESIGN_SHA, 'Amendment refers to another design')
    return a


def job_list(session, a=None):
    """Frozen order: the adapter gate, then the worlds of the session."""
    require(session in SESSIONS, 'Unknown session')
    a = a or amendment()
    d, main = R.design(), M.design()
    family, worlds = SESSIONS[session]
    require(a['sessions'][session] == dict(family=family, worlds=list(worlds)), 'Session differs from the amendment')
    lr = M.learning_rate(main, family)
    require(lr == d['learning_rates'][family], 'Learning rate differs from the design')
    return [dict(id=f'gate_{family}', kind='gate', family=family)] + [
        dict(id=f'emu_{family}_{w}', kind='emulate', family=family, world=w, lr=lr, mode='direct') for w in worlds]


def run_emulation(job, out, report):
    import torch
    import gradpred_core_v01 as G
    import gradpred_core_v01a as GA
    import tpami_model_adapters_v01 as A
    family, world = job['family'], job['world']
    d = R.design()
    E = d['emulation']
    require(family != 'chronos2', 'The amendment covers the adapter families only')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    require(torch.cuda.get_device_name(0) == R.REQUIRED_GPU, 'The emulation runs on the main-grid GPU model: ' + R.REQUIRED_GPU)
    report['environment'] = P.environment(torch)
    W = R.world_inputs(world)
    seed = int(W['training_seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    A.set_determinism()
    report['pins'] = A.PINS[family]
    adapter = A.build(family, device='cuda:0', eval_batch=P.BATCH)
    adapter.module.eval()
    state = adapter.state_sha256
    torch.cuda.reset_peak_memory_stats(0)
    initial = state()
    require(initial == d['base_state_sha256'][family], 'Base state differs from the main grid: ' + family)
    report.update(training_seed=seed, evaluation_sha256=W['evaluation_sha256'], exposed_units={z: int(m.sum()) for z, m in W['masks'].items()},
                  load_seconds=time.monotonic() - t0, initial_state_sha256=initial, training_mode=bool(adapter.module.training),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    require(not adapter.module.training, 'The emulation takes gradients in evaluation mode')
    eq = R.equivalence(adapter, W['contexts'], torch)
    report['equivalence'] = eq
    require(family not in E['equivalence']['required_for'] or eq['max_rel'] <= E['equivalence']['tolerance'],
            'Differentiable path differs from the official forecast')
    ref, gate = d['main_grid_control_step0'][family][world], E['step0_gate']
    loss0, norm0 = G.batch_loss_and_gradient_norm(adapter, W['frag_c'], W['batches'][0], P.C_LEN)
    report['step0'] = dict(loss_logged=ref['loss'], loss_emulated=loss0, grad_norm_logged=ref['grad_norm'], grad_norm_emulated=norm0,
                           gated=family in gate['families'])
    if family in gate['families']:
        require(abs(loss0 / ref['loss'] - 1) <= gate['tolerance'] and abs(norm0 / ref['grad_norm'] - 1) <= gate['tolerance'],
                'Step 0 of the control differs from the main-grid training log')
    arrays, info = GA.emulate_world_direct(adapter, job['lr'], W['frag_c'], W['batches'], W['true_frag'], W['masks'], W['contexts'],
                                           c_len=P.C_LEN, first_probe=R.FIRST_PROBE, state_bytes=E['replay_state_bytes'],
                                           progress=lambda msg: print(json.dumps(dict(job=job['id'], progress=msg)), flush=True))
    torch.cuda.synchronize()
    require(state() == initial and not adapter.module.training, 'The emulation changed the base state or the mode')
    require(set(arrays) == {'F', 'C', *R.TREATED}, 'Unexpected emulation arrays')
    for k, v in arrays.items():
        require(v.shape == (3, R.UNITS, P.H_LEN) and v.dtype == np.float32 and np.isfinite(v).all(), 'Emulation array malformed: ' + k)
    first = info['control_steps'][0]
    tmp = out / 'emulation.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'emulation.npz')
    write_json(out / 'emulation_info.json', info)
    report.update(emulation=dict(file_sha256=file_sha(out / 'emulation.npz'), info_sha256=file_sha(out / 'emulation_info.json'),
                                 array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                  mode=info['mode'], seconds=info['seconds'], additivity=info['composition'], row_independence=info['row_independence'],
                  replay_passes=info['replay_passes'], delta_cache=info['delta_cache'], backward_calls=info['backward_calls'],
                  control_displacement_norm=info['policies']['C']['displacement_norm'], first_step=first,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    am = amendment()
    if a.list:
        print(json.dumps(job_list(a.session, am)))
        return
    require(AMENDMENT_SHA is not None, 'The amendment is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, am)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=file_sha(Path(__file__)),
                  core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01a.py'), frozen_runner_sha256=file_sha(Path(R.__file__)),
                  frozen_core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01.py'), main_runner_sha256=file_sha(Path(M.__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'),
                  design_sha256=R.DESIGN_SHA, amendment_sha256=AMENDMENT_SHA, main_grid_design_sha256=M.DESIGN_SHA)
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        (P.run_adapter_job if job['kind'] == 'gate' else run_emulation)(job, out, report)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=R.now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
