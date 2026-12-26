"""GPU rehearsal of the gradient emulation of the language-model module. Not evidence; one job per family.

Question: does an emulation job (scripts/llm_module_emulation_v01.py: five tensors of the size of the parameters) fit on
the GPU of the training sessions, and how close is the emulated model to the trained one at the learning rate fixed for
the family? The job uses the pilot world pilot_01 and policy C only: the 256 training fragments of C are background and
reserve pages, and the evaluation reads the first 64 background fragments. No evaluation unit and no article of 2026 is
read. Session <family>_emu_rehearsal, one job emu_rehearsal_<family>:
  1 the released weights (FP32); token losses of the 64 background fragments
  2 the emulation of the 96 steps of C at the learning rate of evidence/llm_module_v01/lr_extension/SELECTION.json; peak
    memory and seconds; the parameters must be unchanged afterwards
  3 the emulated model (released + displacement): token losses of the same fragments; then the released weights are restored
  4 the training of the same 96 steps (train of the frozen pilot runner): peak memory and seconds; token losses
  5 comparison: step 0 of emulation and training (identical loss and gradient norm required), the two displacements,
    and the changes of the fragment losses
The record has the fields that the gate cell of the pilot notebooks prints (gate.differences, peak_cuda_allocated_bytes).
LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds from --worlds).
Usage: python3 run_llm_module_emulation_rehearsal_v01.py --session S --list | --job ID --out DIR [--worlds DIR]
"""
from pathlib import Path
import argparse, json, time, traceback

import numpy as np

import llm_module_emulation_v01 as E
import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
SELECTION = ROOT / 'evidence/llm_module_v01/lr_extension/SELECTION.json'
SUFFIX, WORLD, POLICY = '_emu_rehearsal', 'pilot_01', 'C'
require = R.require


def sessions(d):
    return [f'{family}{SUFFIX}' for family in d['families']]


def job_list(session, d):
    require(session in sessions(d), 'Unknown session')
    family = session[:-len(SUFFIX)]
    return [dict(id=f'emu_rehearsal_{family}', kind='gate', family=family, world=WORLD, policy=POLICY)]


def run_job(job, report, d):
    import torch
    R.set_determinism(torch)
    gpu = not R.TEST_MODE
    if gpu:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) in R.ALLOWED_GPUS, 'The GPU is not one of ' + ', '.join(R.ALLOWED_GPUS))
    family = job['family']
    lr = json.loads(SELECTION.read_text())['families'][family]['selected_lr']
    steps = R.STEPS if gpu else R.TEST_STEPS
    report.update(environment=R.environment(torch), test_mode=R.TEST_MODE, rehearsal=True, device=R.DEVICE, lr=lr, steps=steps)
    meta, arrays = R.load_world(job['world'])
    frag = R.policy_fragments(arrays, family, job['policy'])
    batches = [[frag[int(i)] for i in ids] for ids in arrays['schedule']][:steps]
    probe, ones = frag[:R.UNITS], [1] * R.UNITS
    seed = int(meta['training_seed'])
    model, info = R.load_model(family, d)
    initial = R.state_sha(model)
    params = list(model.parameters())
    base = [p.detach().to('cpu').clone() for p in params]
    report.update(model=info, initial_state_sha256=initial, parameter_count=int(sum(p.numel() for p in params)), fragments='policy C of pilot_01: background and reserve pages')
    peak = lambda: torch.cuda.max_memory_allocated(0) if gpu else None

    def seeded():
        torch.manual_seed(seed)
        if gpu:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)

    ev_f = R.evaluate(torch, model, probe, ones, ones)
    seeded()
    t0 = time.monotonic()
    try:
        delta, log_e, bad_e = E.emulate(torch, model, batches, lr, R.STEPS)
    except RuntimeError as exc:                             # out of memory included
        report.update(emulation_error=str(exc)[:2000], peak_cuda_allocated_bytes=peak(), cuda_total_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None)
        raise
    if gpu:
        torch.cuda.synchronize()
    emu = dict(seconds=time.monotonic() - t0, peak_cuda_allocated_bytes=peak(), steps_completed=len(log_e), nonfinite=bad_e,
               losses=[x[0] for x in log_e], grad_norms_before_clipping=[x[1] for x in log_e])
    require(bad_e is None and len(log_e) == steps, 'The emulation did not complete')
    require(R.state_sha(model) == initial, 'The emulation changed the parameters of the model')
    delta = [x.to('cpu') for x in delta]
    if gpu:
        torch.cuda.empty_cache()
    E.apply_displacement(torch, model, delta)
    emu['state_sha256'] = R.state_sha(model)
    ev_e = R.evaluate(torch, model, probe, ones, ones)
    with torch.no_grad():
        for p, b in zip(params, base):
            p.copy_(b.to(p.device))
    require(R.state_sha(model) == initial, 'The released weights were not restored')
    seeded()
    t1 = time.monotonic()
    log_t, bad_t = R.train(torch, model, batches, lr, R.STEPS)
    if gpu:
        torch.cuda.synchronize()
    trn = dict(seconds=time.monotonic() - t1, peak_cuda_allocated_bytes=peak(), steps_completed=len(log_t), nonfinite=bad_t, state_sha256=R.state_sha(model),
               losses=[x[0] for x in log_t], grad_norms_before_clipping=[x[1] for x in log_t])
    require(bad_t is None and len(log_t) == steps, 'The training did not complete')
    ev_t = R.evaluate(torch, model, probe, ones, ones)
    with torch.no_grad():
        moved = [p.detach().to('cpu') - b for p, b in zip(params, base)]
    disp = E.compare_displacements(torch, moved, delta)
    ce, ct = ev_e['loss_all'] - ev_f['loss_all'], ev_t['loss_all'] - ev_f['loss_all']          # change of the mean token loss of each of the 64 fragments
    finite = bool(all(np.isfinite(v['token_nll']).all() for v in (ev_f, ev_e, ev_t)))
    differences = dict(displacement_relative_l2=disp['relative_l2_difference'], displacement_cosine=disp['cosine'],
                       share_parameters_unmoved_in_training_only=disp['share_unmoved_in_training_only'],
                       mean_loss_change_emulated=float(ce.mean()), mean_loss_change_trained=float(ct.mean()),
                       mean_loss_change_relative_difference=float((ce.mean() - ct.mean()) / abs(ct.mean())) if ct.mean() != 0 else None,
                       fragment_loss_change_correlation=float(np.corrcoef(ce, ct)[0, 1]) if ce.std() > 0 and ct.std() > 0 else None,
                       fragment_loss_change_largest_difference=float(np.max(np.abs(ce - ct))), token_loss_largest_difference=float(np.max(np.abs(ev_e['token_nll'] - ev_t['token_nll']))))
    step0 = log_e[0][:2] == log_t[0][:2]
    ok = finite and step0
    report.update(gate=dict(differences=differences, displacement=disp, emulation=emu, training=trn, step0_identical=bool(step0),
                            mean_token_loss_released=float(ev_f['loss_all'].mean()), token_losses_finite=finite),
                  gate_passed=bool(ok), peak_cuda_allocated_bytes=emu['peak_cuda_allocated_bytes'],
                  cuda_total_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None)
    require(ok, 'The emulation rehearsal did not pass its engineering conditions for ' + family)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    require(not R.REHEARSAL, 'LLM_PILOT_REHEARSAL is the rehearsal of the pilot gates, not this one')
    d = R.design()
    R.open_worlds(d, a.worlds)
    jobs = job_list(a.session, d)
    if a.list:
        print(json.dumps(jobs))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__), emulation_sha256=R.file_sha(E.__file__),
                  pilot_runner_sha256=R.file_sha(R.__file__), pilot_design_sha256=R.file_sha(R.DESIGN), selection_sha256=R.file_sha(SELECTION),
                  worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'), not_evidence=True)
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        run_job(job, report, d)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc)[:4000], traceback=traceback.format_exc()[-6000:])
        raise
    finally:
        report.update(finished_utc=R.now(), elapsed_seconds=time.monotonic() - t0)
        R.write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
