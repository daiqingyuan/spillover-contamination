"""Runner of the calculation without training of the language-model variants study (E9;
protocol/llm_variants_precheck_design_v01.json). One process per job. Draft; frozen with that design. No model is trained.

Session <family>_precheck, jobs in this order (worlds a_01 .. d_03 of the pinned worlds manifest):
  gate_<family>                        the engineering gate of the pilot runner on the first world
  f_eval_<family>_<world>              the released weights on the 64 units of every world
  emu_<family>_<world>_<policy>        gradient emulation (scripts/llm_module_emulation_v01.py, unchanged) at the learning
                                       rate of the family; worlds in order; policies C, Z, Z_complement, Q
  emu_<family>_<first world>_C_again   the first emulation job once more: identical bit for bit (required)
  emu10_<family>_<first world>_Z       the emulation of that world and policy at ten times the learning rate
The gate and the F evaluations are handed unchanged to run_model_job of the frozen pilot runner. An emulation job loads the
released weights, takes the batches and the seed of the world and policy, runs emulate(), checks that the parameters are
unchanged, adds the displacement and evaluates the 64 units as the module does (evaluation.npz); it then adds SCALE - 1
times the displacement again, so that the model is the released weights plus SCALE times the displacement, and evaluates
once more (evaluation_x10.npz). The weights are never updated during the emulation and the weight decay is 0, so the
displacement is proportional to the learning rate; the job emu10 runs the emulation at SCALE times the learning rate
directly, and its record holds the differences between its unit losses and those of evaluation_x10.npz of the same world
and policy (reported; no tolerance is required). A job with a non-finite loss or gradient norm, or with non-finite losses
of the emulated model, ends with the status nonfinite and the session goes on; non-finite losses at SCALE times the
displacement alone are recorded (evaluation_scaled.finite) and leave the job passed.

LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds from --worlds; not evidence).
Usage: python3 run_llm_variants_precheck_v01.py --session S --list | --job ID --out DIR [--worlds DIR]
"""
from pathlib import Path
import argparse, json, math, sys, time, traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_module_emulation_v01 as E
import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
DESIGN = ROOT / 'protocol/llm_variants_precheck_design_v01.json'
DESIGN_SHA = '243649f11f9d9b340c7d20e1ea8c76ceebaaf973f6473148ef502444e5cb1f76'      # frozen design (protocol/llm_variants_precheck_freeze_record_v01.json)
PIN = ROOT / 'protocol/llm_variants_precheck_worlds_pin_v01.json'
SUFFIX, SCALE = '_precheck', 10
SCALED_FILE = 'evaluation_x10.npz'
require = R.require


def design():
    require(not R.REHEARSAL, 'The rehearsal mode of the pilot runner is not used by this runner')
    require(DESIGN_SHA is None or R.file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen one')
    require(DESIGN_SHA is not None or R.TEST_MODE, 'The design is not frozen; only the test mode runs')
    d = json.loads(DESIGN.read_text())
    if not R.TEST_MODE:
        b = d['base']
        require(R.file_sha(R.__file__) == b['pilot_runner_sha256'] and R.file_sha(E.__file__) == b['emulation_sha256'], 'The pilot runner or the emulation module is not the pinned file')
    require(d['training']['steps'] == R.STEPS and d['training']['batch_size'] == R.BATCH and d['displacement_scales'] == [1, SCALE],
            'The recipe of the design is not the recipe of this runner')
    return d


def open_worlds(d, worlds_dir=None):
    """The worlds manifest; outside the test mode it must be the manifest of the worlds pin."""
    require(worlds_dir is None or R.TEST_MODE, '--worlds is accepted only in the test mode')
    wdir = Path(worlds_dir) if worlds_dir is not None else ROOT / d['worlds']['folder']
    man = json.loads((wdir / 'manifest.json').read_text())
    if not R.TEST_MODE:
        pin = json.loads(PIN.read_text())
        require(R.file_sha(wdir / 'manifest.json') == pin['worlds_manifest_sha256'] and pin['design_sha256'] == R.file_sha(DESIGN), 'The worlds manifest is not the one of the worlds pin')
        require(man['mode'] == 'precheck' and man['status'] == 'built' and man['design_frozen'], 'The worlds are not built worlds of the frozen design')
    require(man['master_seed'] == d['master_seed'] and set(man['families']) == set(d['families']) and set(d['policies']) <= set(man['policies'])
            and man['world_keys'] == d['worlds']['keys'], 'The worlds belong to another design')
    R.STATE.update(worlds_dir=wdir, manifest=man)
    return man


def sessions(d):
    return [family + SUFFIX for family in d['families']]


def job_list(session, d, man):
    require(session in sessions(d), 'Unknown session')
    family = session[:-len(SUFFIX)]
    worlds, lr = man['world_keys'], d['families'][family]['learning_rate']
    work = lambda w, p: dict(id=f'emu_{family}_{w}_{p}', kind='emu', stage='A', family=family, world=w, policy=p, lr=lr)
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=worlds[0])]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w) for w in worlds]
    jobs += [work(w, p) for w in worlds for p in d['policies']]
    first, scaled = work(worlds[0], d['policies'][0]), work(worlds[0], 'Z')
    jobs.append(dict(first, id=first['id'] + '_again', same_as=first['id']))
    jobs.append(dict(scaled, id=f'emu10_{family}_{worlds[0]}_Z', kind='emu10', lr=SCALE * lr, scaled_job=scaled['id']))
    return jobs


def save_named(out, ev, name):
    np.savez(out / name, **ev)
    return dict(file=name, sha256=R.file_sha(out / name), arrays={k: R.array_hash(v) for k, v in ev.items()},
                mean_loss_target=float(ev['loss_target'].mean()), finite=bool(all(np.isfinite(v).all() for v in ev.values())))


def run_emulation(job, out, out_root, report, d):
    import torch
    R.set_determinism(torch)
    gpu = not R.TEST_MODE
    if gpu:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) in R.ALLOWED_GPUS, 'The GPU is not one of ' + ', '.join(R.ALLOWED_GPUS))
        torch.cuda.reset_peak_memory_stats(0)
    family = job['family']
    report.update(environment=R.environment(torch), test_mode=R.TEST_MODE, rehearsal=False, device=R.DEVICE)
    meta, arrays = R.load_world(job['world'])
    units = R.sequences(arrays, family, 'unit')
    starts = arrays[f'{family}__unit_target_start']
    chars = [u['bounds'][1] - u['bounds'][0] for u in meta['units']]
    t0 = time.monotonic()
    model, info = R.load_model(family, d)
    initial = R.state_sha(model)
    report.update(model=info, load_seconds=time.monotonic() - t0, initial_state_sha256=initial, parameter_count=int(sum(p.numel() for p in model.parameters())),
                  world_arrays_sha256=meta['arrays_sha256'])
    steps = R.STEPS if gpu else R.TEST_STEPS
    frag = R.policy_fragments(arrays, family, job['policy'])
    report['intended_batches'] = R.intended_batches(frag, arrays['schedule'])
    batches = [[frag[int(i)] for i in ids] for ids in arrays['schedule']][:steps]
    seed = int(meta['training_seed'])
    torch.manual_seed(seed)
    if gpu:
        torch.cuda.manual_seed_all(seed)
    t1 = time.monotonic()
    delta, log, bad = E.emulate(torch, model, batches, job['lr'], R.STEPS, force_nonfinite=R.TEST_FORCE_NONFINITE == job['id'])
    if gpu:
        torch.cuda.synchronize()
    report.update(training_seed=seed, emulation_seconds=time.monotonic() - t1, steps_completed=len(log), losses=[x[0] for x in log],
                  grad_norms_before_clipping=[x[1] for x in log], learning_rates=[x[2] for x in log],
                  displacement_norm=math.sqrt(sum(float((x.double() ** 2).sum()) for x in delta)), peak_cuda_allocated_bytes_emulation=torch.cuda.max_memory_allocated(0) if gpu else None)
    if bad is not None:
        report['nonfinite'] = bad
        raise R.NonFinite(f"non-finite {bad['stage']} at step {bad['step']}")
    require(len(log) == steps, 'Emulation incomplete')
    require(R.state_sha(model) == initial, 'The emulation changed the parameters of the model')
    require(report['displacement_norm'] > 0, 'The displacement is zero')
    report['parameters_unchanged_by_emulation'] = True
    E.apply_displacement(torch, model, delta)
    report['final_state_sha256'] = R.state_sha(model)                      # the emulated model: released weights + displacement
    t2 = time.monotonic()
    ev = R.evaluate(torch, model, units, starts, chars)
    report.update(evaluation=R.save_evaluation(out, ev))
    require(R.state_sha(model) == report['final_state_sha256'], 'Evaluation changed the emulated state')
    if job['kind'] == 'emu':
        with torch.no_grad():
            for p, x in zip(model.parameters(), delta):
                p.add_(x.to(p.device), alpha=float(SCALE - 1))
        report['scaled_state_sha256'] = R.state_sha(model)                 # released weights + SCALE * displacement
        scaled = R.evaluate(torch, model, units, starts, chars)
        report.update(displacement_scale=SCALE, evaluation_scaled=save_named(out, scaled, SCALED_FILE))
    del delta
    report.update(eval_seconds=time.monotonic() - t2, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if gpu else None)
    if not report['evaluation']['finite']:                 # a non-finite evaluation at SCALE times the displacement is recorded in evaluation_scaled.finite only
        report['nonfinite'] = dict(stage='evaluation', step=None)
        raise R.NonFinite('non-finite losses of the emulated model')
    if job['kind'] == 'emu10':
        report['scaled_comparison'] = scaled_comparison(out_root, job['scaled_job'], ev['loss_target'], report['displacement_norm'])


def scaled_comparison(out_root, scaled_job, direct_losses, direct_norm):
    """The unit losses of the emulation at SCALE times the learning rate against those of SCALE times the displacement of the
    job `scaled_job` (None when that job ended non-finite or its scaled evaluation is not finite)."""
    first = R.read_result(out_root, scaled_job)
    require(first is not None and first['status'] in ('passed', 'nonfinite'), 'The emulation job of the comparison is missing or did not end')
    if first['status'] != 'passed' or not first['evaluation_scaled']['finite']:
        return None
    path = Path(out_root) / 'jobs' / scaled_job / SCALED_FILE
    require(R.file_sha(path) == first['evaluation_scaled']['sha256'], 'Scaled evaluation file changed: ' + scaled_job)
    with np.load(path, allow_pickle=False) as z:
        other = z['loss_target'].astype(np.float64)
    mine = np.asarray(direct_losses, dtype=np.float64)
    return dict(of=scaled_job, displacement_norm_ratio=direct_norm / first['displacement_norm'], max_abs_difference_loss_target=float(np.max(np.abs(mine - other))),
                relative_l2_difference_loss_target=float(np.linalg.norm(mine - other) / np.linalg.norm(other)),
                mean_loss_target_direct=float(mine.mean()), mean_loss_target_scaled=float(other.mean()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    d = design()
    man = open_worlds(d, a.worlds)
    jobs = job_list(a.session, d, man)
    if a.list:
        print(json.dumps(jobs))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__), design_sha256=R.file_sha(DESIGN),
                  design_frozen=DESIGN_SHA is not None, pilot_runner_sha256=R.file_sha(R.__file__), emulation_sha256=R.file_sha(E.__file__), rehearsal=False,
                  worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] in ('emu', 'emu10'):
            run_emulation(job, out, a.out, report, d)
        else:
            R.run_model_job(job, out, a.out, report, d)
        if job.get('same_as') is not None:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated job is missing or did not pass')
            same = (first['final_state_sha256'] == report['final_state_sha256'] and first['losses'] == report['losses']
                    and first['evaluation']['arrays'] == report['evaluation']['arrays']
                    and first['scaled_state_sha256'] == report['scaled_state_sha256']
                    and first['evaluation_scaled']['arrays'] == report['evaluation_scaled']['arrays'])
            report['repeat'] = dict(of=job['same_as'], identical=bool(same))
            require(same, 'The repeat within the session differs: ' + job['same_as'])
        report['status'] = 'passed'
    except R.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=R.now(), elapsed_seconds=time.monotonic() - t0)
        R.write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
