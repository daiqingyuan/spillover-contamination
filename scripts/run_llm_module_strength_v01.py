# E4 copy of scripts/run_llm_module_formal_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/run_llm_module_formal_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Runner of the formal run of the language-model module: emulation sessions and training sessions. One process per job.
Draft; frozen with the formal design (protocol/llm_module_strength_design_v01.json).

Sessions (W pinned formal worlds; part a = the first ceil(W / 2) worlds, part b = the others):
  <family>_emu_a, <family>_emu_b       gradient emulation: no model is trained (scripts/llm_module_emulation_v01.py)
  <family>_train_a, <family>_train_b   training
Jobs of a session, in this order:
  gate_<family>                        the engineering gate of the pilot runner on the first world of the session
  f_eval_<family>_<world>              the released weights on the 64 units of every world of the session
  <kind>_<family>_<world>_<policy>     kind = emu or train; worlds in order; policies C, Z, Z_complement, R, Q, L, S, T
  <first job>_again                    the first emu/train job of the session once more: identical bit for bit (required)
  <first job of part a>_as_in_a        part b only: the first emu/train job of part a once more (compared across sessions)
The gate, the F evaluations and the trainings are handed unchanged to run_model_job of the frozen pilot runner with the
learning rate that the formal design fixes for the family. An emulation job loads the released weights, takes the same
batches and seed as the training job of the same world and policy, runs emulate(), checks that the parameters are
unchanged, adds the displacement and evaluates the 64 units exactly as a training job does.
--resume-after JOB (with --part K): the continuation of an interrupted session. JOB is the last job of the job list above
that the session completed (the gate when it completed no other job). The continuation runs the gate, the first emu/train
job of the session once more when the session had completed it (compared with its first run afterwards), then the jobs
after JOB.
LLM_FORMAL_REHEARSAL=1: the engineering rehearsal, before the formal design is frozen only and never evidence. Sessions
<family>_rehearsal on the first pinned pilot world: the gate, the F evaluation, one emulation job of the control policy and
its repeat, one training job of the control policy. Only the control policy is run, so that no exposure effect can be
formed from a rehearsal.
LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds from --worlds).
Usage: python3 run_llm_module_strength_v01.py --session S [--resume-after JOB --part K] --list | --job ID --out DIR [--worlds DIR]
"""
from pathlib import Path
import argparse, json, math, os, time, traceback

import llm_module_emulation_v01 as E
import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
DESIGN = ROOT / 'protocol/llm_module_strength_design_v01.json'
DESIGN_SHA = '1e1fd82f57edb75c07932d212d223c3063a4527daaea264c0fab25edb5fd99df'      # frozen E4 design (protocol/llm_module_strength_freeze_record_v01.json)
KINDS = dict(emu='emu', train='train')
REHEARSAL = os.environ.get('LLM_FORMAL_REHEARSAL') == '1'
REHEARSAL_SUFFIX = '_rehearsal'
require = R.require


def design():
    require(not R.REHEARSAL, 'The rehearsal mode of the pilot runner is not used by the formal runner')
    require(DESIGN_SHA is None or R.file_sha(DESIGN) == DESIGN_SHA, 'The formal design differs from the frozen one')
    require(DESIGN_SHA is not None or R.TEST_MODE or REHEARSAL, 'The formal design is not frozen; only the test mode and the rehearsal run')
    require(DESIGN_SHA is None or not REHEARSAL, 'The rehearsal runs before the freeze only')
    d = json.loads(DESIGN.read_text())
    if not R.TEST_MODE:
        b = d['base']
        require(R.file_sha(R.__file__) == b['pilot_runner_sha256'] and R.file_sha(E.__file__) == b['emulation_sha256'], 'The pilot runner or the emulation module is not the pinned file')
    require(d['training']['steps'] == R.STEPS and d['training']['batch_size'] == R.BATCH, 'The recipe of the design is not the recipe of the pilot runner')
    return d


def open_worlds(d, worlds_dir=None):
    """The manifest of the formal worlds; outside the test mode it must be the manifest of the worlds pin."""
    require(worlds_dir is None or R.TEST_MODE, '--worlds is accepted only in the test mode')
    if REHEARSAL and worlds_dir is None:                      # the pinned pilot worlds
        base = d['base']
        require(R.file_sha(ROOT / base['pilot_design']) == base['pilot_design_sha256'], 'The pilot design is not the pinned one')
        p = json.loads((ROOT / base['pilot_design']).read_text())
        wdir = ROOT / p['worlds']['folder']
        man = json.loads((wdir / 'manifest.json').read_text())
        require(R.file_sha(wdir / 'manifest.json') == p['input_pins']['worlds_manifest_sha256'] and set(man['families']) == set(d['families']) and man['policies'] == d['policies'],
                'The rehearsal worlds are not the pinned pilot worlds')
        R.STATE.update(worlds_dir=wdir, manifest=man)
        return man
    wdir = Path(worlds_dir) if worlds_dir is not None else ROOT / d['worlds']['folder']
    man = json.loads((wdir / 'manifest.json').read_text())
    if not R.TEST_MODE:
        pin = json.loads((ROOT / d['worlds']['pin']).read_text())
        require(R.file_sha(wdir / 'manifest.json') == pin['worlds_manifest_sha256'] and pin['worlds_design_sha256'] == d['base']['worlds_design_sha256'],
                'The worlds manifest is not the one of the worlds pin')
        require(man['mode'] == 'formal' and man['status'] == 'built' and man['design_frozen'], 'The worlds are not built formal worlds of a frozen design')
    require(man['master_seed'] == d['master_seed'] and set(man['families']) == set(d['families']) and man['policies'] == d['policies'], 'The worlds belong to another design')
    R.STATE.update(worlds_dir=wdir, manifest=man)
    return man


def sessions(d):
    if REHEARSAL:
        return [family + REHEARSAL_SUFFIX for family in d['families']]
    return [f'{family}_{kind}_{part}' for kind in KINDS for family in d['families'] for part in 'ab']


def rehearsal_jobs(session, d, man):
    """The five jobs of the engineering rehearsal of a family, on the first world and with the control policy only."""
    require(session.endswith(REHEARSAL_SUFFIX) and session[:-len(REHEARSAL_SUFFIX)] in d['families'], 'Unknown session')
    family = session[:-len(REHEARSAL_SUFFIX)]
    w, lr = man['world_keys'][0], d['families'][family]['learning_rate']
    work = lambda kind: dict(id=f'{kind}_{family}_{w}_C', kind=kind, stage='A', family=family, world=w, policy='C', lr=lr)
    return [dict(id=f'gate_{family}', kind='gate', family=family, world=w), dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w),
            work('emu'), dict(work('emu'), id=f'emu_{family}_{w}_C_again', same_as=f'emu_{family}_{w}_C'), work('train')]


def parts(man):
    keys = man['world_keys']
    half = math.ceil(len(keys) / 2)
    return dict(a=keys[:half], b=keys[half:])


def base_jobs(session, d, man):
    require(session in sessions(d), 'Unknown session')
    family, kind, part = session.rsplit('_', 2)
    worlds, lr = parts(man)[part], d['families'][family]['learning_rate']
    work = lambda w, p: dict(id=f'{kind}_{family}_{w}_{p}', kind=kind, stage='A', family=family, world=w, policy=p, lr=lr)
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=worlds[0])]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w) for w in worlds]
    jobs += [work(w, p) for w in worlds for p in d['policies']]
    first = work(worlds[0], d['policies'][0])
    jobs.append(dict(first, id=first['id'] + '_again', same_as=first['id']))
    if part == 'b':
        first_a = work(parts(man)['a'][0], d['policies'][0])
        jobs.append(dict(first_a, id=first_a['id'] + '_as_in_a', as_in_session=f'{family}_{kind}_a', as_job=first_a['id']))
    return jobs


def job_list(session, d, man, resume_after=None, part=None):
    if REHEARSAL:
        require(resume_after is None and part is None, 'A rehearsal has no continuation')
        return rehearsal_jobs(session, d, man)
    jobs = base_jobs(session, d, man)
    if resume_after is None:
        require(part is None, '--part needs --resume-after')
        return jobs
    ids = [j['id'] for j in jobs]
    require(resume_after in ids and isinstance(part, int) and part >= 1, 'A continuation names the last completed job of the session and its part number')
    done = ids.index(resume_after)
    work = [j for j in jobs if j['kind'] in KINDS and 'same_as' not in j and 'as_job' not in j]
    again = [dict(work[0], id=f"{work[0]['id']}_resumed{part}", resumed_job=work[0]['id'])] if done >= ids.index(work[0]['id']) else []
    tail = [dict(j, same_as=again[0]['id']) if again and 'same_as' in j else j for j in jobs[done + 1:]]      # the repeat within the continuation refers to its own first job
    return [dict(jobs[0], id=f"{jobs[0]['id']}_resumed{part}")] + again + tail


def run_emulation(job, out, report, d):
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
    report['parameters_unchanged_by_emulation'] = True
    E.apply_displacement(torch, model, delta)
    del delta
    report['final_state_sha256'] = R.state_sha(model)                      # the emulated model: released weights + displacement
    t2 = time.monotonic()
    ev = R.evaluate(torch, model, units, starts, chars)
    report.update(eval_seconds=time.monotonic() - t2, evaluation=R.save_evaluation(out, ev), peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if gpu else None)
    if not report['evaluation']['finite']:
        report['nonfinite'] = dict(stage='evaluation', step=None)
        raise R.NonFinite('non-finite losses of the emulated model')
    require(R.state_sha(model) == report['final_state_sha256'], 'Evaluation changed the emulated state')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--resume-after')
    ap.add_argument('--part', type=int)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    d = design()
    man = open_worlds(d, a.worlds)
    jobs = job_list(a.session, d, man, a.resume_after, a.part)
    if a.list:
        print(json.dumps(jobs))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, part=a.part, resume_after=a.resume_after, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__),
                  design_sha256=R.file_sha(DESIGN), design_frozen=DESIGN_SHA is not None, pilot_runner_sha256=R.file_sha(R.__file__), emulation_sha256=R.file_sha(E.__file__),
                  rehearsal=False, formal_rehearsal=REHEARSAL, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] == 'emu':
            run_emulation(job, out, report, d)
        else:
            R.run_model_job(job, out, a.out, report, d)
        if job.get('same_as') is not None:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated job is missing or did not pass')
            same = (first['final_state_sha256'] == report['final_state_sha256'] and first['losses'] == report['losses']
                    and first['evaluation']['arrays'] == report['evaluation']['arrays'])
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
