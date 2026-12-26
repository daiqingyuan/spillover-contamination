"""Runner of the calculation without training on the worlds of cell a of the confirmatory experiment of the language-model
variants study (E9; protocol/llm_variants_confirmatory_design_v01.json). One process per job. Draft; frozen with that
design. No model is trained. The runs give the predictions of cell a, which are recorded and registered before any training
of the design.

Session <family>_variants_emulation, jobs in this order (the eight worlds of cell a):
  gate_<family>                        the engineering gate of the pilot runner of the module on the first world
  f_eval_<family>_<world>              the released weights on the 64 units of every world
  emu_<family>_<world>_<policy>        gradient emulation at the learning rate r0 of the family; worlds in order; policies C,
                                       Z, Z_complement, Q
  emu_<family>_<first world>_C_again   the first emulation job once more: identical bit for bit (required)
  emu10_<family>_<first world>_Z       the emulation of that world and policy at ten times the learning rate
The gate and the F evaluations are handed unchanged to run_model_job of the frozen pilot runner of the module. An emulation
job is run_emulation of the frozen runner of the calculation without training (scripts/run_llm_variants_precheck_v01.py),
unchanged: the gradients of the batches of the world and policy at the released weights, the displacement of the optimizer
for them, the released weights plus the displacement evaluated on the 64 units (evaluation.npz), and the released weights
plus ten times the displacement evaluated once more (evaluation_x10.npz). In cell a the strong learning rate H of every
family is ten times r0, so evaluation.npz gives the prediction for r0 and evaluation_x10.npz the prediction for H. The job
emu10 runs the emulation at ten times the learning rate directly; its record holds the differences between its unit losses
and those of evaluation_x10.npz of the same world and policy (reported; no tolerance is required). A job with a non-finite
loss or gradient norm, or with non-finite losses of the emulated model, ends with the status nonfinite and the session goes
on; non-finite losses at ten times the displacement alone are recorded (evaluation_scaled.finite) and leave the job passed.

LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds from --worlds; not evidence).
Usage: python3 run_llm_variants_emulation_v01.py --session S --list | --job ID --out DIR [--worlds DIR]
"""
from pathlib import Path
import argparse, json, math, sys, time, traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_confirmatory_v01 as K          # the design, the worlds and the learning rates of the experiment
import run_llm_variants_precheck_v01 as P              # run_emulation, scaled_comparison (unchanged)

R, E = P.R, P.E
ROOT = R.ROOT
SUFFIX, CELL, PART = '_variants_emulation', 'a', 'confirm_a1'
SCALE, SCALED_FILE = P.SCALE, P.SCALED_FILE
require = R.require


def design():
    d = K.design()
    if not R.TEST_MODE:
        b = d['base']
        require(R.file_sha(P.__file__) == b['precheck_runner_sha256'] and R.file_sha(E.__file__) == b['emulation_sha256'],
                'The runner of the calculation without training or the emulation module is not the pinned file')
    e = d['emulation']
    require(K.R is R and e['cell'] == CELL and e['learning_rate'] == 'r0' and e['displacement_scales'] == [1, SCALE] and tuple(e['policies']) == K.POLICIES
            and d['predictions']['cell'] == CELL and d['predictions']['scales'] == dict(r0=1, H=SCALE)
            and all(math.isclose(v['H'][CELL], SCALE * v['r0'], rel_tol=1e-9) for v in d['learning_rates'].values()), 'The emulation of the design is not the emulation of this runner')
    return d


def sessions(d):
    return [family + SUFFIX for family in d['families']]


def worlds(d):
    return list(d['worlds']['cells'][CELL])


def open_worlds(d, worlds_dir=None):
    """The manifest of the worlds of the experiment (K.open_worlds); the eight worlds of cell a must be in it."""
    man = K.open_worlds(d, PART, worlds_dir)
    require(all(k in man['world_keys'] for k in worlds(d)), 'The worlds belong to another design')
    return man


def job_list(session, d):
    require(session in sessions(d), 'Unknown session')
    family = session[:-len(SUFFIX)]
    keys, lr = worlds(d), d['learning_rates'][family]['r0']
    work = lambda w, p: dict(id=f'emu_{family}_{w}_{p}', kind='emu', stage='A', family=family, world=w, policy=p, lr=lr)
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=keys[0])]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w) for w in keys]
    jobs += [work(w, p) for w in keys for p in K.POLICIES]
    first, scaled = work(keys[0], K.POLICIES[0]), work(keys[0], 'Z')
    jobs.append(dict(first, id=first['id'] + '_again', same_as=first['id']))
    jobs.append(dict(scaled, id=f'emu10_{family}_{keys[0]}_Z', kind='emu10', lr=SCALE * lr, scaled_job=scaled['id']))
    return jobs


def same_run(first, report):
    """True when a repeated emulation job equals its first run bit for bit."""
    return bool(first['final_state_sha256'] == report['final_state_sha256'] and first['losses'] == report['losses']
                and first['grad_norms_before_clipping'] == report['grad_norms_before_clipping'] and first['evaluation']['arrays'] == report['evaluation']['arrays']
                and first['scaled_state_sha256'] == report['scaled_state_sha256'] and first['evaluation_scaled']['arrays'] == report['evaluation_scaled']['arrays'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    d = design()
    jobs = job_list(a.session, d)
    if a.list:
        print(json.dumps(jobs))
        return
    open_worlds(d, a.worlds)
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__), design_sha256=R.file_sha(K.DESIGN),
                  design_frozen=K.DESIGN_SHA is not None, confirmatory_runner_sha256=R.file_sha(K.__file__), precheck_runner_sha256=R.file_sha(P.__file__),
                  pilot_runner_sha256=R.file_sha(R.__file__), emulation_sha256=R.file_sha(E.__file__), rehearsal=False,
                  worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] in ('emu', 'emu10'):
            P.run_emulation(job, out, a.out, report, d)
        else:
            R.run_model_job(job, out, a.out, report, d)
        if job.get('same_as') is not None:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated job is missing or did not pass')
            same = same_run(first, report)
            report['repeat'] = dict(of=job['same_as'], identical=same)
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
