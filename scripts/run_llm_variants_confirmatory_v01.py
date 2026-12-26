"""Runner of the confirmatory experiment of the language-model variants study (E9;
protocol/llm_variants_confirmatory_design_v01.json). One process per job. Draft; frozen with that design.

Sessions of a family (cell a: the target is the worked solution and the answer; cell b: the answer):
  <family>_variants_confirm_a1    cell a, the first four worlds of the experiment
  <family>_variants_confirm_a2    cell a, the last four worlds
  <family>_variants_confirm_b     cell b, the eight worlds
  <family>_variants_symbolic      the GSM-Symbolic worlds of cells a and b, at the strong learning rate only (descriptive)
Jobs of a session, in this order:
  gate_<family>                                the engineering gate of the pilot runner of the module on the first world
  f_eval_<family>_<world>                      the released weights on the 64 units of every world of the session
  train_<family>_<world>_<policy>_<rate>       training; worlds in order; rates r0 then H (GSM-Symbolic: H); policies C, Z,
                                               Z_complement, Q. r0 is the learning rate of the module, H the strong learning
                                               rate of the family and cell fixed by the pilot
  train_<family>_<first world>_C_<first rate>_again    the first training job once more: identical bit for bit (required)
The gate is handed unchanged to run_model_job of the frozen pilot runner of the module. A job f_eval or train is run_job of
the frozen runner of the pilot (scripts/run_llm_variants_pilot_v01.py), unchanged: the training of the module with the
learning rate of the job, then the token losses, the teacher-forced record and the greedy generation without a cache with
the stop rule of the answers module. A training job with a non-finite loss or gradient norm, or with non-finite losses of
the trained model, ends with the status nonfinite and the session goes on. No weights are saved.

LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds of the session from --worlds,
token-piece tables from --pieces or a built-in table; not evidence).
Usage: python3 run_llm_variants_confirmatory_v01.py --session S --list | --job ID --out DIR [--worlds DIR] [--pieces DIR]
"""
from pathlib import Path
import argparse, json, sys, time, traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_pilot_v01 as X          # run_job, same_run (unchanged); X.R the pilot runner of the module, X.A the answers module

R, A = X.R, X.A
ROOT = R.ROOT
DESIGN = ROOT / 'protocol/llm_variants_confirmatory_design_v01.json'
DESIGN_SHA = '0de73f0ba250948ad6c4f95cbb0c62341b9743ca2dc58b22a1331c1b69966ff7'      # frozen design (protocol/llm_variants_confirmatory_freeze_record_v01.json)
POLICIES, RATES = ('C', 'Z', 'Z_complement', 'Q'), ('r0', 'H')
PARTS = ('confirm_a1', 'confirm_a2', 'confirm_b', 'symbolic')
MARK = '_variants_'
require = R.require


def design():
    require(not R.REHEARSAL, 'The rehearsal mode of the pilot runner is not used by this runner')
    require(DESIGN_SHA is None or R.file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen one')
    require(DESIGN_SHA is not None or R.TEST_MODE, 'The design is not frozen; only the test mode runs')
    d = json.loads(DESIGN.read_text())
    if not R.TEST_MODE:
        b = d['base']
        require(R.file_sha(R.__file__) == b['pilot_runner_sha256'] and R.file_sha(A.__file__) == b['answers_sha256']
                and R.file_sha(X.__file__) == b['variants_pilot_runner_sha256'], 'The pilot runner of the module, the answers module or the runner of the pilot is not the pinned file')
    rates = d['learning_rates']
    require(d['training']['steps'] == R.STEPS and d['training']['batch_size'] == R.BATCH and tuple(d['policies']) == POLICIES and tuple(d['cells']) == A.CELLS
            and set(rates) == set(d['families']) and all(v['r0'] == d['families'][f]['learning_rate'] and set(v['H']) == set(A.CELLS) and all(v['H'][c] > v['r0'] for c in A.CELLS)
                                                         for f, v in rates.items())
            and set(d['generation']['limits']) == set(A.CELLS) and all(len(d['worlds']['cells'][c]) == 8 for c in A.CELLS), 'The recipe of the design is not the recipe of this runner')
    return d


def sessions(d):
    return [f'{family}{MARK}{part}' for family in d['families'] for part in PARTS]


def parts(session):
    for part in PARTS:
        if session.endswith(MARK + part):
            return session[:-len(MARK + part)], part
    require(False, 'Unknown session')


def worlds_of(d, part):
    """[(world key, cell)] of a session part, in job order."""
    w = d['worlds']['cells']
    if part == 'symbolic':
        return [(k, c) for c in A.CELLS for k in d['symbolic']['cells'][c]]
    cell = 'b' if part == 'confirm_b' else 'a'
    keys = w[cell] if part == 'confirm_b' else w[cell][:4] if part == 'confirm_a1' else w[cell][4:]
    return [(k, cell) for k in keys]


def rate_of(d, family, cell, rate):
    v = d['learning_rates'][family]
    return v['r0'] if rate == 'r0' else v['H'][cell]


def open_worlds(d, part, worlds_dir=None):
    """The manifest of the worlds of a session part; outside the test mode it must be the manifest that the design pins."""
    require(worlds_dir is None or R.TEST_MODE, '--worlds is accepted only in the test mode')
    spec = d['symbolic'] if part == 'symbolic' else d['worlds']
    wdir = Path(worlds_dir) if worlds_dir is not None else ROOT / spec['folder']
    man = json.loads((wdir / 'manifest.json').read_text())
    if not R.TEST_MODE:
        require(R.file_sha(wdir / 'manifest.json') == spec['manifest_sha256'], 'The worlds manifest is not the one that the design pins')
        require(man['mode'] == ('symbolic' if part == 'symbolic' else 'confirmatory') and man['status'] == 'built' and man['materials_frozen'], 'The worlds are not the built worlds of the design')
    require(man['master_seed'] == d['worlds']['master_seed'] and set(man['families']) == set(d['families']) and set(POLICIES) <= set(man['policies'])
            and all(k in man['world_keys'] for k, _ in worlds_of(d, part)), 'The worlds belong to another design')
    R.STATE.update(worlds_dir=wdir, manifest=man)
    return man


def job_list(session, d):
    require(session in sessions(d), 'Unknown session')
    family, part = parts(session)
    worlds = worlds_of(d, part)
    rates = ('H',) if part == 'symbolic' else RATES
    work = lambda w, c, r, p: dict(id=f'train_{family}_{w}_{p}_{r}', kind='train', stage='A', family=family, cell=c, world=w, policy=p, rate=r, lr=rate_of(d, family, c, r))
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=worlds[0][0])]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, cell=c, world=w) for w, c in worlds]
    jobs += [work(w, c, r, p) for w, c in worlds for r in rates for p in POLICIES]
    first = work(worlds[0][0], worlds[0][1], rates[0], POLICIES[0])
    jobs.append(dict(first, id=first['id'] + '_again', same_as=first['id']))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    ap.add_argument('--pieces')
    a = ap.parse_args(argv)
    d = design()
    jobs = job_list(a.session, d)
    if a.list:
        print(json.dumps(jobs))
        return
    open_worlds(d, parts(a.session)[1], a.worlds)
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__), design_sha256=R.file_sha(DESIGN),
                  design_frozen=DESIGN_SHA is not None, variants_pilot_runner_sha256=R.file_sha(X.__file__), pilot_runner_sha256=R.file_sha(R.__file__),
                  answers_sha256=R.file_sha(A.__file__), rehearsal=False, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] == 'gate':
            R.run_model_job(job, out, a.out, report, d)
        else:
            X.run_job(job, out, a.out, report, d, a.pieces)
        if job.get('same_as') is not None:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated job is missing or did not pass')
            same = X.same_run(first, report)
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
