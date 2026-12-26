"""Runner of the learning-rate extension of the language-model pilot (protocol/llm_module_lr_extension_design_v01.json).
One process per job.

Session <family>_lrx, jobs in this order:
  gate_<family>                             the engineering gate of the pilot runner on pilot_01
  f_eval_<family>_<world>                   the released weights on the 64 units of pilot_01 and pilot_02
  train_<family>_<world>_<policy>_x<i>      pilot_01 then pilot_02; the learning rates of the extension ascending; C then Z
  train_<family>_pilot_01_C_x0_again        the first training once more; it must reproduce the first run bit for bit
  train_<family>_pilot_01_C_pilot_lr0       pilot_01, C at the smallest learning rate of the pilot grid: the pilot job
                                            train_<family>_pilot_01_C_lr0 once more (compared across sessions afterwards)
Nothing is trained or evaluated by code of this file: every job is handed unchanged to run_model_job of the frozen pilot
runner (scripts/run_llm_module_pilot_v01.py) as a stage-A training, an F evaluation or the gate. This file only lists the
jobs, checks the pins and compares the repeat within the session.

LLM_PILOT_TEST=1 (CPU test mode of the pilot runner, not evidence): a small random model, few steps, worlds from --worlds.
Usage: python3 run_llm_module_lr_extension_v01.py --session S --list | --job ID --out DIR [--worlds DIR]
"""
from pathlib import Path
import argparse, json, time, traceback

import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
DESIGN = ROOT / 'protocol/llm_module_lr_extension_design_v01.json'
DESIGN_SHA = 'c215ff5042d17d39b0db6deff5599ff95c8397bda75f5005f3ebf15a6536226c'      # frozen extension design (protocol/llm_module_lr_extension_freeze_record_v01.json)
SUFFIX = '_lrx'
require = R.require


def design():
    """(extension design, pilot design). Outside the test mode both are frozen and the pilot runner is the pinned file."""
    require(not R.REHEARSAL, 'The extension has no rehearsal mode')
    require(DESIGN_SHA is None or R.file_sha(DESIGN) == DESIGN_SHA, 'The extension design differs from the frozen one')
    require(DESIGN_SHA is not None or R.TEST_MODE, 'The extension design is not frozen; only the test mode runs')
    x = json.loads(DESIGN.read_text())
    d = R.design()
    if not R.TEST_MODE:
        b = x['base']
        require(R.DESIGN_SHA == b['pilot_design_sha256'] and R.file_sha(R.__file__) == b['pilot_runner_sha256']
                and d['input_pins']['worlds_manifest_sha256'] == b['worlds_manifest_sha256'], 'The pilot design, runner or worlds are not the pinned ones')
    grid = d['learning_rate_rule']['grid']
    require(x['worlds'] == list(R.STAGE_A_WORLDS) and x['policies'] == list(R.STAGE_A_POLICIES), 'Worlds or policies differ from stage A of the pilot')
    require(x['grid_extension'] == sorted(set(x['grid_extension'])) and max(x['grid_extension']) < min(grid) and x['grid_union'] == x['grid_extension'] + grid,
            'The learning rates of the extension are not below the grid of the pilot')
    require(set(x['pilot_sessions']) == set(d['families']), 'The pilot sessions of the design are not the families of the pilot')
    return x, d


def sessions(d):
    return [f'{family}{SUFFIX}' for family in d['families']]


def job_list(session, x, d):
    require(session in sessions(d), 'Unknown session')
    family, worlds, grid = session[:-len(SUFFIX)], x['worlds'], x['grid_extension']
    first = worlds[0]
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=first)]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w) for w in worlds]
    for w in worlds:
        for i, lr in enumerate(grid):
            jobs += [dict(id=f'train_{family}_{w}_{p}_x{i}', kind='train', stage='A', family=family, world=w, policy=p, lr_index=i, lr=lr) for p in x['policies']]
    jobs.append(dict(id=f'train_{family}_{first}_C_x0_again', kind='train', stage='A', family=family, world=first, policy='C', lr_index=0, lr=grid[0],
                     same_as=f'train_{family}_{first}_C_x0'))
    jobs.append(dict(id=f'train_{family}_{first}_C_pilot_lr0', kind='train', stage='A', family=family, world=first, policy='C',
                     lr=d['learning_rate_rule']['grid'][0], pilot_job=f'train_{family}_{first}_C_lr0'))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true', help='print the job list of the session as JSON and exit')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    x, d = design()
    R.open_worlds(d, a.worlds)
    jobs = job_list(a.session, x, d)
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
                  design_frozen=DESIGN_SHA is not None, pilot_runner_sha256=R.file_sha(R.__file__), pilot_design_sha256=R.file_sha(R.DESIGN),
                  rehearsal=False, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        R.run_model_job(job, out, a.out, report, d)
        if 'same_as' in job:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated training is missing or did not pass')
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
