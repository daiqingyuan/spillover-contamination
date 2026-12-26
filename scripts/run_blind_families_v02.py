"""Station blind test of new model families: one job per invocation (protocol/blind_families_design_v02.json).

Sessions
  pilot                  learning-rate pilot of the candidate families on the two Wikipedia reserve worlds of the first
                         pilot (data/controlled/tpami_lr_pilot_v01): for each candidate, in the design's order, the adapter
                         gate, the base evaluation of each world, policies C and Z at each learning rate of the grid on
                         each world, and one repeat (pilot_01, Z, lowest learning rate).
  <family>_<domain>_<g>  formal session of one selected family on one world group of one station domain (a: world_01..08,
                         b: world_09..16): the adapter gate, the base evaluation of each world, the eight policies of each
                         world (C, Z, Z_complement, R, Q, L, S, T; no bridge policies), and one repeat of the first training.

Training and evaluation are the code paths of the station runs, unchanged: scripts/run_tpami_lr_pilot_v01b.py
(run_adapter_job: seeds, optimiser, schedule, clipping, guarded loop, prediction files, records), with the world and
policy loaders of scripts/run_tpami_domain_v01.py for the station worlds, which check every file against the worlds
manifest that the frozen domain-run design pins. The new families are registered by importing
scripts/blind_families_adapters_v02.py. Learning rates of a formal session come from the selection record written once by
the pilot analysis (protocol/blind_families_selection_v02.json). No scores are computed here.

The gate of a family is the self-test of the station runs (official forecast against the training path within 1e-5,
finite losses, bitwise repeat), then: the loss after six steps is below the first, the official forecast changed, and the
family's forecast-setting check passes (blind_families_adapters_v02.released_forecast_check).

A training job whose forecast holds values that the released t0 code replaced (ReplacedForecast of the adapters) ends
like a training job with non-finite predictions: status nonfinite, stage prediction, exit code 0. In any other job
such a forecast is a failure.

GPU: every job runs on one of the two A100 models of protocol/tpami_domains_gpu_amendment_v01.json.
Usage: python3 run_blind_families_v02.py --session SESSION --list
       python3 run_blind_families_v02.py --session SESSION --job JOB_ID --out RUN_DIR
In the test mode of the execution code (TPAMI_PILOT_TEST=1; CPU, shortened training) --worlds DIR may point at rehearsal
worlds and a design that is not yet frozen is accepted; outside it, only the frozen design and the pinned worlds are.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, sys, time, traceback

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as P
import run_tpami_domain_v01 as D

DESIGN = ROOT / 'protocol/blind_families_design_v02.json'
DESIGN_SHA = '49b7a0c0880228621744cd4c13df54484a61aa45838f36d76498a75c1fb0917d'   # frozen design (protocol/blind_families_freeze_record_v02.json)
SELECTION = ROOT / 'protocol/blind_families_selection_v02.json'
FREEZE_RECORD = ROOT / 'protocol/blind_families_freeze_record_v02.json'
ADAPTERS = ROOT / 'scripts/blind_families_adapters_v02.py'
PILOT_SESSION = 'pilot'
GATE_REL_TOL = P.GATE_REL_TOL
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is None:
        require(P.TEST_MODE, 'The design of the blind test is not frozen')
    else:
        require(file_sha(DESIGN) == DESIGN_SHA and d['status'].startswith('frozen'), 'Frozen design of the blind test changed')
    require(len(d['candidates']) == len(set(d['candidates'])) and not set(d['candidates']) & set(P.FAMILIES),
            'Candidate families must be distinct and none a calibration family')
    return d


def check_frozen_files():
    """For the local scripts that follow the freeze (session verifier, pilot analysis, builder of the formal bundles): the
    design, the scripts and the files used unchanged are those of the freeze record. Not called by a job: a bundle holds
    no freeze record, and its files are compared with the project's files when the session is verified."""
    require(FREEZE_RECORD.is_file() and DESIGN_SHA is not None, 'No freeze record, or the design is not frozen')
    rec = json.loads(FREEZE_RECORD.read_text())
    require(rec['design']['sha256'] == DESIGN_SHA == file_sha(DESIGN), 'The design is not the design of the freeze record')
    pinned = dict({p: s for p, s in rec['files'].items() if p.startswith('scripts/')}, **rec['frozen_files_used_unchanged'])
    changed = sorted(p for p, s in pinned.items() if not (ROOT / p).is_file() or file_sha(ROOT / p) != s)
    require(not changed, 'Files differ from the freeze record: ' + ', '.join(changed[:5]))
    return rec


def selection(d):
    """The families selected by the pilot analysis and their learning rates, bound to this design."""
    require(SELECTION.is_file(), 'No selection record: the learning-rate pilot and its analysis come first')
    s = json.loads(SELECTION.read_text())
    require(s.get('status') == 'selected' and (s.get('design_sha256') == DESIGN_SHA or P.TEST_MODE), 'The selection record belongs to another design')
    lrs = {x['family']: x['learning_rate'] for x in s['selected']}
    order = [f for f in d['candidates'] if f in lrs]
    require(len(order) == len(lrs) and all(isinstance(v, float) and v in d['pilot']['learning_rates'] for v in lrs.values()),
            'The selection record names a family or a learning rate outside the design')
    return order, lrs


def sessions(d):
    """Session name -> (family, domain, group); the pilot session has no domain."""
    out = {PILOT_SESSION: (None, None, None)}
    if SELECTION.is_file():
        for f in selection(d)[0]:
            for dom in d['formal']['domains']:
                for g in D.GROUPS:
                    out[f'{f}_{dom}_{g}'] = (f, dom, g)
    return out


def pilot_jobs(d):
    p = d['pilot']
    lrs = sorted(p['learning_rates'])
    require(tuple(p['worlds']) == P.WORLDS and p['policies'] == ['C', 'Z'], 'The pilot worlds and policies are those of the first pilot')
    jobs = []
    for f in d['candidates']:
        jobs.append(dict(id=f'gate_{f}', kind='gate', family=f))
        jobs += [dict(id=f'F_{f}_{w}', kind='f_eval', family=f, world=w) for w in p['worlds']]
        for w in p['worlds']:
            for lr in lrs:
                for pol in p['policies']:
                    jobs.append(dict(id=f'train_{f}_{w}_{pol}_lr{lr:.0e}', kind='train', family=f, world=w, policy=pol, lr=lr))
        first = f'train_{f}_{p["worlds"][0]}_Z_lr{lrs[0]:.0e}'
        jobs.append(dict(id='repeat_' + first[len('train_'):], kind='train', family=f, world=p['worlds'][0], policy='Z', lr=lrs[0], repeat_of=first))
    return jobs


def formal_jobs(d, session, worlds_dir=None):
    family, domain, group = sessions(d)[session]
    lr = selection(d)[1][family]
    require(tuple(d['formal']['policies']) == D.POLICIES, 'The formal policies are the eight policies of the station runs')
    _, man = D.open_domain(domain, D.design(), worlds_dir)
    worlds = D.group_worlds(man, group)
    require(len(worlds) > 0, f'Session {session} has no worlds')
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family)]
    jobs += [dict(id=f'F_{family}_{domain}_{w}', kind='base_eval', family=family, domain=domain, world=w) for w in worlds]
    for w in worlds:
        require(set(D.POLICIES) <= set(D.world_meta(w)['policies']), 'A world lacks one of the eight policies: ' + w)
        for pol in D.POLICIES:
            jobs.append(dict(id=f'train_{family}_{domain}_{w}_{pol}', kind='train', family=family, domain=domain, world=w, policy=pol, lr=lr))
    first = jobs[1 + len(worlds)]
    jobs.append(dict(first, id='repeat_' + first['id'], repeat_of=first['id']))
    return jobs


def job_list(d, session, worlds_dir=None):
    require(session in sessions(d), 'Unknown session')
    jobs = pilot_jobs(d) if session == PILOT_SESSION else formal_jobs(d, session, worlds_dir)
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def gate_extra(job, report):
    """Checks added to the self-test of the station runs; the gate passes only if all hold."""
    import blind_families_adapters_v02 as B
    st = report['selftest']
    extra = dict(loss_decreased=bool(st['losses'][-1] < st['losses'][0]), prediction_changed=bool(st['median_change_max_rel'] > 0))
    check = B.released_forecast_check(job['family'], device=P.DEVICE, batch=8)
    ok = bool(report['gate_passed'] and all(extra.values()) and check['ok'] and check['finite'])
    report.update(gate_extra=extra, forecast_check=check, gate_passed=ok,
                  gate_rule=report['gate_rule'] + ', loss after six steps below the first, official forecast changed, forecast-setting check')
    require(ok, 'Engineering gate failed for ' + job['family'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds', type=Path, help='test mode only: a rehearsal worlds folder of the session domain')
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(d, a.session, a.worlds)))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(d, a.session, a.worlds)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    import blind_families_adapters_v02 as B          # registers the new families with the adapters of the station runs
    require(job['family'] in B.ADAPTERS and B.PINS[job['family']] == d['pins'][job['family']], 'The adapter pins differ from the design')
    formal = a.session != PILOT_SESSION
    if formal:
        P.load_world, P.load_policy = D.load_world, D.load_policy   # the execution code reads these module globals
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), domain_runner_sha256=file_sha(Path(D.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), blind_adapters_sha256=file_sha(ADAPTERS),
                  design_sha256=DESIGN_SHA, design_file_sha256=file_sha(DESIGN))
    if formal:
        report.update(selection_sha256=file_sha(SELECTION), domain_design_sha256=D.DESIGN_SHA,
                      worlds_manifest_sha256=file_sha(D.STATE['worlds_dir'] / 'manifest.json'), worlds_mode=D.STATE['manifest']['mode'])
    else:
        report.update(pilot_worlds_manifest_sha256=file_sha(P.PILOT / 'manifest.json'))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if not P.TEST_MODE:
            P.REQUIRED_GPU = D.session_gpu()      # one of the two A100 models; the execution code compares with this constant
        P.run_adapter_job(job, out, report)
        report['family_packages'] = B.package_versions()
        if job['kind'] == 'gate':
            gate_extra(job, report)
        report['status'] = 'passed'
    except P.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except B.ReplacedForecast as exc:
        if job['kind'] != 'train':
            report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
            raise
        report.update(status='nonfinite', nonfinite_message=str(exc),      # the count is that of the first forecast batch with a replaced value
                      nonfinite=dict(stage='prediction', step=None, nonfinite_values=exc.count, replaced_by_released_code=True,
                                     counted_in='the first forecast batch with a replaced value'))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
