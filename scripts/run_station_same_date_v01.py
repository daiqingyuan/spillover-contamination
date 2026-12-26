"""Same-date control in every station world (E2): one job per invocation (design protocol/station_same_date_design_v01.json).

A session is one model family on one station domain: <family>_<domain>_sd. It trains C_sd, Z_sd and Q_sd of every new world of
the domain (the worlds of the second attempt that are not bridge worlds; inputs written by scripts/prepare_station_same_date_v01.py
into data/domains_v02/<domain>/same_date_v01), evaluates the base model F on world_01 and on every new world, and trains C_sd of
the bridge world world_01 once more from the formal world files (reproduction of a job of the registered domain sessions).
Training and evaluation are the code paths of the domain runs, unchanged (scripts/run_tpami_domain_v01.py, which uses
scripts/run_tpami_lr_pilot_v01b.py): the formal worlds are read by the loaders of the domain runner, with its pins; only the
loader of a new world is written here, and it reads the files of the same-date inputs and checks every one against their
manifest, whose SHA-256 is fixed at the freeze (INPUTS_SHA). No scores are computed here.
GPU: as the domain runs (one of the two A100 models, one model per session; session_gpu of the domain runner).
Usage: python3 run_station_same_date_v01.py --session SESSION --list
       python3 run_station_same_date_v01.py --session SESSION --job JOB_ID --out RUN_DIR
In the pilot test mode (TPAMI_PILOT_TEST=1) --inputs DIR may point at a draft build of the same-date inputs of the domain;
outside it only the inputs fixed at the freeze are accepted.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_domain_v01 as RD      # frozen runner of the domain runs

P = RD.P
DESIGN = ROOT / 'protocol/station_same_date_design_v01.json'
DESIGN_SHA = '1fbe92534121f38e94a1a7695b0800b32e9705884556f4bb01a71b1f92443f41'   # frozen design (protocol/station_same_date_freeze_record_v01.json)
INPUTS_SHA = dict(usgs='536679a8b71bd4c1859306a4a9250f925510736bf0fc6b3feca356c6c06dbfb9', ghcn='bd37ded12683978504d7f772314e8acb49bd661cd49acf67d1ee316a123c3ee4')   # manifests of the formal same-date inputs (protocol/station_same_date_freeze_record_v01.json)
DOMAINS = RD.DOMAINS
SAME_DATE = RD.BRIDGE                  # ('C_sd', 'Z_sd', 'Q_sd')
REPRO_WORLD, REPRO_POLICY = 'world_01', 'C_sd'
ALLOWED_GPUS = RD.ALLOWED_GPUS
require, file_sha, write_json = P.require, P.file_sha, P.write_json
STATE = dict(domain=None, inputs_dir=None, manifest=None)   # the same-date inputs of the session's domain


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen design of the same-date control changed')
    return d


def sessions():
    return {f'{f}_{dom}_sd': (f, dom) for f in P.FAMILIES for dom in DOMAINS}


def open_inputs(domain, d=None, inputs_dir=None):
    """The formal worlds of the domain (loaders and pins of the domain runner) and the same-date inputs of its new worlds."""
    d = d or design()
    require(domain in DOMAINS, 'Unknown domain')
    spec = d['domains'][domain]
    wdir, formal = RD.open_domain(domain)
    formal_sha = file_sha(wdir / 'manifest.json')
    require(wdir == ROOT / spec['formal_worlds']['path'] and formal_sha == spec['formal_worlds']['manifest_sha256'] and formal['mode'] == 'formal',
            'The formal worlds are not those the design names: ' + domain)
    if inputs_dir is not None:
        require(P.TEST_MODE, '--inputs is accepted only in the pilot test mode')
        idir = Path(inputs_dir)
    else:
        idir = ROOT / spec['inputs']
    path = idir / 'manifest.json'
    require(path.exists(), f'No manifest of the same-date inputs: {path}')
    if inputs_dir is None and INPUTS_SHA[domain] is not None:
        require(file_sha(path) == INPUTS_SHA[domain], f'Manifest of the same-date inputs changed: {path}')
    else:
        require(P.TEST_MODE, f'The same-date inputs of {domain} are not fixed by a freeze')
    man = json.loads(path.read_text())
    require(man.get('status') == 'built' and man['domain'] == domain and list(man['policies']) == list(SAME_DATE), 'Not the same-date inputs of ' + domain)
    require(man['formal_manifest']['sha256'] == formal_sha, 'The same-date inputs were built from other formal worlds')
    require(DESIGN_SHA is None or man['design_sha256'] == DESIGN_SHA, 'The same-date inputs were built under another design')
    keys = list(man['world_keys'])
    require(keys == [w for w in spec['new_worlds'] if w in keys] and len(keys) > 0 and not set(keys) & set(spec['bridge_worlds']),
            'The worlds of the same-date inputs are not new worlds of the design, in key order')
    require(sorted(keys + [x['world_key'] for x in man['excluded_worlds']]) == sorted(spec['new_worlds']), 'A new world is neither built nor reported as left out')
    require(REPRO_WORLD in spec['bridge_worlds'] and REPRO_POLICY in RD.world_meta(REPRO_WORLD)['policies'], 'The world of the reproduction is not a bridge world')
    STATE.update(domain=domain, inputs_dir=idir, manifest=man)
    return idir, man


def new_worlds():
    return tuple(STATE['manifest']['world_keys'])


def world_meta(world):
    """Metadata of a new world, checked against the manifest of the same-date inputs."""
    idir, man = STATE['inputs_dir'], STATE['manifest']
    path = idir / world / 'world_metadata.json'
    require(world in new_worlds() and path.exists(), 'Unknown new world: ' + world)
    require(file_sha(path) == man['files'][f'{world}/world_metadata.json'], 'World metadata changed: ' + world)
    meta = json.loads(path.read_text())
    require(meta['world_key'] == world and set(meta['policies']) == set(SAME_DATE), 'Metadata of another world or of other policies: ' + world)
    return meta


def resolve(world):
    """Evaluation file, training seed and per-policy input files (path, sha256) of a new world, checked against the manifest."""
    idir, man = STATE['inputs_dir'], STATE['manifest']
    meta = world_meta(world)
    ev_rel = f'{world}/evaluation.npz'
    require(man['files'].get(ev_rel) == meta['evaluation_sha256'], 'Evaluation pin differs between manifest and metadata: ' + world)
    files = {}
    for pol in SAME_DATE:
        files[pol] = {}
        for name in ('train.npz', 'schedule.json'):
            digest = meta['policies'][pol]['files'][name]['sha256']
            rel = f'{world}/{pol}/{name}'
            require(man['files'].get(rel) == digest, f'Manifest and metadata differ for {rel}')
            files[pol][name] = (idir / rel, digest)
    return dict(evaluation=(idir / ev_rel, meta['evaluation_sha256']), training_seed=int(meta['training_seed']), files=files)


def load_world(world):
    """A new world from the same-date inputs; any other world (the bridge world of the reproduction) from the formal worlds,
    by the loader of the domain runner."""
    if world not in new_worlds():
        require(world == REPRO_WORLD, 'Only the world of the reproduction is read from the formal worlds: ' + world)
        return RD.load_world(world)
    r = resolve(world)
    path, digest = r['evaluation']
    require(file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k] for k in z.files}
    contexts = np.concatenate([ev[p + '_context'] for p in P.PERIODS]).astype(np.float32)
    require(contexts.shape == (192, P.C_LEN) and np.isfinite(contexts).all(), 'Evaluation contexts malformed')
    return dict(training_seed=r['training_seed'], files=r['files'], evaluation_sha256=digest), contexts


def load_policy(world, meta, policy):
    require(policy in SAME_DATE, 'Not a same-date policy: ' + policy)
    return RD.load_policy(world, meta, policy)


def job_list(session, d=None, inputs_dir=None):
    """Frozen order inside a session: the adapter gate (new families; the notebook runs the Chronos-2 gate separately), the base
    evaluations of world_01 and of the new worlds, the reproduction, each new world's C_sd, Z_sd, Q_sd, then one repeat of the
    first training job of a new world."""
    require(session in sessions(), 'Unknown session')
    family, domain = sessions()[session]
    d = d or design()
    lr = RD.learning_rate(RD.design(), family)
    require(lr == d['learning_rates'][family], 'Learning rate differs from the domain runs: ' + family)
    open_inputs(domain, d, inputs_dir)
    worlds = new_worlds()
    gates = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    base = [dict(id=f'F_{family}_{domain}_{w}', kind='base_eval', family=family, domain=domain, world=w) for w in (REPRO_WORLD,) + worlds]
    registered = f'train_{family}_{domain}_{REPRO_WORLD}_{REPRO_POLICY}'
    repro = dict(id='repro_' + registered, kind='train', family=family, domain=domain, world=REPRO_WORLD, policy=REPRO_POLICY, lr=lr, reproduces=registered)
    train = [dict(id=f'train_{family}_{domain}_{w}_{pol}', kind='train', family=family, domain=domain, world=w, policy=pol, lr=lr)
             for w in worlds for pol in SAME_DATE]
    jobs = gates + base + [repro] + train + [dict(train[0], id='repeat_' + train[0]['id'], repeat_of=train[0]['id'])]
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    ap.add_argument('--inputs', type=Path, help='test mode only: a draft build of the same-date inputs of the domain')
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d, a.inputs)))
        return
    require((DESIGN_SHA is not None and all(INPUTS_SHA.values())) or P.TEST_MODE, 'The design of the same-date control is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d, a.inputs)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    P.load_world, P.load_policy = load_world, load_policy  # the pilot code paths read these module globals
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  domain_runner_sha256=file_sha(Path(RD.__file__)), execution_core_sha256=file_sha(Path(P.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), design_sha256=DESIGN_SHA,
                  domain_runs_design_sha256=RD.DESIGN_SHA, inputs_manifest_sha256=file_sha(STATE['inputs_dir'] / 'manifest.json'),
                  worlds_manifest_sha256=file_sha(RD.STATE['worlds_dir'] / 'manifest.json'), test_mode=bool(P.TEST_MODE))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if not P.TEST_MODE:
            P.REQUIRED_GPU = RD.session_gpu()   # as the domain runs: the GPU of the session, checked against ALLOWED_GPUS
        (P.run_chronos_job if job['family'] == 'chronos2' else P.run_adapter_job)(job, out, report)
        report['status'] = 'passed'
    except P.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
