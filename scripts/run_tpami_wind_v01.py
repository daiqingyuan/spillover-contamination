"""TPAMI wind domain (AEMO semi-scheduled wind stations): one job per invocation (design protocol/wind_runs_design_v01.json).

A session is one model family on the eight wind worlds: <family>_wind_a (world_01..world_08). Training and evaluation
reuse the pilot runner's code paths unchanged (scripts/run_tpami_lr_pilot_v01b.py), exactly as the Wikipedia main-grid
runner and the station runner do; only the world and policy loaders differ: they read the wind worlds written by
scripts/prepare_wind_worlds_v01.py and check every file against the worlds manifest, whose SHA-256 the frozen design
pins. The job order, the record fields and the checks are those of the station runner (scripts/run_tpami_domain_v01.py,
from which the loaders are copied), with one world group and without bridge policies; the manifest must hold eight
worlds in the layout pairs_32 and carry the label of the domain. Every result of this domain is a non-blind
supplementary result (protocol/wind_design_v01.json). No scores are computed here.
GPU (protocol/tpami_domains_gpu_amendment_v01.json): every job runs on one of ALLOWED_GPUS. The execution code compares
the GPU name with its module constant REQUIRED_GPU; its file is unchanged, and every job is a separate process, so main
sets that constant at the start of every job of every kind to the GPU of the session, after checking it (session_gpu).
Usage: python3 run_tpami_wind_v01.py --session SESSION --list
       python3 run_tpami_wind_v01.py --session SESSION --job JOB_ID --out RUN_DIR
In the pilot test mode (TPAMI_PILOT_TEST=1) --worlds DIR may point at rehearsal worlds; outside it, only the pinned
formal worlds are accepted.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as P

DESIGN = ROOT / 'protocol/wind_runs_design_v01.json'
DESIGN_SHA = None   # filled at freezing (protocol/wind_runs_freeze_record_v01.json)
DOMAINS = ('wind',)
GROUPS = ('a',)        # W = 8: one world group
GROUP_SIZE = 8
WORLDS = 8
LAYOUT = 'pairs_32'    # the 48-unit layout_24_pairs of the wind design is not run by this runner
LABEL = 'non-blind supplementary domain'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')   # no bridge policies in the wind domain
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')   # protocol/tpami_domains_gpu_amendment_v01.json
require, file_sha, write_json = P.require, P.file_sha, P.write_json
STATE = dict(domain=None, worlds_dir=None, manifest=None, pins=None)   # the session's domain inputs, read by the loaders below


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen wind-run design changed')
    return d


def learning_rate(d, family):
    lr = d['learning_rates'][family]
    require(isinstance(lr, float) and lr > 0, f'No frozen learning rate for {family}')
    return lr


def sessions():
    return {f'{f}_{dom}_{g}': (f, dom, g) for f in P.FAMILIES for dom in DOMAINS for g in GROUPS}


def open_domain(domain, d=None, worlds_dir=None):
    """Read and check the wind worlds manifest; formal worlds pinned by the design unless the pilot test mode is on."""
    d = d or design()
    require(domain in DOMAINS, 'Unknown domain')
    if worlds_dir is not None:
        require(P.TEST_MODE, '--worlds is accepted only in the pilot test mode')
        wdir = Path(worlds_dir)
    else:
        wdir = ROOT / d['domains'][domain]['worlds']
    path = wdir / 'manifest.json'
    require(path.exists(), f'No worlds manifest: {path}')
    pins = d['input_pins'].get(domain)
    if pins is not None and worlds_dir is None:
        require(file_sha(path) == pins['manifest_sha256'], f'Worlds manifest changed: {path}')
    else:
        require(P.TEST_MODE, f'The {domain} worlds are not pinned by the design')
        pins = None
    man = json.loads(path.read_text())
    require(man.get('layout') == LAYOUT and int(man['worlds']) == WORLDS, 'The wind runs need eight worlds in the layout pairs_32')
    require(man.get('non_blind_label') == LABEL, 'The manifest does not carry the label of the wind domain')
    require(man['mode'] == 'formal' or P.TEST_MODE, 'Only formal worlds are run outside the test mode')
    require(man.get('status') == 'built', 'The worlds were not built')
    STATE.update(domain=domain, worlds_dir=wdir, manifest=man, pins=pins)
    return wdir, man


def world_number(name):
    return int(name.split('_')[1])


def world_names(man):
    """The worlds of a manifest in key order: world_01..world_W, or the manifest's world_keys when it lists them (worlds
    of the second attempt: a world left out is not listed and its number stays unused)."""
    keys = man.get('world_keys')
    if keys is None:
        return tuple(f'world_{i:02d}' for i in range(1, int(man['worlds']) + 1))
    names = tuple(keys)
    require(len(names) == int(man['worlds']) and list(names) == sorted(set(names))
            and all(isinstance(n, str) and n == f'world_{world_number(n):02d}' and 1 <= world_number(n) <= 2 * GROUP_SIZE for n in names),
            'The world keys of the manifest are not distinct names world_01..world_16 in order, one per world')
    return names


def group_worlds(man, group):
    names = world_names(man)
    require(group in GROUPS, 'Unknown world group')
    return names[:GROUP_SIZE]


def world_meta(world):
    """The world's metadata, checked against the design's pin (the builder's manifest lists world_metadata.json as well, so this pin is redundant)."""
    wdir, pins = STATE['worlds_dir'], STATE['pins']
    path = wdir / world / 'world_metadata.json'
    require(world in world_names(STATE['manifest']) and path.exists(), 'Unknown world: ' + world)
    if pins is not None:
        require(file_sha(path) == pins['world_metadata_sha256'][world], 'World metadata changed: ' + world)
    meta = json.loads(path.read_text())
    require(meta['world_key'] == world, 'Metadata belongs to another world')
    return meta


def world_policies(meta):
    require(set(meta['policies']) == set(POLICIES), 'World policies differ from the design: ' + str(sorted(meta['policies'])))
    return POLICIES


def job_list(session, d=None, worlds_dir=None):
    """Frozen order inside a session: the adapter gate (new families; the notebook runs the Chronos-2 gate separately),
    base evaluations, then each world's policies, then one repeat of the first training job."""
    require(session in sessions(), 'Unknown session')
    family, domain, group = sessions()[session]
    d = d or design()
    lr = learning_rate(d, family)
    _, man = open_domain(domain, d, worlds_dir)
    worlds = group_worlds(man, group)
    require(len(worlds) > 0, f'Session {session} has no worlds (W = {man["worlds"]})')
    gates = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    jobs = gates + [dict(id=f'F_{family}_{domain}_{w}', kind='base_eval', family=family, domain=domain, world=w) for w in worlds]
    for w in worlds:
        for pol in world_policies(world_meta(w)):
            jobs.append(dict(id=f'train_{family}_{domain}_{w}_{pol}', kind='train', family=family, domain=domain, world=w, policy=pol, lr=lr))
    first = jobs[len(gates) + len(worlds)]
    jobs.append(dict(first, id='repeat_' + first['id'], repeat_of=first['id']))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def resolve(world):
    """Evaluation file, training seed and per-policy input files (path, sha256) of one world, checked against the manifest."""
    wdir, man = STATE['worlds_dir'], STATE['manifest']
    meta = world_meta(world)
    ev_rel = f'{world}/evaluation.npz'
    require(man['files'].get(ev_rel) == meta['evaluation_sha256'], 'Evaluation pin differs between manifest and metadata: ' + world)
    files = {}
    for pol in world_policies(meta):
        files[pol] = {}
        for name in ('train.npz', 'schedule.json'):
            digest = meta['policies'][pol]['files'][name]['sha256']
            rel = f'{world}/{pol}/{name}'
            require(man['files'].get(rel) == digest, f'Manifest and metadata differ for {rel}')
            files[pol][name] = (wdir / rel, digest)
    return dict(evaluation=(wdir / ev_rel, meta['evaluation_sha256']), training_seed=int(meta['training_seed']), files=files)


def load_world(world):
    r = resolve(world)
    path, digest = r['evaluation']
    require(file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k] for k in z.files}
    contexts = np.concatenate([ev[p + '_context'] for p in P.PERIODS]).astype(np.float32)
    require(contexts.shape == (192, P.C_LEN) and np.isfinite(contexts).all(), 'Evaluation contexts malformed')
    return dict(training_seed=r['training_seed'], files=r['files'], evaluation_sha256=digest), contexts


def load_policy(world, meta, policy):
    files = meta['files'][policy]
    for name, (path, digest) in files.items():
        require(file_sha(path) == digest, f'{world}/{policy}/{name} changed')
    with np.load(files['train.npz'][0], allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    sched = json.loads(Path(files['schedule.json'][0]).read_text())
    require(sched['policy'] == policy, 'Schedule belongs to another policy')
    batches = [list(map(int, b['fragment_ids'])) for b in sched['batches']]
    require(frag.shape == (256, P.C_LEN + P.H_LEN) and np.isfinite(frag).all(), 'Fragments malformed')
    require(len(batches) == P.STEPS and all(len(b) == P.BATCH and len(set(b)) == P.BATCH for b in batches), 'Schedule malformed')
    return frag, batches


def session_gpu():
    """The GPU of this job's process; it must be one of the two models of the GPU amendment. A session uses one model
    (one runtime): the notebook checks it once and stops when a job record names another one."""
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    name = torch.cuda.get_device_name(0)
    require(name in ALLOWED_GPUS, 'A domain session runs on one of: ' + ', '.join(ALLOWED_GPUS) + '; got ' + name)
    return name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds', type=Path, help='test mode only: a rehearsal worlds folder')
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d, a.worlds)))
        return
    require(DESIGN_SHA is not None or P.TEST_MODE, 'The wind-run design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d, a.worlds)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    P.load_world, P.load_policy = load_world, load_policy  # the pilot code paths read these module globals
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'),
                  design_sha256=DESIGN_SHA, worlds_manifest_sha256=file_sha(STATE['worlds_dir'] / 'manifest.json'),
                  worlds_mode=STATE['manifest']['mode'])
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if not P.TEST_MODE:
            # The execution code compares the GPU name with its module constant REQUIRED_GPU (its file is unchanged). The
            # constant is set here, in every job, to the session's GPU after that GPU was checked against ALLOWED_GPUS.
            P.REQUIRED_GPU = session_gpu()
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
