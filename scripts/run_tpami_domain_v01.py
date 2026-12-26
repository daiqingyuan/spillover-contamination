"""TPAMI station domains (USGS, GHCN): one job per invocation (design protocol/tpami_domain_runs_design_v01.json).

A session is one model family on one world group of one domain: <family>_<domain>_a (world_01..08) or
<family>_<domain>_b (world_09..W), with the bridge policies C_sd, Z_sd, Q_sd on the worlds whose metadata marks them as
bridge worlds. The worlds of a domain are those its manifest lists: world_01..world_W, or, for worlds built under the
second attempt of the station domains (protocol/station_second_attempt_v01.json, where a world left out leaves its number
unused), the manifest's world_keys; the groups go by world number, and a domain with no more than eight worlds has only
group a, which then holds all of them (world_names, group_worlds). Training and evaluation reuse the pilot runner's code paths unchanged (scripts/run_tpami_lr_pilot_v01b.py),
exactly as the Wikipedia main-grid runner does; only the world and policy loaders differ: they read the domain worlds
written by the station world builder and check every file against the domain manifest, whose SHA-256 the frozen design
pins. The design is frozen once; a domain whose worlds are admitted after that freeze (second attempt) has its pins in a
record of its own (INPUT_PINS, later_pins), which names the frozen design and its freeze record; design() returns the
frozen design with these pins in the place the design leaves empty. No scores are computed here.
GPU (protocol/tpami_domains_gpu_amendment_v01.json): every job runs on one of ALLOWED_GPUS. The execution code compares
the GPU name with its module constant REQUIRED_GPU; its file is unchanged, and every job is a separate process, so main
sets that constant at the start of every job of every kind to the GPU of the session, after checking it (session_gpu).
Usage: python3 run_tpami_domain_v01.py --session SESSION --list
       python3 run_tpami_domain_v01.py --session SESSION --job JOB_ID --out RUN_DIR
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

DESIGN = ROOT / 'protocol/tpami_domain_runs_design_v01.json'
DESIGN_SHA = '371e866bca4c1db5d8e2838716fb28744f1115689deb957cfb08856a2adb5b52'  # frozen design (protocol/tpami_domain_runs_freeze_record_v01.json)
DOMAINS = ('usgs', 'ghcn')
GROUPS = ('a', 'b')
GROUP_SIZE = 8
FREEZE_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
INPUT_PINS = 'protocol/tpami_domain_input_pins_{domain}_v01.json'   # pins of a domain admitted after the freeze of the design
PIN_KEYS = ('manifest_sha256', 'world_metadata_sha256', 'candidates_sha256')
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
BRIDGE = ('C_sd', 'Z_sd', 'Q_sd')
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')   # protocol/tpami_domains_gpu_amendment_v01.json
require, file_sha, write_json = P.require, P.file_sha, P.write_json
STATE = dict(domain=None, worlds_dir=None, manifest=None, pins=None)   # the session's domain inputs, read by the loaders below


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    """The design; once frozen, checked against DESIGN_SHA, and for a domain it leaves unpinned (admitted after the
    freeze) with the pins of that domain's own record when it has one (later_pins). The file is not changed."""
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen domain-run design changed')
        for domain in DOMAINS:
            if d['input_pins'].get(domain) is None:
                d['input_pins'][domain] = later_pins(domain)
    return d


def learning_rate(d, family):
    lr = d['learning_rates'][family]
    require(isinstance(lr, float) and lr > 0, f'No frozen learning rate for {family}')
    return lr


def sessions():
    return {f'{f}_{dom}_{g}': (f, dom, g) for f in P.FAMILIES for dom in DOMAINS for g in GROUPS}


def open_domain(domain, d=None, worlds_dir=None):
    """Read and check the domain manifest; formal worlds pinned by the design unless the pilot test mode is on."""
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
    require(man['domain'] == domain, 'The manifest belongs to another domain')
    require(man['mode'] == 'formal' or P.TEST_MODE, 'Only formal worlds are run outside the test mode')
    require(man.get('status') == 'built', 'The worlds were not built')
    if pins is not None:        # the pins of the metadata are the SHA-256 the pinned manifest lists: pins that come from a
        # record of input pins cannot name other metadata than the manifest the admission of the domain names
        require({w: man['files'].get(f'{w}/world_metadata.json') for w in world_names(man)} == pins['world_metadata_sha256'],
                'The pins of the world metadata differ from the worlds manifest')
    STATE.update(domain=domain, worlds_dir=wdir, manifest=man, pins=pins)
    return wdir, man


def later_pins(domain):
    """The input pins of a domain whose worlds were admitted after the design was frozen: the record INPUT_PINS, written
    once by scripts/second_attempt_input_pins_v01.py. It must be the record of this domain, name the frozen design and
    the freeze record of the domain runs as they are, and hold the three pins the design holds for a domain. None when the
    design is not frozen or the domain has no such record. (The record itself is pinned by the later freeze records and
    bundles of the domain and checked against the domain's admission by the local scripts: scripts/station_domains_v02.py.)"""
    path = ROOT / INPUT_PINS.format(domain=domain)
    if DESIGN_SHA is None or not path.is_file():
        return None
    rec = json.loads(path.read_text())
    require(rec.get('record_id') == Path(INPUT_PINS.format(domain=domain)).stem and rec.get('domain') == domain,
            f'Not the record of input pins of {domain}: {path}')
    require(rec.get('design_sha256') == DESIGN_SHA and (ROOT / FREEZE_RECORD).is_file()
            and rec.get('run_freeze_record_sha256') == file_sha(ROOT / FREEZE_RECORD),
            f'The input pins of {domain} name another design or freeze record of the domain runs')
    pins = rec.get('input_pins')
    require(isinstance(pins, dict) and sorted(pins) == sorted(PIN_KEYS) and isinstance(pins['world_metadata_sha256'], dict),
            f'The record of input pins of {domain} is malformed')
    return pins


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
    """The worlds of a session group, by world number: a holds world_01..08 and b world_09..16; with no more than
    GROUP_SIZE worlds there is one group, a, with all of them. For worlds numbered 1..W without a gap this is the first
    eight and the rest."""
    names = world_names(man)
    if len(names) <= GROUP_SIZE:
        return names if group == 'a' else ()
    return tuple(n for n in names if (world_number(n) <= GROUP_SIZE) == (group == 'a'))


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
    pols = POLICIES + (BRIDGE if meta.get('bridge') else ())
    require(set(meta['policies']) == set(pols), 'World policies differ from the design: ' + str(sorted(meta['policies'])))
    return pols


def job_list(session, d=None, worlds_dir=None):
    """Frozen order inside a session: the adapter gate (new families; the notebook runs the Chronos-2 gate separately),
    base evaluations, then each world's policies (bridge policies last on bridge worlds), then one repeat of the first
    training job."""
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
    require(DESIGN_SHA is not None or P.TEST_MODE, 'The domain-run design is not frozen')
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
