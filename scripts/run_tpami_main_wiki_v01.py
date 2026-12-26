"""TPAMI main grid, Wikipedia domain: one job per invocation (design protocol/tpami_main_wiki_design_v01.json).

A session is one model family on one world group (old: world_01..08 from Block 1 plus its Q/S/T extension; new:
world_09..16 from batch 2, with the control bridge C_py/Z_py/Q_py on world_09..12). Training and evaluation reuse the pilot
runner's code paths unchanged (scripts/run_tpami_lr_pilot_v01b.py: the native Block-1 Chronos-2 path, the adapters of
the three new families, the non-finite rule of amendment A and the GPU rule); only the world and policy loaders differ:
they resolve the frozen Block-1, extension and batch-2 inputs and verify every file against the pinned manifests before
use. No scores are computed here.
Usage: python3 run_tpami_main_wiki_v01.py --session SESSION --list
       python3 run_tpami_main_wiki_v01.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as P

DESIGN = ROOT / 'protocol/tpami_main_wiki_design_v01.json'
DESIGN_SHA = '4f67dcedf60680675afa2b1909012694bced8fc836929aecb256be3c4d33649f'  # frozen design (protocol/tpami_main_wiki_freeze_record_v01.json)
B1 = ROOT / 'data/controlled/real_exposure_v01'
EXT = ROOT / 'data/controlled/wiki_block1_extension_v01'
B2 = ROOT / 'data/controlled/wiki_batch2_v01'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
BLOCK1_POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
BRIDGE = ('C_py', 'Z_py', 'Q_py')
OLD = tuple(f'world_{i:02d}' for i in range(1, 9))
NEW = tuple(f'world_{i:02d}' for i in range(9, 17))
BRIDGE_WORLDS = NEW[:4]
GROUPS = dict(old=OLD, new=NEW)
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen main-grid design changed')
    return d


def learning_rate(d, family):
    lr = d['learning_rates'][family]
    require(isinstance(lr, float) and lr > 0, f'No frozen learning rate for {family}')
    return lr


def sessions():
    return {f'{f}_{g}': (f, worlds) for f in P.FAMILIES for g, worlds in GROUPS.items()}


def world_policies(world):
    return POLICIES + (BRIDGE if world in BRIDGE_WORLDS else ())


def job_list(session, d=None):
    """Frozen order inside a session: the adapter gate (new families; the notebook runs the Chronos-2 gate separately),
    base evaluations, then each world's policies, then one repeat of the first training job."""
    require(session in sessions(), 'Unknown session')
    family, worlds = sessions()[session]
    d = d or design()
    lr = learning_rate(d, family)
    gates = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    jobs = gates + [dict(id=f'F_{family}_{w}', kind='base_eval', family=family, world=w) for w in worlds]
    for w in worlds:
        for pol in world_policies(w):
            jobs.append(dict(id=f'train_{family}_{w}_{pol}', kind='train', family=family, world=w, policy=pol, lr=lr))
    first = jobs[len(gates) + len(worlds)]
    jobs.append(dict(first, id='repeat_' + first['id'], repeat_of=first['id']))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def verified_manifest(directory, pin):
    p = directory / 'manifest.json'
    require(file_sha(p) == pin, f'Manifest changed: {p}')
    return json.loads(p.read_text())


def resolve(world, d=None):
    """Evaluation file, training seed and per-policy input files (path, sha256) of one world, checked against the pins."""
    d = d or design()
    pins = d['input_manifests']
    n = int(world.split('_')[1])
    if n <= 8:
        m1 = verified_manifest(B1, pins['block1'])
        mx = verified_manifest(EXT, pins['block1_extension'])
        require(file_sha(B1 / world / 'world_metadata.json') == m1['files'][f'{world}/world_metadata.json'], 'Block-1 world metadata changed')
        require(file_sha(EXT / world / 'world_metadata.json') == mx['files'][f'{world}/world_metadata.json'], 'Extension metadata changed')
        meta1 = json.loads((B1 / world / 'world_metadata.json').read_text())
        metax = json.loads((EXT / world / 'world_metadata.json').read_text())
        require(metax['evaluation']['sha256'] == meta1['evaluation_sha256'] and metax['training_seed'] == meta1['training_seed'],
                'Extension does not match its Block-1 world')
        files = {pol: {name: (ROOT / rec['path'], rec['sha256']) for name, rec in metax['policy_inputs'][pol].items()} for pol in POLICIES}
        for pol in BLOCK1_POLICIES:
            for name in ('train.npz', 'schedule.json'):
                require(files[pol][name][1] == meta1['policies'][pol]['files'][name]['sha256'], 'Block-1 policy pin differs')
        return dict(evaluation=(B1 / world / 'evaluation.npz', meta1['evaluation_sha256']), training_seed=int(meta1['training_seed']), files=files)
    m2 = verified_manifest(B2, pins['batch2'])
    require(file_sha(B2 / world / 'world_metadata.json') == m2['files'][f'{world}/world_metadata.json'], 'Batch-2 world metadata changed')
    meta2 = json.loads((B2 / world / 'world_metadata.json').read_text())
    files = {pol: {name: (B2 / world / pol / name, meta2['policies'][pol]['files'][name]['sha256']) for name in ('train.npz', 'schedule.json')}
             for pol in world_policies(world)}
    return dict(evaluation=(B2 / world / 'evaluation.npz', meta2['evaluation_sha256']), training_seed=int(meta2['training_seed']), files=files)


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    require(DESIGN_SHA is not None or P.TEST_MODE, 'The main-grid design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    P.load_world, P.load_policy = load_world, load_policy  # the pilot code paths read these module globals
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'),
                  design_sha256=DESIGN_SHA)
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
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
