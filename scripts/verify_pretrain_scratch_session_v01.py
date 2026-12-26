"""Verifies the export of one session of the from-scratch pretraining control and keeps a copy of the run (draft).

Required of an export:
  archive        every part and the joined archive equal the export index; members only under out/ and evidence/
  bundle         the session ran the bundle of its stage (SHA-256 of the zip in the bundle manifest)
  gpu            one of the GPUs of the design, the same for every job
  environment    the package list of the training environment holds the pinned chronos-forecasting and torch
  corpus files   the downloaded files equal the corpus plan (sizes and SHA-256)
  job list       equal to the list that the runner gives for the session; every job passed; no job in test mode
  sources        the scripts of every job equal the files of the bundle; the world pack equals the design
  gates          the corpus read in the session has the digest and counts of the design; the self-test passed twice identically
                 and equals the reference training
  speed          the steps follow from the recorded speed by the rule of the design
  training       world, arm, repeats, steps and seeds as planned; forecasts of 3 x 64 x 16 finite values with the recorded hash;
                 the corpus digest and the evaluation arrays of the design; the partner world of the design
  arms           the arms of a world share the plan and the initial weights and end in different weights; Q and C2 differ from
                 the control exactly at the steps of exposed items, and at the same number of steps
  repeat         the repeated control is identical to the first run
  rounds         a job list with rounds ran in those rounds; speed tests of one world that ran in different rounds or side by side
                 end in the same weights
  run            the run name belongs to the session and equals the run record; every job has a stage that returned 0; the jobs ran
                 in one environment; the per-step arrays of every training job were copied to Drive (their hashes are recorded)
  frozen files   formal stages: the design, the scripts and the base files equal the freeze record, and so do the scripts of the bundle
Usage: python3 scripts/verify_pretrain_scratch_session_v01.py --stage STAGE --session S --export DIR
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S
import run_pretrain_scratch_v01 as R

ROOT = D.ROOT
EVIDENCE = ROOT / 'evidence/pretrain_scratch_v01'
PINS = {'chronos-forecasting': '2.3.2', 'torch': '2.15.0+cu132', 'transformers': '5.22.1', 'numpy': '2.5.4'}
REHEARSALS = ('rehearsal', 'rehearsal2', 'rehearsal3')
SAME = ('final_state_sha256', 'batches_sha256', 'forecasts_sha256', 'losses_sha256', 'plan_sha256', 'initial_state_sha256')
require = S.require
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def reassemble(export):
    export = Path(export)
    idx = read(export / 'export_index.json')
    data = b''
    for part in idx['parts']:
        b = (export / part['name']).read_bytes()
        require(len(b) == part['bytes'] and sha_bytes(b) == part['sha256'], 'Export part differs from the index: ' + part['name'])
        data += b
    require(len(data) == idx['archive_bytes'] and sha_bytes(data) == idx['archive_sha256'], 'Joined archive differs from the index')
    return idx, data


def extract(data, idx, dest):
    target = Path(dest) / idx['run_id']
    require(not target.exists(), 'Destination exists: ' + str(target))
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as t:
        members = t.getmembers()
        require(all(m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/') and m.name.split('/')[0] in ('out', 'evidence') for m in members),
                'Unexpected archive member')
        target.mkdir(parents=True)
        t.extractall(target, filter='data')
    return target, len(members)


def package_list(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if '==' in line:
            name, version = line.strip().split('==', 1)
            out[name.lower().replace('_', '-')] = version
    return out


def check_training(job, r, run, d, pack_manifest):
    rec = r['record']
    world = D.load_pack(R.PACK, job['world'])
    require((rec['world'], rec['arm'], rec['repeats'], rec['steps']) == (job['world'], job['arm'], job['repeats'], job['steps']), 'Record of another job: ' + job['id'])
    require(rec['seeds'] == J.seeds(world['training_seed'], job['repeats']), 'Seeds differ from the plan: ' + job['id'])
    require(rec['partner'] == D.PARTNER[job['world']] == pack_manifest['worlds'][job['world']]['partner'], 'Partner world differs: ' + job['id'])
    require(rec['evaluation_sha256'] == world['evaluation_sha256'], 'Evaluation arrays differ: ' + job['id'])
    path = run / 'out/jobs' / job['id'] / 'forecasts.npy'
    f = np.load(path, allow_pickle=False)
    require(D.file_sha(path) == rec['forecasts_sha256'] and f.shape == (3, 64, S.HORIZON) and f.dtype == np.float64 and np.isfinite(f).all(), 'Forecasts malformed: ' + job['id'])
    require(all(np.isfinite(rec[k]) for k in ('first_loss', 'last_loss', 'mean_loss_last_tenth')) and 1 <= rec['exposed_steps'] <= 16 * job['repeats'], 'Losses or exposed steps: ' + job['id'])
    return rec


def verify(session, run, d, manifest, expected_jobs, stage, allow_test=False):
    run = Path(run)
    ev, out = run / 'evidence', run / 'out'
    run_record = read(ev / 'run.json')
    require(run_record['zip_sha256'] == manifest['zip_sha256'], 'The session ran another bundle')
    require(allow_test or (run_record['run_id'] == run.name and run.name.startswith(f'pretrain_scratch_{session}_')), 'The run does not belong to the session')
    gpu = read(ev / 'gpu.json')
    require(allow_test or gpu['name'] in d['gpus'], 'GPU outside the design: ' + gpu['name'])
    jobs = read(ev / 'job_list.json')
    require(jobs == expected_jobs and manifest['sessions'][session] == [j['id'] for j in jobs], 'The job list differs from the list of the runner')
    stages = read(ev / 'stages.json')
    require(all(s['returncode'] == 0 for s in stages) and {j['id'] for j in jobs} <= {s['stage'] for s in stages}, 'A stage of the session did not return 0 or a job has no stage')
    done = read(ev / 'jobs_completed.json')
    require(done['session'] == session and done['count'] == sum(j['kind'] != 'gate' for j in jobs), 'The completion record differs from the job list')
    packages = {} if allow_test else package_list(ev / 'env_chronos/pip_freeze.txt')
    require(allow_test or all(packages.get(k) == v for k, v in PINS.items()), 'The training environment differs from the pins')
    if not allow_test:
        plan = read(ROOT / d['corpus']['plan'])
        want = {f['path']: dict(bytes=f['bytes'], sha256=f['sha256']) for r in plan['real'] for f in r['files']}
        want.update({f['path']: dict(bytes=f['bytes'], sha256=f['sha256']) for f in plan['synthetic']['files']})
        got = read(ev / 'corpus_files.json')
        require(got['revision'] == plan['revision'] and got['files'] == want, 'The downloaded corpus files differ from the plan')
    pack_manifest = read(R.PACK / 'manifest.json')
    results, records = {}, {}
    for job in jobs:
        r = results[job['id']] = read(out / 'jobs' / job['id'] / 'result.json')
        require(r['status'] == 'passed' and r['job'] == job and r['session'] == session, 'Job did not pass or belongs elsewhere: ' + job['id'])
        require(allow_test or (r['test_mode'] is False and r['rehearsal'] is (stage in REHEARSALS) and r['design_sha256'] == R.DESIGN_SHA), 'Mode or design of the job: ' + job['id'])
        require(allow_test or all(r['sources'][Path(p).name] == manifest['files'][p] for p in manifest['files'] if p.startswith('scripts/')), 'Scripts differ from the bundle: ' + job['id'])
        require(r['pack_sha256'] == pack_manifest['worlds_sha256'] == d['worlds']['pack_sha256'], 'World pack differs from the design: ' + job['id'])
        require(job.get('gate') == 'corpus' or r['environment']['gpu'] == gpu['name'], 'Job on another GPU: ' + job['id'])
        if job.get('gate') == 'corpus':
            c = r['corpus']
            require(allow_test or (c['digest'], c['real'], c['synthetic'], c['values']) == tuple(d['corpus'][k] for k in ('digest', 'real', 'synthetic', 'values')), 'Corpus of the session differs from the design')
        elif job.get('gate') == 'selftest':
            require(r['selftest']['repeat_identical'] is True and r['selftest']['equals_reference'] is True and r.get('gate_passed') is True, 'Self-test did not pass')
            require(allow_test or r['selftest']['steps'] == d['selftest']['selftest_steps'], 'Self-test of another length')
        elif job['kind'] == 'speed':
            sp = r['speed']
            require(sp['seconds_per_1000_steps'] > 0 and (allow_test or sp['rule'] == R.steps_rule(d, sp['seconds_per_1000_steps'])), 'The steps do not follow from the speed')
            rule, sr = d['training']['steps_rule'], r['record']
            require((sr['world'], sr['arm']) == (job['world'], 'C') and (allow_test or sr['repeats'] == job['repeats']) and sr['steps'] == sp['speed_test_steps'], 'Speed test of another job: ' + job['id'])
            require(allow_test or (sp['speed_test_steps'], sp['timed_from_step'], sp['timed_to_step']) == (rule['speed_test_steps'], rule['timed_from_step'], rule['speed_test_steps']), 'Speed test not as designed')
        else:
            records[job['id']] = check_training(job, r, run, d, pack_manifest)
            require(allow_test or records[job['id']]['corpus_digest'] == d['corpus']['digest'], 'Corpus digest of the job differs: ' + job['id'])
    envs = {json.dumps(results[j['id']]['environment'], sort_keys=True) for j in jobs if j.get('gate') != 'corpus'}
    require(len(envs) == 1, 'The jobs of the session ran in different environments')
    worlds = sorted({j['world'] for j in jobs if j['kind'] == 'train'})
    for w in worlds:
        arms = {j['arm']: records[j['id']] for j in jobs if j['kind'] == 'train' and j['world'] == w}
        require(len({a['plan_sha256'] for a in arms.values()}) == 1 and len({a['initial_state_sha256'] for a in arms.values()}) == 1, 'Arms do not share plan and initial weights: ' + w)
        require(all(len({a[k] for a in arms.values()}) == len(arms) for k in ('final_state_sha256', 'batches_sha256', 'forecasts_sha256')), 'Two arms end in the same weights, batches or forecasts: ' + w)
        for arm in ('Q', 'C2'):
            if arm in arms:
                a = arms[arm]
                require(a['equal_to_control_outside_exposed_steps'] is True and a['steps_differing_from_control'] == a['exposed_steps'] == arms['C']['exposed_steps'],
                        f'Arm {arm} does not differ from the control exactly at the exposed steps: ' + w)
    repeats = [j for j in jobs if j['kind'] == 'repeat']
    for j in repeats:
        r = results[j['id']]
        require(r['repeat']['identical'] is True and all(r['record'][k] == records[j['repeat_of']][k] for k in SAME), 'The repeated control differs')
    speed = [results[j['id']]['speed'] for j in jobs if j['kind'] == 'speed']
    run_jobs = [j for j in jobs if j['kind'] != 'gate']
    side_by_side = None
    per_step = read(ev / 'big_files.json') if (ev / 'big_files.json').exists() else None
    require(per_step is not None or allow_test or stage in ('rehearsal', 'rehearsal2'), 'No record of the per-step arrays')
    if per_step is not None:
        need = {f"{j['id']}/{n}" for j in jobs if j['kind'] in ('train', 'repeat') for n in ('digests.npy', 'losses.npy')}
        require(need <= set(per_step) and all(len(v) == 64 for v in per_step.values()), 'Per-step arrays of a training job were not copied')
    if run_jobs and all('round' in j for j in run_jobs):
        order = sorted({j['round'] for j in run_jobs})
        log = read(ev / 'rounds.json')
        require([x['jobs'] for x in log] == [[j['id'] for j in run_jobs if j['round'] == k] for k in order], 'The rounds of the session differ from the job list')
        probes = [j for j in run_jobs if j['kind'] == 'speed']
        for w in sorted({j['world'] for j in probes}):
            same = {tuple(results[j['id']]['record'][k] for k in ('plan_sha256', 'initial_state_sha256', 'batches_sha256', 'final_state_sha256')) for j in probes if j['world'] == w}
            require(len(same) == 1, 'Speed tests of one world end differently: ' + w)
        if probes:
            side_by_side = []
            for k, x in zip(order, log):
                v = [results[j['id']]['speed']['seconds_per_1000_steps'] for j in probes if j['round'] == k]
                side_by_side.append(dict(jobs=len(v), seconds_per_1000_steps=dict(mean=float(np.mean(v)), slowest=float(max(v))),
                                         gpu_utilization_mean=x.get('gpu_utilization_mean'), gpu_memory_used_max_mib=x.get('gpu_memory_used_max_mib'), cpus=x.get('cpus')))
    return dict(session=session, stage=stage, run_id=run.name, gpu=gpu['name'], driver=gpu.get('driver'), jobs=len(jobs), worlds=worlds,
                training_jobs={k: dict(final_state_sha256=v['final_state_sha256'], forecasts_sha256=v['forecasts_sha256'], steps=v['steps'],
                                       seconds=results[k].get('training_seconds')) for k, v in records.items()},
                repeats_identical=len(repeats), speed=speed[0] if speed else None, side_by_side=side_by_side, earlier_runs=run_record.get('earlier_runs'),
                per_step_files=None if per_step is None else len(per_step), packages={k: packages.get(k) for k in ('chronos-forecasting', 'torch', 'transformers', 'numpy')},
                bundle_zip_sha256=manifest['zip_sha256'], design_sha256=R.DESIGN_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('rehearsal', 'rehearsal2', 'rehearsal3', 'pilot', 'confirmatory'))
    ap.add_argument('--session', required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--dest', type=Path, default=EVIDENCE / 'run_copies')
    a = ap.parse_args(argv)
    record = EVIDENCE / 'sessions' / f'{a.session}_verification.json'
    require(not record.exists(), 'Verification record exists')
    d = R.design()                                                             # refuses a design that differs from the frozen one
    require(a.stage in REHEARSALS or R.frozen(d), 'The design is not frozen')
    R.REHEARSAL = a.stage in REHEARSALS
    require(a.stage in REHEARSALS or d['sessions'][a.session]['kind'] == a.stage, 'The session is not of this stage')
    manifest = read(ROOT / f"dist/pretrain_scratch_{a.session if a.stage == 'pilot' else a.stage}_bundle_manifest_v01.json")
    if a.stage not in REHEARSALS:
        R.require_frozen_files()
        require(manifest['design_sha256'] == R.DESIGN_SHA and all(manifest['files'][p] == D.file_sha(ROOT / p) for p in manifest['files'] if p.startswith('scripts/')),
                'The bundle does not hold the frozen design and scripts')
    idx, data = reassemble(a.export)
    run, n = extract(data, idx, a.dest)
    out = verify(a.session, run, d, manifest, R.job_list(a.session, d), a.stage)
    out.update(status='passed_session_export_verification', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), archive_sha256=idx['archive_sha256'],
               archive_bytes=idx['archive_bytes'], parts=len(idx['parts']), extracted_files=n, run_copy=str(run.relative_to(ROOT)) if run.resolve().is_relative_to(ROOT) else str(run),
               verifier_sha256=D.file_sha(Path(__file__)), evidence=a.stage not in REHEARSALS)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
