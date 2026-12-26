"""Session runner of the from-scratch pretraining control (design text: protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v06.md).

One process per job, started by the session notebook:
  --session S --list                     prints the jobs of the session as JSON
  --session S --job J --out OUT          runs one job; its record is OUT/jobs/J/result.json
Jobs of a session, in order: the gate `corpus` (reads the downloaded corpus files, checks every file and the corpus digest,
writes the arrays that the training jobs read), the gate `selftest` (determinism of the training on this GPU and equality
with the reference training: arm Q of the first pilot world for a few steps, hashes only), then the training jobs of the
session's worlds (arm C first) and one repeated control. A pilot session with more repeats lists its jobs only when the
decisions of the pilots with fewer repeats are present and say `not passed`. Large per-step arrays stay in OUT/../big and are not part of the export.
Jobs that carry the same `round` run side by side on the GPU of the session, each in its own process (design, execution); a round
starts when every job of the rounds before it has ended. The numbers of a job do not depend on what runs beside it.

SCRATCH_TEST=1 (tests and CPU rehearsal only): micro architecture, CPU allowed, the scale given in SCRATCH_TEST_SCALE; the
records say so and are refused by the verifier of formal sessions.
SCRATCH_REHEARSAL=1 (the sessions `rehearsal` and `rehearsal2` only, before the freeze): the study's architecture and corpus on the
GPU of a session. `rehearsal`: the speed test and one short control with its repeat. `rehearsal2`: the speed test with one to four
jobs side by side. `rehearsal3`: the control arm of the pilot worlds at the full number of steps. Their jobs train the control arm
only (the self-test gate trains arm Q for a few steps, as in every session). Their records are not evidence.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S

ROOT = D.ROOT
DESIGN = ROOT / 'protocol/pretrain_scratch_design_v01.json'
DESIGN_SHA = 'ee37059763fc34fb06ef42e1e760977b4feb98ec53739489bec0ca07bb50a3a4'   # frozen design (protocol/pretrain_scratch_freeze_record_v01.json)
CHOICE_RECORD = ROOT / 'protocol/pretrain_scratch_pilot_choice_v01.json'    # written from the verified pilot sessions
PILOT_RECORDS = ROOT / 'evidence/pretrain_scratch_v01/pilot'                # PILOT_r<repeats>.json, the decision of each pilot
FREEZE_RECORD = ROOT / 'protocol/pretrain_scratch_freeze_record_v01.json'
REGISTRATION = ROOT / 'protocol/pretrain_scratch_osf_registration_v01.json'  # written after the registration of the freeze was read back
PACK = ROOT / 'data/controlled/pretrain_scratch_v01'
TEST = os.environ.get('SCRATCH_TEST') == '1'
REHEARSAL = os.environ.get('SCRATCH_REHEARSAL') == '1'
MICRO = dict(S.TINY, d_model=32, d_ff=64, d_kv=8, num_layers=1, num_decoder_layers=1, num_heads=2)
require = S.require


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def file_sha(path):
    return D.file_sha(path)


def write_json(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)


def design():
    d = json.loads(DESIGN.read_text(encoding='utf-8'))
    require(DESIGN_SHA is None or file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    t = d['training']
    require((J.LEARNING_RATE, J.WARMUP, J.WEIGHT_DECAY, J.MAX_GRAD_NORM, J.BATCH) == (t['learning_rate'], t['warmup_steps'], t['weight_decay'], t['max_grad_norm'], t['batch']),
            'The training constants of the job module differ from the design')
    if TEST:
        d = dict(d, test_scale=json.loads(os.environ['SCRATCH_TEST_SCALE']))
    return d


def frozen(d):
    return DESIGN_SHA is not None and str(d.get('status', '')).startswith('frozen')


def steps_of(d):
    """Steps of every training job: the number of the design (test mode: from the test scale)."""
    return int(d['test_scale']['steps']) if TEST else int(d['training']['steps'])


def require_frozen_files():
    """For the local tools of the formal stages (bundles, verification, analysis): the design, the runner, the scripts, the base
    files, the corpus plan and the world pack equal the freeze record. Returns the record."""
    require(FREEZE_RECORD.exists() and DESIGN_SHA is not None, 'The study is not frozen')
    rec = json.loads(FREEZE_RECORD.read_text(encoding='utf-8'))
    require(rec['design']['sha256'] == DESIGN_SHA == file_sha(DESIGN), 'The design differs from the freeze record')
    require(file_sha(ROOT / rec['runner']['path']) == rec['runner']['sha256'], 'The runner differs from the freeze record')
    for group in ('scripts', 'base_files'):
        for rel, digest in rec[group].items():
            require(file_sha(ROOT / rel) == digest, 'A file differs from the freeze record: ' + rel)
    require(file_sha(ROOT / rec['corpus']['plan']) == rec['corpus']['plan_sha256'], 'The corpus plan differs from the freeze record')
    require(file_sha(ROOT / rec['world_pack']['path'] / 'manifest.json') == rec['world_pack']['manifest_sha256'], 'The world pack differs from the freeze record')
    return rec


def require_registration():
    """Formal bundles are built after the registration of the freeze: its record names the freeze record that was registered."""
    require(REGISTRATION.exists(), 'No registration record: the registration of the freeze comes first')
    reg = json.loads(REGISTRATION.read_text(encoding='utf-8'))
    require(reg.get('freeze_record_sha256') == file_sha(FREEZE_RECORD) and reg.get('design_sha256') == DESIGN_SHA
            and str(reg.get('registration_url', '')).startswith('https://osf.io/'), 'The registration record does not belong to this freeze')
    return reg


def earlier_pilot_records(d, repeats):
    """The decisions that must exist, and say `not passed`, before a pilot session with `repeats` may run."""
    order = list(d['pilot']['repeats'])
    return [PILOT_RECORDS / f'PILOT_r{r}.json' for r in order[:order.index(repeats)]]


def require_earlier_pilots_failed(d, repeats):
    for path in earlier_pilot_records(d, repeats):
        require(path.exists(), 'The pilot with fewer repeats is decided first: ' + path.name)
        r = json.loads(path.read_text(encoding='utf-8'))
        require(r['design_sha256'] == DESIGN_SHA and r['rule']['passes'] is False, 'A pilot with fewer repeats did not fail: ' + path.name)


def steps_rule(d, seconds_per_1000):
    """The rule from which the number of steps of the design was taken (used by the speed tests of the rehearsals): the largest
    multiple of `multiple` steps that a speed test projects to finish within `seconds`, at most max_steps; proceed says whether
    that is at least min_steps."""
    rule = d['training']['steps_rule']
    fit = int(rule['seconds'] / seconds_per_1000 * 1000) if seconds_per_1000 > 0 else 0
    steps = min(int(rule['max_steps']), fit - fit % rule['multiple'])
    return dict(steps=steps, proceed=steps >= rule['min_steps'])


def with_rounds(jobs, repeat, parallel):
    """Design, execution: arm by arm (C, Q, C2), the worlds of the session in groups of at most `parallel`; each group is one
    round. The repeated control joins the last group of arm Q when that group has room and otherwise runs last, alone."""
    require(isinstance(parallel, int) and not isinstance(parallel, bool) and 1 <= parallel <= 4, 'execution.parallel must be 1, 2, 3 or 4')
    rnd, room = 0, None
    for arm in S.ARMS:
        group = [j for j in jobs if j['arm'] == arm]
        require(len(group) >= 1, 'No job of arm ' + arm)
        for i in range(0, len(group), parallel):
            rnd += 1
            for j in group[i:i + parallel]:
                j['round'] = rnd
        if arm == 'Q':
            room = (rnd, parallel - len(group[i:i + parallel]))
    repeat['round'] = room[0] if room[1] > 0 else rnd + 1
    return jobs + [repeat]


def job_list(session, d=None):
    d = d or design()
    require(session in d['sessions'], 'Unknown session: ' + session)
    s = d['sessions'][session]
    gates = [dict(id='gate_corpus', kind='gate', gate='corpus'), dict(id='gate_selftest', kind='gate', gate='selftest')]
    if s['kind'] == 'speed':
        return gates + [dict(id='speed_' + s['world'], kind='speed', world=s['world'], repeats=s['repeats'], size=s['size'])]
    if s['kind'] == 'rehearsal':
        require(REHEARSAL or TEST, 'The rehearsal session runs only in rehearsal mode')
        job = dict(id=f"{s['world']}_C_r{s['repeats']}", kind='train', world=s['world'], arm='C', repeats=s['repeats'], size=s['size'],
                   steps=int(d['test_scale']['steps']) if TEST else int(s['steps']))
        return gates + [dict(id='speed_' + s['world'], kind='speed', world=s['world'], repeats=s['repeats'], size=s['size']), job,
                        dict(job, id=job['id'] + '_repeat', kind='repeat', repeat_of=job['id'])]
    if s['kind'] == 'rehearsal_full':                     # the control arm of the session's worlds at the full number of steps, side by side
        require(REHEARSAL or TEST, 'The rehearsal session runs only in rehearsal mode')
        return gates + [dict(id=f"{w}_C_r{s['repeats']}", kind='train', world=w, arm='C', repeats=s['repeats'], size=s['size'],
                             steps=int(d['test_scale']['steps']) if TEST else int(s['steps']), round=1) for w in s['worlds']]
    if s['kind'] == 'rehearsal_parallel':                 # level k: k speed tests side by side, on the session's worlds in turn
        require(REHEARSAL or TEST, 'The rehearsal session runs only in rehearsal mode')
        return gates + [dict(id=f"probe{k}{'abcd'[i]}_{s['worlds'][i % len(s['worlds'])]}", kind='speed', world=s['worlds'][i % len(s['worlds'])], repeats=s['repeats'],
                             size=s['size'], round=k) for k in s['levels'] for i in range(k)]
    if s['kind'] == 'pilot':
        repeats, size = s['repeats'], s['size']
        if not TEST:
            require_earlier_pilots_failed(d, repeats)
    else:
        require(TEST or CHOICE_RECORD.exists(), 'The repeats are not chosen yet: the pilot comes first')
        choice = d['test_scale'] if TEST else json.loads(CHOICE_RECORD.read_text(encoding='utf-8'))
        require(TEST or choice['design_sha256'] == DESIGN_SHA, 'The pilot choice belongs to another design')
        repeats, size = choice['repeats'], choice['size']
    steps = steps_of(d)
    jobs = [dict(id=f'{w}_{arm}_r{repeats}', kind='train', world=w, arm=arm, repeats=repeats, size=size, steps=steps)
            for w in s['worlds'] for arm in S.ARMS]
    first = jobs[0]
    return gates + with_rounds(jobs, dict(first, id=first['id'] + '_repeat', kind='repeat', repeat_of=first['id']), d['execution']['parallel'])


def environment(need_gpu=True):
    import torch
    env = dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__)
    for name in ('chronos', 'transformers'):
        try:
            env[name] = __import__(name).__version__
        except Exception as exc:                                  # recorded, the job fails later if the package is needed
            env[name] = 'unavailable: ' + type(exc).__name__
    if torch.cuda.is_available():
        require(torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    else:
        require(TEST or not need_gpu, 'A CUDA device is required')
        env['gpu'] = 'cpu (test mode)'
    return env


def device_of(env, d):
    if env['gpu'].startswith('cpu'):
        return 'cpu'
    require(TEST or env['gpu'] in d['gpus'], 'A session of this study runs on one of: ' + ', '.join(d['gpus']) + '; got ' + env['gpu'])
    return 'cuda'


def arch_of(size, d):
    return MICRO if TEST else d['model']['sizes'][size]


def cache_dir(out):
    return Path(out).parent / 'cache'


def gate_corpus(out, d, report):
    """Reads the corpus files, checks them against the plan and the corpus digest of the design, and writes the arrays."""
    raw = Path(os.environ['SCRATCH_CORPUS_DIR'])
    plan = Path(os.environ['SCRATCH_TEST_PLAN']) if TEST else ROOT / d['corpus']['plan']
    require(TEST or file_sha(plan) == d['corpus']['plan_sha256'], 'The corpus plan differs from the design')
    c = D.load_corpus(plan, raw, check_files=True)
    report['corpus'] = dict(digest=c['digest'], real=c['real'], synthetic=c['synthetic'], values=int(len(c['values'])), counts=c['counts'])
    require(TEST or (c['digest'] == d['corpus']['digest'] and c['real'] == d['corpus']['real'] and c['synthetic'] == d['corpus']['synthetic']),
            'The corpus read in this session differs from the corpus of the design')
    cache = cache_dir(out)
    cache.mkdir(parents=True, exist_ok=False)
    for k in ('values', 'offsets', 'weights', 'runs'):
        np.save(cache / (k + '.npy'), c[k])
    write_json(cache / 'cache.json', dict(digest=c['digest'], files={k: file_sha(cache / (k + '.npy')) for k in ('values', 'offsets', 'weights', 'runs')}))
    report['corpus']['constant_context_windows_checked'] = bool((c['runs'] >= 1).all())


def load_cache(out, d):
    cache = cache_dir(out)
    meta = json.loads((cache / 'cache.json').read_text())
    require(TEST or meta['digest'] == d['corpus']['digest'], 'The cached corpus differs from the design')
    require(all(file_sha(cache / (k + '.npy')) == meta['files'][k] for k in ('values', 'offsets', 'weights', 'runs')), 'The cached corpus arrays differ from the record of the gate')
    c = {k: np.load(cache / (k + '.npy')) for k in ('values', 'offsets', 'weights', 'runs')}
    c['digest'] = meta['digest']
    return c


def gate_selftest(out, d, report, env):
    """On the device of the session: a short training twice from the same seeds ends in the same weights, and the training of
    the jobs equals the reference training bit for bit."""
    import torch
    scale = d['test_scale'] if TEST else d['selftest']
    arm, name = scale.get('arm', 'Q'), scale.get('world', d['worlds']['pilot'][0])
    corpus, world = load_cache(out, d), D.load_pack(PACK, name)
    device, arch = device_of(env, d), arch_of('tiny', d)
    kw = dict(arm=arm, repeats=scale['selftest_repeats'], steps=scale['selftest_steps'], batch=scale['selftest_batch'], arch=arch, device=device)
    a, aa = J.run_job(world, corpus, **kw)
    b, ba = J.run_job(world, corpus, **kw)
    sd = J.seeds(world['training_seed'], kw['repeats'])
    S.deterministic(torch)
    plan = S.slot_plan(sd['plan'], kw['steps'], kw['batch'], np.diff(corpus['offsets']), n_items=64, repeats=kw['repeats'], weights=corpus['weights'],
                       eligible=D.eligible_windows(corpus))
    ref = S.make_model(sd['init'], arch)
    S.train(ref, plan, D.SeriesView(corpus['values'], corpus['offsets']), S.arm_material(arm, world['exposed'], world['sham'], world['sham2'], world['mask']),
            lr=J.LEARNING_RATE, warmup=J.WARMUP, seed=sd['dropout'], device=device)
    report['selftest'] = dict(repeat_identical=bool(a == b and np.array_equal(aa['forecasts'], ba['forecasts']) and np.array_equal(aa['losses'], ba['losses'])),
                              equals_reference=bool(S.state_sha(ref) == a['final_state_sha256']), final_state_sha256=a['final_state_sha256'], steps=kw['steps'], arm=arm, world=name)
    report['gate_passed'] = report['selftest']['repeat_identical'] and report['selftest']['equals_reference']
    require(report['gate_passed'], 'The self-test of the training did not pass on this device')


def big_dir(out, job_id):
    return Path(out).parent / 'big' / job_id


def run_speed(job, out, d, report, env):
    import torch
    corpus, world = load_cache(out, d), D.load_pack(PACK, job['world'])
    device = device_of(env, d)
    rule = d['test_scale'] if TEST else d['training']['steps_rule']
    steps, start = int(rule['speed_test_steps']), int(rule['timed_from_step'])
    marks = {}

    def tick(done, mean_loss):
        if device == 'cuda':
            torch.cuda.synchronize()
        marks[done] = time.perf_counter()
    rec, arr = J.run_job(world, corpus, arm='C', repeats=job['repeats'] if not TEST else rule['repeats'], steps=steps, batch=d['training']['batch'] if not TEST else rule['batch'],
                         arch=arch_of(job['size'], d), device=device, progress=(start, tick))
    last = max(marks)
    per_1000 = (marks[last] - marks[start]) / (last - start) * 1000
    report['speed'] = dict(speed_test_steps=steps, timed_from_step=start, timed_to_step=last, seconds_per_1000_steps=per_1000, rule=steps_rule(d, per_1000))
    report['record'] = rec


def run_train(job, out, d, report, env):
    corpus, world = load_cache(out, d), D.load_pack(PACK, job['world'])
    device = device_of(env, d)
    control_id = f"{job['world']}_C_r{job['repeats']}"
    control = None
    if job['arm'] != 'C' or job['kind'] == 'repeat':
        path = big_dir(out, control_id) / 'digests.npy'
        require(path.exists(), 'The control of this world has not run in this session: ' + control_id)
        require(json.loads((Path(out) / 'jobs' / control_id / 'result.json').read_text())['status'] == 'passed', 'The control of this world did not pass: ' + control_id)
        control = np.load(path)
    done = [0.0]

    def tick(step, mean_loss):
        done[0] = step
        print(json.dumps(dict(step=step, mean_loss=round(mean_loss, 5), utc=now())), flush=True)
    t0 = time.perf_counter()
    rec, arr = J.run_job(world, corpus, arm=job['arm'], repeats=job['repeats'], steps=job['steps'], batch=d['training']['batch'] if not TEST else d['test_scale']['batch'],
                         arch=arch_of(job['size'], d), device=device, control_digests=control, progress=(max(1, job['steps'] // 20), tick))
    report['training_seconds'] = time.perf_counter() - t0
    here = Path(out) / 'jobs' / job['id']
    np.save(here / 'forecasts.npy', arr['forecasts'])
    k = max(1, job['steps'] // 200)
    np.save(here / 'losses_binned.npy', arr['losses'][:len(arr['losses']) // k * k].reshape(-1, k).mean(axis=1).astype(np.float32))
    big = big_dir(out, job['id'])
    big.mkdir(parents=True, exist_ok=False)
    np.save(big / 'digests.npy', arr['digests'])
    np.save(big / 'losses.npy', arr['losses'])
    rec['forecasts_sha256'], rec['losses_sha256'] = file_sha(here / 'forecasts.npy'), hashlib.sha256(arr['losses'].tobytes()).hexdigest()
    if job['kind'] == 'repeat':
        first = json.loads((Path(out) / 'jobs' / job['repeat_of'] / 'result.json').read_text())['record']
        same = {k: first[k] == rec[k] for k in ('final_state_sha256', 'batches_sha256', 'forecasts_sha256', 'losses_sha256', 'plan_sha256', 'initial_state_sha256')}
        report['repeat'] = dict(of=job['repeat_of'], identical=all(same.values()), fields=same)
        require(report['repeat']['identical'], 'The repeated control differs from the first run')
    report['record'] = rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    rehearsal_session = d['sessions'][a.session]['kind'] in ('rehearsal', 'rehearsal_parallel', 'rehearsal_full')
    require(TEST or frozen(d) or (REHEARSAL and rehearsal_session), 'The design of the study is not frozen')
    require(not REHEARSAL or rehearsal_session, 'Rehearsal mode runs the rehearsal sessions only')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    report = dict(job=job, session=a.session, status='running', started_utc=now(), test_mode=TEST, rehearsal=REHEARSAL, design_sha256=DESIGN_SHA,
                  sources={n: file_sha(scripts / n) for n in ('run_pretrain_scratch_v01.py', 'pretrain_scratch_job_v01.py', 'pretrain_scratch_data_v01.py', 'pretrain_scratch_v01.py')},
                  pack_sha256=json.loads((PACK / 'manifest.json').read_text())['worlds_sha256'])
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job.get('gate') == 'corpus':
            report['environment'] = dict(python=sys.version.split()[0], numpy=np.__version__, pyarrow=__import__('pyarrow').__version__, gpu=os.environ.get('SCRATCH_GPU_NAME', 'not used'))
            gate_corpus(a.out, d, report)
            report['gate_passed'] = True
        else:
            env = report['environment'] = environment()
            if job.get('gate') == 'selftest':
                gate_selftest(a.out, d, report, env)
            elif job['kind'] == 'speed':
                run_speed(job, a.out, d, report, env)
            else:
                run_train(job, a.out, d, report, env)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='nonfinite' if isinstance(exc, FloatingPointError) else 'failed', error_type=type(exc).__name__, error_message=str(exc),
                      traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
