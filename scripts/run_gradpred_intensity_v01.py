"""Frozen-gradient emulation under the conditions of the exposure-intensity study (E1): one job per invocation.

Design: protocol/gradpred_intensity_design_v01.json. A job emulates one family, world and condition: it builds the
condition's inputs (scripts/gradpred_intensity_inputs_v01.py) from the frozen inputs of the intensity study
(scripts/run_intensity_wiki_v01.load_policy, every file checked against the inputs manifest) and the main-grid world
(scripts/run_gradpred_wiki_v01.world_inputs: contexts, true pre windows, masks), checks step by step that the batches the
core will differentiate are the training batches of the control, Z and Z_complement, loads the family at its released
state, records the equivalence of the differentiable path (required for Chronos-2) and the step-0 values against the
intensity training logs (gated for TimesFM 2.5), and calls scripts/gradpred_core_v01a.emulate_world_direct unchanged with
the condition's learning rate. It saves the median forecasts of F, C, Z and Z_complement; no score is computed here.
Gate jobs of TimesFM 2.5 reuse the pilot runner unchanged (scripts/run_tpami_lr_pilot_v01b.run_adapter_job); the notebook
runs the Chronos-2 two-update gate.
Sessions: chronos2_a, chronos2_b, timesfm25_a, timesfm25_b (worlds 01..08 and 09..16). Job order: the gate, then per world
in ascending order the conditions B, LP, LM, A1, A9, D, D1.
Usage: python3 run_gradpred_intensity_v01.py --session SESSION --list
       python3 run_gradpred_intensity_v01.py --session SESSION --check-inputs
       python3 run_gradpred_intensity_v01.py --session SESSION --job JOB_ID --out RUN_DIR
--check-inputs runs the input checks of every world and condition of the session without any model.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, math, os, random, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_wiki_v01 as R             # frozen: world inputs of the main grid, Chronos-2 gradient adapter, equivalence
import run_intensity_wiki_v01 as I            # frozen: inputs of the intensity study, checked against their manifest
import gradpred_intensity_inputs_v01 as GI

P, M = R.P, R.M
DESIGN = ROOT / 'protocol/gradpred_intensity_design_v01.json'
DESIGN_SHA = '3b61e5d99447111c705ee826632e71b835cfa9f443f2b2239d5df3590b294da5'  # frozen design (protocol/gradpred_intensity_freeze_record_v01.json)
STEP0 = ROOT / 'protocol/gradpred_intensity_step0_reference_v01.json'
STEP0_SHA = 'e1bab92dd1c48d2ee00e5860607ce16d1291dcb61bd1f5552c9f36ca29be5471'
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
FAMILIES = ('chronos2', 'timesfm25')
CONDITIONS = ('B', 'LP', 'LM', 'A1', 'A9', 'D', 'D1')
POLICIES = ('Z', 'Z_complement')
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))
SESSIONS = dict(chronos2_a=('chronos2', WORLDS[:8]), chronos2_b=('chronos2', WORLDS[8:]),
                timesfm25_a=('timesfm25', WORLDS[:8]), timesfm25_b=('timesfm25', WORLDS[8:]))
UNITS = R.UNITS
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    require(tuple(d['families']) == FAMILIES and tuple(d['conditions']) == CONDITIONS and tuple(d['worlds']) == WORLDS
            and tuple(d['policies']) == POLICIES, 'Families, conditions, worlds or policies differ from the runner')
    for key, (path, digest) in dict(intensity=(I.DESIGN, d['base']['intensity_design']['sha256']),
                                    emulation=(R.DESIGN, d['base']['emulation_design']['sha256'])).items():
        require(file_sha(path) == digest, 'Base design changed: ' + key)
    require(d['base']['intensity_inputs_manifest']['sha256'] == I.INPUTS_SHA, 'Inputs manifest differs from the intensity runner')
    require(d['base_state_sha256'] == {f: R.design()['base_state_sha256'][f] for f in FAMILIES}, 'Base states differ from the emulation design')
    i = I.design()
    for c in CONDITIONS:
        dc = d['conditions'][c]
        require(dc['input_set'] == GI.OWN_SET[c] and dc['control_input_set'] == GI.CONTROL_SET[c] and dc['core_rounds'] == GI.PRESENTATIONS[c]
                and dc['steps'] == GI.STEPS[GI.OWN_SET[c]] == i['conditions'][c]['steps'], 'Condition differs from the inputs module: ' + c)
        for f in FAMILIES:
            require(d['learning_rates'][c][f] == I.learning_rate(i, c, f), f'Learning rate of {c}/{f} differs from the intensity design')
    return d


def step0_reference():
    require(file_sha(STEP0) == STEP0_SHA, 'Step-0 reference changed')
    return json.loads(STEP0.read_text())


def job_list(session, d=None):
    require(session in SESSIONS, 'Unknown session')
    d = d or design()
    family, worlds = SESSIONS[session]
    jobs = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    for w in worlds:
        for c in CONDITIONS:
            jobs.append(dict(id=f'emu_{family}_{w}_{c}', kind='emulate', family=family, world=w, condition=c,
                             control_input_set=GI.CONTROL_SET[c], input_set=GI.OWN_SET[c], steps=GI.STEPS[GI.OWN_SET[c]],
                             lr=d['learning_rates'][c][family], mode='direct'))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def load_set(world, meta, input_set, policy):
    """Fragments, batches, round numbers and schedule of one input set and policy, through the frozen intensity loader
    (which checks both files against the inputs manifest and the steps against the execution code's module constant)."""
    steps, old = GI.STEPS[input_set], P.STEPS
    P.STEPS = steps
    try:
        frag, batches = I.load_policy(world, meta, policy, input_set=input_set, steps=steps)
    finally:
        P.STEPS = old
    path = I.inputs_dir() / world / input_set / policy / 'schedule.json'
    sched = json.loads(path.read_text())
    require(file_sha(path) == meta['manifest']['files'][f'{world}/{input_set}/{policy}/schedule.json'], 'Schedule changed: ' + str(path))
    require([[int(f) for f in b['fragment_ids']] for b in sched['batches']] == batches, 'Schedule differs from the loaded batches')
    return frag, batches, [int(b['round']) for b in sched['batches']], sched


def condition_inputs(world, condition):
    """Verified emulation inputs of one world and condition (see the module text)."""
    W = R.world_inputs(world)
    meta, contexts = I.load_world(world)
    require(np.array_equal(contexts, W['contexts']) and meta['training_seed'] == int(W['training_seed'])
            and meta['evaluation_sha256'] == W['evaluation_sha256'], 'Intensity inputs and main-grid world differ: ' + world)
    frag_c, batches_c, rounds_c, _ = load_set(world, meta, GI.CONTROL_SET[condition], 'C')
    ren = GI.renumber(condition, frag_c, batches_c, rounds_c)
    GI.verify_control(ren, frag_c, batches_c)
    masks, checked = {}, {}
    for pol in POLICIES:
        frag_p, batches_p, _, sched = load_set(world, meta, GI.OWN_SET[condition], pol)
        mask = np.asarray(sched['probe_slot_exposed'], dtype=np.int8)
        require(np.array_equal(mask, W['masks'][pol]), 'Mask differs from the main grid: ' + pol)
        checked[pol] = GI.verify_policy(ren, W['true_frag'], mask, frag_p, batches_p)
        masks[pol] = mask
    digest = hashlib.sha256(json.dumps(ren['batches'], separators=(',', ':')).encode()).hexdigest()
    return dict(contexts=W['contexts'], true_frag=W['true_frag'], masks=masks, ren=ren, training_seed=int(W['training_seed']),
                evaluation_sha256=W['evaluation_sha256'], steps_checked=checked, renumbered_batches_sha256=digest,
                renumbered_fragments_sha256=hashlib.sha256(np.ascontiguousarray(ren['frag']).tobytes()).hexdigest())


def check_inputs(session):
    out = {}
    for j in job_list(session):
        if j['kind'] != 'emulate':
            continue
        X = condition_inputs(j['world'], j['condition'])
        out[j['id']] = dict(first_probe=X['ren']['first_probe'], rounds=X['ren']['rounds'], steps=len(X['ren']['batches']),
                            fragments=int(X['ren']['frag'].shape[0]), steps_checked=X['steps_checked'],
                            exposed_units={z: int(m.sum()) for z, m in X['masks'].items()},
                            renumbered_batches_sha256=X['renumbered_batches_sha256'],
                            renumbered_fragments_sha256=X['renumbered_fragments_sha256'])
    return out


def finite_json(value, count):
    """A copy with every non-finite number replaced by None; count[0] is raised by their number (as the station runner)."""
    if isinstance(value, dict):
        return {k: finite_json(v, count) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v, count) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        count[0] += 1
        return None
    return value


def gpu_name(torch):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    name = torch.cuda.get_device_name(0)
    require(name in ALLOWED_GPUS, 'The emulation runs on one of: ' + ', '.join(ALLOWED_GPUS) + '; got ' + name)
    return name


def run_gate(job, out, report):
    import torch
    if not P.TEST_MODE:
        P.REQUIRED_GPU = gpu_name(torch)          # the execution code compares the GPU with this module constant
        report['gpu'] = P.REQUIRED_GPU
    P.run_adapter_job(job, out, report)


def run_emulation(job, out, report):
    import torch
    import gradpred_core_v01 as G
    import gradpred_core_v01a as GA
    family, world, condition = job['family'], job['world'], job['condition']
    d, E = design(), R.design()['emulation']
    report['gpu'] = gpu_name(torch)
    report['environment'] = P.environment(torch)
    X = condition_inputs(world, condition)
    ren = X['ren']
    report.update(inputs=dict(first_probe=ren['first_probe'], rounds=ren['rounds'], steps=len(ren['batches']), fragments=int(ren['frag'].shape[0]),
                              steps_checked=X['steps_checked'], renumbered_batches_sha256=X['renumbered_batches_sha256'],
                              renumbered_fragments_sha256=X['renumbered_fragments_sha256']))
    seed = X['training_seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    if family == 'chronos2':
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
        import controlled_training_cuda_runtime as rt
        report['versions'] = rt.verify_source_pins()
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        adapter = R.Chronos2GradAdapter(P.chronos_snapshot(), eval_batch=P.BATCH)
        state = lambda: rt.state_snapshot(adapter.module)['sha256']
    else:
        import tpami_model_adapters_v01 as A
        A.set_determinism()
        report['pins'] = A.PINS[family]
        adapter = A.build(family, device='cuda:0', eval_batch=P.BATCH)
        adapter.module.eval()
        state = adapter.state_sha256
    torch.cuda.reset_peak_memory_stats(0)
    initial = state()
    require(initial == d['base_state_sha256'][family], 'Base state differs from the released model: ' + family)
    report.update(training_seed=seed, evaluation_sha256=X['evaluation_sha256'], exposed_units={z: int(m.sum()) for z, m in X['masks'].items()},
                  load_seconds=time.monotonic() - t0, initial_state_sha256=initial, training_mode=bool(adapter.module.training),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    require(not adapter.module.training, 'The emulation takes gradients in evaluation mode')
    eq = R.equivalence(adapter, X['contexts'], torch)
    report['equivalence'] = eq
    rule = d['emulation']['equivalence']
    require(family not in rule['required_for'] or eq['max_rel'] <= rule['tolerance'], 'Differentiable path differs from the official forecast')
    ref = step0_reference()['values'][family][world][GI.CONTROL_SET[condition] if condition not in ('LP', 'LM') else condition]
    loss0, norm0 = G.batch_loss_and_gradient_norm(adapter, ren['frag'], ren['batches'][0], P.C_LEN)
    require(math.isfinite(loss0) and math.isfinite(norm0), 'Non-finite loss or gradient of the first control batch at the released parameters')
    gate = d['emulation']['step0']
    report['step0'] = dict(reference_job=ref['job'], loss_logged=ref['loss'], loss_emulated=loss0, grad_norm_logged=ref['grad_norm'],
                           grad_norm_emulated=norm0, loss_ratio=loss0 / ref['loss'], gated=family in gate['gated_families'])
    if family in gate['gated_families']:
        require(abs(loss0 / ref['loss'] - 1) <= gate['tolerance'] and abs(norm0 / ref['grad_norm'] - 1) <= gate['tolerance'],
                'Step 0 of the control differs from the intensity training log')
    arrays, info = GA.emulate_world_direct(adapter, job['lr'], ren['frag'], ren['batches'], X['true_frag'], X['masks'], X['contexts'],
                                           c_len=P.C_LEN, first_probe=ren['first_probe'], rounds=ren['rounds'],
                                           state_bytes=d['emulation']['replay_state_bytes'],
                                           progress=lambda msg: print(json.dumps(dict(job=job['id'], progress=msg)), flush=True))
    torch.cuda.synchronize()
    require(state() == initial and not adapter.module.training, 'The emulation changed the base state or the mode')
    require(set(arrays) == {'F', 'C', *POLICIES}, 'Unexpected emulation arrays')
    for k, v in arrays.items():
        require(v.shape == (3, UNITS, P.H_LEN) and v.dtype == np.float32 and np.isfinite(v).all(), 'Emulation array malformed: ' + k)
    tmp = out / 'emulation.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'emulation.npz')
    nulls = [0]
    info = finite_json(info, nulls)
    report['nonfinite_diagnostics_written_as_null'] = nulls[0]
    write_json(out / 'emulation_info.json', info)
    report.update(emulation=dict(file_sha256=file_sha(out / 'emulation.npz'), info_sha256=file_sha(out / 'emulation_info.json'),
                                 array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                  mode=info['mode'], seconds=info['seconds'], composition=info['composition'], row_independence=info['row_independence'],
                  shared_gradient_tensors=info['shared_gradient_tensors'], replay_passes=info['replay_passes'],
                  backward_calls=info['backward_calls'], displacement_norm={z: info['policies'][z]['displacement_norm'] for z in info['policies']},
                  first_step=info['control_steps'][0], peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    d = design()
    if a.list:
        print(json.dumps(job_list(a.session, d)))
        return
    if a.check_inputs:
        print(json.dumps(check_inputs(a.session)))
        return
    require((DESIGN_SHA is not None and d['status'].startswith('frozen')) or P.TEST_MODE, 'The design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), test_mode=P.TEST_MODE, runner_sha256=file_sha(Path(__file__)),
                  inputs_module_sha256=file_sha(ROOT / 'scripts/gradpred_intensity_inputs_v01.py'),
                  core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01a.py'), frozen_core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01.py'),
                  wiki_runner_sha256=file_sha(Path(R.__file__)), intensity_runner_sha256=file_sha(Path(I.__file__)),
                  main_runner_sha256=file_sha(Path(M.__file__)), execution_core_sha256=file_sha(Path(P.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), design_sha256=DESIGN_SHA,
                  emulation_design_sha256=R.DESIGN_SHA, intensity_design_sha256=I.DESIGN_SHA, intensity_inputs_manifest_sha256=I.INPUTS_SHA,
                  step0_reference_sha256=STEP0_SHA)
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        (run_gate if job['kind'] == 'gate' else run_emulation)(job, out, report)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        nulls = [0]
        report = finite_json(report, nulls)
        report['nonfinite_record_values_written_as_null'] = nulls[0]
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
