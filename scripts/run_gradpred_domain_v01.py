"""Frozen-gradient predictions for the station domains (USGS, GHCN): one job per invocation.

Design: protocol/gradpred_domain_prediction_design_v01.json. After the formal worlds of a domain and the domain run
design are frozen, and before any training on those worlds, every world is emulated for the four model families with
the direct emulation (scripts/gradpred_core_v01a.emulate_world_direct): gradients at the released parameters on the
actual batches of every policy, the recipe replayed on them, the forecasts of the emulated models saved. No model is
trained and no score is computed here. The world files are read through the loaders of the domain runner
(scripts/run_tpami_domain_v01.py) with the input checks of the Wikipedia emulation runner; the Chronos-2 gradient
adapter and the equivalence record are those of scripts/run_gradpred_wiki_v01.py, imported unchanged. There is no
step-0 gate: no training log of a domain exists when its predictions are made.
Sessions: fast3_<domain> (moirai2, timesfm25, chronos2; all worlds), tirex_<domain>_a (world_01..08),
tirex_<domain>_b (world_09..W). A further session, check_<domain>, emulates the first world for all four families; it is an
engineering check that exists only in the pilot test mode.
Every emulation record holds, per policy, a digest of the 96 batches in the form of the training records
(intended_batches of the execution code), so that the comparison with the measured values can require that the
emulation and the training job of a family, world and policy used the same batches. Non-finite diagnostics are written
as null and counted; the forecasts themselves must be finite.
Usage: python3 run_gradpred_domain_v01.py --session SESSION --list [--worlds DIR]
       python3 run_gradpred_domain_v01.py --session SESSION --check-inputs [--worlds DIR]
       python3 run_gradpred_domain_v01.py --session SESSION --job JOB_ID --out RUN_DIR [--worlds DIR]
--check-inputs runs the input checks of every world of the session without any model and prints their hashes.
--worlds (rehearsal worlds) is accepted only in the pilot test mode (TPAMI_PILOT_TEST=1); a job of that mode runs the
whole emulation and its record says test_mode.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, random, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_wiki_v01 as R
import run_tpami_domain_v01 as D

P = R.P
DESIGN = ROOT / 'protocol/gradpred_domain_prediction_design_v01.json'
DESIGN_SHA = '74424c9e7ca45edb4ab53ee0f59f0f0d3aad18fcdbdfb16fb73ba20295f3a39c'
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
FAST = ('moirai2', 'timesfm25', 'chronos2')
TREATED, FIRST_PROBE, UNITS = R.TREATED, R.FIRST_PROBE, R.UNITS
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen prediction design changed')
    require(d['predictor']['base_state_sha256'] == R.design()['base_state_sha256'], 'Base states differ from the Wikipedia emulation design')
    return d


def sessions():
    out = {}
    for domain in D.DOMAINS:
        out[f'fast3_{domain}'] = (FAST, domain, None)
        for group in D.GROUPS:
            out[f'tirex_{domain}_{group}'] = (('tirex',), domain, group)
        out[f'check_{domain}'] = (FAST + ('tirex',), domain, 'first')   # engineering check, test mode only
    return out


def job_list(session, worlds_dir=None):
    """Frozen order: the adapter gates of the session's families, the first world of every family, then the remaining
    worlds family by family."""
    require(session in sessions(), 'Unknown session')
    families, domain, group = sessions()[session]
    require(group != 'first' or P.TEST_MODE, 'The check sessions exist only in the pilot test mode')
    dd, g0 = D.design(), R.design()
    _, man = D.open_domain(domain, dd, worlds_dir)
    if group == 'first':
        worlds = D.world_names(man)[:1]
    else:
        worlds = D.world_names(man) if group is None else D.group_worlds(man, group)
    require(len(worlds) > 0, f'Session {session} has no worlds (W = {man["worlds"]})')
    for f in families:
        require(D.learning_rate(dd, f) == g0['learning_rates'][f], 'Learning rate differs from the Wikipedia emulation design: ' + f)
    emu = lambda f, w: dict(id=f'emu_{f}_{domain}_{w}', kind='emulate', family=f, domain=domain, world=w, lr=D.learning_rate(dd, f), mode='direct')
    jobs = [dict(id=f'gate_{f}', kind='gate', family=f) for f in families if f != 'chronos2']
    jobs += [emu(f, worlds[0]) for f in families] + [emu(f, w) for f in families for w in worlds[1:]]
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def world_inputs(world):
    """Verified inputs of one world: contexts, true pre windows, control fragments, schedule and the treated masks. Every
    treated policy must equal the control except in its exposed probe slots, which must hold the unit's true pre window."""
    meta, contexts = D.load_world(world)
    with np.load(D.resolve(world)['evaluation'][0], allow_pickle=False) as z:
        true_frag = np.concatenate([z['pre_context'], z['pre_target']], axis=1).astype(np.float32)
    require(true_frag.shape == (UNITS, P.C_LEN + P.H_LEN) and np.array_equal(true_frag[:, :P.C_LEN], contexts[:UNITS]),
            'True pre windows malformed: ' + world)
    frag_c, batches = D.load_policy(world, meta, 'C')
    require(all(not np.array_equal(frag_c[FIRST_PROBE + i], true_frag[i]) for i in range(UNITS)), 'Control holds a true probe fragment: ' + world)
    masks = {}
    for pol in TREATED:
        frag, b = D.load_policy(world, meta, pol)
        sched = json.loads(Path(meta['files'][pol]['schedule.json'][0]).read_text())
        mask = np.asarray(sched['probe_slot_exposed'], dtype=np.int8)
        require(b == batches and mask.shape == (UNITS,) and np.isin(mask, [0, 1]).all(), 'Schedule or mask differs: ' + pol)
        require(sched['fragment_kinds'][FIRST_PROBE:] == ['probe_slot'] * UNITS and 'probe_slot' not in sched['fragment_kinds'][:FIRST_PROBE],
                'Probe slots are not fragments 192..255: ' + pol)
        require(np.array_equal(frag[:FIRST_PROBE], frag_c[:FIRST_PROBE]), 'Non-probe fragments differ from the control: ' + pol)
        for i in range(UNITS):
            expected = true_frag[i] if mask[i] else frag_c[FIRST_PROBE + i]
            require(np.array_equal(frag[FIRST_PROBE + i], expected), f'Probe slot {i} of {pol} is not the expected fragment')
        masks[pol] = mask
    return dict(contexts=contexts, true_frag=true_frag, frag_c=frag_c, batches=batches, masks=masks,
                training_seed=meta['training_seed'], evaluation_sha256=meta['evaluation_sha256'])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def batch_digests(world):
    """Per policy, the SHA-256 of the 96 batches of the policy's own files in the form the training jobs record
    (intended_batches of the execution code: step, fragment ids, hashes of the contexts and of the targets), as compact
    JSON with sorted keys. world_inputs has shown that these batches are the ones the emulation differentiates: the
    control batches with the exposed probe slots holding the true pre windows."""
    meta, _ = D.load_world(world)
    return {pol: digest(P.intended_batches(*D.load_policy(world, meta, pol))) for pol in ('C',) + TREATED}


def check_inputs(session, worlds_dir=None):
    """The input checks of every world of the session, without any model."""
    out = {}
    for w in sorted({j['world'] for j in job_list(session, worlds_dir) if j['kind'] == 'emulate'}):
        W = world_inputs(w)
        out[w] = dict(evaluation_sha256=W['evaluation_sha256'], training_seed=int(W['training_seed']),
                      exposed_units={z: int(m.sum()) for z, m in W['masks'].items()}, intended_batches_sha256=batch_digests(w))
    return out


def finite_json(value, count):
    """A copy with every non-finite number replaced by None; count[0] is raised by their number."""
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
        # The execution code of the main grid compares the GPU name with its module constant REQUIRED_GPU. Its file is
        # unchanged; the constant is set here to the session's GPU after that GPU has been checked against ALLOWED_GPUS.
        P.REQUIRED_GPU = gpu_name(torch)
        report['gpu'] = P.REQUIRED_GPU
    else:
        report['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    P.run_adapter_job(job, out, report)


def run_emulation(job, out, report):
    import torch
    import gradpred_core_v01 as G
    import gradpred_core_v01a as GA
    family, world = job['family'], job['world']
    d, E = design(), R.design()['emulation']
    report['gpu'] = gpu_name(torch)
    report['environment'] = P.environment(torch)
    W = world_inputs(world)
    report['intended_batches_sha256'] = batch_digests(world)
    seed = int(W['training_seed'])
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
    require(initial == d['predictor']['base_state_sha256'][family], 'Base state differs from the released model: ' + family)
    report.update(training_seed=seed, evaluation_sha256=W['evaluation_sha256'], exposed_units={z: int(m.sum()) for z, m in W['masks'].items()},
                  load_seconds=time.monotonic() - t0, initial_state_sha256=initial, training_mode=bool(adapter.module.training),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    require(not adapter.module.training, 'The emulation takes gradients in evaluation mode')
    eq = R.equivalence(adapter, W['contexts'], torch)
    report['equivalence'] = eq
    require(family not in E['equivalence']['required_for'] or eq['max_rel'] <= E['equivalence']['tolerance'],
            'Differentiable path differs from the official forecast')
    loss0, norm0 = G.batch_loss_and_gradient_norm(adapter, W['frag_c'], W['batches'][0], P.C_LEN)
    require(math.isfinite(loss0) and math.isfinite(norm0), 'Non-finite loss or gradient of the first control batch at the released parameters')
    report['step0'] = dict(loss_logged=None, loss_emulated=loss0, grad_norm_logged=None, grad_norm_emulated=norm0, gated=False)
    arrays, info = GA.emulate_world_direct(adapter, job['lr'], W['frag_c'], W['batches'], W['true_frag'], W['masks'], W['contexts'],
                                           c_len=P.C_LEN, first_probe=FIRST_PROBE, state_bytes=E['replay_state_bytes'],
                                           progress=lambda msg: print(json.dumps(dict(job=job['id'], progress=msg)), flush=True))
    torch.cuda.synchronize()
    require(state() == initial and not adapter.module.training, 'The emulation changed the base state or the mode')
    require(set(arrays) == {'F', 'C', *TREATED}, 'Unexpected emulation arrays')
    for k, v in arrays.items():
        require(v.shape == (3, UNITS, P.H_LEN) and v.dtype == np.float32 and np.isfinite(v).all(), 'Emulation array malformed: ' + k)
    tmp = out / 'emulation.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'emulation.npz')
    nulls = [0]
    info = finite_json(info, nulls)          # diagnostics only: the arrays above are finite
    report['nonfinite_diagnostics_written_as_null'] = nulls[0]
    write_json(out / 'emulation_info.json', info)
    report.update(emulation=dict(file_sha256=file_sha(out / 'emulation.npz'), info_sha256=file_sha(out / 'emulation_info.json'),
                                 array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                  mode=info['mode'], seconds=info['seconds'], additivity=info['composition'], row_independence=info['row_independence'],
                  shared_gradient_tensors=info['shared_gradient_tensors'], replay_passes=info['replay_passes'], delta_cache=info['delta_cache'],
                  backward_calls=info['backward_calls'], control_displacement_norm=info['policies']['C']['displacement_norm'],
                  first_step=info['control_steps'][0], peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--job'); ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds', type=Path, help='test mode only: a rehearsal worlds folder')
    a = ap.parse_args(argv)
    design()
    if a.list:
        print(json.dumps(job_list(a.session, a.worlds)))
        return
    if a.check_inputs:
        print(json.dumps(check_inputs(a.session, a.worlds)))
        return
    require((DESIGN_SHA is not None and D.DESIGN_SHA is not None) or P.TEST_MODE, 'The prediction design or the domain run design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, a.worlds)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), test_mode=P.TEST_MODE, runner_sha256=file_sha(Path(__file__)),
                  core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01a.py'), frozen_core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01.py'),
                  wiki_runner_sha256=file_sha(Path(R.__file__)), domain_runner_sha256=file_sha(Path(D.__file__)),
                  main_runner_sha256=file_sha(Path(R.M.__file__)), execution_core_sha256=file_sha(Path(P.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'), design_sha256=DESIGN_SHA, wiki_design_sha256=R.DESIGN_SHA,
                  domain_run_design_sha256=D.DESIGN_SHA, worlds_manifest_sha256=file_sha(D.STATE['worlds_dir'] / 'manifest.json'),
                  worlds_mode=D.STATE['manifest']['mode'])
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        (run_gate if job['kind'] == 'gate' else run_emulation)(job, out, report)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=R.now(), elapsed_seconds=time.monotonic() - t0)
        nulls = [0]
        report = finite_json(report, nulls)   # a non-finite number in a record is written as null and counted
        report['nonfinite_record_values_written_as_null'] = nulls[0]
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
