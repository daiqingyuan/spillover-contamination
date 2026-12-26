"""Frozen-gradient emulation of the TPAMI main grid, Wikipedia domain: one job per invocation.

Design: protocol/gradpred_wiki_design_v01.json (gate G0 of protocol/NMI_UPGRADE_PLAN_v01.md; development of a predictor
on Wikipedia results that have already been analysed). An emulation job loads one model family at its pinned base state
and one frozen Wikipedia world, verifies the world's inputs against the main-grid pins, and calls
scripts/gradpred_core_v01.emulate_world: gradients are taken at the base parameters only, in evaluation mode, and the
frozen training recipe is replayed on them for the control and the seven treated policies. The job saves the median
forecasts (official forecast API of the family, as in the main grid) of the base model and of the eight emulated
models; no score is computed here. Gate jobs of the three adapter families reuse the pilot runner unchanged
(scripts/run_tpami_lr_pilot_v01b.run_adapter_job); the notebook runs the Chronos-2 two-update gate.
Sessions: fast3 (moirai2, timesfm25, chronos2) and tirex. Job order: gates, the first world of every family, then the
remaining worlds family by family (worlds in the order world_09..16, world_01..08).
Usage: python3 run_gradpred_wiki_v01.py --session SESSION --list
       python3 run_gradpred_wiki_v01.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, os, random, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_main_wiki_v01 as M
import run_tpami_lr_pilot_v01b as P

DESIGN = ROOT / 'protocol/gradpred_wiki_design_v01.json'
DESIGN_SHA = 'a180cd880e3679aa18866b42a65f15cf0002a197c6c0c1280ddde765c872f136'  # frozen design (protocol/gradpred_wiki_freeze_record_v01.json)
SESSIONS = dict(fast3=('moirai2', 'timesfm25', 'chronos2'), tirex=('tirex',))
WORLDS = M.NEW + M.OLD
TREATED = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
REQUIRED_GPU = P.REQUIRED_GPU
FIRST_PROBE, UNITS = 192, 64
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    if DESIGN_SHA is not None:
        require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen gradient-predictor design changed')
    require(d['main_grid_design_sha256'] == M.DESIGN_SHA, 'Design refers to another main-grid design')
    return d


def job_list(session, d=None):
    """Frozen order: adapter gates, the first world of every family, then the remaining worlds family by family."""
    require(session in SESSIONS, 'Unknown session')
    d = d or design()
    main = M.design()
    families = SESSIONS[session]
    require(d['sessions'][session] == list(families) and d['worlds'] == list(WORLDS) and d['policies']['treated'] == list(TREATED),
            'Sessions, worlds or policies differ from the design')
    lrs = {f: M.learning_rate(main, f) for f in families}
    require(all(lrs[f] == d['learning_rates'][f] for f in families), 'Learning rate differs from the design')
    job = lambda f, w: dict(id=f'emu_{f}_{w}', kind='emulate', family=f, world=w, lr=lrs[f])
    jobs = [dict(id=f'gate_{f}', kind='gate', family=f) for f in families if f != 'chronos2']
    jobs += [job(f, WORLDS[0]) for f in families] + [job(f, w) for f in families for w in WORLDS[1:]]
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


class Chronos2GradAdapter:
    """Chronos-2 at the pinned snapshot. loss() is the model's own training objective on (context, label) with every
    series its own group and unknown future covariates, as the Block-1 trainer feeds it; _path_median() is the 0.5
    quantile of the same forward pass (one output patch); predict_median() is the pipeline API with the main-grid
    settings, which reads the parameters of the same module."""
    name = 'chronos2'

    def __init__(self, snapshot, device='cuda:0', eval_batch=8):
        import torch
        from chronos import Chronos2Pipeline
        self.torch, self.device, self.eval_batch = torch, torch.device(device), eval_batch
        self.pipe = Chronos2Pipeline.from_pretrained(str(snapshot), device_map=device, dtype=torch.float32, local_files_only=True)
        self.module = self.pipe.model
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(True)
        self.quantiles = [float(q) for q in self.pipe.quantiles]
        require(self.quantiles.count(0.5) == 1, 'Chronos-2 median quantile missing')
        self.qi = self.quantiles.index(0.5)

    def parameters(self):
        return self.module.parameters()

    def _forward(self, ctx, lab=None):
        torch, n = self.torch, ctx.shape[0]
        unknown = torch.full((n, P.H_LEN), float('nan'), device=ctx.device, dtype=ctx.dtype)
        return self.module(context=ctx, group_ids=torch.arange(n, device=ctx.device), future_covariates=unknown,
                           num_output_patches=1, future_target=lab)

    def loss(self, ctx, lab):
        return self._forward(ctx, lab).loss

    def _path_median(self, ctx):
        return self._forward(ctx).quantile_preds[:, self.qi, :P.H_LEN]

    def predict_median(self, contexts):
        contexts = np.asarray(contexts, dtype=np.float32)
        require(contexts.ndim == 2 and contexts.shape[1] == P.C_LEN, 'Contexts must be [n, 128]')
        with self.torch.no_grad():
            outputs = self.pipe.predict([row.copy() for row in contexts], prediction_length=P.H_LEN, batch_size=self.eval_batch,
                                        context_length=P.C_LEN, cross_learning=False, limit_prediction_length=True)
        return P.extract_native_median(outputs, self.pipe.quantiles, len(contexts))


def equivalence(adapter, contexts, torch):
    """Median of the differentiable path against the official forecast. The difference is taken relative to the larger
    of the forecast's magnitude and the mean absolute value of its context, so that forecasts near zero do not inflate
    it; max_rel_forecast is the plain relative difference (pilot gate definition)."""
    contexts = np.asarray(contexts, dtype=np.float32)
    official = adapter.predict_median(contexts).astype(np.float64)
    with torch.no_grad():
        path = np.concatenate([adapter._path_median(torch.tensor(contexts[i:i + adapter.eval_batch], device=adapter.device)).to('cpu').numpy()
                               for i in range(0, len(contexts), adapter.eval_batch)], 0)
    diff = np.abs(path.astype(np.float64) - official)
    level = np.maximum(np.abs(contexts.astype(np.float64)).mean(axis=1, keepdims=True), 1e-12)
    return dict(max_abs=float(diff.max()), max_rel=float((diff / np.maximum(np.abs(official), level)).max()),
                max_rel_forecast=float((diff / np.maximum(np.abs(official), 1e-12)).max()),
                bit_identical=bool(np.array_equal(path, official.astype(np.float32))), contexts=int(len(contexts)))


def world_inputs(world):
    """Verified inputs of one world: contexts, true pre windows, control fragments, schedule and the treated masks. Every
    treated policy must equal the control except in its exposed probe slots, which must hold the unit's true pre window."""
    meta, contexts = M.load_world(world)
    with np.load(M.resolve(world)['evaluation'][0], allow_pickle=False) as z:
        true_frag = np.concatenate([z['pre_context'], z['pre_target']], axis=1).astype(np.float32)
    require(true_frag.shape == (UNITS, P.C_LEN + P.H_LEN) and np.array_equal(true_frag[:, :P.C_LEN], contexts[:UNITS]),
            'True pre windows malformed: ' + world)
    frag_c, batches = M.load_policy(world, meta, 'C')
    require(all(not np.array_equal(frag_c[FIRST_PROBE + i], true_frag[i]) for i in range(UNITS)), 'Control holds a true probe fragment: ' + world)
    masks = {}
    for pol in TREATED:
        frag, b = M.load_policy(world, meta, pol)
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


def run_emulation(job, out, report):
    import torch
    import gradpred_core_v01 as G
    family, world = job['family'], job['world']
    d = design()
    E = d['emulation']
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    require(torch.cuda.get_device_name(0) == REQUIRED_GPU, 'The emulation runs on the main-grid GPU model: ' + REQUIRED_GPU)
    report['environment'] = P.environment(torch)
    W = world_inputs(world)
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
        adapter = Chronos2GradAdapter(P.chronos_snapshot(), eval_batch=P.BATCH)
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
    require(initial == d['base_state_sha256'][family], 'Base state differs from the main grid: ' + family)
    report.update(training_seed=seed, evaluation_sha256=W['evaluation_sha256'], exposed_units={z: int(m.sum()) for z, m in W['masks'].items()},
                  load_seconds=time.monotonic() - t0, initial_state_sha256=initial, training_mode=bool(adapter.module.training),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    require(not adapter.module.training, 'The emulation takes gradients in evaluation mode')
    eq = equivalence(adapter, W['contexts'], torch)
    report['equivalence'] = eq
    require(family not in E['equivalence']['required_for'] or eq['max_rel'] <= E['equivalence']['tolerance'],
            'Differentiable path differs from the official forecast')
    ref, gate = d['main_grid_control_step0'][family][world], E['step0_gate']
    loss0, norm0 = G.batch_loss_and_gradient_norm(adapter, W['frag_c'], W['batches'][0], P.C_LEN)
    report['step0'] = dict(loss_logged=ref['loss'], loss_emulated=loss0, grad_norm_logged=ref['grad_norm'], grad_norm_emulated=norm0,
                           gated=family in gate['families'])
    if family in gate['families']:
        require(abs(loss0 / ref['loss'] - 1) <= gate['tolerance'] and abs(norm0 / ref['grad_norm'] - 1) <= gate['tolerance'],
                'Step 0 of the control differs from the main-grid training log')
    arrays, info = G.emulate_world(adapter, job['lr'], W['frag_c'], W['batches'], W['true_frag'], W['masks'], W['contexts'],
                                   c_len=P.C_LEN, first_probe=FIRST_PROBE, cache_bytes=E['delta_cache_bytes'], state_bytes=E['replay_state_bytes'],
                                   progress=lambda msg: print(json.dumps(dict(job=job['id'], progress=msg)), flush=True))
    torch.cuda.synchronize()
    require(state() == initial and not adapter.module.training, 'The emulation changed the base state or the mode')
    require(set(arrays) == {'F', 'C', *TREATED}, 'Unexpected emulation arrays')
    for k, v in arrays.items():
        require(v.shape == (3, UNITS, P.H_LEN) and v.dtype == np.float32 and np.isfinite(v).all(), 'Emulation array malformed: ' + k)
    add = info['additivity']
    require(add is not None and add['relative_gradient_difference'] <= E['additivity_tolerance'],
            'The batch gradient is not the mean of the per-series gradients')
    tmp = out / 'emulation.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'emulation.npz')
    write_json(out / 'emulation_info.json', info)
    report.update(emulation=dict(file_sha256=file_sha(out / 'emulation.npz'), info_sha256=file_sha(out / 'emulation_info.json'),
                                 array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                  seconds=info['seconds'], additivity=add, replay_passes=info['replay_passes'], delta_cache=info['delta_cache'],
                  backward_calls=info['backward_calls'], control_displacement_norm=info['policies']['C']['displacement_norm'],
                  first_step=info['control_steps'][0], peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))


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
    require(DESIGN_SHA is not None, 'The gradient-predictor design is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  core_sha256=file_sha(ROOT / 'scripts/gradpred_core_v01.py'), main_runner_sha256=file_sha(Path(M.__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'),
                  design_sha256=DESIGN_SHA, main_grid_design_sha256=M.DESIGN_SHA)
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        (P.run_adapter_job if job['kind'] == 'gate' else run_emulation)(job, out, report)
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
