"""Persistence study, Wikipedia: one job per invocation (design protocol/persistence_wiki_design_v01.json).

A training job is one world, family and policy in two phases:
  exposure    the main-grid training (input set B, 96 steps), then an evaluation (checkpoint k000);
  background  training continued from those weights on the background fragments only (input set P, 384 steps, a new
              optimizer and schedule), with evaluations of the states after 128, 256 and 384 steps (k128, k256, k384).
Gate and F jobs run through the frozen execution code of the main grid unchanged (scripts/run_tpami_lr_pilot_v01b.py).
The exposure phase uses its frozen pieces unchanged (TimesFM 2.5: adapters, train_steps_guarded, the evaluation of
run_adapter_job; Chronos-2: the native audited path of run_chronos_job). What this runner adds, each listed in DIFFERENCES:
  - the input loaders (data/controlled/persistence_wiki_v01/<world>/B/<policy> and <world>/P/background, every file checked
    against the manifest of the inputs);
  - the background phase: TimesFM 2.5, train_steps_checkpointed, a copy of train_steps_guarded that also copies the module
    state after the listed steps; Chronos-2, the frozen native path once more, started from the exposure weights, with a
    callback that saves the model after the listed steps;
  - the evaluation of each checkpoint into <job>/<checkpoint>/predictions.npz;
  - the GPU: one of ALLOWED_GPUS, as in the runner of the exposure-strength study.
No scores are computed here.

Rehearsal (PERSISTENCE_REHEARSAL=1, not evidence): world pilot_01 of the learning-rate pilot, control policy, from
data/controlled/persistence_wiki_rehearsal_v01.
Usage: python3 run_persistence_wiki_v01.py --session SESSION --list
       python3 run_persistence_wiki_v01.py --session SESSION --job JOB_ID --out RUN_DIR
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse, gc, json, os, random, shutil, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as P
import run_tpami_main_wiki_v01 as M

DESIGN = ROOT / 'protocol/persistence_wiki_design_v01.json'
DESIGN_SHA = '63b1d7a127ee7a3dc228a0076f233b0067d305509dc9cbc84b1c5f226d973885'   # frozen design (protocol/persistence_wiki_freeze_record_v01.json)
INPUTS = ROOT / 'data/controlled/persistence_wiki_v01'
INPUTS_SHA = 'c677107c61ab971bc26168ca31e7e92bb208518a927db3b2b50b15b04fd93b37'   # manifest of the formal inputs (protocol/persistence_wiki_freeze_record_v01.json)
REHEARSAL = os.environ.get('PERSISTENCE_REHEARSAL') == '1'
REHEARSAL_INPUTS = ROOT / 'data/controlled/persistence_wiki_rehearsal_v01'
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
FAMILIES = ('chronos2', 'timesfm25')
POLICIES = ('C', 'Z', 'Z_complement')
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))
STEPS_EXPOSURE, STEPS_BACKGROUND, KEEP = 96, 384, (128, 256)
CHECKPOINTS = ('k000', 'k128', 'k256', 'k384')
BACKGROUND_FORCE_NONFINITE_STEP = -1   # tests only
PILOT_LOAD_WORLD = P.load_world
STATE = {}
DIFFERENCES = [
    'train_steps_checkpointed = run_tpami_lr_pilot_v01b.train_steps_guarded with two changes: after the update of every step in keep, '
    'the module state is copied to host memory with its SHA-256; the forced non-finite step of the tests is BACKGROUND_FORCE_NONFINITE_STEP',
    'run_adapter_persistence = run_tpami_lr_pilot_v01b.run_adapter_job (kind train) for the exposure phase, followed by the seeds set again, '
    'the background phase with train_steps_checkpointed and the evaluation of the final state and of the copied states',
    'chronos_phase = the training part of run_tpami_lr_pilot_v01b.run_chronos_job with the start model as an argument (the base model in the '
    'exposure phase, the exposure weights in the background phase), ledger and trainer folders named by phase, the ledger metadata with the '
    'phase and with the start state of the phase as base_initial_state_sha256 (the key the audited trainer checks before the first step), '
    'an optional callback that saves the model after listed steps, and the final model saved for its evaluation',
    'chronos_eval = the evaluation part of run_tpami_lr_pilot_v01b.run_chronos_job, writing into the folder of the checkpoint',
]
require, file_sha, write_json = P.require, P.file_sha, P.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def design():
    d = json.loads(DESIGN.read_text())
    require(DESIGN_SHA is None or file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen design')
    ph = d['phases']
    require(tuple(d['families']) == FAMILIES and ph['exposure']['steps'] == STEPS_EXPOSURE and ph['background']['steps'] == STEPS_BACKGROUND
            and tuple(ph['background']['evaluated_after_steps']) == KEEP + (STEPS_BACKGROUND,) and tuple(d['checkpoints']) == CHECKPOINTS,
            'Families, phases or checkpoints of the design differ from the runner')
    return d


def sessions():
    if REHEARSAL:
        return {f'{f}_per_rehearsal': (f, ('pilot_01',)) for f in FAMILIES}
    return dict(chronos2_per_a=('chronos2', WORLDS[:8]), chronos2_per_b=('chronos2', WORLDS[8:]), timesfm25_per_a=('timesfm25', WORLDS))


def job_list(session, d=None):
    """Order inside a session: the adapter gate (TimesFM 2.5; the notebook runs the Chronos-2 gate separately), F for every
    world, then per world the jobs of C, Z, Z_complement, then one repeat of the first training job. The rehearsal trains the
    control only."""
    require(session in sessions(), 'Unknown session')
    family, worlds = sessions()[session]
    d = d or design()
    lr = d['learning_rate'][family]
    require(isinstance(lr, float) and lr > 0, 'Learning rate of the design')
    gates = [] if family == 'chronos2' else [dict(id=f'gate_{family}', kind='gate', family=family)]
    jobs = gates + [dict(id=f'F_{family}_{w}', kind='base_eval', family=family, world=w) for w in worlds]
    for w in worlds:
        for pol in (('C',) if REHEARSAL else POLICIES):
            jobs.append(dict(id=f'train_{family}_{w}_{pol}', kind='train', family=family, world=w, policy=pol, lr=lr,
                             steps_exposure=STEPS_EXPOSURE, steps_background=STEPS_BACKGROUND, keep=list(KEEP)))
    first = next(j for j in jobs if j['kind'] == 'train')
    jobs.append(dict(first, id='repeat_' + first['id'], repeat_of=first['id']))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def inputs_dir():
    return REHEARSAL_INPUTS if REHEARSAL else INPUTS


def inputs_manifest():
    path = inputs_dir() / 'manifest.json'
    digest = file_sha(path)
    man = json.loads(path.read_text())
    if REHEARSAL:
        require(man['status'] == 'rehearsal_inputs_not_evidence', 'Not the rehearsal inputs')
    else:
        require(man['status'] == 'prepared_persistence_inputs_no_model_results', 'Not the inputs of the study')
        require(INPUTS_SHA is None or digest == INPUTS_SHA, 'The manifest of the inputs differs from its pin')
        require(DESIGN_SHA is None or man['design_sha256'] == DESIGN_SHA, 'The inputs were built under another design')
    return man, digest


def load_world(world):
    """Training seed, evaluation SHA-256 and the 192 evaluation contexts of a world, through the frozen loaders."""
    man = STATE.get('manifest') or inputs_manifest()[0]
    meta, contexts = PILOT_LOAD_WORLD(world) if REHEARSAL else M.load_world(world)
    seed, digest = int(meta['training_seed']), meta['evaluation_sha256']
    rec = man['worlds'][world]
    require(rec['training_seed'] == seed and rec['evaluation_sha256'] == digest, f'{world}: the inputs were built from another world')
    return dict(training_seed=seed, evaluation_sha256=digest, manifest=man), contexts


def _read_set(world, meta, input_set, policy, steps, n_fragments):
    man, directory = meta['manifest'], inputs_dir() / world / input_set / policy
    for name in ('train.npz', 'schedule.json'):
        require(file_sha(directory / name) == man['files'][f'{world}/{input_set}/{policy}/{name}'], f'{world}/{input_set}/{policy}/{name} changed')
    with np.load(directory / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    sched = json.loads((directory / 'schedule.json').read_text())
    require(sched['policy'] == policy and sched.get('input_set', 'B') == input_set, 'Schedule belongs to another policy or input set')
    batches = [list(map(int, b['fragment_ids'])) for b in sched['batches']]
    require(frag.ndim == 2 and frag.shape == (n_fragments, P.C_LEN + P.H_LEN) and len(frag) == sched['fragments'] and np.isfinite(frag).all(),
            'Fragments malformed')
    require(len(batches) == steps and all(len(b) == P.BATCH and len(set(b)) == P.BATCH and min(b) >= 0 and max(b) < len(frag) for b in batches),
            'Schedule malformed')
    return frag, batches


def load_policy(world, meta, policy):
    """Input set B of a policy (the exposure phase); called with the signature of the execution code."""
    require(P.STEPS == STEPS_EXPOSURE, 'The execution code is not set to the steps of the exposure phase')
    return _read_set(world, meta, 'B', policy, STEPS_EXPOSURE, 256)


def load_background(world, meta):
    """Input set P (the background phase), the same for every policy of a world."""
    return _read_set(world, meta, 'P', 'background', STEPS_BACKGROUND, 1024)


def set_seeds(torch, seed, cuda):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)


def session_gpu():
    """The GPU of this job's process; one of ALLOWED_GPUS. A session uses one model: the notebook checks it once and stops
    when a job record names another one."""
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
    name = torch.cuda.get_device_name(0)
    require(name in ALLOWED_GPUS, 'A session of this study runs on one of: ' + ', '.join(ALLOWED_GPUS) + '; got ' + name)
    return name


def nonfinite_chronos(exc):
    """The execution code has no non-finite rule for Chronos-2: it raises RuntimeError('Nonfinite ...')."""
    return isinstance(exc, RuntimeError) and str(exc).startswith(('Nonfinite', 'No finite nonzero gradient'))


# ---------------------------------------------------------------- TimesFM 2.5 (adapter path)

def train_steps_checkpointed(A, adapter, batches, lr, total_steps, keep):
    """run_tpami_lr_pilot_v01b.train_steps_guarded with the same operations in the same order; after the update of every step
    listed in keep (counted from 1), a copy of the module state on the host and its SHA-256 are taken. Returns (log, bad, kept)."""
    torch = A.torch
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                            foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total_steps - s) / total_steps))
    adapter.module.train()
    log, bad, kept = [], None, {}
    for step, (ctx, lab) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        loss = adapter.loss(ctx, lab)
        if step == BACKGROUND_FORCE_NONFINITE_STEP:  # tests only
            loss = loss * float('nan')
        if not torch.isfinite(loss):
            bad = dict(stage='loss', step=step, value=repr(float(loss.detach())))
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=False)
        if not torch.isfinite(norm):
            bad = dict(stage='gradient', step=step, value=repr(float(norm)), loss=float(loss.detach()))
            break
        log.append((float(loss.detach()), float(norm), sched.get_last_lr()[0]))
        opt.step(); sched.step()
        if step + 1 in keep:
            kept[step + 1] = ({k: v.detach().to('cpu').clone() for k, v in adapter.module.state_dict().items()}, adapter.state_sha256())
    adapter.module.eval()
    return log, bad, kept


def adapter_eval(adapter, contexts, out_k, digest, report):
    median = adapter.predict_median(contexts).reshape(3, 64, P.H_LEN).astype(np.float32)
    if not np.isfinite(median).all():
        report['nonfinite'] = dict(stage='prediction', checkpoint=out_k.name, nonfinite_values=int((~np.isfinite(median)).sum()))
        raise P.NonFinite('non-finite predictions at ' + out_k.name)
    require(adapter.state_sha256() == digest, 'Evaluation changed the state: ' + out_k.name)
    out_k.mkdir(parents=True, exist_ok=False)
    return dict(state_sha256=digest, predictions=P.save_predictions(out_k, median))


def run_adapter_persistence(job, out, report):
    import torch
    import tpami_model_adapters_v01 as A
    A.set_determinism()
    if not P.TEST_MODE:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) == P.REQUIRED_GPU, 'The session requires ' + P.REQUIRED_GPU)
        torch.cuda.reset_peak_memory_stats(0)
    sync = (lambda: None) if P.TEST_MODE else torch.cuda.synchronize
    report['environment'] = P.environment(torch)
    report['pins'] = A.PINS[job['family']]
    report['test_mode'] = P.TEST_MODE
    meta, contexts = load_world(job['world'])
    seed = int(meta['training_seed'])
    set_seeds(torch, seed, not P.TEST_MODE)
    t0 = time.monotonic()
    adapter = A.build(job['family'], device=P.DEVICE, eval_batch=P.BATCH)
    report.update(training_seed=seed, load_seconds=time.monotonic() - t0, initial_state_sha256=adapter.state_sha256(),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    ck = report['checkpoints'] = {}
    frag, batches = load_policy(job['world'], meta, job['policy'])
    exp = report['exposure'] = dict(intended_batches=P.intended_batches(frag, batches))
    ft = torch.tensor(frag, device=P.DEVICE)
    t1 = time.monotonic()
    log, bad = P.train_steps_guarded(A, adapter, [(ft[ids, :P.C_LEN], ft[ids, P.C_LEN:]) for ids in batches], job['lr'], STEPS_EXPOSURE)
    sync()
    exp.update(train_seconds=time.monotonic() - t1, steps_completed=len(log), losses=[x[0] for x in log],
               grad_norms_before_clipping=[x[1] for x in log], learning_rates=[x[2] for x in log], final_state_sha256=adapter.state_sha256())
    if bad is not None:
        report['nonfinite'] = dict(bad, phase='exposure')
        raise P.NonFinite(f"non-finite {bad['stage']} at exposure step {bad['step']}")
    require(len(log) == STEPS_EXPOSURE and all(np.isfinite(x[0]) and np.isfinite(x[1]) for x in log), 'Exposure training incomplete or non-finite')
    ck['k000'] = adapter_eval(adapter, contexts, out / 'k000', exp['final_state_sha256'], report)
    set_seeds(torch, seed, not P.TEST_MODE)
    fragb, batchesb = load_background(job['world'], meta)
    bg = report['background'] = dict(intended_batches=P.intended_batches(fragb, batchesb), initial_state_sha256=adapter.state_sha256())
    require(bg['initial_state_sha256'] == exp['final_state_sha256'], 'The background phase does not start from the exposure weights')
    fb = torch.tensor(fragb, device=P.DEVICE)
    t2 = time.monotonic()
    log2, bad2, kept = train_steps_checkpointed(A, adapter, [(fb[ids, :P.C_LEN], fb[ids, P.C_LEN:]) for ids in batchesb], job['lr'],
                                                STEPS_BACKGROUND, set(KEEP))
    sync()
    bg.update(train_seconds=time.monotonic() - t2, steps_completed=len(log2), losses=[x[0] for x in log2],
              grad_norms_before_clipping=[x[1] for x in log2], learning_rates=[x[2] for x in log2], final_state_sha256=adapter.state_sha256(),
              kept_state_sha256={str(k): v[1] for k, v in sorted(kept.items())})
    if bad2 is None:
        require(len(log2) == STEPS_BACKGROUND and all(np.isfinite(x[0]) and np.isfinite(x[1]) for x in log2), 'Background training incomplete or non-finite')
        ck['k384'] = adapter_eval(adapter, contexts, out / 'k384', bg['final_state_sha256'], report)
    for k in KEEP:
        if k in kept:
            state, digest = kept[k]
            adapter.module.load_state_dict(state)
            require(adapter.state_sha256() == digest, f'The copied state after {k} steps does not reload')
            ck[f'k{k:03d}'] = adapter_eval(adapter, contexts, out / f'k{k:03d}', digest, report)
    report['peak_cuda_allocated_bytes'] = None if P.TEST_MODE else torch.cuda.max_memory_allocated(0)
    if bad2 is not None:
        report['nonfinite'] = dict(bad2, phase='background')
        raise P.NonFinite(f"non-finite {bad2['stage']} at background step {bad2['step']}")


# ---------------------------------------------------------------- Chronos-2 (native path)

def chronos_phase(env, start_model, start_sha, frag, batches, seed, lr, steps, out, name, save_after, job_id, rec):
    """The training part of run_tpami_lr_pilot_v01b.run_chronos_job: a fresh clone of the start model, the audited trainer on the
    scheduled dataset, the recipe CHRONOS_TRAINING, max_steps = steps. Returns (trained clone, {step: (folder, state SHA-256)})."""
    torch, rt, TrainingArguments, TrainerCallback, Chronos2Model = env
    intended = rt.expected_batches(frag, batches)
    rec['intended_batches'] = P.intended_batches(frag, batches)
    clone = Chronos2Model(deepcopy(start_model.config)).to(device='cuda:0', dtype=torch.float32)
    clone.load_state_dict(start_model.state_dict())
    for p in clone.parameters():
        p.requires_grad_(True)
    require(rt.state_snapshot(clone)['sha256'] == start_sha, 'Fresh clone differs from the start of the phase: ' + name)
    ledger = rt.AuditLedger(out / f'audit_{name}.json', intended, dict(job=job_id, phase=name, base_initial_state_sha256=start_sha, seed=seed),
                            deadline_seconds=1800)
    dataset = rt.ScheduledChronos2Dataset(frag, batches, ledger)
    args = TrainingArguments(output_dir=str(out / f'trainer_{name}'), per_device_train_batch_size=P.BATCH, per_device_eval_batch_size=P.BATCH,
                             max_steps=steps, use_cpu=False, report_to='none', logging_strategy='no', logging_nan_inf_filter=False,
                             disable_tqdm=True, learning_rate=lr, seed=seed, data_seed=seed, **P.CHRONOS_TRAINING)
    require(args.device.type == 'cuda', 'Training device fallback is forbidden')
    saved = {}

    class SaveAfter(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step in save_after:
                folder = out / 'tmp_models' / f'k{state.global_step:03d}'
                model.save_pretrained(str(folder), safe_serialization=True)
                saved[state.global_step] = (folder, rt.state_snapshot(model)['sha256'])
            return control

    trainer = rt.AuditedChronos2Trainer(model=clone, args=args, train_dataset=dataset, audit_ledger=ledger,
                                        callbacks=[SaveAfter()] if save_after else None)
    t1 = time.monotonic()
    try:
        trainer.train()
        rt.synchronize()
    finally:
        rec['saved_state_sha256'] = {str(k): v[1] for k, v in sorted(saved.items())}
        rec['saved_folders'] = {str(k): str(v[0].relative_to(out)) for k, v in sorted(saved.items())}
        STATE['saved'] = saved
    require(trainer.state.global_step == steps and trainer.pending is None, 'Uncommitted or short training: ' + name)
    trainer.close_audit_hooks()
    final = rt.state_snapshot(clone)
    ledger.data['status'] = 'passed'; ledger.persist()
    losses = [e['value'] for e in ledger.data['events'] if e['kind'] == 'finite_native_training_loss']
    norms = [e['l2_norm_after_native_clipping'] for e in ledger.data['events'] if e['kind'] == 'finite_gradients_before_optimizer']
    require(len(losses) == steps and ledger.data['update_completed'] == steps, 'Ledger incomplete: ' + name)
    rec.update(train_seconds=time.monotonic() - t1, steps_completed=steps, losses=losses, grad_norms_after_native_clipping=norms,
               final_state_sha256=final['sha256'])
    del trainer
    gc.collect(); torch.cuda.empty_cache()
    return clone, saved


def chronos_eval(env, Chronos2Pipeline, model_dir, expected_sha, contexts, seed, out_k):
    """The evaluation part of run_tpami_lr_pilot_v01b.run_chronos_job, into the folder of the checkpoint."""
    torch, rt = env[0], env[1]
    t2 = time.monotonic()
    set_seeds(torch, seed, True)  # as Block-1 do_evaluate
    pipe = Chronos2Pipeline.from_pretrained(str(model_dir), device_map='cuda:0', dtype=torch.float32, local_files_only=True)
    pipe.model.eval()
    for p in pipe.model.parameters():
        p.requires_grad_(False)
    before = rt.state_snapshot(pipe.model)
    require(before['sha256'] == expected_sha, 'Reloaded model differs from the saved state: ' + out_k.name)
    outputs = pipe.predict([row.copy() for row in contexts], prediction_length=P.H_LEN, batch_size=P.BATCH, context_length=P.C_LEN,
                           cross_learning=False, limit_prediction_length=True)
    median = P.extract_native_median(outputs, pipe.quantiles, 192).reshape(3, 64, P.H_LEN)
    require(rt.state_snapshot(pipe.model) == before, 'Prediction changed the model state')
    out_k.mkdir(parents=True, exist_ok=False)
    rec = dict(state_sha256=expected_sha, eval_seconds=time.monotonic() - t2, predictions=P.save_predictions(out_k, median),
               native_quantiles=[float(q) for q in pipe.quantiles])
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    return rec


def run_chronos_persistence(job, out, report):
    require(not P.TEST_MODE, 'Chronos-2 jobs have no CPU test mode')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    import torch
    import controlled_training_cuda_runtime as rt
    from chronos import Chronos2Pipeline
    from chronos.chronos2.model import Chronos2Model
    from transformers import TrainingArguments, TrainerCallback
    report['versions'] = rt.verify_source_pins()
    report['cuda_device_probe'] = rt.require_cuda_device()
    require(torch.cuda.get_device_name(0) == P.REQUIRED_GPU, 'The session requires ' + P.REQUIRED_GPU)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats(0)
    report['environment'] = P.environment(torch)
    env = (torch, rt, TrainingArguments, TrainerCallback, Chronos2Model)
    meta, contexts = load_world(job['world'])
    seed = int(meta['training_seed'])
    snap = P.chronos_snapshot()
    set_seeds(torch, seed, True)
    base = Chronos2Pipeline.from_pretrained(str(snap), device_map='cuda:0', dtype=torch.float32, local_files_only=True).model
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    initial = rt.state_snapshot(base)
    require(initial['sha256'] == P.CHRONOS['base_sha'], 'Chronos-2 base state differs')
    report.update(training_seed=seed, initial_state_sha256=initial['sha256'])
    ck = report['checkpoints'] = {}
    tmp = out / 'tmp_models'
    try:
        frag, batches = load_policy(job['world'], meta, job['policy'])
        exp = report['exposure'] = {}
        trained, _ = chronos_phase(env, base, P.CHRONOS['base_sha'], frag, batches, seed, job['lr'], STEPS_EXPOSURE, out, 'exposure', (), job['id'], exp)
        require(rt.state_snapshot(base) == initial, 'Frozen base changed')
        trained.save_pretrained(str(tmp / 'k000'), safe_serialization=True)
        ck['k000'] = chronos_eval(env, Chronos2Pipeline, tmp / 'k000', exp['final_state_sha256'], contexts, seed, out / 'k000')
        set_seeds(torch, seed, True)
        fragb, batchesb = load_background(job['world'], meta)
        bg = report['background'] = dict(initial_state_sha256=exp['final_state_sha256'])
        failure = None
        try:
            final, _ = chronos_phase(env, trained, exp['final_state_sha256'], fragb, batchesb, seed, job['lr'], STEPS_BACKGROUND, out,
                                     'background', set(KEEP), job['id'], bg)
            final.save_pretrained(str(tmp / 'k384'), safe_serialization=True)
            del final
            STATE['saved'][STEPS_BACKGROUND] = (tmp / 'k384', bg['final_state_sha256'])
        except RuntimeError as exc:
            if not nonfinite_chronos(exc):
                raise
            failure = exc
        del trained
        gc.collect(); torch.cuda.empty_cache()
        for k, (folder, digest) in sorted(STATE.get('saved', {}).items()):
            ck[f'k{k:03d}'] = chronos_eval(env, Chronos2Pipeline, folder, digest, contexts, seed, out / f'k{k:03d}')
        report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
        if failure is not None:
            report['nonfinite'] = dict(stage='chronos2_execution_code', phase='background', message=str(failure))
            raise failure
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)   # weights are not kept (as the main grid)


# ---------------------------------------------------------------- main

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
    require(REHEARSAL or P.TEST_MODE or (DESIGN_SHA is not None and INPUTS_SHA is not None and d['status'].startswith('frozen')), 'The design of the study is not frozen')
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list(a.session, d)}
    require(a.job in jobs, 'Unknown job for this session')
    job = jobs[a.job]
    man, man_sha = inputs_manifest()
    STATE.clear()
    STATE.update(job=job, manifest=man)
    P.load_world, P.load_policy = load_world, load_policy   # the execution code reads these module globals
    P.STEPS = STEPS_EXPOSURE
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(Path(__file__)),
                  execution_core_sha256=file_sha(Path(P.__file__)), main_runner_sha256=file_sha(Path(M.__file__)),
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'),
                  runtime_sha256=file_sha(ROOT / 'scripts/controlled_training_cuda_runtime.py'), design_sha256=DESIGN_SHA,
                  inputs_manifest_sha256=man_sha, rehearsal=REHEARSAL, steps_of_execution_code=int(P.STEPS))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if not P.TEST_MODE:
            P.REQUIRED_GPU = session_gpu()
        if job['kind'] == 'train':
            (run_chronos_persistence if job['family'] == 'chronos2' else run_adapter_persistence)(job, out, report)
        else:
            (P.run_chronos_job if job['family'] == 'chronos2' else P.run_adapter_job)(job, out, report)
        report['status'] = 'passed'
    except P.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        if job['kind'] == 'train' and job['family'] == 'chronos2' and nonfinite_chronos(exc):
            report.update(status='nonfinite', nonfinite_message=str(exc))
            report.setdefault('nonfinite', dict(stage='chronos2_execution_code', message=str(exc)))
        else:
            report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
            raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
