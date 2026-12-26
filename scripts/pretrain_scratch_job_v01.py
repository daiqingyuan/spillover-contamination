"""One training job of the from-scratch pretraining control: plan, training with per-step records, forecasts. Draft, not frozen
(protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v04.md).

The three arms of a world at one number of repeats share the plan (base windows and item slots), the initial weights and the
dropout stream; they differ only in the windows that the items of the exposed units carry. train_job performs the arithmetic
of pretrain_scratch_v01.train (same optimiser, schedule, clipping and order of operations) with the indexed batch assembly and
records the SHA-256 of every input batch; a test requires identical weights and losses.
"""
from __future__ import annotations

import hashlib

import numpy as np

import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S

require = S.require
LEARNING_RATE, WARMUP, WEIGHT_DECAY, MAX_GRAD_NORM, BATCH = 1e-3, 1000, 0.0, 1.0, 256


def seeds(training_seed, repeats):
    """Seeds shared by the arms of a world: plan (depends on the repeats), initial weights and dropout stream."""
    one = lambda *key: int(np.random.SeedSequence([int(training_seed), *key]).generate_state(1)[0])
    return dict(plan=one(11, int(repeats)), init=one(12), dropout=one(13))


def exposed_steps(plan, mask):
    """Steps whose batch holds an item of an exposed unit: the only steps at which the arms may differ."""
    m = S.validated_mask(mask, int(plan['exposure'][:, 2].max()) + 1)
    return np.unique(plan['exposure'][m[plan['exposure'][:, 2]], 0])


def train_job(model, plan, corpus, material, *, lr=LEARNING_RATE, warmup=WARMUP, weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM,
              seed=0, device='cpu', progress=None):
    """Pretrain in place. Returns (losses float32 [steps], digests uint8 [steps, 32]). Stops with FloatingPointError at the
    first step whose loss, gradient norm before clipping or updated parameters are not all finite."""
    import torch
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    steps = plan['steps']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: S.lr_factor(s, steps, warmup))
    by_step = S.exposure_by_step(plan)
    params = [p for p in model.parameters()]
    losses, digests = np.empty(steps, dtype=np.float32), np.empty((steps, 32), dtype=np.uint8)
    for s in range(steps):
        ctx, tgt = D.fast_batch(s, plan, corpus['values'], corpus['offsets'], material, by_step)
        h = hashlib.sha256()
        h.update(ctx.tobytes())
        h.update(tgt.tobytes())
        digests[s] = np.frombuffer(h.digest(), dtype=np.uint8)
        loss = model(context=torch.from_numpy(ctx).to(device), target=torch.from_numpy(tgt).to(device)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        opt.step()
        sched.step()
        with torch.no_grad():
            check = torch.stack([loss.detach(), norm.detach(), torch.stack([p.sum() for p in params]).sum()])
            finite = torch.isfinite(check).cpu().numpy()
        if not finite[0]:
            raise FloatingPointError(f'Non-finite loss at step {s}')
        if not finite[1]:
            raise FloatingPointError(f'Non-finite gradient norm at step {s}')
        if not finite[2] and not S.params_finite(model):
            raise FloatingPointError(f'Non-finite parameters after step {s}')
        losses[s] = float(loss.detach())
        if progress is not None and (s + 1) % progress[0] == 0:
            progress[1](s + 1, float(losses[max(0, s - progress[0] + 1):s + 1].mean()))
    return losses, digests


def run_job(world, corpus, *, arm, repeats, steps, batch=BATCH, arch=S.TINY, device='cpu', control_digests=None, progress=None, **train_kwargs):
    """Train one arm of one world. `world` is D.world_material(...). Returns the record of the job and its arrays.
    control_digests: the digests of arm C of the same world and repeats; when given, the batches of this arm must equal them
    outside the steps of exposed-unit items and differ at every such step that carries other content."""
    import torch
    require(arm in S.ARMS and repeats >= 1 and steps >= 1, 'Unknown arm, repeats or steps')
    sd = seeds(world['training_seed'], repeats)
    S.deterministic(torch)
    plan = S.slot_plan(sd['plan'], steps, batch, np.diff(corpus['offsets']), n_items=len(world['mask']), repeats=repeats, weights=corpus['weights'],
                       eligible=D.eligible_windows(corpus) if 'runs' in corpus else None)
    material = S.arm_material(arm, world['exposed'], world['sham'], world['sham2'], world['mask'])
    model = S.make_model(sd['init'], arch)
    initial = S.state_sha(model)
    losses, digests = train_job(model, plan, corpus, material, seed=sd['dropout'], device=device, progress=progress, **train_kwargs)
    final = S.state_sha(model)
    forecasts = np.stack([S.median_forecast(model, world['contexts'][t], device=device) for t in range(3)])
    at = exposed_steps(plan, world['mask'])
    record = dict(world=world['world'], arm=arm, repeats=int(repeats), steps=int(steps), batch=int(batch), seeds=sd, partner=world['partner'],
                  initial_state_sha256=initial, final_state_sha256=final, corpus_digest=corpus['digest'],
                  plan_sha256=hashlib.sha256(plan['base'].tobytes() + plan['exposure'].tobytes()).hexdigest(),
                  batches_sha256=hashlib.sha256(digests.tobytes()).hexdigest(), exposed_steps=int(len(at)),
                  first_loss=float(losses[0]), last_loss=float(losses[-1]), mean_loss_last_tenth=float(losses[-max(1, steps // 10):].mean()),
                  evaluation_sha256=world['evaluation_sha256'])
    if control_digests is not None:
        same = (digests == np.asarray(control_digests)).all(axis=1)
        outside = np.ones(steps, dtype=bool)
        outside[at] = False
        record['equal_to_control_outside_exposed_steps'] = bool(same[outside].all())
        record['steps_differing_from_control'] = int((~same).sum())
        if arm == 'C':
            require(bool(same.all()), 'A repeated control differs from the control')
        else:
            require(record['equal_to_control_outside_exposed_steps'], f'Arm {arm} differs from the control outside the exposed steps')
            require(bool((~same[at]).all()), f'Arm {arm} equals the control at an exposed step')
    return record, dict(forecasts=forecasts, losses=losses, digests=digests)
