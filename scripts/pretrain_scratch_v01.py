"""From-scratch pretraining with randomized exposure: draft, not frozen (protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v02.md).

A Chronos-Bolt encoder-decoder (T5) is initialised at random and pretrained on a base corpus in which a fixed set of
exposure slots carries exposure material (an exposed unit's own window) or sham material (a reserve unit's window).
Within a world the three arms share the initial weights, the dropout stream, the base windows and the slot positions
(common random numbers) and differ only at the items of the exposed units: C carries the first sham window there, Q the
exposed unit's own window, C2 a second sham window. Q - C is the exposure effect; C2 - C, at the same items, is the effect
of changing sham content (the placebo).

This module holds the parts that do not depend on the corpus: model, slot plan, batch assembly and digests, training loop
with finite checks, median and seasonal-naive forecasts, hashes, and the pre-specified readings over the confirmatory
worlds. The per-world estimands come from the frozen main-grid scorer (scripts/score_tpami_wiki_v01.record) with the
reference F set to C (the study has no earlier checkpoint). Corpus selection, world loading, the session runner and the
Colab bundle follow once the corpus licences are checked. The official chronos-forecasting repository ships no
Chronos-Bolt training script; the loss is the model's own quantile loss (ChronosBoltModelForForecasting.forward with a
target), checked against chronos-forecasting 2.3.2.
"""
from __future__ import annotations

import hashlib

import numpy as np

CONTEXT, HORIZON = 128, 16  # context and horizon of the main grid (scripts/tpami_model_adapters_v01.py)
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEDIAN = QUANTILES.index(0.5)
ARMS = ('C', 'Q', 'C2')
# Architecture of autogluon/chronos-bolt-tiny (config.json); context and horizon are this study's
TINY = dict(d_model=256, d_ff=1024, d_kv=64, num_layers=4, num_decoder_layers=4, num_heads=4, dropout_rate=0.1,
            initializer_factor=0.05, feed_forward_proj='relu', is_encoder_decoder=True, layer_norm_epsilon=1e-6,
            relative_attention_num_buckets=32, relative_attention_max_distance=128, vocab_size=2, pad_token_id=0,
            eos_token_id=1, decoder_start_token_id=0, n_positions=512)
# Readings (design v02, section 5): world bootstrap with this generator, fixed before the pilot
BOOTSTRAP_KEY, BOOTSTRAP_DRAWS = (20261118, 7), 10000
FAR_MARGIN = 0.10              # equivalence margin of lambda_far
COMPETENCE_MARGIN = 0.10       # competence check: in a world the control may be at most this share worse than seasonal naive
SEASON = 7                     # seasonal-naive period (daily page views)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def bolt_config(arch=TINY, context=CONTEXT, horizon=HORIZON):
    from transformers import T5Config
    cfg = T5Config(**arch)
    cfg.chronos_config = dict(context_length=context, prediction_length=horizon, input_patch_size=16,
                              input_patch_stride=16, quantiles=list(QUANTILES), use_reg_token=True)
    cfg.chronos_pipeline_class = 'ChronosBoltPipeline'
    return cfg


def deterministic(torch):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def make_model(seed, arch=TINY):
    """Randomly initialised Chronos-Bolt; the same seed gives the same weights."""
    import torch
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    torch.manual_seed(seed)
    return ChronosBoltModelForForecasting(bolt_config(arch))


def state_sha(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def params_finite(model):
    import torch
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def slot_plan(seed, steps, batch, base_lengths, n_items, repeats, first_step=0, weights=None, eligible=None):
    """Plan shared by the arms of a world.

    base: int64 [steps, batch, 2], (series index, window start) for every slot. exposure: int64 [n_items * repeats, 3],
    (step, slot, item) of the slots that carry item material instead of their base window; every item occurs exactly
    `repeats` times, at distinct positions in steps [first_step, steps). `weights` (optional) are sampling weights of the
    base series; series shorter than CONTEXT + HORIZON are never drawn. `eligible` (optional) maps arrays of series indices
    and window starts to booleans; the base slots whose window is not eligible are drawn again, all of them together in slot
    order, from the same generator and by the same rule, until every base window is eligible. With no ineligible window the
    plan equals the plan made without `eligible`."""
    rng = np.random.default_rng(seed)
    lengths = np.asarray(base_lengths, dtype=np.int64)
    need = CONTEXT + HORIZON
    usable = np.flatnonzero(lengths >= need)
    require(usable.size > 0, 'No base series is long enough')
    p = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[usable]
        require(np.all(w >= 0) and w.sum() > 0, 'Invalid sampling weights')
        p = w / w.sum()
    series = rng.choice(usable, size=(steps, batch), p=p)
    starts = np.floor(rng.random((steps, batch)) * (lengths[series] - need + 1)).astype(np.int64)
    if eligible is not None:
        for _ in range(1000):
            bad = np.flatnonzero(~np.asarray(eligible(series.ravel(), starts.ravel()), dtype=bool))
            if bad.size == 0:
                break
            again = rng.choice(usable, size=bad.size, p=p)
            series.ravel()[bad] = again
            starts.ravel()[bad] = np.floor(rng.random(bad.size) * (lengths[again] - need + 1)).astype(np.int64)
        else:
            raise RuntimeError('Eligible base windows could not be drawn')
    total = n_items * repeats
    room = (steps - first_step) * batch
    require(0 <= first_step < steps and total <= room, 'Not enough slots for the exposure items')
    positions = rng.choice(room, size=total, replace=False)
    items = np.repeat(np.arange(n_items, dtype=np.int64), repeats)
    rng.shuffle(items)
    expo = np.stack([first_step + positions // batch, positions % batch, items], axis=1).astype(np.int64)
    expo = expo[np.lexsort((expo[:, 1], expo[:, 0]))]
    return dict(base=np.stack([series, starts], axis=-1), exposure=expo, steps=steps, batch=batch)


def validated_mask(exposed_mask, n):
    """The exposure mask of a world: n values, each 0 or 1 (or False/True), with at least one exposed and one unexposed
    item. Any other value, length or type is refused."""
    a = np.asarray(exposed_mask)
    require(a.ndim == 1 and a.shape[0] == n, 'Mask length differs from the items')
    if a.dtype != bool:
        require(np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating), 'Mask values must be 0 or 1')
        values = a.astype(np.float64)
        require(np.isfinite(values).all() and np.isin(values, (0.0, 1.0)).all(), 'Mask values must be 0 or 1')
        a = values == 1.0
    require(a.any() and not a.all(), 'A world exposes some, not all, of its items')
    return a.copy()


def arm_material(arm, exposed, sham, sham2, exposed_mask):
    """Windows [n_items, CONTEXT + HORIZON] carried by the exposure slots; item i belongs to unit i of the world.
    C: the first sham window of every item. Q: the exposed unit's own window at the items of exposed units (mask 1), the
    first sham window elsewhere. C2: the second sham window at exactly the items Q replaces, the first sham window
    elsewhere. Q and C2 thus differ from C at the same items: Q by exposure, C2 by a change of sham content."""
    if arm not in ARMS:
        raise ValueError(f'Unknown arm: {arm}')
    exposed, sham, sham2 = (np.asarray(a, dtype=np.float32) for a in (exposed, sham, sham2))
    require(exposed.ndim == 2 and exposed.shape == sham.shape == sham2.shape and exposed.shape[1] == CONTEXT + HORIZON,
            'Material shapes differ')
    require(all(np.isfinite(a).all() for a in (exposed, sham, sham2)), 'Material holds non-finite values')
    mask = validated_mask(exposed_mask, len(sham))
    out = sham.copy()
    if arm == 'Q':
        out[mask] = exposed[mask]
    elif arm == 'C2':
        out[mask] = sham2[mask]
    return out


def exposure_by_step(plan):
    out = {}
    for step, slot, item in plan['exposure']:
        out.setdefault(int(step), []).append((int(slot), int(item)))
    return out


def batch_at(step, plan, base_series, material, by_step=None):
    """(contexts [batch, CONTEXT], targets [batch, HORIZON]) as float32 for one step."""
    need = CONTEXT + HORIZON
    rows = []
    for s, t in plan['base'][step]:
        w = np.asarray(base_series[int(s)][int(t):int(t) + need], dtype=np.float32)
        require(w.shape == (need,), 'Base window out of range')
        rows.append(w)
    windows = np.stack(rows)
    for slot, item in (by_step if by_step is not None else exposure_by_step(plan)).get(int(step), []):
        windows[slot] = material[item]
    return windows[:, :CONTEXT], windows[:, CONTEXT:]


def batch_digests(plan, base_series, material):
    """SHA-256 of every step's input batch (float32 bytes of contexts, then targets), in step order: the record of what an
    arm trained on, compared across arms and against the training job's own record."""
    by = exposure_by_step(plan)
    out = []
    for s in range(plan['steps']):
        ctx, tgt = batch_at(s, plan, base_series, material, by)
        h = hashlib.sha256()
        h.update(ctx.tobytes())
        h.update(tgt.tobytes())
        out.append(h.hexdigest())
    return out


def lr_factor(step, steps, warmup):
    """Linear warmup to the peak learning rate, then linear decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (steps - step) / max(1, steps - warmup))


def train(model, plan, base_series, material, *, lr, warmup, weight_decay=0.0, max_grad_norm=1.0, seed=0, device='cpu'):
    """Pretrain in place for plan['steps'] steps (AdamW, clipping, warmup and linear decay, FP32). Returns the losses.
    Every step checks that the loss, the gradient norm before clipping and, after the update, every parameter are finite;
    the first failure stops the training with FloatingPointError. The dropout stream is seeded with `seed`, so arms that
    share the seed and the plan draw the same dropout masks."""
    import torch
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    steps = plan['steps']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, warmup))
    by_step = exposure_by_step(plan)
    losses = []
    for s in range(steps):
        ctx, tgt = batch_at(s, plan, base_series, material, by_step)
        loss = model(context=torch.from_numpy(ctx).to(device), target=torch.from_numpy(tgt).to(device)).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {s}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError(f'Non-finite gradient norm at step {s}')
        opt.step()
        sched.step()
        if not params_finite(model):
            raise FloatingPointError(f'Non-finite parameters after step {s}')
        losses.append(float(loss.detach()))
    return losses


def median_forecast(model, contexts, device='cpu', batch=256):
    """Median forecasts [n, HORIZON] (float64) for contexts [n, CONTEXT]; refuses non-finite forecasts."""
    import torch
    contexts = np.asarray(contexts, dtype=np.float32)
    require(contexts.ndim == 2 and contexts.shape[1] == CONTEXT, 'Contexts must be [n, CONTEXT]')
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(contexts), batch):
            q = model(context=torch.from_numpy(contexts[i:i + batch]).to(device)).quantile_preds
            out.append(q[:, MEDIAN, :HORIZON].detach().cpu().numpy())
    f = np.concatenate(out).astype(np.float64)
    require(np.isfinite(f).all(), 'Non-finite forecasts')
    return f


def seasonal_naive(contexts, horizon=HORIZON, period=SEASON):
    """Seasonal-naive forecasts [n, horizon]: step h repeats the context value at position len - period + (h mod period)."""
    c = np.asarray(contexts, dtype=np.float64)
    require(c.ndim == 2 and c.shape[1] >= period, 'Contexts must be [n, >= period]')
    idx = c.shape[1] - period + (np.arange(horizon) % period)
    return c[:, idx]


def scaled_mae(forecasts, targets, scale):
    """Per unit: mean absolute error over the horizon divided by the unit's scale (the main grid's unit loss)."""
    f, y, s = (np.asarray(a, dtype=np.float64) for a in (forecasts, targets, scale))
    require(f.shape == y.shape and s.shape == (len(y),) and (s > 0).all(), 'Shapes or scales invalid')
    return np.abs(f - y).mean(axis=1) / s


def competence(model_mae, naive_mae, min_worlds, margin=COMPETENCE_MARGIN):
    """Competence check of the control models: per world, the mean scaled MAE of the C model and of the seasonal-naive
    forecast over the same targets. Competent when the model's mean over worlds is lower than that of seasonal naive and the
    model is at most `margin` (as a share) worse than seasonal naive in at least min_worlds worlds."""
    m, n = np.asarray(model_mae, dtype=np.float64), np.asarray(naive_mae, dtype=np.float64)
    require(m.shape == n.shape and m.ndim == 1 and len(m) > 0 and np.isfinite(m).all() and np.isfinite(n).all(), 'Invalid MAE')
    better, within = int((m < n).sum()), int((m <= (1 + margin) * n).sum())
    return dict(model_mean=float(m.mean()), naive_mean=float(n.mean()), worlds_better=better, worlds_within_margin=within, margin=margin, worlds=len(m),
                competent=bool(m.mean() < n.mean() and within >= min_worlds))


def bootstrap_rows(n_worlds, draws=BOOTSTRAP_DRAWS, key=BOOTSTRAP_KEY):
    rng = np.random.default_rng(np.random.SeedSequence(list(key)))
    return rng.integers(0, n_worlds, size=(draws, n_worlds))


def _stat(fn, n, rows):
    point = fn(np.arange(n))
    values = np.array([fn(r) for r in rows], dtype=np.float64)
    used = values[np.isfinite(values)]
    lo, hi = (np.quantile(used, [0.025, 0.975]) if used.size else (np.nan, np.nan))
    return dict(point=float(point), interval=[float(lo), float(hi)], draws_used=int(used.size), draws=len(rows))


def _direction(stat):
    lo, hi = stat['interval']
    return 'established' if hi < 0 else 'opposite' if lo > 0 else 'not established'


def sign_flip_p(values):
    """Two-sided p-value of the exact sign-flip test for the mean of world-level values: the share of the 2^n sign patterns
    whose absolute mean is at least the observed one."""
    v = np.asarray(values, dtype=np.float64)
    require(v.ndim == 1 and 2 <= len(v) <= 20 and np.isfinite(v).all(), 'The sign-flip test needs 2 to 20 finite values')
    signs = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
    return float((np.abs((signs * v).mean(axis=1)) >= abs(v.mean()) * (1 - 1e-12)).mean())


def readings(q, placebo, rows=None):
    """The pre-specified readings over the confirmatory worlds (design text, section 5). q and placebo: per-world records of
    policy Q against C and of C2 against C (scripts/score_tpami_wiki_v01.record, F = C), in the same world order; each
    holds tau, sigma_sib and sigma_far (scaled MAE, pre period, overall scope; policy loss minus control loss, so a
    benefit is negative). Pooled values are means over worlds (ratios: ratios of the means); intervals are 95% percentile
    intervals over the world bootstrap (bootstrap_rows).
      R1 exposure: tau < 0 and tau - tau(placebo) < 0, both intervals entirely below 0.
      R2 siblings: undetermined unless R1 is established; then sigma_sib - sigma_far < 0, interval entirely below 0. The
         difference, sigma_sib and sigma_far are reported with their intervals in every case.
      R3 far units: undetermined unless R1 is established and tau is negative in every bootstrap draw (a weak denominator
         is not used for a substantive reading); then lambda_far = sigma_far / tau inside [-FAR_MARGIN, FAR_MARGIN]
         (interval inside: equivalent; entirely outside: not equivalent; otherwise undetermined). Reported with it:
         sigma_far on the loss scale, the draws with tau >= 0 and the draws used for the interval of lambda_far.
    Secondary: lambda_sib, (sigma_sib - sigma_far) / tau, 1 - lambda_X, and the sibling contrast against the placebo.
    Sensitivity (descriptive): the exact sign-flip test over worlds for tau, tau - tau(placebo) and sigma_sib - sigma_far."""
    n = len(q)
    require(n >= 2 and len(placebo) == n, 'Records of Q and of the placebo for the same worlds are required')
    get = lambda recs, k: np.array([np.nan if r.get(k) is None else r[k] for r in recs], dtype=np.float64)
    tq, sq, fq, xq = (get(q, k) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X'))
    tp, sp, fp = (get(placebo, k) for k in ('tau', 'sigma_sib', 'sigma_far'))
    require(np.isfinite(np.concatenate([tq, sq, fq, tp, sp, fp])).all(), 'Every world needs tau, sigma_sib and sigma_far of Q and the placebo')
    rows = bootstrap_rows(n) if rows is None else np.asarray(rows)
    ratio = lambda a, b: (lambda i: a[i].mean() / b[i].mean() if b[i].mean() != 0 else np.nan)
    out = dict(
        tau=_stat(lambda i: tq[i].mean(), n, rows),
        tau_minus_placebo=_stat(lambda i: tq[i].mean() - tp[i].mean(), n, rows),
        sib_minus_far=_stat(lambda i: (sq[i] - fq[i]).mean(), n, rows),
        sib_minus_far_minus_placebo=_stat(lambda i: (sq[i] - fq[i]).mean() - (sp[i] - fp[i]).mean(), n, rows),
        lambda_sib=_stat(ratio(sq, tq), n, rows), lambda_far=_stat(ratio(fq, tq), n, rows),
        sib_minus_far_over_tau=_stat(lambda i: (sq[i] - fq[i]).mean() / tq[i].mean() if tq[i].mean() != 0 else np.nan, n, rows))
    if np.isfinite(xq).all():
        out['one_minus_lambda_X'] = _stat(lambda i: 1 - xq[i].mean() / tq[i].mean() if tq[i].mean() != 0 else np.nan, n, rows)
    r1 = _direction(out['tau'])
    if r1 == 'established' and _direction(out['tau_minus_placebo']) != 'established':
        r1 = 'not established'
    out['sigma_far'] = _stat(lambda i: fq[i].mean(), n, rows)                 # loss scale, reported with R3
    out['sigma_sib'] = _stat(lambda i: sq[i].mean(), n, rows)                 # loss scale, reported with R2
    tau_draws = np.array([tq[r].mean() for r in rows], dtype=np.float64)
    not_negative = int((~(tau_draws < 0)).sum())                               # draws with tau >= 0 (or undefined)
    if r1 != 'established':
        r3, why = 'undetermined', 'R1 not established'
    elif not_negative:
        r3, why = 'undetermined', f'weak denominator: tau >= 0 in {not_negative} of {len(rows)} draws'
    else:
        lo, hi = out['lambda_far']['interval']
        r3 = ('equivalent' if -FAR_MARGIN <= lo and hi <= FAR_MARGIN else
              'not equivalent' if hi < -FAR_MARGIN or lo > FAR_MARGIN else 'undetermined')
        why = None if r3 != 'undetermined' else 'interval of lambda_far across the margin'
    difference = _direction(out['sib_minus_far'])
    out['readings'] = dict(R1_exposure=r1, R2_siblings=difference if r1 == 'established' else 'undetermined', R3_far_units=r3)
    out['R2'] = dict(reason=None if r1 == 'established' else 'R1 not established', direction_of_the_difference=difference)
    out['sensitivity'] = dict(method='exact sign-flip test over worlds: all 2^n sign patterns, statistic the mean, two-sided', tau=sign_flip_p(tq),
                              tau_minus_placebo=sign_flip_p(tq - tp), sib_minus_far=sign_flip_p(sq - fq))
    out['R3'] = dict(reason=why, tau_draws_not_negative=not_negative, lambda_far_draws_used=out['lambda_far']['draws_used'],
                     draws=len(rows))
    return out
