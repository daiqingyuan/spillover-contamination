"""Frozen-gradient emulation of an exposure world: the optimizer is replayed on gradients taken at the unchanged model.

Design: protocol/gradpred_wiki_design_v01.json. The exposure experiment trains, from the same base parameters theta_0,
a control model C and policy models whose training batches differ only in the probe slots of exposed units (an exposed
slot holds the unit's true pre window, an unexposed slot a sham fragment). The emulation never updates the model while
gradients are taken:

  1. Gradients at theta_0. For every step s the gradient g_C[s] of the control batch, and for every unit i the
     difference delta_i = grad l(true_i) - grad l(sham_i). The training loss is a batch mean of per-series losses, so
     the batch gradient of policy z at step s is g_z[s] = g_C[s] + (1 / B) * sum of delta_i over the probe slots of
     that batch that z exposes. Once per world a composed gradient is compared with the gradient of the actual
     policy batch (info['additivity']).
  2. Replay. For the control and for every policy the frozen recipe is applied to its own sequence of gradients:
     clipping to norm 1, AdamW with betas (0.9, 0.999), eps 1e-8 and no weight decay, linear decay of the learning
     rate without warm-up. This gives a displacement d_z; the emulated model of policy z is theta_0 + d_z.
  3. The median forecasts of the emulated models are returned, to be scored like those of trained models.

Not modelled: the change of the gradients along the training trajectory (every gradient is taken at theta_0) and
training-mode behaviour such as dropout (the caller puts the model in evaluation mode).

The adapter provides parameters(), loss(ctx, lab) (batch-mean native objective, differentiable) and
predict_median(contexts) (numpy [n, C] -> numpy float32 [n, H], no gradients). Probe slot first_probe + i belongs to
unit i; units 2p and 2p + 1 are siblings.
"""
import math
import time

import numpy as np

BETAS, EPS, MAX_NORM = (0.9, 0.999), 1e-8, 1.0
CACHE_BYTES = 12 * 2 ** 30   # the unit differences delta_i are kept in memory when all of them fit into this budget
STATE_BYTES = 14 * 2 ** 30   # replay states (three vectors per policy) held at once; more policies take further passes


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def _grads(torch, adapter, params, ctx, lab):
    loss = adapter.loss(ctx, lab)
    require(bool(torch.isfinite(loss)), 'Non-finite loss in the emulation')
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return float(loss.detach()), [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, grads)]


def _dot(torch, a, b):
    return math.fsum(float(torch.sum(x * y, dtype=torch.float64)) for x, y in zip(a, b))


def _norm(torch, a):
    return math.sqrt(_dot(torch, a, a))


def _cos(torch, a, b):
    na, nb = _norm(torch, a), _norm(torch, b)
    return _dot(torch, a, b) / (na * nb) if na > 0 and nb > 0 else None


def _replay_step(state, g, clip, lr_t, t):
    """One AdamW update of a replay state (first moment m, second moment v, displacement d), as torch.optim.AdamW
    applies it to a parameter: the clipped gradient enters the moments, the bias-corrected step is added to d."""
    bc1, bc2 = 1 - BETAS[0] ** (t + 1), 1 - BETAS[1] ** (t + 1)
    for k in range(len(g)):
        gk = g[k] * clip
        state['m'][k].mul_(BETAS[0]).add_(gk, alpha=1 - BETAS[0])
        state['v'][k].mul_(BETAS[1]).addcmul_(gk, gk, value=1 - BETAS[1])
        state['d'][k].addcdiv_(state['m'][k], (state['v'][k].sqrt() / math.sqrt(bc2)).add_(EPS), value=-lr_t / bc1)


def batch_loss_and_gradient_norm(adapter, frag, ids, c_len=128):
    """Loss and gradient norm of one training batch at the current parameters; the model is not changed."""
    import torch
    params = [p for p in adapter.parameters() if p.requires_grad]
    rows = torch.tensor(np.asarray(frag, dtype=np.float32)[[int(f) for f in ids]], device=params[0].device)
    loss, g = _grads(torch, adapter, params, rows[:, :c_len], rows[:, c_len:])
    return loss, _norm(torch, g)


def emulate_world(adapter, lr, frag_c, batches, true_frag, masks, contexts, c_len=128, first_probe=192, rounds=3,
                  cache_bytes=CACHE_BYTES, state_bytes=STATE_BYTES, progress=None):
    """Emulate the control and every policy of one world.

    frag_c [F, C+H] control fragments; batches: the schedule shared by all policies, a list of lists of fragment ids;
    true_frag [U, C+H] true pre windows (context + target) by unit; masks {policy: 0/1 [U]} exposure by unit;
    contexts [3*U, C] evaluation contexts (pre, post_near, post_far).
    Returns (arrays, info). arrays: float32 medians [3, U, H] under the keys 'F' (base model), 'C' (emulated control)
    and every policy name. info: step logs, unit and pair gradient summaries, the additivity check, timings.
    cache_bytes and state_bytes only bound memory: the results do not depend on them beyond rounding."""
    import torch
    t_start = time.monotonic()
    frag_c = np.asarray(frag_c, dtype=np.float32); true_frag = np.asarray(true_frag, dtype=np.float32)
    contexts = np.asarray(contexts, dtype=np.float32)
    batches = [[int(f) for f in ids] for ids in batches]
    units, steps, batch = true_frag.shape[0], len(batches), len(batches[0])
    require(contexts.shape == (3 * units, c_len) and units % 2 == 0, 'Contexts must be [3 * units, C]')
    require(frag_c.ndim == 2 and frag_c.shape[1] == true_frag.shape[1] and frag_c.shape[0] >= first_probe + units, 'Fragments malformed')
    require(all(len(ids) == batch and len(set(ids)) == batch for ids in batches), 'Batches must have one size and distinct fragments')
    require('C' not in masks and 'F' not in masks, 'Reserved policy name')
    exposure = {}
    for z, mask in masks.items():
        mask = np.asarray(mask)
        require(mask.shape == (units,) and np.isin(mask, [0, 1]).all(), 'Binary mask by unit required: ' + z)
        exposure[z] = mask.astype(bool)
    names = ['C'] + list(exposure)
    seen = [[] for _ in range(units)]
    for s, ids in enumerate(batches):
        for f in ids:
            if f >= first_probe:
                seen[f - first_probe].append(s)
    require(all(len(x) == rounds for x in seen), 'Every probe slot must be presented once per round')
    params = [p for p in adapter.parameters() if p.requires_grad]
    require(len(params) > 0, 'No trainable parameters')
    device, n_par = params[0].device, int(sum(p.numel() for p in params))
    theta0 = [p.detach().clone() for p in params]
    tt = lambda a: torch.tensor(a, device=device)
    say = progress or (lambda *_: None)
    calls = dict(batch=0, single=0)

    def set_model(disp=None):
        with torch.no_grad():
            for k, p in enumerate(params):
                p.copy_(theta0[k])
                if disp is not None:
                    p.add_(disp[k])

    def medians():
        out = adapter.predict_median(contexts)
        require(out.dtype == np.float32 and out.shape[0] == 3 * units and np.isfinite(out).all(), 'Emulated forecast malformed')
        return out.reshape(3, units, -1)

    fc, tf, sf = tt(frag_c), tt(true_frag), tt(frag_c[first_probe:first_probe + units])

    def unit_gradients(i):
        calls['single'] += 2
        loss_true, g_true = _grads(torch, adapter, params, tf[i:i + 1, :c_len], tf[i:i + 1, c_len:])
        loss_sham, g_sham = _grads(torch, adapter, params, sf[i:i + 1, :c_len], sf[i:i + 1, c_len:])
        return loss_true, loss_sham, g_true, g_sham

    try:
        arrays = dict(F=medians())
        # ---- unit pass: delta_i, its size, and its alignment within a sibling pair and with a unit of another pair
        t0 = time.monotonic()
        keep = units * n_par * params[0].element_size() <= cache_bytes
        cache, unit_info, pair_info, previous = {}, [None] * units, [], None
        for p in range(units // 2):
            a, b = 2 * p, 2 * p + 1
            g_true, g_sham = {}, {}
            for i in (a, b):
                loss_true, loss_sham, g_true[i], g_sham[i] = unit_gradients(i)
                unit_info[i] = dict(unit=i, loss_true=loss_true, loss_sham=loss_sham, grad_norm_true=_norm(torch, g_true[i]),
                                    grad_norm_sham=_norm(torch, g_sham[i]), steps=seen[i])
            cos_true = _cos(torch, g_true[a], g_true[b])
            for i in (a, b):                                   # g_true[i] becomes delta_i in place
                for k in range(len(params)):
                    g_true[i][k].sub_(g_sham[i][k])
                unit_info[i]['delta_norm'] = _norm(torch, g_true[i])
            del g_sham
            pair_info.append(dict(pair=p, cos_true=cos_true, cos_delta=_cos(torch, g_true[a], g_true[b]),
                                  cos_delta_other_pair=None if previous is None else _cos(torch, g_true[a], previous)))
            previous = g_true[a]
            if keep:
                cache[a], cache[b] = g_true[a], g_true[b]
            del g_true
        del previous
        t_units = time.monotonic() - t0
        say('unit gradients done')

        def delta_of(i):
            if i in cache:
                return cache[i]
            _, _, g_true, g_sham = unit_gradients(i)
            for k in range(len(params)):
                g_true[k].sub_(g_sham[k])
            return g_true

        # ---- replay of the recipe for the control and every policy, then the forecasts of the emulated models
        t0 = time.monotonic()
        per_pass = max(1, int(state_bytes // (3 * n_par * params[0].element_size())))
        passes = [names[k:k + per_pass] for k in range(0, len(names), per_pass)]
        logs, control_steps, additivity, policy_info, d_control = {z: [] for z in names}, [], None, {}, None
        t_forecasts = 0.0
        for number, members_of_pass in enumerate(passes):
            state = {z: {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')} for z in members_of_pass}
            for t, ids in enumerate(batches):
                calls['batch'] += 1
                loss_c, g_c = _grads(torch, adapter, params, fc[ids, :c_len], fc[ids, c_len:])
                probe = [f - first_probe for f in ids if f >= first_probe]
                groups = {}                                    # exposed probe units of this batch -> policies
                for z in members_of_pass:
                    groups.setdefault(tuple(i for i in probe if z != 'C' and exposure[z][i]), []).append(z)
                deltas = {i: delta_of(i) for i in sorted({i for key in groups for i in key})}
                lr_t = lr * (steps - t) / steps                # LambdaLR / linear schedule without warm-up
                for key, members in groups.items():
                    if key:
                        g = [x.clone() for x in g_c]
                        for i in key:
                            for k in range(len(params)):
                                g[k].add_(deltas[i][k], alpha=1.0 / batch)
                    else:
                        g = g_c
                    norm = _norm(torch, g)
                    require(math.isfinite(norm), 'Non-finite gradient norm in the emulation')
                    clip = min(1.0, MAX_NORM / (norm + 1e-6))  # torch.nn.utils.clip_grad_norm_
                    for z in members:
                        _replay_step(state[z], g, clip, lr_t, t)
                        logs[z].append(dict(grad_norm=norm, clip=clip))
                    if key and additivity is None:             # the composed gradient against the actual policy batch
                        rows = frag_c[ids].copy()
                        for i in key:
                            rows[ids.index(first_probe + i)] = true_frag[i]
                        rows = tt(rows)
                        calls['batch'] += 1
                        loss_direct, g_direct = _grads(torch, adapter, params, rows[:, :c_len], rows[:, c_len:])
                        n_direct = _norm(torch, g_direct)
                        for k in range(len(params)):
                            g_direct[k].sub_(g[k])
                        additivity = dict(step=t, policies=list(members), units=list(key), loss_direct=loss_direct,
                                          loss_composed=loss_c + sum(unit_info[i]['loss_true'] - unit_info[i]['loss_sham'] for i in key) / batch,
                                          grad_norm_direct=n_direct, grad_norm_composed=norm,
                                          relative_gradient_difference=_norm(torch, g_direct) / n_direct)
                        del g_direct, rows
                    del g
                if 'C' in members_of_pass:
                    control_steps.append(dict(step=t, loss=loss_c, lr=lr_t, **logs['C'][-1]))
                del g_c, deltas
                if (t + 1) % 32 == 0:
                    say(f'pass {number + 1}/{len(passes)}: replay step {t + 1}/{steps}')
            t1 = time.monotonic()
            if 'C' in members_of_pass:
                d_control = state['C']['d']
            for z in members_of_pass:
                set_model(state[z]['d'])
                arrays[z] = medians()
                away = 0.0 if z == 'C' else _norm(torch, [x - y for x, y in zip(state[z]['d'], d_control)])
                policy_info[z] = dict(exposed=0 if z == 'C' else int(exposure[z].sum()), displacement_norm=_norm(torch, state[z]['d']),
                                      difference_from_control_norm=away, steps=logs[z])
            set_model()                                        # gradients of a further pass are taken at theta_0 again
            del state
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            t_forecasts += time.monotonic() - t1
        t_replay = time.monotonic() - t0 - t_forecasts
        cache.clear()
    finally:
        set_model()
    info = dict(units=units, parameters=n_par, parameter_tensors=len(params), learning_rate=lr, batch_size=batch, steps=steps,
                control_steps=control_steps, policies=policy_info, unit_info=unit_info, pair_info=pair_info, additivity=additivity,
                delta_cache=bool(keep), replay_passes=[list(x) for x in passes], backward_calls=calls,
                seconds=dict(units=t_units, replay=t_replay, forecasts=t_forecasts, total=time.monotonic() - t_start))
    return arrays, info
