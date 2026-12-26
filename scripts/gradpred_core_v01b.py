"""Training-mode variant of the direct frozen-gradient emulation, for the diagnostic E1b of Chronos-2
(design protocol/gradpred_trainmode_design_v01.json).

emulate_world_direct_train is scripts/gradpred_core_v01a.emulate_world_direct with the replacements in REPLACEMENTS applied to
its source and no other change (tested). What they change:
  1. the gradient of every replayed batch is taken with the module in training mode (dropout active); the module is returned
     to evaluation mode right after, so that the forecasts, the unit pass and the row-independence check stay in evaluation
     mode as in the frozen core;
  2. the random number generators are seeded with seed at the start of every replay pass; at the start of every step the
     state of the generator of the device is kept and set again before the batch of every group of that step, so that the
     control and every policy draw the same dropout masks at a step, as their training runs (same seed, same shapes) did; at
     the end of the step the generator is left in the state that one batch leaves (one forward pass per training step);
     info['rng_consumption_equal'] records that every batch of every step consumed the same draws;
  3. the composition record of the frozen core is not formed (COMPOSITION = False): it would compare a batch gradient taken
     in training mode with unit gradients taken in evaluation mode;
  4. info['mode'] is 'direct_train_mode' and info records seed, the rates of the dropout modules with p > 0 and the
     dropout_rate of the model configuration.
With no active dropout the function returns the arrays and displacements of the frozen function bit for bit (tested).
"""
import math
import time

import numpy as np

import gradpred_core_v01 as G
import gradpred_core_v01a as GA
from gradpred_core_v01a import row_independence  # noqa: F401  (called by the copied function)

require = G.require
COMPOSITION = False
REPLACEMENTS = [('def emulate_world_direct(adapter, lr, frag_c, batches, true_frag, masks, contexts, c_len=128, first_probe=192, rounds=3,\n'
  '                         state_bytes=G.STATE_BYTES, progress=None):\n',
  'def emulate_world_direct_train(adapter, lr, frag_c, batches, true_frag, masks, contexts, seed, c_len=128, first_probe=192, rounds=3,\n'
  '                               state_bytes=G.STATE_BYTES, progress=None):\n'),
 ('    """Emulate the control and every policy of one world; arguments and returned arrays as\n',
  '    """Emulate the control and every policy of one world with the gradients of the replay taken in training mode, the dropout\n'
  '    masks of a step shared by all its batches and seeded with seed (module text); otherwise arguments and returned arrays as\n'),
 ('    calls = dict(batch=0, single=0)\n',
  '    calls = dict(batch=0, single=0)\n'
  "    rng_get, rng_set = ((lambda: torch.cuda.get_rng_state(device)), (lambda s: torch.cuda.set_rng_state(s, device))) if device.type == 'cuda' \\\n"
  '        else (torch.get_rng_state, torch.set_rng_state)\n'
  '    dropout = [float(m.p) for m in adapter.module.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]\n'
  '    rng_equal = []\n'),
 ("            state = {z: {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')} for z in members_of_pass}\n",
  "            state = {z: {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')} for z in members_of_pass}\n"
  '            torch.manual_seed(seed)                            # the dropout masks of every pass start from the training seed\n'),
 ('            for t, ids in enumerate(batches):\n',
  '            for t, ids in enumerate(batches):\n'
  '                step_state, after = rng_get(), None            # every batch of this step draws the same dropout masks\n'),
 ('                    loss, g = G._grads(torch, adapter, params, rows[:, :c_len], rows[:, c_len:])\n',
  '                    rng_set(step_state)\n'
  '                    adapter.module.train()\n'
  '                    try:\n'
  '                        loss, g = G._grads(torch, adapter, params, rows[:, :c_len], rows[:, c_len:])\n'
  '                    finally:\n'
  '                        adapter.module.eval()\n'
  '                    state_now = rng_get()\n'
  '                    after = state_now if after is None else after\n'
  '                    rng_equal.append(bool(torch.equal(state_now, after)))\n'),
 ("                    elif composition is None and g_c is not None:   # the frozen core's composition, for the record\n",
  '                    elif composition is None and g_c is not None and COMPOSITION:   # not formed in training mode (module text)\n'),
 ('                del g, g_c\n',
  '                del g, g_c\n                rng_set(after)                                 # the state that one training step leaves\n'),
 ("    info = dict(mode='direct', ",
  "    info = dict(mode='direct_train_mode', seed=seed, dropout_rates=dropout,\n"
  "                dropout_rate_config=getattr(getattr(adapter.module, 'config', None), 'dropout_rate', None),\n"
  '                rng_consumption_equal=bool(rng_equal) and all(rng_equal), ')]


def emulate_world_direct_train(adapter, lr, frag_c, batches, true_frag, masks, contexts, seed, c_len=128, first_probe=192, rounds=3,
                               state_bytes=G.STATE_BYTES, progress=None):
    """Emulate the control and every policy of one world with the gradients of the replay taken in training mode, the dropout
    masks of a step shared by all its batches and seeded with seed (module text); otherwise arguments and returned arrays as
    gradpred_core_v01.emulate_world. info additionally holds mode, composition and row_independence; the step log of
    every policy holds the loss of its own batch."""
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
    rng_get, rng_set = ((lambda: torch.cuda.get_rng_state(device)), (lambda s: torch.cuda.set_rng_state(s, device))) if device.type == 'cuda' \
        else (torch.get_rng_state, torch.set_rng_state)
    dropout = [float(m.p) for m in adapter.module.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    rng_equal = []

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
        loss_true, g_true = G._grads(torch, adapter, params, tf[i:i + 1, :c_len], tf[i:i + 1, c_len:])
        loss_sham, g_sham = G._grads(torch, adapter, params, sf[i:i + 1, :c_len], sf[i:i + 1, c_len:])
        return loss_true, loss_sham, g_true, g_sham

    try:
        arrays = dict(F=medians())
        rows_check = row_independence(torch, adapter, fc, batches[0], c_len)
        # ---- unit pass, one series at a time, for the summaries only (sizes and alignment of the unit differences)
        t0 = time.monotonic()
        unit_info, pair_info, previous, shared = [None] * units, [], None, None
        for p in range(units // 2):
            a, b = 2 * p, 2 * p + 1
            g_true, delta = {}, {}
            for i in (a, b):
                loss_true, loss_sham, g_true[i], g_sham = unit_gradients(i)
                if shared is None:                             # parameters whose gradient tensor is shared with another one
                    pointers = [g.data_ptr() for g in g_true[i] if g.numel() > 0]
                    shared = len(pointers) - len(set(pointers))
                delta[i] = [x - y for x, y in zip(g_true[i], g_sham)]      # out of place: see the module docstring
                unit_info[i] = dict(unit=i, loss_true=loss_true, loss_sham=loss_sham, grad_norm_true=G._norm(torch, g_true[i]),
                                    grad_norm_sham=G._norm(torch, g_sham), delta_norm=G._norm(torch, delta[i]), steps=seen[i])
                del g_sham
            pair_info.append(dict(pair=p, cos_true=G._cos(torch, g_true[a], g_true[b]), cos_delta=G._cos(torch, delta[a], delta[b]),
                                  cos_delta_other_pair=None if previous is None else G._cos(torch, delta[a], previous)))
            previous = delta[a]
            del g_true, delta
        del previous
        t_units = time.monotonic() - t0
        say('unit gradients done')
        # ---- replay on the gradients of the actual batches, then the forecasts of the emulated models
        t0 = time.monotonic()
        per_pass = max(1, int(state_bytes // (3 * n_par * params[0].element_size())))
        passes = [names[k:k + per_pass] for k in range(0, len(names), per_pass)]
        logs, control_steps, composition, policy_info, d_control = {z: [] for z in names}, [], None, {}, None
        t_forecasts = 0.0
        for number, members_of_pass in enumerate(passes):
            state = {z: {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')} for z in members_of_pass}
            torch.manual_seed(seed)                            # the dropout masks of every pass start from the training seed
            for t, ids in enumerate(batches):
                step_state, after = rng_get(), None            # every batch of this step draws the same dropout masks
                probe = [f - first_probe for f in ids if f >= first_probe]
                groups = {}                                    # exposed probe units of this batch -> policies
                for z in members_of_pass:
                    groups.setdefault(tuple(i for i in probe if z != 'C' and exposure[z][i]), []).append(z)
                lr_t = lr * (steps - t) / steps                # LambdaLR / linear schedule without warm-up
                loss_c = g_c = None
                for key in sorted(groups, key=len):            # the control batch (no exposed slot) first when present
                    rows = fc[ids].clone()
                    for i in key:
                        rows[ids.index(first_probe + i)] = tf[i]
                    calls['batch'] += 1
                    rng_set(step_state)
                    adapter.module.train()
                    try:
                        loss, g = G._grads(torch, adapter, params, rows[:, :c_len], rows[:, c_len:])
                    finally:
                        adapter.module.eval()
                    state_now = rng_get()
                    after = state_now if after is None else after
                    rng_equal.append(bool(torch.equal(state_now, after)))
                    norm = G._norm(torch, g)
                    require(math.isfinite(norm), 'Non-finite gradient norm in the emulation')
                    clip = min(1.0, G.MAX_NORM / (norm + 1e-6))  # torch.nn.utils.clip_grad_norm_
                    for z in groups[key]:
                        G._replay_step(state[z], g, clip, lr_t, t)
                        logs[z].append(dict(grad_norm=norm, clip=clip, loss=loss))
                    if not key:
                        loss_c, g_c = loss, g
                    elif composition is None and g_c is not None and COMPOSITION:   # not formed in training mode (module text)
                        composed, loss_composed = list(g_c), loss_c
                        for i in key:
                            loss_true, loss_sham, g_true, g_sham = unit_gradients(i)
                            composed = [c + (x - y) / batch for c, x, y in zip(composed, g_true, g_sham)]
                            loss_composed += (loss_true - loss_sham) / batch
                            del g_true, g_sham
                        composition = dict(step=t, policies=list(groups[key]), units=list(key), loss_direct=loss, loss_composed=loss_composed,
                                           relative_loss_difference=abs(loss_composed - loss) / abs(loss),
                                           grad_norm_direct=norm, grad_norm_composed=G._norm(torch, composed),
                                           relative_gradient_difference=G._norm(torch, [c - x for c, x in zip(composed, g)]) / norm, gated=False)
                        del composed
                    del rows
                if 'C' in members_of_pass:
                    control_steps.append(dict(step=t, loss=loss_c, lr=lr_t, grad_norm=logs['C'][-1]['grad_norm'], clip=logs['C'][-1]['clip']))
                del g, g_c
                rng_set(after)                                 # the state that one training step leaves
                if (t + 1) % 32 == 0:
                    say(f'pass {number + 1}/{len(passes)}: replay step {t + 1}/{steps}')
            t1 = time.monotonic()
            if 'C' in members_of_pass:
                d_control = state['C']['d']
            for z in members_of_pass:
                set_model(state[z]['d'])
                arrays[z] = medians()
                away = 0.0 if z == 'C' else G._norm(torch, [x - y for x, y in zip(state[z]['d'], d_control)])
                policy_info[z] = dict(exposed=0 if z == 'C' else int(exposure[z].sum()), displacement_norm=G._norm(torch, state[z]['d']),
                                      difference_from_control_norm=away, steps=logs[z])
            set_model()                                        # gradients of a further pass are taken at theta_0 again
            del state
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            t_forecasts += time.monotonic() - t1
        t_replay = time.monotonic() - t0 - t_forecasts
    finally:
        set_model()
    info = dict(mode='direct_train_mode', seed=seed, dropout_rates=dropout,
                dropout_rate_config=getattr(getattr(adapter.module, 'config', None), 'dropout_rate', None),
                rng_consumption_equal=bool(rng_equal) and all(rng_equal), units=units, parameters=n_par, parameter_tensors=len(params), learning_rate=lr, batch_size=batch, steps=steps,
                control_steps=control_steps, policies=policy_info, unit_info=unit_info, pair_info=pair_info, composition=composition,
                row_independence=rows_check, shared_gradient_tensors=shared, delta_cache=False, replay_passes=[list(x) for x in passes],
                backward_calls=calls,
                seconds=dict(units=t_units, replay=t_replay, forecasts=t_forecasts, total=time.monotonic() - t_start))
    return arrays, info
