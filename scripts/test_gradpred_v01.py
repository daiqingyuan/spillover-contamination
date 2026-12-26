"""Tests of the frozen-gradient emulation (scripts/gradpred_core_v01.py, scripts/run_gradpred_wiki_v01.py).

They need torch (CPU is enough). A small network is trained with the project's own loop
(tpami_model_adapters_v01.train_steps) on a synthetic world laid out like a Wikipedia world (256 fragments, 96 steps of
8, probe slots 192..255 presented once per round), for the control and for treated policies. The emulation takes no
optimizer step on the model; it must agree with the trained models up to an error that vanishes with the learning
rate, in a regime where gradients are never clipped and in one where they are always clipped.
"""
from pathlib import Path
import hashlib, math, sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gradpred_core_v01 as G

torch = pytest.importorskip('torch')
torch.set_num_threads(2)
C, H, UNITS, FIRST = 128, 16, 64, 192
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def schedule(rng, fragments=256, batch=8, rounds=3):
    out = []
    for _ in range(rounds):
        perm = rng.permutation(fragments)
        out += [list(map(int, perm[k:k + batch])) for k in range(0, fragments, batch)]
    return out


def random_walks(rng, n, length):
    return (np.cumsum(rng.normal(0, 1.0, (n, length)), axis=1) + rng.normal(0, 0.5, (n, length))).astype(np.float32)


def toy_world(seed=0):
    """Sibling pairs share a slow component; every unit has three windows (pre, post_near, post_far)."""
    rng = np.random.default_rng(seed)
    t = np.arange(3 * (C + H), dtype=np.float64)
    series = []
    for _ in range(UNITS // 2):
        shared = np.cumsum(rng.normal(0, 1.0, t.size)) + 6 * np.sin(2 * np.pi * t / 7 + rng.uniform(0, 6.3))
        series += [shared + np.cumsum(rng.normal(0, 0.35, t.size)) + rng.normal(0, 0.5, t.size) for _ in range(2)]
    windows = np.stack(series).astype(np.float32).reshape(UNITS, 3, C + H)
    contexts = np.concatenate([windows[:, p, :C] for p in range(3)]).astype(np.float32)
    return dict(true_frag=windows[:, 0].copy(), contexts=contexts, frag_c=random_walks(rng, 256, C + H), batches=schedule(rng))


def toy_masks():
    rng = np.random.default_rng(5)
    z = np.zeros(UNITS, dtype=np.int8); z[2 * np.arange(32) + rng.integers(0, 2, 32)] = 1      # one member of every pair
    q = np.zeros(UNITS, dtype=np.int8); q[rng.permutation(UNITS)[:16]] = 1
    t = np.zeros(UNITS, dtype=np.int8); t[[5, 40]] = 1
    return dict(Z=z, Z_complement=1 - z, Q=q, T=t)


class Toy:
    """Quantile network on standardized windows; float64 keeps rounding out of the comparison with training."""
    name = 'toy'

    def __init__(self, loss_scale=1.0, dtype=torch.float64):
        torch.manual_seed(0)
        self.module = torch.nn.Sequential(torch.nn.Linear(C, 96), torch.nn.Tanh(), torch.nn.Linear(96, 96), torch.nn.Tanh(),
                                          torch.nn.Linear(96, len(LEVELS) * H)).to(dtype)
        self.dtype, self.loss_scale = dtype, loss_scale

    def parameters(self):
        return self.module.parameters()

    def _quantiles(self, ctx):
        ctx = ctx.to(self.dtype)
        mu, sd = ctx.mean(1, keepdim=True), ctx.std(1, keepdim=True) + 1e-6
        return self.module((ctx - mu) / sd).view(ctx.shape[0], len(LEVELS), H), mu, sd

    def loss(self, ctx, lab):
        q, mu, sd = self._quantiles(ctx)
        y = ((lab.to(self.dtype) - mu) / sd).unsqueeze(1)
        lv = torch.tensor(LEVELS, dtype=self.dtype)[None, :, None]
        return self.loss_scale * torch.maximum(lv * (y - q), (lv - 1) * (y - q)).mean()

    def predict_median(self, contexts):
        with torch.no_grad():
            q, mu, sd = self._quantiles(torch.tensor(np.asarray(contexts, dtype=np.float32)))
            return (q[:, LEVELS.index(0.5), :] * sd + mu).numpy().astype(np.float32)


_PRETRAINED = {}


def base_model(loss_scale, dtype=torch.float64):
    """The toy after a short pretraining on unrelated random walks, so that the experiment starts from a fitted model."""
    key = (loss_scale, dtype)
    adapter = Toy(loss_scale, dtype)
    if key not in _PRETRAINED:
        data = torch.tensor(random_walks(np.random.default_rng(99), 4096, C + H))
        opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
        for s in range(300):
            idx = torch.randint(0, 4096, (64,), generator=torch.Generator().manual_seed(s))
            opt.zero_grad()
            adapter.loss(data[idx, :C], data[idx, C:]).backward()
            opt.step()
        _PRETRAINED[key] = [p.detach().clone() for p in adapter.parameters()]
    with torch.no_grad():
        for p, q in zip(adapter.parameters(), _PRETRAINED[key]):
            p.copy_(q)
    return adapter


def trained(world, mask, lr, loss_scale):
    """Train with the project's loop; returns (forecasts [3, UNITS, H], training log)."""
    import tpami_model_adapters_v01 as A
    frag = world['frag_c'].copy()
    for i in np.flatnonzero(mask):
        frag[FIRST + i] = world['true_frag'][i]
    ft = torch.tensor(frag)
    adapter = base_model(loss_scale)
    log = A.train_steps(adapter, [(ft[ids, :C], ft[ids, C:]) for ids in world['batches']], lr, 96)
    return adapter.predict_median(world['contexts']).astype(np.float64).reshape(3, UNITS, H), log


def state_hash(adapter):
    h = hashlib.sha256()
    for p in adapter.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_replay_step_is_the_frozen_recipe():
    """The replay against torch.optim.AdamW with clipping and linear decay on a fixed sequence of gradients."""
    gen = torch.Generator().manual_seed(3)
    shapes, steps, lr = [(5, 4), (7,)], 24, 3e-4
    params = [torch.nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float64)) for s in shapes]
    start = [p.detach().clone() for p in params]
    grads = [[torch.randn(s, generator=gen, dtype=torch.float64) * (0.05 if t % 3 else 3.0) for s in shapes] for t in range(steps)]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (steps - s) / steps))
    state = {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')}
    clipped = 0
    for t in range(steps):
        for p, g in zip(params, grads[t]):
            p.grad = g.clone()
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        raw = G._norm(torch, grads[t])
        assert math.isclose(raw, norm, rel_tol=1e-12)
        clip = min(1.0, G.MAX_NORM / (raw + 1e-6)); clipped += clip < 1.0
        G._replay_step(state, grads[t], clip, lr * (steps - t) / steps, t)
    assert 0 < clipped < steps
    for p, s, d in zip(params, start, state['d']):
        assert torch.allclose(p.detach() - s, d, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize('loss_scale', [1.0, 40.0])   # gradients almost never clipped / always clipped
def test_emulation_converges_to_training(loss_scale):
    world, masks = toy_world(), toy_masks()
    errors = {}
    for lr in (2e-6, 2e-7):
        base = base_model(loss_scale)
        before = state_hash(base)
        arrays, info = G.emulate_world(base, lr, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'])
        assert state_hash(base) == before                                          # the model is restored exactly
        assert set(arrays) == {'F', 'C', *masks} and all(v.shape == (3, UNITS, H) and v.dtype == np.float32 for v in arrays.values())
        assert np.array_equal(arrays['F'].reshape(-1, H), base.predict_median(world['contexts']))
        clips = [e['clip'] for e in info['control_steps']]
        assert max(clips) < 1.0 if loss_scale > 1.0 else sum(c == 1.0 for c in clips) > 48
        assert info['additivity']['relative_gradient_difference'] < 1e-9
        assert math.isclose(info['additivity']['loss_direct'], info['additivity']['loss_composed'], rel_tol=1e-9)
        assert info['delta_cache'] and info['backward_calls'] == dict(batch=97, single=128)
        assert [len(u['steps']) for u in info['unit_info']] == [3] * UNITS and len(info['pair_info']) == UNITS // 2
        med_c, log_c = trained(world, np.zeros(UNITS, dtype=np.int8), lr, loss_scale)
        # step 0 of the training run is taken at the same parameters on the same batch
        assert G.batch_loss_and_gradient_norm(base_model(loss_scale), world['frag_c'], world['batches'][0]) == pytest.approx(
            (info['control_steps'][0]['loss'], info['control_steps'][0]['grad_norm']), rel=1e-12)
        assert math.isclose(info['control_steps'][0]['loss'], log_c[0][0], rel_tol=1e-9)
        assert math.isclose(info['control_steps'][0]['grad_norm'], log_c[0][1], rel_tol=1e-9)
        assert [e['lr'] for e in info['control_steps']] == pytest.approx([row[2] for row in log_c], rel=1e-12)
        err = dict(control=rel(arrays['C'].astype(np.float64) - arrays['F'], med_c - arrays['F']))
        for name, mask in masks.items():
            med_z, _ = trained(world, mask, lr, loss_scale)
            actual, emulated = med_z - med_c, arrays[name].astype(np.float64) - arrays['C']
            exposed = mask == 1
            sibling = (mask == 0) & (mask[np.arange(UNITS) ^ 1] == 1)
            err[name, 'exposed'] = rel(emulated[0, exposed], actual[0, exposed])
            err[name, 'sibling'] = rel(emulated[0, sibling], actual[0, sibling])
            err[name, 'all'] = rel(emulated, actual)
        errors[lr] = err
    small, large = errors[2e-7], errors[2e-6]
    assert small['control'] < 0.01 and large['control'] < 0.05
    for name in masks:
        bound = 0.03 if name == 'T' else 0.01                                      # two exposed units: smallest effects
        assert all(small[name, part] < bound for part in ('exposed', 'sibling', 'all')), (name, small)
    for name in ('Z', 'Z_complement'):                                              # the error is first order in the learning rate
        assert small[name, 'all'] < 0.5 * large[name, 'all'], (name, small, large)


def test_memory_bounds_do_not_change_the_result():
    """Unit differences recomputed at every presentation instead of cached, and the policies replayed two per pass."""
    world, masks = toy_world(1), toy_masks()
    run = lambda **kw: G.emulate_world(base_model(1.0), 1e-5, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'], **kw)
    one_vector = sum(p.numel() for p in base_model(1.0).parameters()) * 8
    (a0, i0), (a1, i1), (a2, i2) = run(), run(cache_bytes=0), run(state_bytes=6 * one_vector)
    assert i0['delta_cache'] and len(i0['replay_passes']) == 1 and i0['backward_calls'] == dict(batch=97, single=128)
    assert not i1['delta_cache'] and i1['backward_calls'] == dict(batch=97, single=128 + 2 * 3 * UNITS)
    assert i2['replay_passes'] == [['C', 'Z'], ['Z_complement', 'Q'], ['T']] and i2['backward_calls'] == dict(batch=3 * 96 + 1, single=128)
    for key in a0:
        assert np.array_equal(a0[key], a1[key]) and np.array_equal(a0[key], a2[key]), key
    for z in ('C', *masks):
        assert i0['policies'][z] == i1['policies'][z] == i2['policies'][z]


def test_malformed_inputs_are_refused():
    world, masks = toy_world(2), toy_masks()
    call = lambda **kw: G.emulate_world(base_model(1.0), 1e-5, **{**dict(frag_c=world['frag_c'], batches=world['batches'], true_frag=world['true_frag'],
                                                                         masks=masks, contexts=world['contexts']), **kw})
    with pytest.raises(RuntimeError, match='once per round'):
        call(batches=world['batches'][:64])
    with pytest.raises(RuntimeError, match='Binary mask'):
        call(masks=dict(Z=np.full(UNITS, 2)))
    with pytest.raises(RuntimeError, match='Reserved'):
        call(masks=dict(C=masks['Z']))
    with pytest.raises(RuntimeError, match='Contexts'):
        call(contexts=world['contexts'][:UNITS])


def test_frozen_world_inputs_and_emulation_on_a_wikipedia_world():
    """The runner's input checks on a frozen world, and the emulation of that world with the toy network (float32)."""
    if not (ROOT / 'data/controlled/wiki_batch2_v01/world_09/evaluation.npz').exists():
        pytest.skip('frozen Wikipedia worlds are not in this checkout')
    import run_gradpred_wiki_v01 as R
    W = R.world_inputs('world_09')
    assert {z: int(m.sum()) for z, m in W['masks'].items()} == dict(Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)
    assert np.array_equal(W['masks']['Z'] + W['masks']['Z_complement'], np.ones(UNITS, dtype=np.int8))
    assert (W['masks']['Z'].reshape(-1, 2).sum(1) == 1).all()
    arrays, info = G.emulate_world(base_model(1.0, torch.float32), 1e-5, W['frag_c'], W['batches'], W['true_frag'], W['masks'], W['contexts'])
    assert set(arrays) == {'F', 'C', *R.TREATED}
    assert all(v.shape == (3, UNITS, H) and v.dtype == np.float32 and np.isfinite(v).all() for v in arrays.values())
    assert info['backward_calls'] == dict(batch=97, single=128) and info['additivity']['relative_gradient_difference'] < 1e-3
    assert not np.array_equal(arrays['Z'], arrays['C']) and not np.array_equal(arrays['T'], arrays['C'])
