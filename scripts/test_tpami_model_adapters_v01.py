"""Fast unit tests for tpami_model_adapters_v01 (no model downloads).
Model-level checks (official-path equivalence, native loss, bitwise repeat) run through the module's selftest CLI."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tpami_model_adapters_v01 as A


def released_pointwise(Wx, Ry, b, states):
    """Verbatim copy of tirex-ts 1.4.2 sLSTMCellTorch.slstm_forward_pointwise."""
    y, c, n, m = states
    raw = Wx + Ry + b
    iraw, fraw, zraw, oraw = torch.unbind(raw.view(raw.shape[0], 4, -1), dim=1)
    logfplusm = m + F.logsigmoid(torch.clamp(fraw, max=15))
    mnew = torch.where(torch.all(n == 0.0), iraw, torch.max(iraw, logfplusm))
    ogate = torch.sigmoid(oraw)
    igate = torch.minimum(torch.exp(iraw - mnew), torch.ones_like(iraw))
    fgate = torch.minimum(torch.exp(logfplusm - mnew), torch.ones_like(iraw))
    zgate = torch.tanh(zraw)
    cnew = fgate * c + igate * zgate
    nnew = fgate * n + igate
    hnew = ogate * cnew / nnew
    return [hnew, cnew, nnew, mnew]


def gate_inputs(seed, first_step, scale=40.0):
    g = torch.Generator().manual_seed(seed)
    B, H = 5, 16
    Wx = torch.randn(B, 4 * H, generator=g) * scale
    Ry = torch.randn(B, 4 * H, generator=g) * scale
    b = torch.randn(4 * H, generator=g)
    if first_step:
        states = [torch.zeros(B, H) for _ in range(4)]
    else:
        states = [torch.randn(B, H, generator=g), torch.randn(B, H, generator=g),
                  torch.rand(B, H, generator=g) + 1.0, torch.randn(B, H, generator=g) * 5]
    return Wx, Ry, b, states


@pytest.mark.parametrize('seed', range(20))
@pytest.mark.parametrize('first_step', [True, False])
def test_safe_gate_forward_is_bit_identical(seed, first_step):
    args = gate_inputs(seed, first_step)
    a = released_pointwise(*args)
    b = A._tirex_safe_pointwise(*args)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_released_gate_gives_nan_gradient_and_safe_gate_does_not():
    Wx, Ry, b, states = gate_inputs(3, True, scale=80.0)
    for fn, expect_finite in ((released_pointwise, False), (A._tirex_safe_pointwise, True)):
        w = Wx.clone().requires_grad_(True)
        out = fn(w, Ry, b, states)
        out[0].sum().backward()
        assert bool(torch.isfinite(w.grad).all()) is expect_finite


def test_safe_gate_gradient_matches_released_where_released_is_finite():
    Wx, Ry, b, states = gate_inputs(5, False, scale=1.0)
    grads = []
    for fn in (released_pointwise, A._tirex_safe_pointwise):
        w = Wx.clone().requires_grad_(True)
        fn(w, Ry, b, states)[0].sum().backward()
        grads.append(w.grad)
    assert torch.isfinite(grads[0]).all()
    assert torch.allclose(grads[0], grads[1], rtol=0, atol=1e-6)


def test_pinball_matches_definition():
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # [B=1, Q=2, H=2]
    target = torch.tensor([[2.0, 2.0]])
    levels = (0.25, 0.75)
    got = float(A.pinball(pred, target, levels))
    manual = []
    for qi, q in enumerate(levels):
        for h in range(2):
            d = float(target[0, h] - pred[0, qi, h])
            manual.append(max(q * d, (q - 1) * d))
    assert math.isclose(got, sum(manual) / len(manual), rel_tol=0, abs_tol=1e-7)


class Dummy(A.Adapter):
    name = 'dummy'

    def __init__(self):
        super().__init__('cpu', 4)
        torch.manual_seed(0)
        self.module = torch.nn.Linear(A.CONTEXT, A.HORIZON)

    def loss(self, ctx, lab):
        return ((self.module(ctx) - lab) ** 2).mean() * 1e4  # large loss so clipping is active


def test_train_steps_recipe_linear_decay_and_clipping():
    d = Dummy()
    ctx = torch.randn(4, A.CONTEXT); lab = torch.randn(4, A.HORIZON)
    before = [p.detach().clone() for p in d.parameters()]
    log = d_log = A.train_steps(d, [(ctx, lab)] * 4, 1e-3, 4)
    assert [round(x[2], 12) for x in d_log] == [1e-3, 7.5e-4, 5e-4, 2.5e-4]
    assert all(x[1] > 1.0 for x in log)  # pre-clipping norms were above the threshold
    # AdamW with weight decay 0: the first update moves each parameter by at most lr (Adam's normalised step)
    assert all(torch.isfinite(p).all() for p in d.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, d.parameters()))


def test_train_steps_rejects_nonfinite_loss():
    class Bad(Dummy):
        def loss(self, ctx, lab):
            return torch.tensor(float('nan'), requires_grad=True)
    with pytest.raises(RuntimeError):
        A.train_steps(Bad(), [(torch.zeros(4, A.CONTEXT), torch.zeros(4, A.HORIZON))], 1e-3, 1)


def test_train_steps_bitwise_repeatable():
    hashes = []
    for _ in range(2):
        d = Dummy()
        g = torch.Generator().manual_seed(1)
        batches = [(torch.randn(4, A.CONTEXT, generator=g), torch.randn(4, A.HORIZON, generator=g)) for _ in range(5)]
        A.train_steps(d, batches, 1e-3, 5)
        hashes.append(d.state_sha256())
    assert hashes[0] == hashes[1]


def test_synthetic_shapes_and_positive():
    c, l = A.synthetic(1, 8)
    assert c.shape == (8, A.CONTEXT) and l.shape == (8, A.HORIZON) and c.dtype == np.float32
    assert (c > 0).all() and (l > 0).all()


def test_pins_are_full_commit_shas():
    for pin in A.PINS.values():
        assert len(pin['revision']) == 40 and all(ch in '0123456789abcdef' for ch in pin['revision'])
