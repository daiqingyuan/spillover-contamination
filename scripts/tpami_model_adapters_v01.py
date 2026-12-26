"""Uniform adapters for the three new model families of the TPAMI expansion.

Each adapter exposes
  predict_median(contexts)  official forecast API, frozen settings, median (0.5) forecast, no gradients
  loss(ctx, lab)            the family's native forecasting objective on (context 128, label 16) fragments,
                            computed on a differentiable path that reproduces the official forecast exactly
  check_equivalence(ctx)    max |training-path median - official median|; must be 0 on the frozen settings

Families and pins (Hugging Face commit SHAs):
  timesfm25  google/timesfm-2.5-200m-pytorch  1d952420fba87f3c6dee4f240de0f1a0fbc790e3  Apache-2.0      timesfm==3.0.2
  moirai2    Salesforce/moirai-2.0-R-small    30f43ff08c8494f4943ae1521e9d4e94a0fbb389  CC-BY-NC-4.0    uni2ts==2.0.0 (--no-deps)
  tirex      NX-AI/TiRex                      63c740922493f5fbe60b277609ec62babfba2762  NXAI Community  tirex-ts==1.4.2

Training recipe shared with Block 1 (train_steps): AdamW non-fused, weight decay 0, betas (0.9, 0.999), eps 1e-8,
gradient-norm clipping 1.0, linear decay without warm-up, fp32, deterministic algorithms, TF32 off.

Feasibility evidence: evidence/TPAMI_MODEL_FEASIBILITY_v01.md.
TiRex note: the released sLSTM gate update computes min(exp(x), 1); exp overflows on the first recurrent step for
some units, which leaves the forward value at 1 but makes every gradient NaN (0 * inf). This module installs the
algebraically identical exp(min(x, 0)); verify_tirex_gate_patch() checks bit-identical official forecasts.
TiRex is distributed under the NXAI Community License: redistributing this adapter requires the licence text and
the notice "Built with technology from NXAI".
"""
import hashlib
import os

import numpy as np
import torch
import torch.nn.functional as F

CONTEXT, HORIZON = 128, 16
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PINS = {
    'timesfm25': dict(repo='google/timesfm-2.5-200m-pytorch', revision='1d952420fba87f3c6dee4f240de0f1a0fbc790e3',
                      package='timesfm==3.0.2', license='Apache-2.0'),
    'moirai2': dict(repo='Salesforce/moirai-2.0-R-small', revision='30f43ff08c8494f4943ae1521e9d4e94a0fbb389',
                    package='uni2ts==2.0.0 installed with --no-deps', license='CC-BY-NC-4.0'),
    'tirex': dict(repo='NX-AI/TiRex', revision='63c740922493f5fbe60b277609ec62babfba2762',
                  package='tirex-ts==1.4.2', license='NXAI Community License'),
}
TIMESFM_CONFIG = dict(max_context=128, max_horizon=128, normalize_inputs=False, use_continuous_quantile_head=False,
                      force_flip_invariance=False, infer_is_positive=False, fix_quantile_crossing=False)


def set_determinism():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')


def pinball(pred, target, levels):
    """pred [..., Q, H], target [..., H]; mean over everything."""
    lv = torch.tensor(levels, dtype=pred.dtype, device=pred.device)[:, None]
    diff = target.unsqueeze(-2) - pred
    return torch.maximum(lv * diff, (lv - 1) * diff).mean()


def state_sha256(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().to('cpu').contiguous().numpy().tobytes())
    return h.hexdigest()


class Adapter:
    name = None
    module = None  # the torch.nn.Module whose parameters are trained

    def __init__(self, device='cpu', eval_batch=8):
        self.device = torch.device(device)
        self.eval_batch = eval_batch

    def parameters(self):
        return self.module.parameters()

    def predict_median(self, contexts):
        contexts = np.asarray(contexts, dtype=np.float32)
        assert contexts.ndim == 2 and contexts.shape[1] == CONTEXT
        out = [self._official_median(contexts[i:i + self.eval_batch]) for i in range(0, len(contexts), self.eval_batch)]
        return np.concatenate(out, 0)

    def check_equivalence(self, contexts):
        contexts = np.asarray(contexts, dtype=np.float32)
        official = self.predict_median(contexts)
        with torch.no_grad():
            path = np.concatenate([self._path_median(torch.tensor(contexts[i:i + self.eval_batch], device=self.device))
                                   .to('cpu').numpy() for i in range(0, len(contexts), self.eval_batch)], 0)
        diff = np.abs(path.astype(np.float64) - official.astype(np.float64))
        return dict(max_abs=float(diff.max()), max_rel=float((diff / np.maximum(np.abs(official.astype(np.float64)), 1e-12)).max()),
                    bit_identical=bool(np.array_equal(path, official)))

    def state_sha256(self):
        return state_sha256(self.module)


class TimesFM25Adapter(Adapter):
    name = 'timesfm25'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        import timesfm
        from timesfm import timesfm_2p5_torch as tm
        self.tm = tm
        pin = PINS[self.name]
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(pin['repo'], revision=pin['revision'])
        self.module = self.model.model
        self.module.to(self.device); self.module.device = self.device
        self.model.compile(timesfm.ForecastConfig(per_core_batch_size=eval_batch, **TIMESFM_CONFIG))

    def _official_median(self, ctx):
        point, _ = self.model.forecast(horizon=HORIZON, inputs=[r.astype(np.float64) for r in ctx])
        return point.astype(np.float32)

    def _normalised(self, ctx):
        tm, m = self.tm, self.module
        B = ctx.shape[0]
        patched = ctx.reshape(B, -1, m.p)
        masks = torch.zeros_like(patched, dtype=torch.bool)
        n = torch.zeros(B, device=ctx.device); mu = torch.zeros(B, device=ctx.device); sigma = torch.zeros(B, device=ctx.device)
        mus, sigmas = [], []
        for i in range(patched.shape[1]):
            (n, mu, sigma), _ = tm.util.update_running_stats(n, mu, sigma, patched[:, i], masks[:, i])
            mus.append(mu); sigmas.append(sigma)
        cmu, csig = torch.stack(mus, 1), torch.stack(sigmas, 1)
        normed = torch.where(masks, 0.0, tm.revin(patched, cmu, csig, reverse=False))
        (_, _, out, _), _ = m(normed, masks, None)
        out = torch.reshape(out, (B, -1, m.o, m.q))
        return out[:, -1, :HORIZON, :], cmu[:, -1], csig[:, -1]

    def _path_median(self, ctx):
        out, mu, sig = self._normalised(ctx)
        return self.tm.revin(out[..., self.module.aridx], mu[:, None], sig[:, None], reverse=True)

    def loss(self, ctx, lab):
        """TimesFM objective structure: MSE on the mean head + pinball on the nine quantile heads (1..9 <-> 0.1..0.9),
        in the model's own context-normalised space."""
        out, mu, sig = self._normalised(ctx)
        y = self.tm.revin(lab, mu[:, None], sig[:, None], reverse=False)
        return ((out[..., 0] - y) ** 2).mean() + pinball(out[..., 1:].transpose(-1, -2), y, LEVELS)


class Moirai2Adapter(Adapter):
    name = 'moirai2'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        pin = PINS[self.name]
        self.module = Moirai2Module.from_pretrained(pin['repo'], revision=pin['revision']).to(self.device)
        self.forecast = Moirai2Forecast(module=self.module, prediction_length=HORIZON, context_length=CONTEXT,
                                        target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        self.mi = list(self.module.quantile_levels).index(0.5)
        assert tuple(self.module.quantile_levels) == LEVELS

    def _masks(self, ctx):
        return torch.ones_like(ctx[..., None], dtype=torch.bool), torch.zeros_like(ctx, dtype=torch.bool)

    def _official_median(self, ctx):
        ctx = torch.tensor(ctx, device=self.device)
        obs, pad = self._masks(ctx)
        with torch.no_grad():
            out = self.forecast.forward(past_target=ctx[..., None], past_observed_target=obs, past_is_pad=pad)
        return out[:, self.mi, :].to('cpu').numpy()

    def _packed(self, ctx, lab):
        obs, pad = self._masks(ctx)
        return self.forecast._convert(self.module.patch_size, ctx[..., None], obs, pad, future_target=lab[..., None],
                                      future_observed_target=torch.ones_like(lab[..., None], dtype=torch.bool),
                                      future_is_pad=torch.zeros_like(lab, dtype=torch.long))

    def _first_future_patch(self, preds):
        m = self.module
        last = CONTEXT // m.patch_size - 1
        p = preds[:, last, :].reshape(preds.shape[0], m.num_predict_token, m.num_quantiles, m.patch_size)
        return p[:, 0]  # [B, Q, patch]

    def _path_median(self, ctx):
        preds = self.module(*self._packed(ctx, torch.zeros(ctx.shape[0], HORIZON, device=ctx.device)), training_mode=False)
        return self._first_future_patch(preds)[:, self.mi, :HORIZON]

    def loss(self, ctx, lab):
        """Moirai 2.0 objective: pinball over the nine quantiles in the module's own scaled space (context-only
        statistics), for the first predicted patch of the last context token. Causal attention keeps the label,
        which sits in the future slot, out of that token's input."""
        preds, scaled = self.module(*self._packed(ctx, lab), training_mode=True)
        return pinball(self._first_future_patch(preds)[..., :HORIZON], scaled[:, CONTEXT // self.module.patch_size, :HORIZON], LEVELS)


def _tirex_safe_pointwise(Wx, Ry, b, states):
    y, c, n, m = states
    raw = Wx + Ry + b
    iraw, fraw, zraw, oraw = torch.unbind(raw.view(raw.shape[0], 4, -1), dim=1)
    logfplusm = m + F.logsigmoid(torch.clamp(fraw, max=15))
    mnew = torch.where(torch.all(n == 0.0), iraw, torch.max(iraw, logfplusm))
    ogate = torch.sigmoid(oraw)
    igate = torch.exp(torch.clamp(iraw - mnew, max=0.0))      # == min(exp(iraw - mnew), 1)
    fgate = torch.exp(torch.clamp(logfplusm - mnew, max=0.0))  # == min(exp(logfplusm - mnew), 1)
    zgate = torch.tanh(zraw)
    cnew = fgate * c + igate * zgate
    nnew = fgate * n + igate
    hnew = ogate * cnew / nnew
    return [hnew, cnew, nnew, mnew]


class TiRexAdapter(Adapter):
    name = 'tirex'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from tirex import load_model
        from tirex.models.slstm import cell
        self.cell = cell
        if not hasattr(cell.sLSTMCellTorch, '_released_pointwise'):
            cell.sLSTMCellTorch._released_pointwise = cell.sLSTMCellTorch.slstm_forward_pointwise
        cell.sLSTMCellTorch.slstm_forward_pointwise = staticmethod(_tirex_safe_pointwise)
        pin = PINS[self.name]
        self.module = load_model(pin['repo'], device=str(self.device), backend='torch', hf_kwargs=dict(revision=pin['revision']))
        assert tuple(self.module.config.quantiles) == LEVELS
        self.mi = LEVELS.index(0.5)

    def _official_median(self, ctx):
        _, mean = self.module.forecast(context=torch.tensor(ctx), prediction_length=HORIZON, output_type='torch',
                                       batch_size=len(ctx))
        return mean.to('cpu').numpy()

    def _scaled_next_patch(self, ctx):
        m = self.module
        L = m.config.train_ctx_len
        context, _ = m._adjust_context_length(ctx.to(torch.float32), L, L)
        tok, st = m.tokenizer.input_transform(context)
        pred = m._forward_model_tokenized(input_token=tok, new_patch_count=1)
        return pred[:, :, -1, :], st  # [B, Q, patch] scaled

    def _path_median(self, ctx):
        last, st = self._scaled_next_patch(ctx)
        return last[:, self.mi, :HORIZON] * st.scale + st.loc

    def loss(self, ctx, lab):
        """TiRex objective: pinball over the nine quantiles of the next patch, first 16 values, in the tokenizer's
        standardised space (context mean and standard deviation), on the official left-padded input."""
        last, st = self._scaled_next_patch(ctx)
        return pinball(last[..., :HORIZON], (lab - st.loc) / st.scale, LEVELS)

    def verify_gate_patch(self, contexts):
        """Official forecasts with the released and the safe gate update must be bit-identical."""
        released = self.cell.sLSTMCellTorch._released_pointwise
        self.cell.sLSTMCellTorch.slstm_forward_pointwise = staticmethod(released)
        a = self.predict_median(contexts)
        self.cell.sLSTMCellTorch.slstm_forward_pointwise = staticmethod(_tirex_safe_pointwise)
        b = self.predict_median(contexts)
        return dict(bit_identical=bool(np.array_equal(a, b)), series=len(contexts))


ADAPTERS = dict(timesfm25=TimesFM25Adapter, moirai2=Moirai2Adapter, tirex=TiRexAdapter)


def build(name, device='cpu', eval_batch=8):
    return ADAPTERS[name](device=device, eval_batch=eval_batch)


def train_steps(adapter, batches, lr, total_steps):
    """Block-1 recipe. batches: iterable of (ctx [B,128], lab [B,16]) float32 tensors on the adapter's device.
    Returns per-step (loss, grad_norm_before_clipping, lr)."""
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                            foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total_steps - s) / total_steps))
    adapter.module.train()
    log = []
    for ctx, lab in batches:
        opt.zero_grad(set_to_none=True)
        loss = adapter.loss(ctx, lab)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        log.append((float(loss.detach()), float(norm), sched.get_last_lr()[0]))
        opt.step(); sched.step()
    adapter.module.eval()
    return log


def synthetic(seed, n=8):
    rng = np.random.default_rng(seed)
    t = np.arange(CONTEXT + HORIZON, dtype=np.float64)
    level = rng.uniform(50, 5000, size=(n, 1)); amp = rng.uniform(0.05, 0.4, size=(n, 1)) * level
    x = level + amp * np.sin(2 * np.pi * t / 7 + rng.uniform(0, 6.3, size=(n, 1))) + rng.normal(0, 0.05, size=(n, CONTEXT + HORIZON)) * level
    x = np.maximum(x, 1.0).astype(np.float32)
    return x[:, :CONTEXT], x[:, CONTEXT:]


def selftest(name, device='cpu', batch=8, steps=6, lr=1e-5):
    """Equivalence, finite native loss, loss decrease and bitwise repeat on synthetic data."""
    set_determinism()
    res = dict(family=name, device=str(device), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() and str(device).startswith('cuda') else None)
    hashes = []
    for rep in range(2):
        torch.manual_seed(0)
        a = build(name, device=device, eval_batch=batch)
        ctx, lab = synthetic(1, batch)
        if rep == 0:
            res['equivalence'] = a.check_equivalence(ctx)
            if name == 'tirex':
                res['gate_patch'] = a.verify_gate_patch(synthetic(2, batch)[0])
            before = a.predict_median(ctx)
            res['median_before'] = before[0, :4].round(4).tolist()
        c, l = torch.tensor(ctx, device=a.device), torch.tensor(lab, device=a.device)
        log = train_steps(a, [(c, l)] * steps, lr, steps)
        if rep == 0:
            res['losses'] = [round(x[0], 6) for x in log]; res['grad_norms'] = [round(x[1], 4) for x in log]
            after = a.predict_median(ctx)
            res['median_change_max_rel'] = float((np.abs(after - before) / np.abs(before)).max())
        hashes.append(a.state_sha256())
        del a
    res['state_sha256'] = hashes[0]; res['bitwise_repeat'] = hashes[0] == hashes[1]
    return res


if __name__ == '__main__':
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument('family', choices=sorted(ADAPTERS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    print(json.dumps(selftest(args.family, args.device, args.batch)))
