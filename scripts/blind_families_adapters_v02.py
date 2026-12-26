"""Adapters for the model families of the station blind test (protocol/blind_families_design_v02.json).

The interface, the training recipe, the synthetic series and the self-test are those of
scripts/tpami_model_adapters_v01.py, which is imported unchanged. This module adds one adapter class per new family and
registers it in that module's ADAPTERS and PINS, so that the execution code of the station runs
(scripts/run_tpami_lr_pilot_v01b.py, run_adapter_job) handles a new family exactly as it handles the calibration
families: same optimiser, same schedule, same clipping, same determinism settings, same gate.

Each adapter exposes
  _official_median(ctx)  the family's released forecasting interface at its frozen settings: the median (0.5 quantile)
                         forecast, or the point forecast of a family that has no quantiles, without gradients
  _path_median(ctx)      a differentiable path that reproduces that forecast
  loss(ctx, lab)         the family's loss function on the 16 forecast steps of that path, in the family's own
                         normalised space (context 128, label 16)

Families and pins (Hugging Face commit SHAs):
  timemoe    Maple728/TimeMoE-50M                          446753ee48ff3726d0606a81d0092d54acee995e  Apache-2.0  transformers==4.40.1
  timer      thuml/timer-base-84m                          70077a71acce1b4c00d98332fcaabc694255d8e5  Apache-2.0  transformers==4.40.1
  flowstate  ibm-granite/granite-timeseries-flowstate-r1   b80e0f1b1c2d90edebe3d4f243ad046a3f935daa  Apache-2.0  granite-tsfm==0.3.12 (--no-deps)
  t0gamma    theforecastingcompany/t0-gamma                fef67abad3eed4f227c7b536a6e8ee4e9ab1080d  Apache-2.0  tfc-t0==0.6.1

Forecast settings and loss of each family
  timemoe    Point forecast. Released usage: the context is standardised with its mean and sample standard deviation,
             generate(max_new_tokens=16) continues it, the result is rescaled. With 16 steps to go the model's forward
             selects its 8-step head twice; the path runs these two passes without the key-value cache. Loss: the
             model's Huber loss (delta 2.0) between the 16 path values and the standardised label. The auxiliary
             router-balance term of pretraining is not a forecasting loss and is left out.
  timer      Point forecast. Released usage: generate(series, max_new_tokens=16); the model keeps the last 96 points
             (one input token), standardises them itself and returns the first 16 values of the next token. The adapter
             standardises these 96 points with the same statistics and calls generate with the model's own
             standardisation off, so that a constant window can be handled (below); the forecast-setting check compares
             this with the default call. Loss: the model's squared error between these 16 values and the label
             standardised with the same statistics.
  flowstate  Nine quantile curves (0.1 to 0.9). Released usage: the model's forward with scale_factor and
             prediction_length=16; the forecast is the 0.5 quantile of quantile_outputs. The scale factor is the
             package's own rule for daily data without a weekly cycle, get_fixed_factor('D') = 24/365. Loss: pinball over
             the nine curves of the decoder, 16 steps, in the model's causally normalised space (decoder_hidden_state).
  t0gamma    21 quantile levels. Released usage: predict(context, horizon=16, quantile_levels=(0.5,)) with the default
             settings (the four optional adjustments stay off). The path is one pass of the model's forward on the
             same window. Loss: pinball over the 21 trained levels, equal weights, 16 steps, in the model's scaled space
             (causal location and scale at the last context step, arcsinh).

Constant windows. The released standardisation of timemoe (all 128 context points) and of timer (the last 96) divides by
the standard deviation of the window and is undefined when every value of the window is the same. For such a window
these two adapters take the standard deviation as 1, in the forecast and in the loss alike; every other window is
treated as released. flowstate and t0gamma have their own floors and are used as released.

Replaced values. The released predict of t0gamma replaces non-finite prediction values by 0.0 and reports their number
in a warning of its logger (t0.quantile, sanitize_predictions). The adapter reads that number during every forecast and
raises ReplacedForecast when it is above zero, at the first batch of a forecast in which a value was replaced; the runner
records such a job as it records a job of another family whose predictions are not finite. A forecast in which nothing was replaced is the released forecast, bit for bit.

The whole module of each family is trained; weights are never saved.
"""
import logging
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

import tpami_model_adapters_v01 as base
from tpami_model_adapters_v01 import CONTEXT, HORIZON, LEVELS, Adapter, pinball

FAMILIES = ('timemoe', 'timer', 'flowstate', 't0gamma')
PINS = {
    'timemoe': dict(repo='Maple728/TimeMoE-50M', revision='446753ee48ff3726d0606a81d0092d54acee995e',
                    package='transformers==4.40.1', license='Apache-2.0'),
    'timer': dict(repo='thuml/timer-base-84m', revision='70077a71acce1b4c00d98332fcaabc694255d8e5',
                  package='transformers==4.40.1', license='Apache-2.0'),
    'flowstate': dict(repo='ibm-granite/granite-timeseries-flowstate-r1', revision='b80e0f1b1c2d90edebe3d4f243ad046a3f935daa',
                      package='granite-tsfm==0.3.12 installed with --no-deps', license='Apache-2.0'),
    't0gamma': dict(repo='theforecastingcompany/t0-gamma', revision='fef67abad3eed4f227c7b536a6e8ee4e9ab1080d',
                    package='tfc-t0==0.6.1', license='Apache-2.0'),
}
TIMEMOE_HEADS = (1, 8, 32, 64)
TIMEMOE_HUBER_DELTA = 2.0
TIMER_TOKEN = 96
T0_LEVELS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)
FLOWSTATE_FREQ = 'D'      # daily series; no weekly-cycle domain is passed to the package's rule
T0_LOGGER = 't0.quantile'                                                  # the module of sanitize_predictions in tfc-t0 0.6.1
T0_REPLACED_MESSAGE = 'replaced %d non-finite prediction values with 0.0'   # its warning; the argument is the number replaced


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class TimeMoEAdapter(Adapter):
    name = 'timemoe'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from transformers import AutoModelForCausalLM
        pin = PINS[self.name]
        self.module = AutoModelForCausalLM.from_pretrained(pin['repo'], revision=pin['revision'], trust_remote_code=True).to(self.device)
        self.module.eval()
        require(tuple(self.module.config.horizon_lengths) == TIMEMOE_HEADS and self.module.config.input_size == 1,
                'Time-MoE heads differ from the pinned configuration')
        require(float(self.module.loss_function.delta) == TIMEMOE_HUBER_DELTA, 'Time-MoE loss differs from the pinned code')

    @staticmethod
    def _stats(ctx):
        mean, std = ctx.mean(dim=-1, keepdim=True), ctx.std(dim=-1, keepdim=True)
        return mean, torch.where(std == 0, torch.ones_like(std), std)      # a constant window: the released division is undefined

    def _official_median(self, ctx):
        ctx = torch.tensor(ctx, device=self.device)
        mean, std = self._stats(ctx)
        with torch.no_grad():
            out = self.module.generate((ctx - mean) / std, max_new_tokens=HORIZON)   # a new tensor: forward reshapes its input in place
        require(out.shape == (ctx.shape[0], CONTEXT + HORIZON), 'Unexpected Time-MoE output shape')
        return (out[:, -HORIZON:] * std + mean).to('cpu').numpy()

    def _standardised(self, ctx):
        """The released greedy continuation written out: each pass takes the head the model's forward selects for the
        steps still to go (max_horizon_length) and appends its values to the input of the next pass."""
        mean, std = self._stats(ctx)
        x = (ctx - mean) / std
        parts, done = [], 0
        while done < HORIZON:
            step = self.module(input_ids=x.unsqueeze(-1), max_horizon_length=HORIZON - done, use_cache=False, return_dict=True).logits[:, -1, :]
            parts.append(step); done += step.shape[1]
            x = torch.cat([x, step], dim=1)
        return torch.cat(parts, dim=1)[:, :HORIZON], mean, std

    def _path_median(self, ctx):
        out, mean, std = self._standardised(ctx)
        return out * std + mean

    def loss(self, ctx, lab):
        out, mean, std = self._standardised(ctx)
        return F.huber_loss(out, (lab - mean) / std, delta=TIMEMOE_HUBER_DELTA)


class TimerAdapter(Adapter):
    name = 'timer'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from transformers import AutoModelForCausalLM
        pin = PINS[self.name]
        self.module = AutoModelForCausalLM.from_pretrained(pin['repo'], revision=pin['revision'], trust_remote_code=True).to(self.device)
        self.module.eval()
        cfg = self.module.config
        require(cfg.input_token_len == TIMER_TOKEN and list(cfg.output_token_lens) == [TIMER_TOKEN] and len(self.module.lm_heads) == 1,
                'Timer token lengths differ from the pinned configuration')
        require(isinstance(self.module.loss_function, torch.nn.MSELoss), 'Timer loss differs from the pinned code')
        require(TIMER_TOKEN <= CONTEXT < 2 * TIMER_TOKEN and HORIZON <= TIMER_TOKEN, 'One input token and one output token are assumed')

    @staticmethod
    def _stats(ctx):
        """The window the model keeps (its last whole input token) and the statistics its forward standardises it with."""
        x = ctx[:, -TIMER_TOKEN:]
        mean, std = x.mean(dim=-1, keepdim=True), x.std(dim=-1, keepdim=True)
        return x, mean, torch.where(std == 0, torch.ones_like(std), std)   # a constant window: the released division is undefined

    def _default_generate(self, ctx):
        """The released call as it stands (the model standardises the window itself); used by the forecast-setting check."""
        with torch.no_grad():
            return self.module.generate(torch.tensor(ctx, device=self.device), max_new_tokens=HORIZON).to('cpu').numpy()

    def _official_median(self, ctx):
        x, mean, std = self._stats(torch.tensor(ctx, device=self.device))
        with torch.no_grad():
            out = self.module.generate((x - mean) / std, max_new_tokens=HORIZON, revin=False)
        require(out.shape == (ctx.shape[0], HORIZON), 'Unexpected Timer output shape')
        return (out * std + mean).to('cpu').numpy()

    def _standardised(self, ctx):
        """generate keeps the last whole input token and forward standardises it (revin) before the model."""
        x, mean, std = self._stats(ctx)
        hidden = self.module.model(input_ids=(x - mean) / std, return_dict=True, use_cache=False).last_hidden_state
        return self.module.lm_heads[0](hidden)[:, -1, :HORIZON], mean, std

    def _path_median(self, ctx):
        out, mean, std = self._standardised(ctx)
        return out * std + mean

    def loss(self, ctx, lab):
        out, mean, std = self._standardised(ctx)
        return F.mse_loss(out, (lab - mean) / std)


class FlowStateAdapter(Adapter):
    name = 'flowstate'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from tsfm_public import FlowStateForPrediction
        from tsfm_public.models.flowstate.utils.utils import get_fixed_factor
        pin = PINS[self.name]
        self.module = FlowStateForPrediction.from_pretrained(pin['repo'], revision=pin['revision']).to(self.device)
        self.module.eval()
        self.scale_factor = float(get_fixed_factor(FLOWSTATE_FREQ))
        cfg = self.module.config
        require(tuple(cfg.quantiles) == LEVELS and cfg.with_missing is True, 'FlowState quantiles differ from the pinned configuration')
        require(int(cfg.decoder_patch_len / self.scale_factor + 1e-6) >= HORIZON, 'The forecast must fit one decoder pass')
        self.mi = LEVELS.index(0.5)

    def _forward(self, ctx):
        return self.module(past_values=ctx.unsqueeze(-1), scale_factor=self.scale_factor, prediction_length=HORIZON,
                           batch_first=True, prediction_type='median', return_dict=True)

    def _official_median(self, ctx):
        with torch.no_grad():
            out = self._forward(torch.tensor(ctx, device=self.device))
        require(out.quantile_outputs.shape == (ctx.shape[0], len(LEVELS), HORIZON, 1), 'Unexpected FlowState output shape')
        return out.quantile_outputs[:, self.mi, :, 0].to('cpu').numpy()

    def _normalised(self, ctx):
        """The nine curves of the decoder for the last context step, before the model's inverse normalisation, and the
        statistics of that step (the model's own causal statistics of the context)."""
        curves = self._forward(ctx).decoder_hidden_state
        require(curves.shape[0] == 1 and curves.shape[1:3] == (ctx.shape[0], len(LEVELS)) and curves.shape[3] >= HORIZON,
                'Unexpected FlowState decoder output')
        with torch.no_grad():
            x = torch.cat((ctx.unsqueeze(-1), torch.zeros_like(ctx).unsqueeze(-1)), dim=-1)   # value and missing flag, as in the model
            mean, std = self.module.model.norm._get_statistics(x)
        return curves[0, :, :, :HORIZON, 0], mean[:, -1, :], std[:, -1, :]

    def _path_median(self, ctx):
        curves, mean, std = self._normalised(ctx)
        return torch.quantile(curves * std.unsqueeze(-1) + mean.unsqueeze(-1), 0.5, dim=1)

    def loss(self, ctx, lab):
        curves, mean, std = self._normalised(ctx)
        return pinball(curves, (lab - mean) / std, LEVELS)


class ReplacedForecast(Exception):
    """The released t0 code replaced non-finite prediction values by 0.0 in a forecast; the forecast is not used."""

    def __init__(self, count):
        super().__init__(f'the released code replaced {int(count)} non-finite prediction values by 0.0')
        self.count = int(count)


class ReplacedCounter(logging.Handler):
    """Counts the values that sanitize_predictions of the released t0 code reports as replaced."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record):
        if record.msg == T0_REPLACED_MESSAGE:
            self.count += int(record.args[0])


class T0GammaAdapter(Adapter):
    name = 't0gamma'

    def __init__(self, device='cpu', eval_batch=8):
        super().__init__(device, eval_batch)
        from t0 import T0Forecaster
        from t0.rollout import prepare_rollout_buffer
        pin = PINS[self.name]
        self.module = T0Forecaster.from_pretrained(pin['repo'], revision=pin['revision']).to(self.device)
        self.module.eval()
        self._buffer = prepare_rollout_buffer
        self.patch = int(self.module.patch_size)
        self.levels = tuple(round(float(q), 2) for q in self.module.config.quantile_levels)
        require(self.levels == T0_LEVELS and self.module.scaler.use_arcsinh is True, 't0 levels or scaler differ from the pinned configuration')
        require(CONTEXT % self.patch == 0 and HORIZON <= self.patch, 'One forecast patch after whole context patches is assumed')
        self.mi = self.levels.index(0.5)

    def _official_median(self, ctx):
        log, counter = logging.getLogger(T0_LOGGER), ReplacedCounter()
        require(log.isEnabledFor(logging.WARNING), 'The warnings of the released t0 code cannot be observed')
        log.addHandler(counter)
        try:
            out = self.module.predict(torch.tensor(ctx, device=self.device), horizon=HORIZON, quantile_levels=(0.5,))
        finally:
            log.removeHandler(counter)
        require(out.quantiles.shape == (ctx.shape[0], HORIZON, 1), 'Unexpected t0 output shape')
        if counter.count:
            raise ReplacedForecast(counter.count)
        return out.median.to('cpu').numpy()

    def _scaled(self, ctx):
        """One pass of the model's forward on the window predict builds (context, then one withheld patch), in the
        model's scaled space, with the location and scale predict uses to rescale the forecast patch."""
        m = self.module
        series = m._series_from_array(ctx, HORIZON, None, None, None)[0]
        window = self._buffer(series, HORIZON, CONTEXT, self.patch).time_slice(0, CONTEXT + self.patch)
        scaled, stats = m.scaler.scale_input(window)
        k = CONTEXT // self.patch - 1                      # the last context patch predicts the forecast patch
        out = m(scaled)[:, k, :HORIZON, :]                 # [B, 16, levels]
        loc = stats.loc[:, self.patch - 1::self.patch][:, k]
        scale = stats.scale[:, self.patch - 1::self.patch][:, k]
        return out, loc.unsqueeze(-1), scale.unsqueeze(-1)

    def _path_median(self, ctx):
        out, loc, scale = self._scaled(ctx)
        return torch.sinh(out[..., self.mi]) * scale + loc

    def loss(self, ctx, lab):
        out, loc, scale = self._scaled(ctx)
        return pinball(out.transpose(-1, -2), torch.asinh((lab - loc) / scale), self.levels)


ADAPTERS = dict(timemoe=TimeMoEAdapter, timer=TimerAdapter, flowstate=FlowStateAdapter, t0gamma=T0GammaAdapter)
PACKAGES = ('transformers', 'tokenizers', 'granite-tsfm', 'tfc-t0', 'rotary-embedding-torch', 'datasets', 'scikit-learn', 'deprecated')


def register():
    """Add the new families to the adapter registry and the pins of tpami_model_adapters_v01. A name of a calibration
    family is never replaced."""
    for name, cls in ADAPTERS.items():
        require(base.ADAPTERS.get(name, cls) is cls and base.PINS.get(name, PINS[name]) == PINS[name], 'Family name already registered: ' + name)
        base.ADAPTERS[name] = cls
        base.PINS[name] = PINS[name]


def package_versions():
    """Versions of the family packages that the execution code's environment record does not list."""
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


def released_forecast_check(name, device='cpu', batch=8):
    """Family-specific checks of the forecast settings on the synthetic series, beyond the self-test:
    timemoe   the forward pass selects the 8-step head for both passes;
    timer     the forecast does not depend on the context before the last input token, and equals the released default call;
    flowstate the middle curve of the decoder is the 0.5 quantile on most cells, and the curves are in level order on most;
    t0gamma   the median is the same whether one level or the default three are requested; the released replacement of
              non-finite prediction values is observed (one non-finite value given to it is counted once).
    Every family: forecast and loss are finite on a context that is constant, or constant on its last 96 points."""
    base.set_determinism()
    torch.manual_seed(0)
    a = base.build(name, device=device, eval_batch=batch)
    ctx, _ = base.synthetic(1, batch)
    ref = a.predict_median(ctx)
    res = dict(family=name, finite=bool(np.isfinite(ref).all()), shape=list(ref.shape))
    c = torch.tensor(ctx, device=a.device)
    # constant windows: the whole context constant, and constant on its last 96 points only; forecast and loss must be finite
    flat = np.repeat(ctx[:, :1], CONTEXT, axis=1)
    tail = ctx.copy(); tail[:, CONTEXT - TIMER_TOKEN:] = ctx[:, CONTEXT - TIMER_TOKEN:CONTEXT - TIMER_TOKEN + 1]
    lab = torch.tensor(base.synthetic(2, batch)[1], device=a.device)
    with torch.no_grad():
        res['finite_on_constant_windows'] = bool(all(np.isfinite(a.predict_median(w)).all() and bool(torch.isfinite(a.loss(torch.tensor(w, device=a.device), lab)))
                                                     and bool(torch.isfinite(a.loss(torch.tensor(w, device=a.device), torch.tensor(w[:, -HORIZON:], device=a.device))))
                                                     for w in (flat, tail)))
    with torch.no_grad():
        if name == 'timemoe':
            mean, std = a._stats(c)
            x = (c - mean) / std
            first = a.module(input_ids=x.unsqueeze(-1), max_horizon_length=HORIZON, use_cache=False, return_dict=True).logits
            res['head_lengths'] = [int(first.shape[-1]), int(a.module(input_ids=torch.cat([x, first[:, -1, :]], 1).unsqueeze(-1),
                                                                    max_horizon_length=HORIZON - first.shape[-1], use_cache=False, return_dict=True).logits.shape[-1])]
            res['ok'] = res['head_lengths'] == [8, 8]
        elif name == 'timer':
            other = ctx.copy(); other[:, :CONTEXT - TIMER_TOKEN] = other[:, :CONTEXT - TIMER_TOKEN][:, ::-1] * 1.5
            res['independent_of_earlier_context'] = bool(np.array_equal(a.predict_median(other), ref))
            default = a._default_generate(ctx)
            res['default_call_max_rel'] = float(np.max(np.abs(default - ref) / np.maximum(np.abs(default), 1e-12)))
            res['default_call_bit_identical'] = bool(np.array_equal(default, ref))
            res['ok'] = res['independent_of_earlier_context'] and res['default_call_max_rel'] <= 1e-5
        elif name == 'flowstate':
            curves = a._normalised(c)[0].to('cpu').numpy()
            res['scale_factor'] = a.scale_factor
            res['middle_curve_is_median_share'] = float((np.argsort(curves, axis=1)[:, a.mi, :] == a.mi).mean())
            res['curves_in_level_order_share'] = float((np.diff(curves, axis=1) >= 0).all(axis=1).mean())
            res['ok'] = res['middle_curve_is_median_share'] > 0.5
        elif name == 't0gamma':
            three = a.module.predict(c, horizon=HORIZON).median.to('cpu').numpy()
            res['median_same_for_default_levels'] = bool(np.array_equal(three, ref))
            from t0.quantile import sanitize_predictions
            log, counter = logging.getLogger(T0_LOGGER), ReplacedCounter()
            log.addHandler(counter)
            try:
                cleaned = sanitize_predictions(torch.tensor([float('nan'), 1.0], device=a.device))
            finally:
                log.removeHandler(counter)
            res['replacement_observed'] = bool(counter.count == 1 and cleaned.tolist() == [0.0, 1.0])
            res['ok'] = res['median_same_for_default_levels'] and res['replacement_observed']
    res['ok'] = bool(res['ok'] and res['finite_on_constant_windows'])
    return res


register()

if __name__ == '__main__':
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument('family', choices=sorted(ADAPTERS))
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--check', action='store_true', help='family-specific forecast checks instead of the self-test')
    args = p.parse_args()
    if args.check:
        print(json.dumps(released_forecast_check(args.family, args.device, args.batch)))
    else:
        res = base.selftest(args.family, args.device, args.batch)
        res['packages'] = package_versions()
        print(json.dumps(res))
