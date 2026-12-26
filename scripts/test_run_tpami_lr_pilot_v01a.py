"""Tests for the pilot runner with amendment A. Run from the project root:
python3 -m pytest -q scripts/test_run_tpami_lr_pilot_v01a.py
The data-contract tests need only numpy; the training tests need torch and the three new families (CPU test mode,
model weights in the local Hugging Face cache) and are skipped otherwise."""
import gc, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01a as R


def has_families():
    try:
        import torch, timesfm, tirex, uni2ts  # noqa: F401
        return True
    except Exception:
        return False


needs_models = pytest.mark.skipif(not has_families(), reason='torch and the new families are not installed')


def test_pins_and_amendment():
    assert R.file_sha(R.DESIGN) == R.DESIGN_SHA and R.file_sha(R.AMENDMENT) == R.AMENDMENT_SHA
    am = json.loads(R.AMENDMENT.read_text())
    assert am['status'].startswith('frozen') and am['amends']['sha256'] == R.DESIGN_SHA
    assert am['pilot_executed_before_this_amendment'] is False and R.REQUIRED_GPU == 'NVIDIA A100-SXM4-40GB'


def test_job_list_identical_to_v01():
    import run_tpami_lr_pilot_v01 as V1
    assert R.job_list() == V1.job_list() and len(R.job_list()) == 56


def test_data_contracts_unchanged():
    for w in R.WORLDS:
        meta, ctx = R.load_world(w)
        assert ctx.shape == (192, 128)
        for pol in ('C', 'Z'):
            frag, batches = R.load_policy(w, meta, pol)
            assert frag.shape == (256, 144) and len(batches) == 96


@needs_models
def test_guarded_loop_detects_infinite_gradient():
    import torch
    import tpami_model_adapters_v01 as A

    class Fake:
        def __init__(self):
            self.module = torch.nn.Module(); self.module.p = torch.nn.Parameter(torch.zeros(3))
        def parameters(self):
            return self.module.parameters()
        def loss(self, ctx, lab):
            return torch.sqrt(self.module.p).sum()  # finite loss (0), infinite gradient at 0
    fake = Fake()
    log, bad = R.train_steps_guarded(A, fake, [(None, None)] * 3, 1e-5, 96)
    assert log == [] and bad['stage'] == 'gradient' and bad['step'] == 0 and bad['value'] == 'inf'
    assert torch.equal(fake.module.p.detach(), torch.zeros(3))  # no update was applied


@needs_models
@pytest.mark.parametrize('family,batch', [('moirai2', 8), ('timesfm25', 8), ('tirex', 4)])
def test_guarded_loop_equals_train_steps_for_finite_runs(family, batch):
    import torch
    import tpami_model_adapters_v01 as A
    A.set_determinism()
    rng = np.random.default_rng(3)
    x = (100 + 20 * np.sin(np.arange(144) / 3)[None, :] + rng.normal(0, 3, (batch * 3, 144))).astype(np.float32)
    data = [(torch.tensor(x[i * batch:(i + 1) * batch, :128]), torch.tensor(x[i * batch:(i + 1) * batch, 128:])) for i in range(3)]
    results = []
    for guarded in (False, True):
        torch.manual_seed(0)
        ad = A.build(family, device='cpu', eval_batch=batch)
        log = R.train_steps_guarded(A, ad, data, 1e-5, 96)[0] if guarded else A.train_steps(ad, data, 1e-5, 96)
        results.append((log, ad.state_sha256()))
        del ad
        gc.collect()
    assert results[0] == results[1]


def run_job(tmp_path, job, extra_env=None, code=None):
    env = dict(os.environ, TPAMI_PILOT_TEST='1', TPAMI_PILOT_DEVICE='cpu', TPAMI_PILOT_TEST_STEPS='2', TPAMI_PILOT_TEST_BATCH='4',
               HF_HUB_OFFLINE='1', **(extra_env or {}))
    cmd = [sys.executable, str(ROOT / 'scripts/run_tpami_lr_pilot_v01a.py'), '--job', job, '--out', str(tmp_path)]
    if code is not None:
        cmd = [sys.executable, '-c', code, job, str(tmp_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=1200)
    rec = json.loads((tmp_path / 'jobs' / job / 'result.json').read_text())
    return p, rec


@needs_models
def test_forced_nonfinite_loss_is_recorded_and_exits_zero(tmp_path):
    job = 'train_moirai2_pilot_01_C_lr1e-05'
    p, rec = run_job(tmp_path, job, dict(TPAMI_PILOT_TEST_FORCE_NONFINITE_STEP='1'))
    assert p.returncode == 0, p.stderr[-2000:]
    assert rec['status'] == 'nonfinite' and rec['nonfinite']['stage'] == 'loss' and rec['nonfinite']['step'] == 1
    assert rec['steps_completed'] == 1 and len(rec['losses']) == 1 and rec['amendment_sha256'] == R.AMENDMENT_SHA
    assert not (tmp_path / 'jobs' / job / 'predictions.npz').exists()


@needs_models
def test_finite_job_passes(tmp_path):
    job = 'train_moirai2_pilot_02_Z_lr3e-06'
    p, rec = run_job(tmp_path, job)
    assert p.returncode == 0, p.stderr[-2000:]
    assert rec['status'] == 'passed' and rec['steps_completed'] == 2 and (tmp_path / 'jobs' / job / 'predictions.npz').exists()


NAN_PREDICTION_WRAPPER = r'''
import sys
import numpy as np
sys.path.insert(0, 'scripts')
import tpami_model_adapters_v01 as A
orig = A.build
def build(*a, **k):
    ad = orig(*a, **k)
    ad.predict_median = lambda ctx: np.full((len(ctx), 16), np.nan, np.float32)
    return ad
A.build = build
import run_tpami_lr_pilot_v01a as R
sys.argv = ['run_tpami_lr_pilot_v01a.py', '--job', sys.argv[1], '--out', sys.argv[2]]
R.main()
'''


@needs_models
def test_nonfinite_prediction_is_recorded(tmp_path):
    job = 'train_moirai2_pilot_01_Z_lr1e-06'
    p, rec = run_job(tmp_path, job, code=NAN_PREDICTION_WRAPPER)
    assert p.returncode == 0, p.stderr[-2000:]
    assert rec['status'] == 'nonfinite' and rec['nonfinite']['stage'] == 'prediction'
    assert rec['nonfinite']['nonfinite_values'] == 3 * 64 * 16


@needs_models
def test_nonfinite_f_evaluation_still_stops(tmp_path):
    job = 'F_moirai2_pilot_01'
    p, rec = run_job(tmp_path, job, code=NAN_PREDICTION_WRAPPER)
    assert p.returncode != 0 and rec['status'] == 'failed'
