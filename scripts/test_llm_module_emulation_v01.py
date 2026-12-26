"""Tests of scripts/llm_module_emulation_v01.py with the small random model of the CPU test mode of the pilot runner."""
import os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest
import torch

import llm_module_emulation_v01 as E
import run_llm_module_pilot_v01 as R
from test_prepare_llm_module_worlds_v01 import acquisition, build, similarity_file

FAMILY = 'qwen3_17b'


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_emu')
    acq = acquisition(tmp / 'acq')
    build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA
    R.DESIGN_SHA = None
    d = R.design()
    R.open_worlds(d, tmp / 'worlds')
    meta, arrays = R.load_world('pilot_01')
    frag = R.policy_fragments(arrays, FAMILY, 'Z')
    batches = [[frag[int(i)] for i in ids] for ids in arrays['schedule']]
    try:
        yield dict(d=d, batches=batches, arrays=arrays)
    finally:
        R.DESIGN_SHA = saved


def fresh(env):
    R.set_determinism(torch)
    return R.load_model(FAMILY, env['d'])[0]


def vec(tensors):
    return np.concatenate([t.detach().numpy().ravel() for t in tensors])


def test_the_model_is_not_changed_and_the_first_step_is_the_first_training_step(env):
    model = fresh(env)
    before = R.state_sha(model)
    base = [p.detach().clone() for p in model.parameters()]
    delta, log, bad = E.emulate(torch, model, env['batches'][:1], 1e-4, 96)
    assert bad is None and len(log) == 1 and R.state_sha(model) == before and all(p.grad is None for p in model.parameters()) and not model.training
    trained = fresh(env)
    log_t, bad_t = R.train(torch, trained, env['batches'][:1], 1e-4, 96)
    assert log == log_t                                    # loss, gradient norm and learning rate of step 0
    t = vec(p - b for p, b in zip(trained.parameters(), base))
    e, b0 = vec(delta), vec(base)
    assert np.all(np.abs(vec(trained.parameters()) - (b0 + e)) <= np.spacing(np.abs(b0 + e)))       # the same update, added once
    assert np.all(np.abs(e) < 1.01e-4) and abs(np.median(np.abs(e[e != 0])) - 1e-4) < 1e-6          # the first AdamW step moves a parameter by about lr
    E.apply_displacement(torch, model, delta)
    assert np.all(np.abs(vec(model.parameters()) - vec(trained.parameters())) <= np.spacing(np.abs(b0 + e))) and R.state_sha(model) != before


def test_replay_against_plain_adam_in_float64(env):
    """Gradients at the released weights taken with autograd, clipped, then the textbook Adam recursion in float64."""
    steps, lr, total = 4, 3e-5, 96
    model = fresh(env)
    delta, log, bad = E.emulate(torch, model, env['batches'][:steps], lr, total)
    ref_model = fresh(env)
    ref_model.train()
    params = list(ref_model.parameters())
    m = [np.zeros(p.shape) for p in params]
    v = [np.zeros(p.shape) for p in params]
    d = [np.zeros(p.shape) for p in params]
    for s, seqs in enumerate(env['batches'][:steps]):
        ref_model.zero_grad(set_to_none=True)
        loss = R.batch_loss(torch, ref_model, seqs)
        g = [p.grad.double().numpy() for p in params]
        norm = np.sqrt(sum(float((x * x).sum()) for x in g))
        assert abs(loss - log[s][0]) < 1e-12 and abs(norm - log[s][1]) < 1e-5 * norm
        scale = min(1.0, 1.0 / (norm + 1e-6))
        lr_s = lr * (total - s) / total
        assert abs(lr_s - log[s][2]) < 1e-18
        for k in range(len(params)):
            gk = g[k] * scale
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * gk * gk
            d[k] -= lr_s * (m[k] / (1 - 0.9 ** (s + 1))) / (np.sqrt(v[k] / (1 - 0.999 ** (s + 1))) + 1e-8)
    a, b = np.concatenate([x.ravel() for x in d]), vec(delta).astype(np.float64)
    assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a) and np.abs(a - b).max() < 1e-3 * np.abs(a).max()


def test_emulation_is_close_to_training_when_the_model_hardly_moves(env):
    steps, lr = 3, 1e-5
    model, trained = fresh(env), fresh(env)
    base = [p.detach().clone() for p in model.parameters()]
    delta, log, _ = E.emulate(torch, model, env['batches'][:steps], lr, 96)
    log_t, _ = R.train(torch, trained, env['batches'][:steps], lr, 96)
    c = E.compare_displacements(torch, [p.detach() - b for p, b in zip(trained.parameters(), base)], delta)
    assert log[0] == log_t[0] and c['cosine'] > 0.99 and c['relative_l2_difference'] < 0.1 and c['parameters'] == sum(p.numel() for p in base)
    far = E.compare_displacements(torch, delta, [-x for x in delta])
    assert abs(far['cosine'] + 1) < 1e-12 and abs(far['relative_l2_difference'] - 2) < 1e-12 and far['share_unmoved_in_training_only'] == 0
    zero = E.compare_displacements(torch, [torch.zeros_like(x) for x in delta], delta)
    assert zero['cosine'] is None and zero['share_unmoved_in_training_only'] > 0.9


def test_nonfinite_values_end_the_emulation_as_they_end_a_training(env):
    model = fresh(env)
    delta, log, bad = E.emulate(torch, model, env['batches'][:3], 1e-5, 96, force_nonfinite=True)
    trained = fresh(env)
    log_t, bad_t = R.train(torch, trained, env['batches'][:3], 1e-5, 96, force_nonfinite=True)
    assert bad == bad_t == dict(stage='loss', step=1, value='nan') and len(log) == len(log_t) == 1 and not model.training
