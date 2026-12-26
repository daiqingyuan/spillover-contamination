"""Tests of the training job of the from-scratch pretraining control (draft)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
torch = pytest.importorskip('torch')
pytest.importorskip('chronos')
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S

MICRO = dict(S.TINY, d_model=32, d_ff=64, d_kv=8, num_layers=1, num_decoder_layers=1, num_heads=2)
NEED = D.NEED


def toy_corpus(n=40, seed=0):
    rng = np.random.default_rng(seed)
    series = []
    for _ in range(n):
        L = int(rng.integers(NEED, NEED + 150))
        t = np.arange(L)
        series.append((5 + np.sin(2 * np.pi * t / rng.choice([7, 12, 24])) + 0.1 * rng.normal(size=L)).astype(np.float32))
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in series])])
    return dict(values=np.concatenate(series), offsets=offsets, weights=np.full(n, 1 / n), digest='toy')


def toy_world(seed=3, n=8):
    rng = np.random.default_rng(seed)
    t = np.arange(NEED)
    exposed = np.stack([20 + 3 * np.sin(2 * np.pi * t / 7 + k) + 0.2 * rng.normal(size=NEED) for k in range(n)]).astype(np.float32)
    sham = np.stack([10 + np.cos(2 * np.pi * t / 5 + k) for k in range(n)]).astype(np.float32)
    sham2 = (sham + rng.normal(size=sham.shape)).astype(np.float32)
    mask = np.array([1, 0, 0, 0, 0, 1, 0, 0])
    contexts = np.stack([exposed[:, :S.CONTEXT]] * 3)
    targets = np.stack([exposed[:, S.CONTEXT:].astype(np.float64)] * 3)
    return dict(world='toy', training_seed=77, mask=mask, exposed=exposed, sham=sham, sham2=sham2, contexts=contexts, targets=targets,
                scale=np.ones(n), evaluation_sha256='toy', partner='toy2')


KW = dict(repeats=2, steps=14, batch=8, arch=MICRO, lr=1e-3, warmup=2)


def test_train_job_equals_the_reference_training_bit_for_bit():
    corpus, world = toy_corpus(), toy_world()
    sd = J.seeds(world['training_seed'], 2)
    plan = S.slot_plan(sd['plan'], 14, 8, np.diff(corpus['offsets']), n_items=8, repeats=2, weights=corpus['weights'])
    material = S.arm_material('Q', world['exposed'], world['sham'], world['sham2'], world['mask'])
    view = D.SeriesView(corpus['values'], corpus['offsets'])
    S.deterministic(torch)
    ref = S.make_model(sd['init'], MICRO)
    ref_losses = S.train(ref, plan, view, material, lr=1e-3, warmup=2, seed=sd['dropout'])
    new = S.make_model(sd['init'], MICRO)
    losses, digests = J.train_job(new, plan, corpus, material, lr=1e-3, warmup=2, seed=sd['dropout'])
    assert S.state_sha(new) == S.state_sha(ref) and np.array_equal(losses, np.asarray(ref_losses, dtype=np.float32))
    assert [bytes(d).hex() for d in digests] == S.batch_digests(plan, view, material)
    record, arrays = J.run_job(world, corpus, arm='Q', **KW)
    assert record['final_state_sha256'] == S.state_sha(ref) and arrays['forecasts'].shape == (3, 8, S.HORIZON)


def test_arms_share_everything_but_the_exposed_items():
    corpus, world = toy_corpus(), toy_world()
    c, ca = J.run_job(world, corpus, arm='C', **KW)
    q, qa = J.run_job(world, corpus, arm='Q', control_digests=ca['digests'], **KW)
    c2, c2a = J.run_job(world, corpus, arm='C2', control_digests=ca['digests'], **KW)
    again, aa = J.run_job(world, corpus, arm='C', control_digests=ca['digests'], **KW)
    assert again == dict(c, equal_to_control_outside_exposed_steps=True, steps_differing_from_control=0) and np.array_equal(aa['forecasts'], ca['forecasts'])
    assert c['initial_state_sha256'] == q['initial_state_sha256'] == c2['initial_state_sha256'] and c['plan_sha256'] == q['plan_sha256']
    assert len({c['final_state_sha256'], q['final_state_sha256'], c2['final_state_sha256']}) == 3
    assert q['steps_differing_from_control'] == q['exposed_steps'] == c2['steps_differing_from_control'] and 1 <= q['exposed_steps'] <= 4
    same_as_sham = dict(world, exposed=world['sham'].copy(), sham2=world['sham'].copy())           # zero exposure replays the control
    with pytest.raises(RuntimeError):
        J.run_job(same_as_sham, corpus, arm='Q', control_digests=ca['digests'], **KW)              # refused: equals the control at an exposed step
    replay, ra = J.run_job(same_as_sham, corpus, arm='Q', **KW)
    assert replay['final_state_sha256'] == c['final_state_sha256'] and np.array_equal(ra['forecasts'], ca['forecasts'])
    other, _ = J.run_job(world, corpus, arm='C', **dict(KW, repeats=3))
    assert other['plan_sha256'] != c['plan_sha256'] and other['initial_state_sha256'] == c['initial_state_sha256']
    with pytest.raises(RuntimeError):
        J.run_job(world, corpus, arm='Q', control_digests=np.roll(ca['digests'], 1, axis=0), **KW)  # a control of another plan


def test_non_finite_input_stops_the_job():
    corpus, world = toy_corpus(), toy_world()
    bad = dict(corpus, values=corpus['values'].copy())
    bad['values'][:] = np.inf
    with pytest.raises((FloatingPointError, RuntimeError)):
        J.run_job(world, bad, arm='C', **KW)


def test_seeds_are_fixed_and_separate():
    a, b = J.seeds(1588351718, 10), J.seeds(1588351718, 100)
    assert a == J.seeds(1588351718, 10) and a['init'] == b['init'] and a['dropout'] == b['dropout'] and a['plan'] != b['plan']
    assert len({a['plan'], a['init'], a['dropout']}) == 3 and J.seeds(1, 10) != a
