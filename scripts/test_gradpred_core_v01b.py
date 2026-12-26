"""Tests of the training-mode emulation core of the diagnostic E1b (scripts/gradpred_core_v01b.py) on the toy network of the
frozen core's tests, on the CPU: the function is the frozen function with its listed replacements only; without dropout it
returns the frozen results bit for bit; with dropout every batch of a step draws the masks that a training run with the same
seed draws at that step, in every replay pass.
Run from the project root: python3 -m pytest -q scripts/test_gradpred_core_v01b.py"""
from pathlib import Path
import inspect, sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gradpred_core_v01a as GA
import gradpred_core_v01b as GB
import test_gradpred_v01 as T

torch = T.torch
UNITS, H, FIRST, C = T.UNITS, T.H, T.FIRST, T.C
SEED, LR = 1234, 2e-6


class DropToy(T.Toy):
    """The toy network with a dropout layer after its first hidden layer, starting from the fitted parameters of the toy;
    the generator state at every forward pass in training mode is recorded."""
    def __init__(self, p=0.1):
        super().__init__(1.0)
        base = T.base_model(1.0)
        self.module = torch.nn.Sequential(torch.nn.Linear(C, 96), torch.nn.Tanh(), torch.nn.Dropout(p), torch.nn.Linear(96, 96), torch.nn.Tanh(),
                                          torch.nn.Linear(96, len(T.LEVELS) * H)).to(torch.float64)
        with torch.no_grad():
            for a, b in zip(self.module.parameters(), base.parameters()):
                a.copy_(b)
        self.module.eval()
        self.states = []
        self.module.register_forward_pre_hook(lambda m, args: self.states.append(torch.get_rng_state().clone()) if m.training else None)


def emulate(adapter, world, masks, **kw):
    return GB.emulate_world_direct_train(adapter, LR, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'], SEED, **kw)


def test_the_function_is_the_frozen_function_with_the_listed_replacements():
    source = inspect.getsource(GA.emulate_world_direct)
    for old, new in GB.REPLACEMENTS:
        assert source.count(old) == 1
        source = source.replace(old, new)
    assert source == inspect.getsource(GB.emulate_world_direct_train)
    assert GB.COMPOSITION is False and len(GB.REPLACEMENTS) == 9


def test_without_dropout_the_frozen_results_bit_for_bit():
    world, masks = T.toy_world(), T.toy_masks()
    a0, i0 = GA.emulate_world_direct(T.base_model(1.0), LR, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'])
    a1, i1 = emulate(T.base_model(1.0), world, masks)
    assert set(a0) == set(a1) and all(np.array_equal(a0[k], a1[k]) for k in a0)
    for z in i0['policies']:
        assert i0['policies'][z]['displacement_norm'] == i1['policies'][z]['displacement_norm']
        assert [s['loss'] for s in i0['policies'][z]['steps']] == [s['loss'] for s in i1['policies'][z]['steps']]
    assert i1['mode'] == 'direct_train_mode' and i1['seed'] == SEED and i1['dropout_rates'] == [] and i1['rng_consumption_equal'] is True
    assert i1['composition'] is None and i0['composition'] is not None and i1['backward_calls']['batch'] == i0['backward_calls']['batch']


def training_states(world, mask, p=0.1):
    """A training run of the policy with the project's loop, seeded as the training jobs are; the generator state at the
    forward pass of every step and the loss of step 0."""
    import tpami_model_adapters_v01 as A
    frag = world['frag_c'].copy()
    for i in np.flatnonzero(mask):
        frag[FIRST + i] = world['true_frag'][i]
    ft, adapter = torch.tensor(frag), DropToy(p)
    torch.manual_seed(SEED)
    log = A.train_steps(adapter, [(ft[ids, :C], ft[ids, C:]) for ids in world['batches']], LR, len(world['batches']))
    return adapter.states, log[0][0]


def test_with_dropout_every_batch_of_a_step_draws_the_masks_of_the_training_step():
    world, masks = T.toy_world(), T.toy_masks()
    adapter = DropToy()
    arrays, info = emulate(adapter, world, masks)
    assert info['dropout_rates'] == [0.1] and info['rng_consumption_equal'] is True and not adapter.module.training
    names = ['C'] + list(masks)
    groups = [len({tuple(i for i in (f - FIRST for f in ids if f >= FIRST) if z != 'C' and masks[z][i]) for z in names}) for ids in world['batches']]
    assert len(adapter.states) == sum(groups)                     # one forward in training mode per group and step
    k, per_step = 0, []
    for n in groups:
        block = adapter.states[k:k + n]
        assert all(torch.equal(s, block[0]) for s in block)       # the same masks for every batch of the step
        per_step.append(block[0]); k += n
    assert len({bytes(s.numpy()) for s in per_step}) == len(world['batches'])   # different masks at different steps
    for z in ('C', 'Z'):                                           # and those of the training run of the policy, step by step
        states, _ = training_states(world, np.zeros(UNITS, dtype=np.int8) if z == 'C' else masks['Z'])
        assert len(states) == len(per_step) and all(torch.equal(a, b) for a, b in zip(states, per_step))


def test_dropout_changes_the_replay_and_passes_do_not():
    world, masks = T.toy_world(), dict(Z=T.toy_masks()['Z'], Z_complement=T.toy_masks()['Z_complement'])
    a_eval, i_eval = GA.emulate_world_direct(DropToy(), LR, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'])
    a1, i1 = emulate(DropToy(), world, masks)
    assert not np.array_equal(a1['Z'], a_eval['Z']) and np.array_equal(a1['F'], a_eval['F'])      # forecasts of F in evaluation mode
    one = sum(p.numel() for p in DropToy().parameters()) * 8
    a2, i2 = emulate(DropToy(), world, masks, state_bytes=3 * one)
    assert len(i2['replay_passes']) == 3 and all(np.array_equal(a1[k], a2[k]) for k in a1)
    for z in i1['policies']:
        assert i1['policies'][z]['displacement_norm'] == i2['policies'][z]['displacement_norm']


def test_the_loss_of_step_0_is_that_of_the_training_run():
    world, masks = T.toy_world(), T.toy_masks()
    _, logged = training_states(world, np.zeros(UNITS, dtype=np.int8))
    _, info = emulate(DropToy(), world, masks)
    assert info['control_steps'][0]['loss'] == logged
    _, info_eval = GA.emulate_world_direct(DropToy(), LR, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'])
    assert info_eval['control_steps'][0]['loss'] != logged
