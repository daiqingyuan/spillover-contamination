"""Tests of the runner of the diagnostic E1b (scripts/run_gradpred_trainmode_v01.py) without a GPU: the design and its pins, the
job lists, the input checks of a session (the frozen inputs of the intensity study), and the step-0 alignment on the toy network
with dropout of the core's tests (training mode with the seeded generators gives the loss of the training run; evaluation mode
does not).
Run from the project root: python3 -m pytest -q scripts/test_run_gradpred_trainmode_v01.py"""
from pathlib import Path
import json, sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_trainmode_v01 as T
import test_gradpred_core_v01b as TB

torch = TB.torch


def test_design_and_job_lists():
    d = T.design()
    assert d['families'] == ['chronos2'] and tuple(d['conditions']) == ('B', 'LM') and d['learning_rates'] == dict(B=dict(chronos2=1e-06), LM=dict(chronos2=1e-07))
    for session, worlds in T.SESSIONS.items():
        jobs = T.job_list(session, d)
        assert len(jobs) == 17 and jobs[0] == dict(id=f'repro_chronos2_{worlds[0]}_B', kind='reproduce', mode='eval', family='chronos2', world=worlds[0],
                                                   condition='B', control_input_set='B', input_set='B', steps=96, lr=1e-06)
        assert [(j['world'], j['condition'], j['mode']) for j in jobs[1:]] == [(w, c, 'train') for w in worlds for c in ('B', 'LM')]
    assert sorted(T.SESSIONS['chronos2_tm_a'] + T.SESSIONS['chronos2_tm_b']) == list(T.WORLDS)


def test_a_changed_pin_is_refused(tmp_path, monkeypatch):
    d = json.loads(T.DESIGN.read_text())
    d['base']['e1_result']['sha256'] = '0' * 64
    path = tmp_path / 'design.json'
    path.write_text(json.dumps(d))
    monkeypatch.setattr(T, 'DESIGN', path)
    monkeypatch.setattr(T, 'DESIGN_SHA', T.file_sha(path))          # as if this copy were the frozen design
    with pytest.raises(RuntimeError, match='pinned by the design changed: e1_result'):
        T.design()


def test_input_checks_of_a_session():
    out = T.check_inputs('chronos2_tm_b')
    assert len(out) == 17 and all(v['steps'] == 96 and v['steps_checked'] == dict(Z=96, Z_complement=96) for v in out.values())
    assert out['repro_chronos2_world_09_B']['renumbered_batches_sha256'] == out['emutrain_chronos2_world_09_B']['renumbered_batches_sha256']
    assert out['emutrain_chronos2_world_09_B']['renumbered_batches_sha256'] == out['emutrain_chronos2_world_09_LM']['renumbered_batches_sha256']


def test_step0_alignment_on_the_toy_with_dropout():
    import gradpred_core_v01 as G
    world = TB.T.toy_world()
    _, logged = TB.training_states(world, np.zeros(TB.UNITS, dtype=np.int8))
    ref = dict(job='toy_control', loss=logged, grad_norm=1.0)
    adapter = TB.DropToy()
    out = T.step0(adapter, G, torch, world['frag_c'], world['batches'][0], TB.SEED, ref, 1e-6)
    assert out['aligned'] is True and out['loss_train'] == logged and out['loss_eval'] != logged and not adapter.module.training
    other = T.step0(TB.DropToy(), G, torch, world['frag_c'], world['batches'][0], TB.SEED + 1, ref, 1e-6)
    assert other['aligned'] is False                                # other masks, other loss
