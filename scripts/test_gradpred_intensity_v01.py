"""Tests of the emulation under the conditions of the exposure-intensity study (E1): scripts/gradpred_intensity_inputs_v01.py,
scripts/run_gradpred_intensity_v01.py and scripts/analyze_gradpred_intensity_v01.py.

  - The renumbering puts every condition in the form the frozen core reads (layout, presentations) and, on the frozen
    inputs of all 16 worlds, reproduces the training batches of the control, Z and Z_complement step by step; a wrong mask
    is refused.
  - On a small network (torch, CPU), the core called with the renumbered inputs of A1 and D gives the same forecasts as a
    replay written out here from the core's own primitives on the training batches of the condition (exposure in round 1
    only for A1; the diluted schedule for D).
  - Job lists, the step-0 reference and the reading rule.
  - The scoring path of the analysis: emulated forecasts equal to the trained ones give r_tau = 1 and d_lambda = 0 in every
    condition, and the measured values equal the RESULT.json of the intensity study.
Run from the project root: python3 -m pytest -q scripts/test_gradpred_intensity_v01.py
"""
from pathlib import Path
import json, sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gradpred_intensity_inputs_v01 as GI

INPUTS = ROOT / 'data/controlled/intensity_wiki_v01'
WORLDS = tuple(f'world_{i:02d}' for i in range(1, 17))
CONDITIONS = ('B', 'LP', 'LM', 'A1', 'A9', 'D', 'D1')


def load(world, input_set, policy):
    d = INPUTS / world / input_set / policy
    with np.load(d / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    s = json.loads((d / 'schedule.json').read_text())
    return frag, [list(map(int, b['fragment_ids'])) for b in s['batches']], [int(b['round']) for b in s['batches']], \
        np.asarray(s['probe_slot_exposed'], dtype=np.int8)


# ---------------------------------------------------------------- renumbering

def synthetic(n, steps, seed=0):
    rng = np.random.default_rng(seed)
    frag = rng.normal(size=(n, 144)).astype(np.float32)
    per = steps // 3
    batches, rounds = [], []
    for r in range(3):
        perm = rng.permutation(n).tolist()
        for k in range(per):
            batches.append(perm[8 * k:8 * k + 8])
            rounds.append(r)
    return frag, batches, rounds


@pytest.mark.parametrize('condition,n,steps,first,count', [('B', 256, 96, 192, 3), ('LP', 256, 96, 192, 3), ('A1', 256, 96, 256, 1),
                                                           ('D', 1024, 384, 960, 3), ('D1', 1024, 384, 1024, 1)])
def test_layouts(condition, n, steps, first, count):
    frag, batches, rounds = synthetic(n, steps)
    ren = GI.renumber(condition, frag, batches, rounds)
    assert ren['first_probe'] == first and ren['rounds'] == count and ren['frag'].shape[0] == first + 64
    assert np.array_equal(ren['frag'][first:], frag[192:256])           # the probe slots hold the control's slots
    if condition in ('A1', 'D1'):
        assert np.array_equal(ren['frag'][first - 64:first], frag[192:256])   # the copies hold the same content
        assert all(f < first for ids, r in zip(ren['batches'], rounds) if r != 1 for f in ids)
    GI.verify_control(ren, frag, batches)


def test_wrong_steps_or_size_are_refused():
    frag, batches, rounds = synthetic(256, 96)
    with pytest.raises(GI.InputError):
        GI.renumber('D', frag, batches, rounds)
    with pytest.raises(GI.InputError):
        GI.renumber('A9', frag, batches, rounds)


@pytest.mark.skipif(not INPUTS.is_dir(), reason='frozen intensity inputs not present')
def test_renumbering_reproduces_every_training_batch():
    import run_gradpred_wiki_v01 as R
    for world in WORLDS:
        W = R.world_inputs(world)
        for c in CONDITIONS:
            fc, bc, rc, _ = load(world, GI.CONTROL_SET[c], 'C')
            ren = GI.renumber(c, fc, bc, rc)
            assert GI.verify_control(ren, fc, bc) == GI.STEPS[GI.CONTROL_SET[c]]
            for pol in ('Z', 'Z_complement'):
                fp, bp, _, mask = load(world, GI.OWN_SET[c], pol)
                assert np.array_equal(mask, W['masks'][pol])
                assert GI.verify_policy(ren, W['true_frag'], mask, fp, bp) == GI.STEPS[GI.OWN_SET[c]]
            bad = W['masks']['Z'].copy()
            bad[np.flatnonzero(bad)[0]] = 0
            fp, bp, _, _ = load(world, GI.OWN_SET[c], 'Z')
            with pytest.raises(GI.InputError):
                GI.verify_policy(ren, W['true_frag'], bad, fp, bp)


# ---------------------------------------------------------------- the core on renumbered inputs (torch)

def reference_replay(T, G, lr, rows_by_step, contexts):
    """The replay of the core, written out: the gradient of each training batch at the base parameters, clipped, AdamW
    moments and displacement as gradpred_core_v01._replay_step, then the median forecasts of the displaced model."""
    torch = T.torch
    adapter = T.base_model(1.0)
    params = [p for p in adapter.parameters() if p.requires_grad]
    theta0 = [p.detach().clone() for p in params]
    state = {key: [torch.zeros_like(p) for p in params] for key in ('m', 'v', 'd')}
    steps = len(rows_by_step)
    for t, rows in enumerate(rows_by_step):
        x = torch.tensor(rows)
        _, g = G._grads(torch, adapter, params, x[:, :T.C], x[:, T.C:])
        norm = G._norm(torch, g)
        G._replay_step(state, g, min(1.0, G.MAX_NORM / (norm + 1e-6)), lr * (steps - t) / steps, t)
    with torch.no_grad():
        for p, p0, dd in zip(params, theta0, state['d']):
            p.copy_(p0 + dd)
    return adapter.predict_median(contexts).reshape(3, T.UNITS, T.H)


@pytest.mark.parametrize('condition', ['A1', 'D'])
def test_core_on_renumbered_inputs_equals_the_written_out_replay(condition):
    T = pytest.importorskip('test_gradpred_v01')
    import gradpred_core_v01 as G
    import gradpred_core_v01a as GA
    world, masks = T.toy_world(), T.toy_masks()
    mask = masks['Z']
    rng = np.random.default_rng(3)
    if condition == 'D':
        extra = T.random_walks(rng, 768, T.C + T.H)
        frag_c = np.concatenate([world['frag_c'], extra])
        batches, rounds = [], []
        for r in range(3):
            perm = rng.permutation(1024).tolist()
            batches += [perm[k:k + 8] for k in range(0, 1024, 8)]
            rounds += [r] * 128
    else:
        frag_c, batches = world['frag_c'], world['batches']
        rounds = [t // 32 for t in range(96)]
    ren = GI.renumber(condition, frag_c, batches, rounds)
    lr = 2e-6
    arrays, info = GA.emulate_world_direct(T.base_model(1.0), lr, ren['frag'], ren['batches'], world['true_frag'], dict(Z=mask),
                                           world['contexts'], first_probe=ren['first_probe'], rounds=ren['rounds'])
    # training batches of Z as the intensity input sets define them
    rows = []
    for ids, r in zip(batches, rounds):
        x = frag_c[ids].copy()
        for k, f in enumerate(ids):
            if 192 <= f < 256 and mask[f - 192] and (condition == 'D' or r == 1):
                x[k] = world['true_frag'][f - 192]
        rows.append(x)
    ref = reference_replay(T, G, lr, rows, world['contexts'])
    assert info['steps'] == len(batches) and np.allclose(arrays['Z'], ref, rtol=0, atol=1e-6)
    control = reference_replay(T, G, lr, [frag_c[ids] for ids in batches], world['contexts'])
    assert np.allclose(arrays['C'], control, rtol=0, atol=1e-6)


# ---------------------------------------------------------------- runner and analysis

def test_job_lists_and_step0_reference():
    import run_gradpred_intensity_v01 as RI
    d = RI.design()
    ref = RI.step0_reference()
    for session, (family, worlds) in RI.SESSIONS.items():
        jobs = RI.job_list(session, d)
        emu = [j for j in jobs if j['kind'] == 'emulate']
        assert [j['kind'] for j in jobs[:len(jobs) - len(emu)]] == ([] if family == 'chronos2' else ['gate'])
        assert [(j['world'], j['condition']) for j in emu] == [(w, c) for w in worlds for c in RI.CONDITIONS]
        for j in emu:
            assert j['lr'] == d['learning_rates'][j['condition']][family] and j['steps'] == d['conditions'][j['condition']]['steps']
            key = j['condition'] if j['condition'] in ('LP', 'LM') else GI.CONTROL_SET[j['condition']]
            assert ref['values'][family][j['world']][key]['steps'] == GI.STEPS[GI.CONTROL_SET[j['condition']]]


@pytest.mark.parametrize('r_tau,d_lambda,expected', [(1.0, 0.0, 'accurate'), (1.25, 0.05, 'accurate'), (0.79, 0.0, 'intermediate'),
                                                     (1.3, 0.06, 'intermediate'), (1.51, 0.0, 'inaccurate'), (1.0, 0.101, 'inaccurate'),
                                                     (0.66, 0.0, 'inaccurate'), (None, 0.0, 'undefined')])
def test_reading_rule(r_tau, d_lambda, expected):
    import analyze_gradpred_intensity_v01 as AG
    assert AG.reading(dict(r_tau=dict(point=r_tau), d_lambda=dict(point=d_lambda))) == expected


@pytest.mark.skipif(not (ROOT / 'evidence/intensity_wiki_v01/sessions').is_dir(), reason='verified intensity sessions not present')
@pytest.mark.parametrize('family', ['timesfm25'])
def test_scoring_path_with_emulations_equal_to_the_trained_models(family):
    import analyze_gradpred_intensity_v01 as AG
    AI, MA, M = AG.AI, AG.MA, AG.M
    first, second, d_int = AI.verify_frozen()
    records = AI.session_records(family, second)
    _, preds_m = AI.load_family(d_int, records)
    emu = {}
    for w in WORLDS:
        for c in CONDITIONS:
            owner = c if c in AG.OWN_CONTROL else AG.SAME_CONTROL[c]
            arrays = dict(F=preds_m[f'F_{family}_{w}'], C=preds_m[f'train_{family}_{w}_{owner}_C'],
                          **{p: preds_m[f'train_{family}_{w}_{c}_{p}'] for p in AG.POLICIES})
            emu[family, w, c] = dict(arrays=arrays)
    preds_e, checks = AG.emulated_models(family, emu)
    assert checks['base_forecast_max_rel'] == 0 and all(v == 0 for v in checks['control_max_rel'].values())
    W = {w: MA.world_inputs(w, M.design()) for w in WORLDS}
    measured, emulated = AG.scored(family, preds_m, d_int, W), AG.scored(family, preds_e, d_int, W)
    stored = json.loads((ROOT / f'evidence/intensity_wiki_v01/analysis/{family}/RESULT.json').read_text())
    index = MA.bootstrap_index()['all16']
    for c in CONDITIONS:
        cmp = AG.paired(measured, emulated, c, 'overall', index)
        assert cmp['r_tau']['point'] == pytest.approx(1.0, abs=1e-12) and cmp['d_lambda']['point'] == pytest.approx(0.0, abs=1e-12)
        assert AG.reading(cmp) == 'accurate'
        ref = stored['pooled'][MA.PRIMARY][c]['overall']['quantities']['lambda_X']
        assert cmp['measured']['lambda_X']['point'] == pytest.approx(ref['point'], rel=1e-9)
        assert cmp['measured']['lambda_X']['interval'] == pytest.approx(ref['interval'], rel=1e-9)
