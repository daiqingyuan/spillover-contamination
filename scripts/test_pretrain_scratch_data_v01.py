"""Tests of the data module of the from-scratch pretraining control (draft): corpus, batch assembly, world material, pilot rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S

pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq

NEED = D.NEED


def write(path, column, series):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({'id': [str(i) for i in range(len(series))], column: [list(map(float, s)) for s in series]}), path)


def toy_corpus(tmp_path):
    rng = np.random.default_rng(0)
    good = [rng.normal(size=n) for n in (NEED, NEED + 7, 300)]
    short, holed, huge = rng.normal(size=NEED - 1), rng.normal(size=200), rng.normal(size=200)
    holed[17] = np.nan
    huge[3] = 1e39                                        # finite as float64, infinite as float32
    write(tmp_path / 'a/train-0.parquet', 'target', [good[0], short, good[1]])
    write(tmp_path / 'b/train-0.parquet', 'load', [holed, huge, good[2]])
    syn = [rng.normal(size=NEED + 1) for _ in range(4)]
    write(tmp_path / 's/train-0.parquet', 'target', syn)
    f = lambda p: dict(path=p, bytes=(tmp_path / p).stat().st_size, sha256=D.file_sha(tmp_path / p))
    plan = dict(shares=dict(real=0.9, synthetic=0.1),
                real=[dict(config='a', columns=['target'], files=[f('a/train-0.parquet')]), dict(config='b', columns=['load'], files=[f('b/train-0.parquet')])],
                synthetic=dict(config='s', columns=['target'], files=[f('s/train-0.parquet')]))
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    return plan, good, syn


def test_corpus_keeps_usable_series_in_plan_order_with_weights_and_digest(tmp_path):
    plan, good, syn = toy_corpus(tmp_path)
    c = D.load_corpus(tmp_path / 'plan.json', tmp_path)
    view = D.SeriesView(c['values'], c['offsets'])
    assert len(view) == 7 and (c['real'], c['synthetic']) == (3, 4)
    for got, want in zip([view[i] for i in range(7)], good + syn):
        assert got.dtype == np.float32 and np.array_equal(got, np.asarray(want, dtype=np.float32))
    assert c['counts'] == dict(a=dict(kind='real', series=3, usable=2), b=dict(kind='real', series=3, usable=1), s=dict(kind='synthetic', series=4, usable=4))
    assert np.allclose(c['weights'], [0.3, 0.3, 0.3, 0.025, 0.025, 0.025, 0.025]) and np.isclose(c['weights'].sum(), 1.0)
    d = D.corpus_digest(tmp_path / 'plan.json', tmp_path)
    assert d == dict(digest=c['digest'], real=3, synthetic=4, values=len(c['values']))
    write(tmp_path / 's/train-0.parquet', 'target', syn[:3] + [syn[3] + 1e-3])            # one value of one series changes
    assert D.corpus_digest(tmp_path / 'plan.json', tmp_path)['digest'] != c['digest']
    with pytest.raises(RuntimeError):
        D.load_corpus(tmp_path / 'plan.json', tmp_path)                                   # the file no longer matches the plan


def test_fast_batches_equal_the_reference_assembly(tmp_path):
    plan_json, good, syn = toy_corpus(tmp_path)
    c = D.load_corpus(tmp_path / 'plan.json', tmp_path)
    view = D.SeriesView(c['values'], c['offsets'])
    plan = S.slot_plan(5, steps=40, batch=6, base_lengths=np.diff(c['offsets']), n_items=8, repeats=3, weights=c['weights'])
    rng = np.random.default_rng(1)
    material = rng.normal(size=(8, NEED)).astype(np.float32)
    by = S.exposure_by_step(plan)
    reference = S.batch_digests(plan, view, material)
    for s in range(plan['steps']):
        ctx, tgt = D.fast_batch(s, plan, c['values'], c['offsets'], material, by)
        ref_ctx, ref_tgt = S.batch_at(s, plan, view, material, by)
        assert np.array_equal(ctx, ref_ctx) and np.array_equal(tgt, ref_tgt) and ctx.dtype == np.float32
        assert D.step_digest(ctx, tgt) == reference[s]
    bad = dict(plan, base=plan['base'].copy())
    bad['base'][0, 0] = (0, len(view[0]) - NEED + 1)                                      # one position past the last window
    with pytest.raises(RuntimeError):
        D.fast_batch(0, bad, c['values'], c['offsets'], material, by)
    synthetic_share = np.isin(plan['base'][:, :, 0], np.arange(3, 7)).mean()
    assert 0.0 < synthetic_share < 0.35                                                    # 10% expected over 240 slots


@pytest.mark.parametrize('world', ['world_01', 'world_02', 'world_09', 'world_16'])
def test_world_material_from_the_main_grid_files(world):
    w = D.world_material(world)
    assert w['exposed'].shape == w['sham'].shape == w['sham2'].shape == (64, NEED) and w['mask'].sum() == 16
    assert w['partner'] == D.PARTNER[world] and np.array_equal(w['sham2'], D.load_world(D.PARTNER[world])['sham'])
    assert np.array_equal(w['exposed'][:, :S.CONTEXT], w['contexts'][0]) and np.allclose(w['exposed'][:, S.CONTEXT:], w['targets'][0])
    q = S.arm_material('Q', w['exposed'], w['sham'], w['sham2'], w['mask'])
    c2 = S.arm_material('C2', w['exposed'], w['sham'], w['sham2'], w['mask'])
    changed = lambda a: np.flatnonzero((a != w['sham']).any(axis=1))
    assert np.array_equal(changed(q), np.flatnonzero(w['mask'])) and np.array_equal(changed(c2), np.flatnonzero(w['mask']))
    losses = D.unit_losses(np.stack([S.seasonal_naive(w['contexts'][t]) for t in range(3)]), w)
    assert losses.shape == (3, 64) and np.isfinite(losses).all() and (losses >= 0).all()


def test_partner_worlds_are_fixed_and_never_the_world_itself():
    assert all(D.PARTNER[w] != w and D.PARTNER[w] in D.PARTNER for w in D.PARTNER) and len(D.PARTNER) == 10
    assert D.PARTNER['world_16'] == 'world_09' and D.PARTNER['world_01'] == 'world_02'
    assert sorted(D.PARTNER[w] for w in D.CONFIRMATORY_WORLDS) == list(D.CONFIRMATORY_WORLDS)


def pilot_worlds(effect, placebo, noise, model=0.8, naive=1.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        mask = np.zeros(64, dtype=int)
        mask[rng.permutation(64)[:16]] = 1
        c = np.full(64, model) + rng.normal(0, 0.01, 64)
        q = c + mask * (effect + rng.normal(0, noise, 64))
        c2 = c + mask * (placebo + rng.normal(0, noise, 64))
        out.append(dict(mask=mask, C=c, Q=q, C2=c2, naive=np.full(64, naive)))
    return out


def test_pilot_rule_conditions():
    ok = D.pilot_choice(pilot_worlds(-0.20, 0.0, 0.01))
    assert ok['passes'] and all(ok['conditions'].values()) and ok['tau_interval'][1] < 0 and ok == D.pilot_choice(pilot_worlds(-0.20, 0.0, 0.01))
    weak = D.pilot_choice(pilot_worlds(-0.02, 0.0, 0.03))                                  # visible, but not ten times the placebo spread
    assert weak['conditions']['exposure'] and not weak['conditions']['strength'] and not weak['passes']
    none = D.pilot_choice(pilot_worlds(0.0, 0.0, 0.03))
    assert not none['conditions']['exposure'] and not none['passes']
    sham = D.pilot_choice(pilot_worlds(-0.20, -0.25, 0.01))                                # changing sham content does as much
    assert sham['conditions']['exposure'] and not sham['conditions']['placebo'] and not sham['passes']
    poor = D.pilot_choice(pilot_worlds(-0.20, 0.0, 0.01, model=1.2))                       # the control model is worse than seasonal naive
    assert not poor['conditions']['competent'] and not poor['passes']
    near = pilot_worlds(-0.20, 0.0, 0.01)                                                 # one world a little worse than seasonal naive, both together better
    near[1] = dict(near[1], naive=np.full(64, 0.78))
    near = D.pilot_choice(near)
    assert near['conditions']['competent'] and near['competent_worlds'] == [True, True] and near['control_means'][1] > near['naive_means'][1] and near['passes']
    even = D.pilot_choice(pilot_worlds(-0.20, 0.0, 0.01, model=1.05))                     # within the margin in each world, but not better together
    assert even['competent_worlds'] == [True, True] and not even['conditions']['competent'] and not even['passes']
    split = pilot_worlds(-0.60, 0.0, 0.01)                                               # one world carries the pooled effect, the other goes the other way
    exposed = np.asarray(split[1]['mask']) == 1
    split[1]['Q'] = np.where(exposed, np.asarray(split[1]['C']) + 0.05, split[1]['C'])
    split = D.pilot_choice(split)
    assert split['conditions']['exposure'] and not split['conditions']['consistent'] and not split['passes'] and split['world_effects'][0] < 0 < split['world_effects'][1]
    assert list(ok['conditions']) == ['competent', 'exposure', 'consistent', 'placebo', 'strength'] and all(e < 0 for e in ok['world_effects'])
    worse = D.pilot_choice(pilot_worlds(+0.20, 0.0, 0.01))
    assert not worse['conditions']['exposure'] and not worse['passes']
    with pytest.raises(RuntimeError):
        D.pilot_choice([dict(pilot_worlds(-0.2, 0, 0.01)[0], mask=np.ones(64, dtype=int))])


def brute_runs(values, offsets, cap=255):
    out = np.zeros(len(values), dtype=np.uint8)
    for a, b in zip(offsets[:-1], offsets[1:]):
        for p in range(a, b):
            q = p
            while q + 1 < b and values[q + 1] == values[p]:
                q += 1
            out[p] = min(q - p + 1, cap)
    return out


@pytest.mark.parametrize('chunk', [1, 3, 7, 64, 1 << 22])
def test_constant_runs_equal_a_direct_count_for_any_block_size(chunk):
    rng = np.random.default_rng(4)
    series = [rng.integers(0, 2, size=n).astype(np.float32) for n in (1, 5, 40, 17)] + [np.zeros(300, dtype=np.float32), np.array([2, 2, 2, 3], dtype=np.float32)]
    values = np.concatenate(series)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in series])])
    assert np.array_equal(D.constant_runs(values, offsets, chunk=chunk), brute_runs(values, offsets))
    assert D.constant_runs(values, offsets, chunk=chunk)[offsets[4]] == 255 and D.constant_runs(values, offsets, cap=9, chunk=chunk).max() == 9


def test_plan_draws_constant_contexts_again():
    rng = np.random.default_rng(5)
    flat = np.concatenate([np.zeros(NEED + 60), rng.normal(size=40)]).astype(np.float32)       # most windows start on a constant context
    series = [flat, rng.normal(size=NEED + 30).astype(np.float32), rng.normal(size=NEED + 5).astype(np.float32)]
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in series])])
    corpus = dict(values=np.concatenate(series), offsets=offsets)
    corpus['runs'] = D.constant_runs(corpus['values'], offsets)
    ok = D.eligible_windows(corpus)
    lengths = np.diff(offsets)
    free = S.slot_plan(9, 30, 8, lengths, n_items=4, repeats=2)
    plan = S.slot_plan(9, 30, 8, lengths, n_items=4, repeats=2, eligible=ok)
    assert not ok(free['base'][..., 0].ravel(), free['base'][..., 1].ravel()).all()            # the free plan holds constant contexts
    assert ok(plan['base'][..., 0].ravel(), plan['base'][..., 1].ravel()).all()
    kept = ok(free['base'][..., 0], free['base'][..., 1])
    assert np.array_equal(plan['base'][kept], free['base'][kept])                              # eligible draws keep their window
    view = D.SeriesView(corpus['values'], offsets)
    for s in range(30):
        ctx, _ = S.batch_at(s, dict(plan, exposure=np.zeros((0, 3), dtype=np.int64)), view, np.zeros((4, NEED), dtype=np.float32))
        assert (ctx.max(axis=1) > ctx.min(axis=1)).all()
    assert all(np.array_equal(plan[k], S.slot_plan(9, 30, 8, lengths, n_items=4, repeats=2, eligible=ok)[k]) for k in ('base', 'exposure'))
    varied = [rng.normal(size=NEED + 9).astype(np.float32) for _ in range(3)]                 # nothing to draw again: same plan as without the test
    off2 = np.concatenate([[0], np.cumsum([len(s) for s in varied])])
    c2 = dict(values=np.concatenate(varied), offsets=off2, runs=D.constant_runs(np.concatenate(varied), off2))
    assert np.array_equal(S.slot_plan(9, 30, 8, np.diff(off2), 4, 2, eligible=D.eligible_windows(c2))['base'], S.slot_plan(9, 30, 8, np.diff(off2), 4, 2)['base'])
    with pytest.raises(RuntimeError):
        S.slot_plan(9, 5, 4, lengths, 2, 1, eligible=lambda a, b: np.zeros(len(a), dtype=bool))


def test_world_pack_round_trip(tmp_path):
    arrays, meta = D.build_pack(('world_01', 'world_02'))
    np.savez(tmp_path / 'worlds_v01.npz', **arrays)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(worlds_sha256=D.file_sha(tmp_path / 'worlds_v01.npz'), worlds=meta)))
    got, want = D.load_pack(tmp_path, 'world_02'), D.world_material('world_02')
    assert all(np.array_equal(got[k], want[k]) and got[k].dtype == want[k].dtype for k in D.PACK_KEYS)
    assert (got['world'], got['training_seed'], got['partner'], got['evaluation_sha256']) == ('world_02', want['training_seed'], 'world_01', want['evaluation_sha256'])
    with pytest.raises(RuntimeError):
        D.load_pack(tmp_path, 'world_09')
    with open(tmp_path / 'worlds_v01.npz', 'ab') as f:
        f.write(b'x')
    with pytest.raises(RuntimeError):
        D.load_pack(tmp_path, 'world_01')
