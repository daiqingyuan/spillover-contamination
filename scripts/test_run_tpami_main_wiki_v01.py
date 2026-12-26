"""Tests of the main-grid Wikipedia runner's job lists and loaders on the real frozen inputs (no model).
Run from the project root: python3 -m pytest -q scripts/test_run_tpami_main_wiki_v01.py"""
import json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_main_wiki_v01 as M

pytestmark = pytest.mark.skipif(not (M.B2 / 'manifest.json').exists() or not (M.EXT / 'manifest.json').exists(),
                                reason='frozen Wikipedia inputs not present')
TEST_LRS = dict(chronos2=1e-06, timesfm25=3e-06, moirai2=1e-05, tirex=1e-06)


@pytest.fixture
def design(monkeypatch):
    d = json.loads(M.DESIGN.read_text())
    d['learning_rates'] = dict(TEST_LRS)
    monkeypatch.setattr(M, 'design', lambda: d)
    return d


def test_session_job_lists(design):
    assert sorted(M.sessions()) == sorted(f'{f}_{g}' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex') for g in ('old', 'new'))
    for s, (family, worlds) in M.sessions().items():
        jobs = M.job_list(s, design)
        kinds = Counter(j['kind'] for j in jobs)
        bridge = [j for j in jobs if j.get('policy') in M.BRIDGE]
        gate = 0 if family == 'chronos2' else 1
        assert kinds['gate'] == gate and (gate == 0 or jobs[0]['id'] == f'gate_{family}')
        assert len(jobs) == gate + (73 if worlds == M.OLD else 85) and kinds['base_eval'] == 8
        assert all(j['family'] == family for j in jobs) and all(j['lr'] == TEST_LRS[family] for j in jobs if j['kind'] == 'train')
        assert {j['world'] for j in bridge} == (set() if worlds == M.OLD else set(M.BRIDGE_WORLDS)) and len(bridge) == (0 if worlds == M.OLD else 12)
        first = jobs[gate + 8]
        assert jobs[-1]['repeat_of'] == first['id'] and first['policy'] == 'C' and first['world'] == worlds[0]


def test_every_world_and_policy_loads_and_verifies(design):
    for w in M.OLD + M.NEW:
        meta, ctx = M.load_world(w)
        assert ctx.shape == (192, 128) and ctx.dtype == np.float32
        frags = {}
        for pol in M.world_policies(w):
            frag, batches = M.load_policy(w, meta, pol)
            frags[pol] = frag
            assert Counter(i for b in batches for i in b) == Counter({i: 3 for i in range(256)})
        for pol, frag in frags.items():   # every policy differs from its control only in exposed probe slots
            base = frags['C_py'] if pol in ('Z_py', 'Q_py') else frags['C']
            diff = np.flatnonzero((frag != base).any(axis=1))
            assert diff.size == 0 or diff.min() >= 192


def test_block1_inputs_are_the_frozen_block1_files(design):
    r = M.resolve('world_03', design)
    for pol in M.BLOCK1_POLICIES:
        assert r['files'][pol]['train.npz'][0] == M.B1 / 'world_03' / pol / 'train.npz'
    for pol in ('Q', 'S', 'T'):
        assert r['files'][pol]['train.npz'][0] == M.EXT / 'world_03' / pol / 'train.npz'


def test_changed_input_is_refused(design, tmp_path, monkeypatch):
    copy = tmp_path / 'b2'; shutil.copytree(M.B2, copy)
    monkeypatch.setattr(M, 'B2', copy)
    meta, _ = M.load_world('world_11')
    with np.load(copy / 'world_11/Q/train.npz') as z:
        f = z['fragments'].copy()
    f[0, 0] += 1
    np.savez(copy / 'world_11/Q/train.npz', fragments=f)
    with pytest.raises(RuntimeError):
        M.load_policy('world_11', meta, 'Q')
    (copy / 'manifest.json').write_text((copy / 'manifest.json').read_text() + ' ')
    with pytest.raises(RuntimeError):
        M.resolve('world_11', design)
