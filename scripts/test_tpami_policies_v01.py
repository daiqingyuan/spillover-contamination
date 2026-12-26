"""Tests for tpami_policies_v01 (run from the project root: python3 -m pytest -q scripts/test_tpami_policies_v01.py).
The Block-1 reproduction test reads the frozen Block-1 assignments when they are present."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_policies_v01 as P

B1_MASTER = 2277197805
B2_MASTER = 2420474105
B1 = ROOT / 'data/controlled/real_exposure_v01'


@pytest.mark.skipif(not B1.exists(), reason='Block-1 inputs not present')
@pytest.mark.parametrize('w', range(8))
def test_block1_policies_reproduced_exactly(w):
    m = P.masks(B1_MASTER, w)
    with np.load(B1 / f'world_{w + 1:02d}' / 'assignments.npz') as a:
        for name in ('C', 'Z', 'Z_complement', 'R', 'L'):
            assert np.array_equal(m[name], a[name]), name


def test_sizes_balance_and_independence():
    for master in (B1_MASTER, B2_MASTER):
        for w in range(16):
            m = P.masks(master, w)
            assert {k: int(v.sum()) for k, v in m.items()} == dict(C=0, Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)
    # Q/L/S/T are not nested in Z: some exposed units of each are unexposed under Z in at least one world
    for name in ('Q', 'L', 'S', 'T'):
        assert any((P.masks(B2_MASTER, w)[name] & (1 - P.masks(B2_MASTER, w)['Z'])).any() for w in range(8))


def test_t_rotation_covers_each_stratum_eight_times_and_all_pairs():
    cover, combos = Counter(), set()
    for master in (B1_MASTER, B2_MASTER):          # old Wikipedia worlds and batch 2, each w = 0..7
        for w in range(8):
            m = P.masks(master, w)['T']
            used = tuple(s for s in range(4) if m[16 * s:16 * s + 16].any())
            assert used == P.t_strata(w)
            cover.update(used); combos.add(used)
    assert cover == Counter({0: 8, 1: 8, 2: 8, 3: 8})
    assert combos == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    assert Counter(s for w in range(16) for s in P.t_strata(w)) == Counter({0: 8, 1: 8, 2: 8, 3: 8})  # 16-world domains


def test_sibling_split_and_composition_weights():
    m = P.masks(B2_MASTER, 3)
    for name, w_expected in dict(Z=1.0, Q=1 / 3, L=1 / 7, S=1 / 15).items():
        sib, far = P.sibling_split(m[name])
        assert len(sib) + len(far) == int((m[name] == 0).sum())
        for s in range(4):
            n_sib = sum(16 * s <= i < 16 * s + 16 for i in sib); n_un = 16 - int(m[name][16 * s:16 * s + 16].sum())
            assert n_sib / n_un == pytest.approx(w_expected)


def test_check_rejects_bad_masks():
    m = P.masks(B2_MASTER, 0)
    bad = dict(m); bad['L'] = m['L'].copy(); bad['L'][0] = 1; bad['L'][1] = 1
    with pytest.raises(RuntimeError):
        P.check(bad, 0)
    bad = dict(m); bad['T'] = P.masks(B2_MASTER, 1)['T']   # T of another rotation slot
    if P.t_strata(1) != P.t_strata(0):
        with pytest.raises(RuntimeError):
            P.check(bad, 0)
