"""Exposure policies of the TPAMI expansion (C, Z, Z_complement, R, Q, L, S, T) for one world of 32 pairs / 64 units.

Unit layout as in Block 1: unit 16*s + 2*k and 16*s + 2*k + 1 are the two members of the k-th pair of stratum s;
pair_id p = 8*s + k. Keys (default_rng(SeedSequence([master_seed, key, ...]))), as frozen in the domain designs:
  Z [20, w]; R [21, w]; L pairs [22, w, s], bits [23, w]; Q pairs [24, w, s], bits [25, w];
  S pairs [26, w, s], bits [27, w]; T pairs [28, w, s] in its two strata, bits [29, w].
w is the world's local index (0-based: world_01 is w = 0; batch-2 world_09 is w = 0 of batch 2). T strata
(design v03 section 1.4): s1 = w mod 4, s2 = (w + 1 + (floor(w / 4) mod 2)) mod 4, so every 8 consecutive worlds use
each stratum 4 times and all six stratum pairs. Member bits are drawn for all 32 pairs and used by pair_id.
Z, Z_complement, R and L reproduce Block 1 exactly (scripts/prepare_real_exposure_v01.py).
"""
import numpy as np

POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
SATURATION = dict(C=0.0, Z=0.5, Z_complement=0.5, R=0.5, Q=0.25, L=0.125, S=0.0625, T=0.03125)
PAIRS_PER_STRATUM_SELECTED = dict(Q=4, L=2, S=1)


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def _pairs_mask(selected, bits):
    m = np.zeros(64, dtype=np.int8)
    for p in selected:
        m[2 * p + int(bits[p])] = 1
    return m


def t_strata(w):
    return tuple(sorted((w % 4, (w + 1 + (w // 4) % 2) % 4)))


def masks(master, w):
    m = {'C': np.zeros(64, dtype=np.int8)}
    z = rng(master, 20, w).integers(0, 2, 32); m['Z'] = _pairs_mask(range(32), z)
    m['Z_complement'] = (1 - m['Z']).astype(np.int8)
    r = rng(master, 21, w).integers(0, 2, 32); m['R'] = _pairs_mask(range(32), r)
    for name, (kp, kb) in dict(Q=(24, 25), L=(22, 23), S=(26, 27)).items():
        bits = rng(master, kb, w).integers(0, 2, 32)
        sel = [8 * s + int(k) for s in range(4) for k in rng(master, kp, w, s).permutation(8)[:PAIRS_PER_STRATUM_SELECTED[name]]]
        m[name] = _pairs_mask(sel, bits)
    bits = rng(master, 29, w).integers(0, 2, 32)
    sel = [8 * s + int(rng(master, 28, w, s).permutation(8)[0]) for s in t_strata(w)]
    m['T'] = _pairs_mask(sel, bits)
    check(m, w)
    return m


def check(m, w):
    expected = dict(C=0, Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)
    for name, n in expected.items():
        if int(m[name].sum()) != n:
            raise RuntimeError(f'{name}: {int(m[name].sum())} exposed units, expected {n}')
        if any(m[name][2 * p] + m[name][2 * p + 1] > 1 for p in range(32)):
            raise RuntimeError(f'{name}: both members of a pair exposed')
    for name, per in dict(Q=4, L=2, S=1).items():
        for s in range(4):
            if int(m[name][16 * s:16 * s + 16].sum()) != per:
                raise RuntimeError(f'{name}: stratum {s} not balanced')
    used = [s for s in range(4) if m['T'][16 * s:16 * s + 16].sum() > 0]
    if used != list(t_strata(w)):
        raise RuntimeError('T: wrong strata')


def sibling_split(mask):
    """Indices of unexposed units whose sibling is exposed (sib) and whose sibling is unexposed (far)."""
    z = np.asarray(mask, dtype=int); twin = np.arange(64) ^ 1
    return np.flatnonzero((z == 0) & (z[twin] == 1)), np.flatnonzero((z == 0) & (z[twin] == 0))
