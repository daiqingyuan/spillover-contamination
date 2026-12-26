"""Tests of the TPAMI Wikipedia scorer. The regression test needs the Block-1 run copies and records (run from the project
root on the machine that holds them): python3 -m pytest -q scripts/test_score_tpami_wiki_v01.py"""
import csv, json, math, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import score_tpami_wiki_v01 as S
import tpami_policies_v01 as P

RUNS = ROOT / 'evidence/real_exposure_v01_run_copies'
RECORDS = ROOT / 'evidence/real_exposure_v01_scores/REAL_EXPOSURE_RECORDS_v01.csv'
B1 = ROOT / 'data/controlled/real_exposure_v01'
have_block1 = RUNS.exists() and RECORDS.exists() and B1.exists()


def block1_world(w):
    """Native predictions, targets, scale and masks of Block-1 world w (0-based)."""
    world = f'world_{w + 1:02d}'
    run = next(p for p in RUNS.iterdir() if (p / 'scientific' / world).exists()) / 'scientific' / world / 'evaluation'
    with np.load(B1 / world / 'evaluation.npz') as z:
        targets = np.stack([z[p + '_target'] for p in ('pre', 'post_near', 'post_far')]).astype(np.float32)
        scale = z['scale_lag7_fixed_pre_context']
    losses = {'scaled_mae': {}, 'mae': {}}
    for model in ('F', 'C', 'Z', 'Z_complement', 'R', 'L'):
        with np.load(run / model / 'predictions.npz') as z:
            nat = S.B1S.native_losses(z['median'], targets, scale)
        for metric in losses:
            losses[metric][model] = nat[metric]
    with np.load(B1 / world / 'assignments.npz') as z:
        masks = {k: z[k] for k in z.files}
    return losses, masks


@pytest.mark.skipif(not have_block1, reason='Block-1 run copies not present')
def test_block1_records_are_reproduced_exactly():
    rows = list(csv.DictReader(open(RECORDS)))
    index = {(int(r['world']), r['policy'], r['metric'], r['scope']): r for r in rows}
    fields = [f for f in rows[0] if f not in ('world', 'policy', 'metric', 'scope', 'saturation')]
    checked = 0
    for w in range(8):
        losses, masks = block1_world(w)
        got = S.world_records(losses, masks, w, ('Z', 'Z_complement', 'R', 'L'), scopes=('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3'))
        for g in got:
            ref = index[(w + 1, g['policy'], g['metric'], g['scope'])]
            for f in fields:
                if f == 'max_identity_residual':
                    continue
                a, b = g[f], ref[f]
                if b in ('', 'None'):
                    assert a is None, (f, a)
                else:
                    assert a is not None and math.isclose(a, float(b), rel_tol=1e-12, abs_tol=1e-15), (w, g['policy'], g['scope'], f, a, b)
                checked += 1
    assert checked > 5000


@pytest.mark.skipif(not have_block1, reason='Block-1 run copies not present')
def test_sibling_far_split_on_block1_matches_the_exploratory_numbers():
    sib, far, tau = {p: [] for p in ('Z', 'L')}, {'L': []}, {p: [] for p in ('Z', 'L')}
    for w in range(8):
        losses, masks = block1_world(w)
        for g in S.world_records({'scaled_mae': losses['scaled_mae']}, masks, w, ('Z', 'L')):
            sib[g['policy']].append(g['sigma_sib']); tau[g['policy']].append(g['tau'])
            if g['policy'] == 'Z':
                assert g['sigma_far'] is None and math.isclose(g['sigma_sib'], g['sigma_X'], rel_tol=1e-12)
            else:
                far['L'].append(g['sigma_far'])
                assert g['n_sib'] == 8 and g['n_far'] == 48
    explore = json.loads((ROOT / 'evidence/BLOCK1_SIBLING_FAR_EXPLORATORY_v01.json').read_text())
    assert round(np.mean(sib['L']) / np.mean(tau['L']), 3) == 0.184 and round(np.mean(far['L']) / np.mean(tau['L']), 3) == -0.009
    assert round(np.mean(sib['Z']) / np.mean(tau['Z']), 3) == 0.469
    assert explore  # the exploratory record exists


def synthetic_losses(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.5, 1.5, size=(3, 64))
    return {m: base + rng.normal(0, 0.01, size=(3, 64)) for m in ('F', 'C', 'C_py', 'Z', 'Z_py', 'Q', 'Q_py', 'S', 'T', 'L', 'R', 'Z_complement')}


def test_t_scope_and_identities_on_synthetic_losses():
    m = P.masks(2420474105, 5)
    masks = dict(m, C_py=m['C'], Z_py=m['Z'], Q_py=m['Q'])
    rows = S.world_records({'scaled_mae': synthetic_losses()}, masks, 5, S.TREATED + ('Z_py', 'Q_py'))
    t = [r for r in rows if r['policy'] == 'T'][0]
    assert t['scope_strata'] == list(P.t_strata(5)) and t['saturation_in_scope'] == 1 / 16 and t['n_exposed'] == 2 and t['n_sib'] == 2 and t['n_far'] == 28
    for r in rows:
        assert r['max_identity_residual'] <= 1e-12
        if r['policy'] in ('Q', 'L', 'S', 'T', 'Q_py'):
            assert r['sigma_sib'] is not None and r['sigma_far'] is not None
    assert [r['control'] for r in rows if r['policy'] in ('Z_py', 'Q_py')] == ['C_py', 'C_py']


def test_invalid_masks_are_refused():
    m = P.masks(2420474105, 0)
    bad = dict(m); bad['T'] = P.masks(2420474105, 1)['T']
    if P.t_strata(1) != P.t_strata(0):
        with pytest.raises(S.ScoringError):
            S.validate_masks(bad, 0)
    with pytest.raises(S.ScoringError):
        S.validate_masks(dict(m, Z_py=m['Q']), 0)
    both = m['L'].copy(); both[0] = 1; both[1] = 1
    with pytest.raises(S.ScoringError):
        S.validate_masks(dict(L=both), 0)
