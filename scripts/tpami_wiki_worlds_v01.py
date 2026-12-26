"""Shared Wikipedia world construction for the TPAMI expansion (batch 2 and the Block-1 world extension).

Every step repeats scripts/prepare_real_exposure_v01.py (Block 1) line for line, using that frozen module's own
helpers (span, window, corr_log, exact_hits); only the policy set comes from tpami_policies_v01. The Block-1
extension builder rebuilds the eight Block-1 worlds with these functions and requires the result to equal the frozen
Block-1 arrays exactly before it writes anything, so the same code path is checked on real inputs.
No model, no outcomes, no network.
"""
import numpy as np
import prepare_real_exposure_v01 as b1
import tpami_policies_v01 as P

PERIODS = b1.PERIODS
FRAGMENT_KINDS = ['background'] * 64 + ['early_history'] * 64 + ['internal_pre_context'] * 64 + ['probe_slot'] * 64
require = b1.require
rng = b1.rng


def split(master, passing):
    require(len(passing) == 512, 'Need exactly 512 passing pairs')
    perm = rng(master, 2).permutation(512)
    return [passing[int(i)] for i in perm[:256]], [passing[int(i)] for i in perm[256:]]


def load_series(passing, load):
    series = {}
    for pr in passing:
        series[('en', pr['en'])] = load('en.wikipedia', pr['en']); series[('de', pr['de'])] = load('de.wikipedia', pr['de'])
    return series


def corr_diff_log(xe, xd, w):
    """Pearson correlation of first differences of log1p over window w (reported next to Block 1's corr_log)."""
    a, b = b1.span(w); u, v = np.diff(np.log1p(xe[a:b])), np.diff(np.log1p(xd[a:b]))
    u, v = u - u.mean(), v - v.mean(); den = np.sqrt((u * u).sum() * (v * v).sum())
    return float((u * v).sum() / den) if den > 0 else 0.0


def stratify(master, evaluation, series, W):
    for pr in evaluation:
        pr['similarity'] = b1.corr_log(series[('en', pr['en'])], series[('de', pr['de'])], W['pre_context'])
        pr['similarity_diff'] = corr_diff_log(series[('en', pr['en'])], series[('de', pr['de'])], W['pre_context'])
    ranked = sorted(evaluation, key=lambda r: (r['similarity'], r['order']))
    strata = [ranked[64 * s:64 * s + 64] for s in range(4)]
    cut = [strata[s][-1]['similarity'] for s in range(3)]
    world_pairs = [[None] * 32 for _ in range(8)]
    for s in range(4):
        ps = rng(master, 3, s).permutation(64)
        for w in range(8):
            for k in range(8): world_pairs[w][8 * s + k] = dict(strata[s][int(ps[8 * w + k])], stratum=s)
    return ranked, cut, world_pairs


def reserve_pages(master, reserve, w):
    rperm = rng(master, 4).permutation(256)
    res_pairs = [reserve[int(i)] for i in rperm[32 * w:32 * w + 32]]
    return [(('en', res_pairs[i // 2]['en']) if i % 2 == 0 else ('de', res_pairs[i // 2]['de'])) for i in range(64)]


def world_arrays(pairs_w, res_pages, series, windows):
    """Units, evaluation arrays, the 256 control fragments and the true probe windows of one world (as Block 1)."""
    W = windows; f = windows
    units = []
    for p, pr in enumerate(pairs_w):
        units.append(dict(unit_id=2 * p, pair_id=p, stratum=pr['stratum'], language='en', title=pr['en'], similarity=pr['similarity'], fetch_order=pr['order']))
        units.append(dict(unit_id=2 * p + 1, pair_id=p, stratum=pr['stratum'], language='de', title=pr['de'], similarity=pr['similarity'], fetch_order=pr['order']))
    X = [series[(u['language'], u['title'])] for u in units]; Rv = [series[k] for k in res_pages]
    ev = {}
    for per in PERIODS:
        ev[per + '_context'] = np.stack([x[slice(*b1.span(W[per + '_context']))] for x in X]).astype(np.float32)
        ev[per + '_target'] = np.stack([x[slice(*b1.span(W[per + '_target']))] for x in X]).astype(np.float32)
    pc = ev['pre_context'].astype(np.float64)
    ev['scale_lag7_fixed_pre_context'] = np.mean(np.abs(pc[:, 7:] - pc[:, :-7]), axis=1).astype(np.float32)
    require(np.isfinite(ev['scale_lag7_fixed_pre_context']).all() and (ev['scale_lag7_fixed_pre_context'] > 0).all(), 'Invalid fixed scale')
    control = np.concatenate([
        np.stack([b1.window(r, f['train_background_reserve']['context'], f['train_background_reserve']['label']) for r in Rv]),
        np.stack([b1.window(x, f['train_early_history_eval']['context'], f['train_early_history_eval']['label']) for x in X]),
        np.stack([b1.window(x, f['train_internal_pre_context_eval']['context'], f['train_internal_pre_context_eval']['label']) for x in X]),
        np.stack([b1.window(r, f['train_probe_slot']['context'], f['train_probe_slot']['label']) for r in Rv])]).astype(np.float32)
    require(control.shape == (256, 144) and np.isfinite(control).all(), 'Control fragments malformed')
    probe_true = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1)
    return units, ev, control, probe_true


def schedule_batches(master, w):
    batches = []
    for r_ in range(3):
        order = rng(master, 11, w, r_).permutation(256).tolist()
        for st in range(0, 256, 8): batches.append(dict(optimizer_step=len(batches), round=r_, fragment_ids=order[st:st + 8]))
    return batches


def training_seed(master, w):
    return int(np.random.SeedSequence([master, 10, w]).generate_state(1)[0])


def policy_fragments(control, probe_true, mask):
    frag = control.copy(); exposed = np.flatnonzero(mask)
    frag[192 + exposed] = probe_true[exposed]
    return frag


def leak_check(frag, ev, mask, name):
    """Block-1 leak checks: no post target anywhere; pre targets only in the exposed probe slots at offset 128."""
    exposed = np.flatnonzero(mask)
    post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
    require(b1.exact_hits(frag, post_targets) == [], f'Post target leaked into training ({name})')
    expected = sorted((192 + int(i), 128, int(i)) for i in exposed)
    require(sorted(b1.exact_hits(frag, ev['pre_target'])) == expected, f'Unexpected pre target exposure pattern ({name})')


def schedule(policy, world_number, batches, mask):
    return dict(policy=policy, world=world_number, fragments=256, batches=batches, rounds=3, batch_size=8,
                fragment_kinds=FRAGMENT_KINDS, probe_slot_exposed=np.asarray(mask).tolist())


def masks(master, w):
    return P.masks(master, w)


# Control bridge (design v03 section 1.2): probe slots from the reserve pages' previous-year same-date fragments.
PREVIOUS_YEAR_PROBE = dict(context=['2024-12-24', '2025-04-30'], label=['2025-05-01', '2025-05-16'])


def previous_year_control(control, res_pages, series):
    """C_py: the control fragments with the 64 probe slots replaced by the reserve pages' previous-year windows."""
    c = control.copy()
    w = PREVIOUS_YEAR_PROBE
    c[192:] = np.stack([b1.window(series[k], w['context'], w['label']) for k in res_pages]).astype(np.float32)
    require(np.isfinite(c).all(), 'Previous-year probe fragments malformed')
    return c
