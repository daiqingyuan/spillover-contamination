"""Inputs of the frozen-gradient emulation under the conditions of the exposure-intensity study (E1), in the form the frozen
emulation core reads them. numpy only; no model, no file access.

The core (scripts/gradpred_core_v01a.emulate_world_direct, unchanged) takes the control fragments, one batch list shared by
the control and every policy, the true windows of the units and one exposure mask per policy. It reads fragment ids at or
above first_probe as probe slots (unit = id - first_probe), exposes an exposed unit in every batch that holds its probe id,
and requires every probe id to appear `rounds` times. The conditions of the intensity study (protocol/intensity_wiki_design_v01.json)
are put in that form by renumbering fragments; no content changes:

  B, LP, LM, A9  the control fragments and batches of the condition's input set as they are (probe slots 192..255);
                 rounds 3 (A9: 9).
  D              the 1,024 fragments ordered [0..191, 256..1023, 192..255]: the probe slots become 960..1023; rounds 3.
  A1             the 256 fragments of the control of B, then a copy of its 64 probe slots, ordered [0..191, copies,
                 probe slots] (probe slots 256..319). In rounds 0 and 2 every probe id of a batch is replaced by its copy,
                 in round 1 it stays, so every probe id appears once (rounds 1): an exposed unit is exposed in round 1 only,
                 and in rounds 0 and 2 every probe slot holds the control's content. This is the A1 input set: there the
                 probe slot of an exposed unit holds its placebo in rounds 0 and 2, and the placebo is the control's
                 content of the slot.
  D1             the 1,024 fragments of the control of D, then the copies, ordered [0..191, 256..1023, copies, probe slots]
                 (probe slots 1024..1087); batches as for A1, from those of D; rounds 1.

verify_policy() checks, step by step, that the rows the core differentiates for a policy (the renumbered control rows,
the probe slots of exposed units holding their true windows) equal the rows of the policy's own training inputs at its own
batches; verify_control() checks the same for the control with no unit exposed. A job refuses inputs that fail either.
"""
import numpy as np

UNITS, FIRST, BASE = 64, 192, 256
CONTROL_SET = dict(B='B', LP='B', LM='B', A1='B', A9='A9', D='D', D1='D')     # input set of the control of a condition
OWN_SET = dict(B='B', LP='B', LM='B', A1='A1', A9='A9', D='D', D1='D1')       # input set of the condition's policies
STEPS = dict(B=96, A1=96, A9=144, D=384, D1=384)
PRESENTATIONS = dict(B=3, LP=3, LM=3, A1=1, A9=9, D=3, D1=1)                    # probe ids per unit in the renumbered batches


class InputError(RuntimeError):
    pass


def require(ok, msg):
    if not ok:
        raise InputError(msg)


def renumber(condition, frag_c, batches_c, rounds_c):
    """The emulation inputs of a condition from the fragments, batches and round numbers of its control.
    Returns dict(frag, batches, first_probe, rounds, order) where order[k] is the control fragment at position k."""
    require(condition in CONTROL_SET, 'Unknown condition: ' + str(condition))
    frag_c = np.asarray(frag_c, dtype=np.float32)
    batches_c = [[int(f) for f in ids] for ids in batches_c]
    rounds_c = [int(r) for r in rounds_c]
    n = frag_c.shape[0]
    require(len(batches_c) == len(rounds_c) == STEPS[CONTROL_SET[condition]], 'Steps of the control differ from the input set')
    require(n == (1024 if CONTROL_SET[condition] == 'D' else BASE), 'Number of control fragments differs from the input set')
    require(set(rounds_c) == {0, 1, 2}, 'Rounds must be 0, 1 and 2')
    if condition in ('B', 'LP', 'LM', 'A9'):
        order = list(range(n))
        position = {old: old for old in order}
        first = FIRST
        new_id = lambda f, r: position[f]
    elif condition == 'D':
        order = list(range(FIRST)) + list(range(BASE, n)) + list(range(FIRST, BASE))
        position = {old: k for k, old in enumerate(order)}
        first = n - UNITS
        new_id = lambda f, r: position[f]
    else:                                   # A1 and D1: copies of the probe slots before the probe slots
        rest = list(range(FIRST)) + list(range(BASE, n))
        slots = list(range(FIRST, BASE))
        order = rest + slots + slots
        copy_at = {old: len(rest) + (old - FIRST) for old in slots}
        probe_at = {old: len(rest) + UNITS + (old - FIRST) for old in slots}
        position = {old: k for k, old in enumerate(rest)}
        first = len(rest) + UNITS

        def new_id(f, r):
            if FIRST <= f < BASE:
                return probe_at[f] if r == 1 else copy_at[f]
            return position[f]
    frag = frag_c[order]
    batches = [[new_id(f, r) for f in ids] for ids, r in zip(batches_c, rounds_c)]
    counts = np.zeros(UNITS, dtype=np.int64)
    for ids in batches:
        require(len(set(ids)) == len(ids), 'A renumbered batch repeats a fragment')
        for f in ids:
            if f >= first:
                counts[f - first] += 1
    require(frag.shape[0] == first + UNITS, 'The probe slots are not the last fragments')
    require((counts == PRESENTATIONS[condition]).all(), f'Probe ids appear {sorted(set(counts.tolist()))} times, not {PRESENTATIONS[condition]}')
    return dict(frag=frag, batches=batches, first_probe=int(first), rounds=int(PRESENTATIONS[condition]), order=order)


def core_rows(ren, true_frag, mask, step):
    """The rows the core differentiates for a policy at one step: the renumbered control rows of the batch, the probe slots
    of exposed units holding their true windows (as gradpred_core_v01a.emulate_world_direct forms them)."""
    ids = ren['batches'][step]
    rows = ren['frag'][ids].copy()
    for k, f in enumerate(ids):
        if f >= ren['first_probe'] and mask[f - ren['first_probe']]:
            rows[k] = true_frag[f - ren['first_probe']]
    return rows


def verify_policy(ren, true_frag, mask, frag_p, batches_p):
    """Every step: the core's rows for the policy equal the rows of the policy's own training inputs at its own batches."""
    true_frag = np.asarray(true_frag, dtype=np.float32)
    mask = np.asarray(mask)
    frag_p = np.asarray(frag_p, dtype=np.float32)
    require(true_frag.shape == (UNITS, frag_p.shape[1]) and mask.shape == (UNITS,) and np.isin(mask, [0, 1]).all(), 'True windows or mask malformed')
    require(len(batches_p) == len(ren['batches']), 'Number of steps differs from the control')
    for t, ids in enumerate(batches_p):
        actual = frag_p[[int(f) for f in ids]]
        require(np.array_equal(core_rows(ren, true_frag, mask, t), actual), f'Step {t}: the emulated batch differs from the training batch')
    return len(batches_p)


def verify_control(ren, frag_c, batches_c):
    """The control: with no unit exposed the core's rows equal the control's own rows at its own batches."""
    zeros = np.zeros(UNITS, dtype=np.int8)
    return verify_policy(ren, np.zeros((UNITS, np.asarray(frag_c).shape[1]), dtype=np.float32), zeros, frag_c, batches_c)
