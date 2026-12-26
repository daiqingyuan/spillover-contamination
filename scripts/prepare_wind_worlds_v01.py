"""World construction for the AEMO wind domain (protocol/wind_design_v01.json): draft for review.

Input: the acquisition record of scripts/acquire_wind_v01.py (candidates, daily values, screening log, passed pairs).
Steps: strata of the P pairs passing A (r ascending, ties by formation order; stratum s = ranks floor(sP/4)..floor((s+1)P/4)-1),
worlds (key [3, s, w]: the k-th pair of stratum s is at position perm[k]), the wind reserve sequence (every candidate wind
station sorted by STATIONID and permuted with key [6], without the world's evaluation stations) and the solar sequence
(key [8]), the probe-first fill of the fragment blocks with the shared-station-day rule over every accepted reserve and solar
fragment of a world (probe slots in the order of key [9, w]: rounds over the pair positions k, strata permuted per world, both
members of a pair in turn; when the wind count of the probe block is odd the last accepted wind fragment is released, so both
members of every pair share the control class; changes_after_rehearsal 2026-11-08), the layouts (32 pairs; layout_24_pairs for all eight worlds) and the stop rule, evaluation arrays
(lag-7 and lag-1 scales over the shared screening window), the 256 control fragments, the eight policies
(scripts/tpami_policies_v01.py), the Block-1 leak checks (target windows with fewer than 4 distinct values recorded, not
fatal), schedules and training seeds. Every world is built in memory and passes its leak checks before any file is written.
The acquisition outputs are read only after their SHA-256 match acquisition_manifest.json; the statistics behind every
candidate-fragment decision are kept (selection_summary.json) for the invariance test; the share of days at or below 0 MW
in each unit's history fragments is reported (world_metadata.json, manifest.json; no rule).
Modes: 'recount' (fragment-pool capacity of the worlds built as if every formed pair passed A, both layouts; no
evaluation arrays: no value after the cutoff is read), 'rehearsal', 'formal'.
Usage: python3 prepare_wind_worlds_v01.py --mode {recount,rehearsal,formal} --acq DIR --out DIR
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys, zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import tpami_wiki_worlds_v01 as WW
import prepare_real_exposure_v01 as b1
import acquire_wind_v01 as A

PERIODS = ('pre', 'post_near', 'post_far')
SOLAR_LABEL = 'different-class series (solar)'
LAYOUTS = dict(pairs_32=8, layout_24_pairs=6)
require = A.require


def sha(b):
    return hashlib.sha256(b).hexdigest()


def npz(**arrays):
    """An .npz (zip of .npy members, read by numpy.load) with a fixed member timestamp, so that the same arrays always give
    the same bytes (numpy.savez stamps the current time) and rebuilt world files can be compared by SHA-256."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as z:
        for name, value in arrays.items():
            with z.open(zipfile.ZipInfo(name + '.npy', date_time=(1980, 1, 1, 0, 0, 0)), 'w', force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(value), allow_pickle=False)
    return buf.getvalue()


def strata(passed):
    """The P pairs ranked by r ascending, ties by formation order; stratum s holds ranks floor(sP/4)..floor((s+1)P/4)-1."""
    ranked = sorted(passed, key=lambda p: (p['r'], p['order']))
    P = len(ranked)
    return [ranked[s * P // 4:(s + 1) * P // 4] for s in range(4)]


def bounds(st):
    return [dict(stratum=s, size=len(x), r_min=x[0]['r'] if x else None, r_max=x[-1]['r'] if x else None) for s, x in enumerate(st)]


def world_pairs(st, master, per_stratum):
    """worlds[w] = list of 32 entries (pair_id 8s + k); entries with k >= per_stratum are vacated (None)."""
    worlds = []
    for w in range(8):
        entries = [None] * 32
        for s in range(4):
            require(len(st[s]) >= per_stratum, f'Stratum {s} holds {len(st[s])} pairs, fewer than {per_stratum}')
            perm = C.rng(master, 3, s, w).permutation(len(st[s]))
            for k in range(per_stratum):
                entries[8 * s + k] = dict(st[s][int(perm[k])], stratum=s, k=k)
        worlds.append(entries)
    return worlds


def sequence(master, key, ids):
    ids = sorted(ids)
    perm = C.rng(master, key).permutation(len(ids)) if ids else []
    return [ids[int(i)] for i in perm]


def probe_candidates(W, wind_seq, solar_seq, classes=('wind', 'solar')):
    if 'wind' in classes:
        for k in A.PROBE_YEARS:
            for s in wind_seq:
                yield 'wind', s, k, W['probe_pool'][f'k{k}']
    if 'solar' in classes:
        for s in solar_seq:
            yield 'solar', s, 1, W['probe_pool']['k1']


def background_candidates(W, wind_seq, solar_seq):
    for cls, seq in (('wind', wind_seq), ('solar', solar_seq)):
        for k in A.BACKGROUND_YEARS:
            for s in seq:
                yield cls, s, k, W['background_pool'][f'k{k}']


class Fragments:
    """Acceptance of reserve and solar candidate fragments (reserves.acceptance) with the station-day occupancy of a world.
    The statistics behind each decision (validity of the 144 days; positive days, lag-7 MAE and longest identical run of the
    128-day context) are kept per candidate window in stats, for the invariance test."""

    def __init__(self, daily):
        self.daily, self.memo, self.stats = daily, {}, {}

    def valid(self, station, win):
        key = (station, win['context'][0])
        if key not in self.memo:
            vals = C.values_in(self.daily.series(station), win['context'][0], win['label'][1])
            complete = len(vals) == 144 and all(v is not None for v in vals)
            st = A.s_statistics(vals[:128]) if complete else None
            ok = bool(complete and all(A.s_rules(vals[:128], st).values()))
            self.memo[key] = ok
            self.stats[f'{station}|{win["context"][0]}'] = dict(complete=complete, accepted_rules=ok, statistics=st)
        return self.memo[key]

    @staticmethod
    def days(station, win):
        return {(station, d) for d in C.dates(win['context'][0], win['label'][1])}

    def walk(self, candidates, n, occupied, take=True):
        """Accepts candidates in order until n are accepted (n None: walk the whole sequence); a rejected candidate is not
        reconsidered. With take, the accepted fragments are added to the occupancy."""
        out = []
        occ = occupied if take else set(occupied)
        for cls, s, k, win in candidates:
            if n is not None and len(out) >= n:
                break
            if not self.valid(s, win):
                continue
            days = self.days(s, win)
            if days & occ:
                continue
            occ |= days
            out.append(dict(cls=cls, station=s, k=k, context=list(win['context']), label=list(win['label'])))
        return out


def counts(frags):
    out = dict(total=len(frags), wind=0, solar=0, wind_by_k={}, solar_by_k={})
    for f in frags:
        out[f['cls']] += 1
        d = out[f['cls'] + '_by_k']
        d[str(f['k'])] = d.get(str(f['k']), 0) + 1
    return out


def probe_slot_order(master, w, layout):
    """Order in which the probe sequence fills the probe slots (reserves.fill_order; changes_after_rehearsal 2026-11-08):
    rounds k = 0..per-1; in every round the strata in the order default_rng(SeedSequence([master, 9, w])).permutation(4)
    (canonical order 0, 1, 2, 3; one permutation per world, the same in every round); within a stratum member 0 then member 1
    of its k-th pair (units 16s+2k, 16s+2k+1). Under layout_24_pairs the vacated slots follow in increasing order. The wind
    candidates come first in the probe sequence, so wind controls are spread over the strata round by round."""
    per = LAYOUTS[layout]
    strata_order = [int(s) for s in C.rng(master, 9, w).permutation(4)]
    order = [16 * s + 2 * k + j for k in range(per) for s in strata_order for j in (0, 1)]
    vacated = [16 * s + 2 * k + j for s in range(4) for k in range(per, 8) for j in (0, 1)]
    return order + vacated, strata_order


def class_table(rows, real):
    """Per stratum, over the real units: control class of the probe slots (units, pairs with two wind or two solar controls,
    mixed pairs) and the probe fragments by class and k."""
    real = set(real)
    out = []
    for s in range(4):
        units = [i for i in range(16 * s, 16 * s + 16) if i in real]
        cls = {i: rows[192 + i]['cls'] for i in units}
        pairs = sorted({i // 2 for i in units})
        both = [{cls[2 * p], cls[2 * p + 1]} for p in pairs]
        by_k = {}
        for i in units:
            key = f"{cls[i]}_k{rows[192 + i]['k']}"
            by_k[key] = by_k.get(key, 0) + 1
        out.append(dict(stratum=s, wind_units=sum(c == 'wind' for c in cls.values()), solar_units=sum(c == 'solar' for c in cls.values()),
                        wind_pairs=sum(b == {'wind'} for b in both), solar_pairs=sum(b == {'solar'} for b in both),
                        mixed_pairs=sum(len(b) > 1 for b in both), by_k=dict(sorted(by_k.items()))))
    return out


def class_totals(tables):
    """Sum of class_table records over worlds, per stratum."""
    out = []
    for s in range(4):
        rec = dict(stratum=s, wind_units=0, solar_units=0, wind_pairs=0, solar_pairs=0, mixed_pairs=0, by_k={})
        for t in tables:
            for f in ('wind_units', 'solar_units', 'wind_pairs', 'solar_pairs', 'mixed_pairs'):
                rec[f] += t[s][f]
            for k, v in t[s]['by_k'].items():
                rec['by_k'][k] = rec['by_k'].get(k, 0) + v
        rec['by_k'] = dict(sorted(rec['by_k'].items()))
        out.append(rec)
    return out


def fill_world(F, W, eval_stations, wind_all, solar_seq, layout, master, pool_sizes=False):
    """Probe block first (slots in probe_slot_order), then the background block (and, under layout_24_pairs, the vacated rows
    of blocks 1 and 2). Returns the slot assignment and counts; 'filled' tells whether every slot got a fragment."""
    per = LAYOUTS[layout]
    vacated = [16 * s + 2 * k + j for s in range(4) for k in range(per, 8) for j in (0, 1)]
    real = [i for i in range(64) if i not in vacated]
    wind_seq = [s for s in wind_all if s not in eval_stations]
    occupied = set()
    probe_order, strata_order = probe_slot_order(master, W['w'], layout)
    probe = F.walk(probe_candidates(W, wind_seq, solar_seq, ('wind',)), 64, occupied)
    released = None
    if len(probe) < 64 and len(probe) % 2:   # an odd wind count: the last accepted wind fragment is released (reserves.fill_order)
        released = probe.pop()
        occupied -= F.days(released['station'], released)
    probe += F.walk(probe_candidates(W, wind_seq, solar_seq, ('solar',)), 64 - len(probe), occupied)
    bg_rows = list(range(64)) + [64 + i for i in vacated] + [128 + i for i in vacated]
    background = F.walk(background_candidates(W, wind_seq, solar_seq), len(bg_rows), occupied)
    rows = {}
    for slot, f in zip(probe_order, probe):
        rows[192 + slot] = dict(f, block=3, slot=slot)
    for row, f in zip(bg_rows, background):
        rows[row] = dict(f, block=row // 64, slot=row % 64)
    out = dict(layout=layout, wind_reserve_stations=len(wind_seq), real_units=real, vacated_units=vacated, rows=rows,
               probe_slot_order=probe_order, probe_strata_order=strata_order, released_wind_fragment=released,
               probe=counts(probe), background=counts(background[:64]), vacated_rows=counts(background[64:]),
               filled=len(probe) == 64 and len(background) == len(bg_rows),
               probe_filled=len(probe) == 64, background_filled=len(background) >= 64, vacated_rows_filled=len(background) == len(bg_rows))
    if len(probe) == 64:
        out['control_class_by_stratum'] = class_table(rows, real)
    if pool_sizes:   # capacity: every acceptable candidate of each sequence (probe from an empty world; background after the probe fill)
        occ0 = set()
        out['probe_pool'] = counts(F.walk(probe_candidates(W, wind_seq, solar_seq), None, occ0, take=False))
        occ1 = set().union(*(F.days(f['station'], f) for f in probe)) if probe else set()
        out['background_pool_after_probe'] = counts(F.walk(background_candidates(W, wind_seq, solar_seq), None, occ1, take=False))
    return out


def eval_stations_of(entries):
    return {m for e in entries if e is not None for m in e['pair']}


def construct(design, acq, capacity=False):
    """Strata, worlds, sequences, layout decision (fallbacks 3 and 4) and fills. capacity: both layouts are filled for
    reference and nothing stops (recount)."""
    master = A.master_seed(design)
    cal, cand, daily = acq['calendar'], acq['candidates'], acq['daily']
    passed = acq['passed']
    st = strata(passed)
    wind_all = sequence(master, 6, cand['wind'])
    solar_seq = sequence(master, 8, cand['solar'])
    F = Fragments(daily)
    P = len(passed)
    built = dict(master=master, calendar=cal, P=P, strata=st, bounds=bounds(st), wind_sequence=wind_all, solar_sequence=solar_seq,
                 daily=daily, candidates=cand, history=[])
    if capacity:
        built['capacity'] = {}
        built['fragment_statistics'] = F.stats
        for layout, per in LAYOUTS.items():
            if all(len(x) >= per for x in st):
                worlds = world_pairs(st, master, per)
                built['capacity'][layout] = [dict(w=w, **{k: v for k, v in fill_world(F, cal['worlds'][w], eval_stations_of(worlds[w]), wind_all, solar_seq,
                                                                                    layout, master, pool_sizes=True).items() if k != 'rows'})
                                             for w in range(8)]
            else:
                built['capacity'][layout] = f'not possible: stratum sizes {[len(x) for x in st]}'
        return built
    order = ['pairs_32', 'layout_24_pairs'] if P >= 32 else ['layout_24_pairs']
    for layout in order:
        if P < 4 * LAYOUTS[layout]:
            continue
        worlds = world_pairs(st, master, LAYOUTS[layout])
        fills = [fill_world(F, cal['worlds'][w], eval_stations_of(worlds[w]), wind_all, solar_seq, layout, master) for w in range(8)]
        ok = all(f['probe_filled'] and f['background_filled'] for f in fills) if layout == 'pairs_32' else all(f['filled'] for f in fills)
        built['history'].append(dict(layout=layout, filled=[dict(w=w, probe=f['probe'], background=f['background'], vacated_rows=f['vacated_rows'],
                                                                  filled=f['filled']) for w, f in enumerate(fills)], accepted=ok))
        if ok:
            built.update(layout=layout, worlds=worlds, fills=fills, fragment_statistics=dict(sorted(F.stats.items())))
            return built
    reason = ('P < 24' if P < 24 else 'a world cannot fill its probe block, its background block or the vacated rows of blocks 1 and 2 '
              'under layout_24_pairs')
    raise A.DomainStop(f'stop (reserves.fallbacks step 4): {reason}; P = {P}, history: ' + json.dumps(built['history'])[:2000])


def arr(series, a, b):
    v = C.values_in(series, a, b)
    require(all(x is not None for x in v), f'Missing value inside a used window {a}..{b}')
    return np.asarray(v, dtype=np.float32)


def window(series, w):
    return np.concatenate([arr(series, *w['context']), arr(series, *w['label'])])


def lag_scales(ctx):
    pc = np.asarray(ctx, np.float64)
    return np.mean(np.abs(pc[:, 7:] - pc[:, :-7]), axis=1).astype(np.float32), np.mean(np.abs(np.diff(pc, axis=1)), axis=1).astype(np.float32)


def probe_label_diagnostic(control, pre_target):
    """analysis_preregistered diagnostic: the largest |Pearson correlation| of first differences (raw MW, 15 values) between
    the labels of the 64 probe-slot fragments of C and the evaluation pre targets; reported only."""
    def unit(x):
        d = np.diff(np.asarray(x, np.float64), axis=1)
        d = d - d.mean(axis=1, keepdims=True)
        n = np.sqrt((d * d).sum(axis=1, keepdims=True))
        return np.divide(d, n, out=np.zeros_like(d), where=n > 0)
    return float(np.abs(unit(control[192:, 128:]) @ unit(pre_target).T).max())


def world_blobs(built, w):
    """Arrays, policies, leak checks and metadata of world w as {relative path: bytes}; nothing is written."""
    cal, master, daily = built['calendar'], built['master'], built['daily']
    W = cal['worlds'][w]
    fill = built['fills'][w]
    entries = built['worlds'][w]
    real = fill['real_units']
    is_real = np.zeros(64, dtype=bool)
    is_real[real] = True
    units = []
    for i in real:
        e = entries[i // 2]
        units.append(dict(unit_id=i, pair_id=i // 2, stratum=e['stratum'], k=e['k'], member=i % 2, station=e['pair'][i % 2],
                          region=built['candidates']['wind'][e['pair'][i % 2]]['region'], similarity=e['r'],
                          level_correlation=e.get('level_correlation'), similarity_weekday_removed=e.get('weekday_removed_r'),
                          formation_order=e['order']))
    X = [daily.series(u['station']) for u in units]
    for u, x in zip(units, X):   # diagnostic (analysis_preregistered; review N2): share of days at or below 0 MW in the history fragments
        u['zero_day_share'] = {name: float(np.mean([v <= 0 for v in C.values_in(x, W[name]['context'][0], W[name]['label'][1])]))
                               for name in ('train_early_history_eval', 'train_internal_pre_context_eval')}
    ev = {}
    for per in PERIODS:
        ev[per + '_context'] = np.stack([arr(x, *W[per + '_context']) for x in X])
        ev[per + '_target'] = np.stack([arr(x, *W[per + '_target']) for x in X])
    shared = np.stack([arr(x, *cal['shared_window']) for x in X])
    ev['scale_lag7_fixed_pre_context'], ev['scale_lag1_fixed_pre_context'] = lag_scales(shared)
    require((ev['scale_lag7_fixed_pre_context'] > 0).all() and (ev['scale_lag1_fixed_pre_context'] > 0).all(), 'Invalid fixed scale')
    if not is_real.all():
        ev['unit_positions'] = np.asarray(real, dtype=np.int16)
    flags = {per + '_target': np.array([[c < A.INTERVALS for c in daily.counts(u['station'], *W[per + '_target'])] for u in units], dtype=bool)
             for per in PERIODS}
    control = np.zeros((256, 144), dtype=np.float32)
    rows = fill['rows']
    for j, i in enumerate(real):
        control[64 + i] = window(X[j], W['train_early_history_eval'])
        control[128 + i] = window(X[j], W['train_internal_pre_context_eval'])
    frag_meta = []
    for row, f in sorted(rows.items()):
        control[row] = window(daily.series(f['station']), f)
        frag_meta.append(dict(row=row, block=f['block'], slot=f['slot'], cls=f['cls'], station=f['station'], k=f['k'], context=f['context'],
                              label=f['label'], label_text=SOLAR_LABEL if f['cls'] == 'solar' else 'wind reserve station, earlier year',
                              region=built['candidates'][f['cls']][f['station']]['region']))
    expected_rows = set(range(64)) | {192 + i for i in range(64)} | {64 + i for i in fill['vacated_units']} | {128 + i for i in fill['vacated_units']}
    require(set(rows) == expected_rows, 'Fragment rows not filled')
    require(np.isfinite(control).all(), 'Control fragments malformed')
    probe_true = np.zeros((64, 144), dtype=np.float32)
    for j, i in enumerate(real):
        probe_true[i] = np.concatenate([ev['pre_context'][j], ev['pre_target'][j]])
    masks = TP.masks(master, w)
    effective = {p: (m * is_real).astype(np.int8) for p, m in masks.items()}   # an exposure on a vacated position has no effect
    n = len(real)
    ridx = {i: j for j, i in enumerate(real)}
    post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
    low_info = {i for i, row in enumerate(np.concatenate([ev['pre_target'], post_targets])) if len(set(row.tolist())) < 4}
    blobs, files, leaks = {}, {}, {}
    key = f'world_{w + 1:02d}'

    def put(rel, data):
        blobs[f'{key}/{rel}'] = data
        files[f'{key}/{rel}'] = sha(data)
    put('evaluation.npz', npz(**ev))
    put('target_flags.npz', npz(**flags))
    assign = {k: np.asarray(v, dtype=np.int8) for k, v in masks.items()}
    if not is_real.all():
        assign['real_units'] = is_real.astype(np.int8)
    put('assignments.npz', npz(**assign))
    batches = WW.schedule_batches(master, w)
    for pol in TP.POLICIES:
        frag = WW.policy_fragments(control, probe_true, effective[pol])
        require(frag.shape == (256, 144) and np.isfinite(frag).all(), 'Fragments malformed')
        post_hits = b1.exact_hits(frag, post_targets)
        pre_hits = sorted(b1.exact_hits(frag, ev['pre_target']))
        expected = sorted((192 + int(i), 128, ridx[int(i)]) for i in np.flatnonzero(effective[pol]))
        fatal_post = [h for h in post_hits if (n + h[2]) not in low_info]
        fatal_pre = [h for h in pre_hits if h not in expected and h[2] not in low_info]
        require(not fatal_post and not fatal_pre and all(h in pre_hits for h in expected),
                f'Leak check failed ({pol}, world {w + 1}): post {fatal_post[:3]}, pre {fatal_pre[:3]}')
        leaks[pol] = dict(post_hits_low_information=len(post_hits), pre_hits_low_information=len(pre_hits) - len(expected),
                          pre_hits_expected=len(expected))
        put(f'{pol}/train.npz', npz(fragments=frag))
        put(f'{pol}/schedule.json', (json.dumps(WW.schedule(pol, w + 1, batches, effective[pol]), indent=1) + '\n').encode())
    low_targets = [dict(unit_id=real[j % n], station=units[j % n]['station'], period=PERIODS[j // n]) for j in sorted(low_info)]
    meta = dict(world=w + 1, world_key=key, local_index=w, master_seed=master, layout=built['layout'], p=W['p'], windows=W,
                scale_window=cal['shared_window'], t_strata=list(TP.t_strata(w)), training_seed=WW.training_seed(master, w), units=units,
                vacated_units=fill['vacated_units'], fragments=frag_meta,
                fragment_counts=dict(probe=fill['probe'], background=fill['background'], vacated_rows=fill['vacated_rows']),
                probe_slot_order=fill['probe_slot_order'], probe_strata_order=fill['probe_strata_order'],
                released_wind_fragment=fill['released_wind_fragment'],
                probe_control_class=[rows[192 + i]['cls'] for i in range(64)], control_class_by_stratum=fill['control_class_by_stratum'],
                low_information_targets=low_targets,
                wind_reserve_stations=fill['wind_reserve_stations'], leak_checks=leaks, low_information_target_windows=len(low_info),
                probe_label_max_abs_diff_corr=probe_label_diagnostic(control, ev['pre_target']),
                realised_saturation={p: float(effective[p].sum()) / n for p in TP.POLICIES},
                non_blind_label='non-blind supplementary domain',
                evaluation_sha256=files[f'{key}/evaluation.npz'], assignments_sha256=files[f'{key}/assignments.npz'],
                policies={p: {'files': {nm: {'sha256': files[f'{key}/{p}/{nm}']} for nm in ('train.npz', 'schedule.json')}} for p in TP.POLICIES})
    put('world_metadata.json', (json.dumps(meta, indent=1) + '\n').encode())
    return blobs


def write_blobs(blobs, out_dir):
    files = {}
    for rel, data in blobs.items():
        path = Path(out_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = sha(data)
    return files


def reserve_report(built):
    """Per world, wind and solar fragments against the evaluation units over the shared window (reserves.report)."""
    daily, cal = built['daily'], built['calendar']
    out = []
    for w in range(8):
        f = built['fills'][w]
        groups = {'evaluation_units_shared_window': [], 'wind_fragment_contexts': [], 'solar_fragment_contexts': []}
        for e in built['worlds'][w]:
            if e is not None:
                for s in e['pair']:
                    groups['evaluation_units_shared_window'].append((s, C.values_in(daily.series(s), *cal['shared_window'])))
        for row, fr in f['rows'].items():
            groups[f'{fr["cls"]}_fragment_contexts'].append((fr['station'], C.values_in(daily.series(fr['station']), *fr['context'])))
        rec = dict(w=w)
        for name, xs in groups.items():
            if not xs:
                rec[name] = dict(n=0)
                continue
            x = np.array([v for _, v in xs], np.float64)
            scale = np.mean(np.abs(x[:, 7:] - x[:, :-7]), axis=1)
            cv = x.std(axis=1) / np.where(x.mean(axis=1) != 0, np.abs(x.mean(axis=1)), np.nan)
            regions = {}
            for s, _ in xs:
                cls = 'wind' if s in built['candidates']['wind'] else 'solar'
                rg = built['candidates'][cls][s]['region']
                regions[rg] = regions.get(rg, 0) + 1
            rec[name] = dict(n=len(xs), scale_lag7_median=float(np.median(scale)), cv_median=float(np.nanmedian(cv)),
                             share_days_le_zero_mean=float(np.mean(x <= 0)), regions=dict(sorted(regions.items())))
        out.append(rec)
    return out


def summary(built):
    return dict(P=built['P'], strata=built['bounds'], layout=built.get('layout'), history=built['history'],
                fragment_statistics=built.get('fragment_statistics'),
                wind_sequence=built['wind_sequence'], solar_sequence=built['solar_sequence'],
                worlds=[[None if e is None else dict(pair=e['pair'], stratum=e['stratum'], k=e['k'], r=e['r']) for e in wp] for wp in built['worlds']],
                fragments=[{str(r): [f['cls'], f['station'], f['k']] for r, f in sorted(fl['rows'].items())} for fl in built['fills']],
                fragment_counts=[dict(w=w, probe=fl['probe'], background=fl['background'], vacated_rows=fl['vacated_rows'],
                                      wind_reserve_stations=fl['wind_reserve_stations']) for w, fl in enumerate(built['fills'])])


def formal_acquisition_check(acq, rec):
    """formal_mode (review S4): the acquisition outputs (already checked against acquisition_manifest.json by A.load) come from
    a formal run of the frozen acquisition code under the frozen design that passed the newest-month start gate."""
    man = acq['manifest']
    require(man['mode'] == 'formal' and acq['report']['mode'] == 'formal', 'The acquisition is not a formal run')
    require(man['code_sha256'] == rec['code_files']['scripts/acquire_wind_v01.py'], 'The acquisition code differs from the freeze record')
    require(man['design_sha256'] == rec['design']['sha256'] == acq['report']['design_sha256'], 'The acquisition design differs from the freeze record')
    require(bool(acq['report'].get('newest_month_gate')), 'The acquisition carries no newest-month start-gate record')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('recount', 'rehearsal', 'formal'))
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    design_bytes = A.DESIGN.read_bytes()
    design = json.loads(design_bytes)
    rec = None
    if a.mode == 'formal':
        import wind_freeze_v01 as F
        require(design['status'].startswith('frozen'), 'The design is not frozen')
        rec = F.check_record()   # design, code, numpy, master seed and the calendar of the code against the design (review N9)
    acq = A.load(a.acq, a.mode)   # every acquisition output checked against acquisition_manifest.json (review S4)
    require(acq['report']['mode'] == a.mode, 'The acquisition folder holds another mode')
    if rec is not None:
        formal_acquisition_check(acq, rec)
    acq_pin = dict(folder=str(a.acq), manifest_sha256=acq['manifest_sha256'], files=acq['manifest']['files'])
    require(not a.out.exists(), 'Output exists')
    created = datetime.now(timezone.utc).isoformat()
    if a.mode == 'recount':
        built = construct(design, acq, capacity=True)
        rep = dict(status='recount_capacity', created_utc=created, mode=a.mode, P_greedy=built['P'], strata=built['bounds'],
                   note='worlds built as if every formed pair passed A (no value after the cutoff is read); fragment counts per block, '
                        'class and k under the decided fill order (probe slots in the order of key [9, w]); pools = every acceptable '
                        'candidate of the sequence; control_class_by_stratum per world and summed over the worlds',
                   wind_sequence=built['wind_sequence'], solar_sequence=built['solar_sequence'], capacity=built['capacity'],
                   control_class_by_stratum_total={lay: class_totals([x['control_class_by_stratum'] for x in ws]) for lay, ws in built['capacity'].items()
                                                   if isinstance(ws, list) and all('control_class_by_stratum' in x for x in ws)},
                   design_sha256=sha(design_bytes), builder_sha256=sha(Path(__file__).read_bytes()), numpy_version=np.__version__,
                   acquisition=acq_pin)
        a.out.mkdir(parents=True)
        (a.out / 'capacity_report.json').write_text(json.dumps(rep, indent=1) + '\n')
        print(json.dumps(dict(P_greedy=rep['P_greedy'], strata=rep['strata']), indent=1))
        return
    try:
        built = construct(design, acq)
    except A.DomainStop as e:
        a.out.mkdir(parents=True)
        (a.out / 'stop_report.json').write_text(json.dumps(dict(status='stopped', reason=str(e), utc=created), indent=1) + '\n')
        print(json.dumps(dict(status='stopped', reason=str(e)[:500])))
        sys.exit(5)
    blobs = {}
    for w in range(8):
        blobs.update(world_blobs(built, w))   # every world passes its leak checks before anything is written
    a.out.mkdir(parents=True)
    files = write_blobs(blobs, a.out)
    s = summary(built)
    metas = [json.loads(blobs[f'world_{w + 1:02d}/world_metadata.json']) for w in range(8)]
    manifest = dict(status='built', created_utc=created, mode=a.mode, layout=built['layout'], worlds=8, P=built['P'], strata=built['bounds'],
                    layout_history=built['history'], fragment_counts=s['fragment_counts'], reserve_report=reserve_report(built),
                    leak_checks=[dict(w=w, low_information_target_windows=m['low_information_target_windows'], low_information_targets=m['low_information_targets'],
                                      policies=m['leak_checks']) for w, m in enumerate(metas)],
                    control_class=dict(per_world=[dict(w=w, strata_order=m['probe_strata_order'], strata=m['control_class_by_stratum']) for w, m in enumerate(metas)],
                                       by_stratum=class_totals([m['control_class_by_stratum'] for m in metas])),
                    probe_label_max_abs_diff_corr=[m['probe_label_max_abs_diff_corr'] for m in metas],
                    released_wind_fragments=[m['released_wind_fragment'] for m in metas],
                    zero_day_share_of_history_fragments=[dict(w=w, units_above_0_1=sorted({u['station'] for u in m['units'] if max(u['zero_day_share'].values()) > 0.1}),
                                                              max=max(max(u['zero_day_share'].values()) for u in m['units'])) for w, m in enumerate(metas)],
                    acquisition=acq_pin,
                    wind_sequence=built['wind_sequence'], solar_sequence=built['solar_sequence'],
                    non_blind_label='non-blind supplementary domain', design_sha256=sha(design_bytes),
                    builder_sha256=sha(Path(__file__).read_bytes()), acquisition_code_sha256=A.CODE_SHA, numpy_version=np.__version__, files=files)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (a.out / 'selection_summary.json').write_text(json.dumps(s) + '\n')
    print(json.dumps({k: manifest[k] for k in ('layout', 'P', 'strata', 'fragment_counts')}, indent=1))


if __name__ == '__main__':
    main()
