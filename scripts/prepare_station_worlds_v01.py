"""World construction for the TPAMI station domains (USGS discharge, GHCN TMAX): draft for review.

Input: the acquisition outputs (candidates.json, screening_log.json, passed_pairs.json, acquisition_report.json) and the
cached client for reserve values. A domain adapter supplies what differs between domains: the value request, the S2 rule,
the screening view (GHCN: a value with a non-empty QFLAG counts as missing in the S rules; arrays keep the published
value) and the similarity transform (USGS log1p, GHCN raw). Steps (protocol/usgs_design_v01.json,
protocol/ghcn_design_v01.json): world count W, quartile strata over the first
32W passed pairs, worlds (key [3, stratum]), main reserves (previous-year probe windows; tiers and turn order; reuse; W
reduced when a world cannot be filled), bridge reserves for w = 0..3 (same-date windows, >= 100 km), evaluation arrays,
the 256 control fragments, C_sd for the bridge, the eight policies (scripts/tpami_policies_v01.py), the Block-1 leak
checks (target windows with fewer than 4 distinct values recorded, not fatal), schedules and training seeds.
Usage: python3 prepare_station_worlds_v01.py --domain {usgs,ghcn} --mode {formal,rehearsal} --acq DIR --out DIR
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse, hashlib, io, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import tpami_wiki_worlds_v01 as WW
import prepare_real_exposure_v01 as b1
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G

PERIODS = ('pre', 'post_near', 'post_far')
BRIDGE_WORLDS = 4
BRIDGE_MIN_KM = 100.0


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def arr(series, a, b):
    v = C.values_in(series, a, b)
    require(all(x is not None for x in v), f'Missing value inside a used window {a}..{b}')
    return np.asarray(v, dtype=np.float32)


def window(series, w):
    return np.concatenate([arr(series, *w['context']), arr(series, *w['label'])])


def diff_corr(x, y, transform):
    u, v = np.diff(transform(np.asarray(x, np.float64))), np.diff(transform(np.asarray(y, np.float64)))
    u, v = u - u.mean(), v - v.mean()
    den = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / den) if den > 0 else 0.0


def log1p_nonnegative(x):
    return np.log1p(np.clip(x, 0.0, None))   # published discharge can be negative at tidal sites


class UsgsAdapter:
    """USGS daily discharge: the published values serve both the S rules and the arrays; similarity on log1p values."""
    name, design_path = 'usgs', U.DESIGN
    s2 = staticmethod(U.s2_usgs)
    transform = staticmethod(log1p_nonnegative)

    def __init__(self, stations):
        self.series_ids = {s['id']: s['series_id'] for s in stations}

    def fetch(self, client, ids, start, end):
        values, dup, _ = U.daily(client, ids, {x: self.series_ids[x] for x in ids}, start, end)
        return values, values, dup


class GhcnAdapter:
    """GHCN-Daily TMAX: the S rules read the screening view (flagged value = missing); the arrays keep the published
    values; similarity on raw values."""
    name, design_path = 'ghcn', G.DESIGN
    s2 = staticmethod(G.s2_ghcn)
    transform = staticmethod(lambda x: np.asarray(x, np.float64))

    def __init__(self, stations):
        pass

    def fetch(self, client, ids, start, end):
        values, flagged, dup = G.daily(client, ids, start, end)
        return values, {s: G.screening_view(values[s], flagged[s]) for s in ids}, dup


ADAPTERS = dict(usgs=UsgsAdapter, ghcn=GhcnAdapter)


class Reserves:
    """Reserve candidate sequence (tiers 1-3) and lazily fetched reserve series with the reserve S rules."""

    def __init__(self, client, design, shift, candidates, log, evaluation_ids, adapter):
        self.client, self.design, self.shift, self.adapter = client, design, shift, adapter
        master = design['master_seed']
        st = {s['id']: s for s in candidates['stations']}
        self.stations = st
        in_pairs = {m for p in candidates['pairs'] for m in p['pair']}
        perm = C.rng(master, 6).permutation(len(st))
        ids = sorted(st)
        tier1 = [ids[int(i)] for i in perm if ids[int(i)] not in in_pairs]
        screened = [r for r in log if 'fetched_after_stop' not in r]
        screened_ids = {tuple(r['pair']) for r in screened}
        self.fetch_failed = {m for r in screened if 'fetch_error' in r for m in r['pair']}   # never requested again
        tier2 = [m for r in screened for m in r['pair'] if m not in evaluation_ids and m not in self.fetch_failed]
        tier3 = [m for p in candidates['pairs'] if tuple(p['pair']) not in screened_ids for m in p['pair']]
        seen, self.sequence = set(), []
        for s in tier1 + tier2 + tier3:
            if s not in seen and s not in evaluation_ids and s not in self.fetch_failed:
                seen.add(s); self.sequence.append(s)
        self.tiers = dict(tier1=len(tier1), tier2=len(tier2), tier3=len(tier3))
        self.failures_file = Path(client.cache) / 'station_failures.json' if hasattr(client, 'cache') else None
        known = set(json.loads(self.failures_file.read_text())) if self.failures_file and self.failures_file.exists() else set()
        self.sequence = [x for x in self.sequence if x not in known]   # a station that failed once is never requested again
        self.cache, self.station_failures = {}, set(known)
        W = C.shift_windows(design['windows'], shift)
        self.W = W
        d0 = W['data_range'][0]
        self.fetch_window = (d0, C.shift_date('2026-05-16', shift))
        self.main_rules, self.bridge_rules, self.bridge_label = C.reserve_rules(W, shift)

    def _load(self, s):
        if s not in self.cache:
            k = self.sequence.index(s) if s in self.sequence else 0
            batch = [x for x in self.sequence[k:k + U.BATCH_STATIONS] if x not in self.cache] or [s]
            if s not in batch:
                batch = [s] + batch[:U.BATCH_STATIONS - 1]
            try:
                values, screen, dup = self.adapter.fetch(self.client, sorted(batch), *self.fetch_window)
            except U.FetchError:   # isolate the failing station: one request per station, failures recorded by the client
                values, screen, dup = {}, {}, {}
                for x in batch:
                    try:
                        v, sc, d = self.adapter.fetch(self.client, [x], *self.fetch_window)
                        values[x], screen[x], dup[x] = v[x], sc[x], d[x]
                    except U.FetchError:
                        values[x], screen[x], dup[x] = None, None, True
                        self.station_failures.add(x)
                        if self.failures_file:
                            self.failures_file.write_text(json.dumps(sorted(self.station_failures)) + '\n')
            for x in batch:
                self.cache[x] = None if dup[x] or values[x] is None else (values[x], screen[x])
        return self.cache[s]

    def series(self, s):
        """Published values (arrays and rule A)."""
        c = self._load(s)
        return None if c is None else c[0]

    def screening(self, s):
        """Values as the S rules read them."""
        c = self._load(s)
        return None if c is None else c[1]

    def passes_main(self, s):
        x = self.screening(s)
        return x is not None and C.screen(x, self.main_rules, self.adapter.s2)[0]

    def passes_bridge(self, s):
        x = self.screening(s)
        return x is not None and C.screen(x, self.bridge_rules, self.adapter.s2)[0] and C.available(self.series(s), *self.bridge_label)


def build_worlds(passed, W_count, master, pre_context, transform):
    use = passed[:32 * W_count]
    for p in use:
        a, b = p['pair']
        p['similarity'] = diff_corr(C.values_in(p['series'][a], *pre_context), C.values_in(p['series'][b], *pre_context), transform)
    ranked = sorted(use, key=lambda p: (p['similarity'], p['order']))
    n = 8 * W_count
    strata = [ranked[n * s:n * s + n] for s in range(4)]
    cuts = [strata[s][-1]['similarity'] for s in range(3)]
    worlds = [[None] * 32 for _ in range(W_count)]
    for s in range(4):
        perm = C.rng(master, 3, s).permutation(n)
        for w in range(W_count):
            for k in range(8):
                worlds[w][8 * s + k] = dict(strata[s][int(perm[8 * w + k])], stratum=s)
    return worlds, cuts


def far_enough(res, s, units):
    st = res.stations[s]
    return min(C.haversine(st['lon'], st['lat'], u['lon'], u['lat']) for u in units) >= BRIDGE_MIN_KM


def assign_main(res, W_count, worlds_units, bridge_worlds=None):
    """Main reserves: worlds in turn take the next eligible candidate; a station serves at most once per round and at most
    twice in all. Eligible for world w: passes the main-reserve rules, lies 100 km or more from every unit of w, and, for
    w in bridge_worlds (default: w < 4, the control-bridge worlds), also passes the bridge rules, so that C_sd uses the same
    stations' same-date windows. Every reason to skip a candidate for a world is permanent within a round, so each world
    keeps a forward pointer into the candidate sequence (same result as rescanning from the start, in linear time)."""
    bridge_worlds = set(range(min(BRIDGE_WORLDS, W_count))) if bridge_worlds is None else set(bridge_worlds)
    taken, out, failed_bridge, far = {}, [[] for _ in range(W_count)], set(), {}
    seq = res.sequence

    def far_ok(w, s):
        if (w, s) not in far:
            far[(w, s)] = far_enough(res, s, worlds_units[w])
        return far[(w, s)]
    for round_ in (1, 2):
        ptr = [0] * W_count
        progress = True
        while progress and any(len(o) < 64 for o in out):
            progress = False
            for w in range(W_count):
                if len(out[w]) >= 64:
                    continue
                while ptr[w] < len(seq):
                    s = seq[ptr[w]]
                    ptr[w] += 1
                    if taken.get(s, 0) >= round_ or s in out[w] or not far_ok(w, s):
                        continue
                    if not res.passes_main(s):
                        taken[s] = 99   # fails the reserve rules; never reconsidered
                        continue
                    if w in bridge_worlds:
                        if s in failed_bridge:
                            continue
                        if not res.passes_bridge(s):
                            failed_bridge.add(s); continue   # still eligible for the other worlds
                    out[w].append(s); taken[s] = taken.get(s, 0) + 1; progress = True
                    break
        if all(len(o) == 64 for o in out):
            break
    return out, taken


def construct(design, mode, acq_dir, client, domain='usgs'):
    shift = C.REHEARSAL_SHIFT_DAYS if mode == 'rehearsal' else 0
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    master = design['master_seed']
    acq = Path(acq_dir)
    candidates = json.loads((acq / 'candidates.json').read_text())
    adapter = ADAPTERS[domain](candidates['stations'])
    transform = adapter.transform
    log = json.loads((acq / 'screening_log.json').read_text())
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    W = C.shift_windows(design['windows'], shift)
    W_count = min(16, len(passed) // 32)
    history = []
    while W_count >= 8:
        worlds, cuts = build_worlds([dict(p) for p in passed], W_count, master, W['pre_context'], transform)
        eval_ids = {m for wp in worlds for p in wp for m in p['pair']}
        res = Reserves(client, design, shift, candidates, log, eval_ids, adapter)
        st = res.stations
        worlds_units = [[dict(id=p['pair'][j], lon=st[p['pair'][j]]['lon'], lat=st[p['pair'][j]]['lat']) for p in wp for j in (0, 1)] for wp in worlds]
        bridge_worlds = set(range(min(BRIDGE_WORLDS, W_count)))
        while True:
            main, taken = assign_main(res, W_count, worlds_units, bridge_worlds)
            short = {w for w in bridge_worlds if len(main[w]) < 64}
            if not short:
                break
            bridge_worlds -= short   # too few bridge-eligible reserves: that world loses its bridge, the domain keeps the world
        history.append(dict(W=W_count, filled=[len(o) for o in main], bridge_dropped=sorted(set(range(min(BRIDGE_WORLDS, W_count))) - bridge_worlds),
                            reserve_station_fetch_failures=sorted(res.station_failures)))
        if all(len(o) == 64 for o in main):
            break
        W_count -= 1
    require(W_count >= 8, 'Fewer than 8 worlds can be filled: the domain stops (no rule is changed)')
    bridge = [main[w] if w in bridge_worlds else [] for w in range(min(BRIDGE_WORLDS, W_count))]   # the same stations, same-date windows
    return dict(W=W_count, history=history, worlds=worlds, cuts=cuts, main=main, bridge=bridge, reserves=res, windows=W, master=master,
                domain=domain)


def world_blobs(built, w):
    """Arrays, policies, leak checks and metadata of world w as {relative path: bytes}; nothing is written, so a failed
    leak check leaves no partial world on disk."""
    W, master, res = built['windows'], built['master'], built['reserves']
    pairs = built['worlds'][w]
    units = []
    for p in pairs:
        for j in (0, 1):
            units.append(dict(unit_id=len(units), pair_id=len(units) // 2, stratum=p['stratum'], station=p['pair'][j],
                              similarity=p['similarity'], distance_km=p['distance_km'], screening_order=p['order']))
    X = [p['series'][p['pair'][j]] for p in pairs for j in (0, 1)]
    ev = {}
    for per in PERIODS:
        ev[per + '_context'] = np.stack([arr(x, *W[per + '_context']) for x in X])
        ev[per + '_target'] = np.stack([arr(x, *W[per + '_target']) for x in X])
    pc = ev['pre_context'].astype(np.float64)
    ev['scale_lag7_fixed_pre_context'] = np.mean(np.abs(pc[:, 7:] - pc[:, :-7]), axis=1).astype(np.float32)
    require((ev['scale_lag7_fixed_pre_context'] > 0).all(), 'Invalid fixed scale')
    R = [res.series(s) for s in built['main'][w]]
    control = np.concatenate([np.stack([window(r, W['train_background_reserve']) for r in R]),
                              np.stack([window(x, W['train_early_history_eval']) for x in X]),
                              np.stack([window(x, W['train_internal_pre_context_eval']) for x in X]),
                              np.stack([window(r, W['train_probe_slot_previous_year']) for r in R])]).astype(np.float32)
    probe_true = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1)
    masks = TP.masks(master, w)
    inputs = {pol: control for pol in TP.POLICIES}
    bridge_ok = w < BRIDGE_WORLDS and len(built['bridge'][w]) == 64
    if bridge_ok:
        c_sd = control.copy()
        c_sd[192:] = np.stack([window(res.series(s), W['train_probe_slot_same_date_bridge']) for s in built['bridge'][w]]).astype(np.float32)
        inputs.update(C_sd=c_sd, Z_sd=c_sd, Q_sd=c_sd)
        masks = dict(masks, C_sd=masks['C'], Z_sd=masks['Z'], Q_sd=masks['Q'])
    blobs, files, leaks = {}, {}, {}
    def put(rel, data):
        blobs[f'world_{w + 1:02d}/{rel}'] = data; files[f'world_{w + 1:02d}/{rel}'] = sha(data)
    def npz(**arrays):
        buf = io.BytesIO(); np.savez(buf, **arrays); return buf.getvalue()
    put('evaluation.npz', npz(**ev))
    flag_key = 'flagged_dates' if all('flagged_dates' in p for p in pairs) else 'qualified_dates' if all('qualified_dates' in p for p in pairs) else None
    if flag_key:   # GHCN QFLAG or USGS qualifier on target days, for the preregistered masked-target sensitivity
        flags = [set(p[flag_key][p['pair'][j]]) for p in pairs for j in (0, 1)]
        put('target_flags.npz', npz(**{per + '_target': np.array([[d in f for d in C.dates(*W[per + '_target'])] for f in flags], dtype=bool)
                                       for per in PERIODS}))
    put('assignments.npz', npz(**{k: np.asarray(v, dtype=np.int8) for k, v in masks.items()}))
    batches = WW.schedule_batches(master, w)
    post_targets = np.concatenate([ev['post_near_target'], ev['post_far_target']])
    low_info = {i for i, row in enumerate(np.concatenate([ev['pre_target'], post_targets])) if len(set(row.tolist())) < 4}
    for pol, base in inputs.items():
        frag = WW.policy_fragments(base, probe_true, masks[pol])
        require(frag.shape == (256, 144) and np.isfinite(frag).all(), 'Fragments malformed')
        post_hits = b1.exact_hits(frag, post_targets)
        pre_hits = sorted(b1.exact_hits(frag, ev['pre_target']))
        expected = sorted((192 + int(i), 128, int(i)) for i in np.flatnonzero(masks[pol]))
        fatal_post = [h for h in post_hits if (64 + h[2]) not in low_info]
        fatal_pre = [h for h in pre_hits if h not in expected and h[2] not in low_info]
        require(not fatal_post and not fatal_pre and all(h in pre_hits for h in expected), f'Leak check failed ({pol}, world {w + 1})')
        leaks[pol] = dict(post_hits_low_information=len(post_hits) - len(fatal_post), pre_hits_low_information=len(pre_hits) - len(expected))
        put(f'{pol}/train.npz', npz(fragments=frag))
        put(f'{pol}/schedule.json', (json.dumps(WW.schedule(pol, w + 1, batches, masks[pol]), indent=1) + '\n').encode())
    meta = dict(world=w + 1, world_key=f'world_{w + 1:02d}', local_index=w, master_seed=master, t_strata=list(TP.t_strata(w)),
                training_seed=WW.training_seed(master, w), units=units, reserves=built['main'][w],
                bridge_reserves=built['bridge'][w] if bridge_ok else None, bridge_reserves_are_main_reserves=bridge_ok, bridge=bridge_ok, leak_checks=leaks,
                evaluation_sha256=files[f'world_{w + 1:02d}/evaluation.npz'], assignments_sha256=files[f'world_{w + 1:02d}/assignments.npz'],
                policies={pol: {'files': {n: {'sha256': files[f'world_{w + 1:02d}/{pol}/{n}']} for n in ('train.npz', 'schedule.json')}} for pol in inputs})
    put('world_metadata.json', (json.dumps(meta, indent=1) + '\n').encode())
    return blobs


def write_blobs(blobs, out_dir):
    files = {}
    for rel, data in blobs.items():
        path = Path(out_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data); files[rel] = sha(data)
    return files


def world_files(built, w, out_dir):
    """Builds world w and writes it (all its checks pass first); returns the manifest entries."""
    return write_blobs(world_blobs(built, w), out_dir)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=sorted(ADAPTERS))
    ap.add_argument('--mode', required=True, choices=('formal', 'rehearsal'))
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    design_path = ADAPTERS[a.domain].design_path
    design = json.loads(design_path.read_text())
    deadline = None
    if a.mode == 'formal':
        import station_freeze_v01 as F
        require(design['status'].startswith('frozen'), 'The design is not frozen')
        F.check_record(a.domain)
        acq_report = json.loads((a.acq / 'acquisition_report.json').read_text())
        require(acq_report['mode'] == 'formal', 'The acquisition folder does not hold a formal acquisition')
        if a.domain == 'ghcn':   # reserve requests fall inside the same 72-hour download window
            start = datetime.fromisoformat(json.loads((a.acq / 'raw/formal_start.json').read_text())['start_utc'])
            deadline = start + timedelta(hours=G.DEADLINE_HOURS)
    require(not a.out.exists(), 'Output exists')
    client = U.Client(a.acq / 'raw', deadline=deadline)
    built = construct(design, a.mode, a.acq, client, a.domain)
    blobs = {}
    for w in range(built['W']):
        blobs.update(world_blobs(built, w))   # every world passes its leak checks before anything is written
    a.out.mkdir(parents=True)
    files = write_blobs(blobs, a.out)
    manifest = dict(status='built', created_utc=datetime.now(timezone.utc).isoformat(), domain=a.domain, mode=a.mode, worlds=built['W'],
                    world_count_history=built['history'], similarity_stratum_upper_bounds=built['cuts'],
                    reserve_tiers=built['reserves'].tiers, reserves_used_twice=sum(1 for s in set(sum(built['main'], [])) if sum(s in m for m in built['main']) > 1),
                    bridge_worlds=[w for w in range(BRIDGE_WORLDS) if len(built['bridge'][w]) == 64],
                    design_sha256=sha(design_path.read_bytes()), builder_sha256=sha(Path(__file__).read_bytes()), files=files)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps({k: manifest[k] for k in ('worlds', 'world_count_history', 'similarity_stratum_upper_bounds', 'reserve_tiers', 'bridge_worlds')}, indent=1))


if __name__ == '__main__':
    main()
