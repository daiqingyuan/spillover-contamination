"""Shared, domain-independent steps of the TPAMI station domains (USGS discharge, GHCN TMAX): draft for review.

Pure functions; no network. Pairing by mutual nearest neighbour (haversine, R = 6371.0088 km, ties to the smaller id),
tiers and candidate order, the screening rules S1-S4, the degenerate-pair rule and the availability rule A on daily
series given as {iso_date: value or None}, the date-shift used by the 2020 rehearsal, and the key-based permutations.
Window and fragment construction reuse the frozen Block-1 helpers (scripts/prepare_real_exposure_v01.py).
"""
from datetime import date, timedelta
import math

import numpy as np

R_EARTH = 6371.0088
REHEARSAL_SHIFT_DAYS = 2191   # 2026-05-01 -> 2020-05-01 (window lengths unchanged)


def rng(master, *key):
    return np.random.default_rng(np.random.SeedSequence([master, *key]))


def haversine(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(min(1.0, math.sqrt(h)))


def _unit_vectors(lon, lat):
    lon, lat = np.radians(np.asarray(lon, dtype=np.float64)), np.radians(np.asarray(lat, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def nearest_neighbours(stations, group_key=None, chunk=2048):
    """stations: list of dict(id, lon, lat[, group]). For each station, its nearest other station (within the same group
    if group_key is given) by haversine distance, ties to the smaller id. Candidates are found by chord distance on
    unit vectors (monotone in great-circle distance); the reported distance is the haversine of the published
    coordinates. Returns {id: (distance_km, neighbour_id)}."""
    out = {}
    groups = {}
    for s in stations:
        groups.setdefault(s.get(group_key) if group_key else None, []).append(s)
    for members in groups.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda s: s['id'])
        ids = [s['id'] for s in members]
        V = _unit_vectors([s['lon'] for s in members], [s['lat'] for s in members])
        for a in range(0, len(members), chunk):
            block = V[a:a + chunk]
            d2 = np.maximum(0.0, 2.0 - 2.0 * block @ V.T)          # squared chord distance
            for r in range(block.shape[0]):
                i = a + r
                d2[r, i] = np.inf
                m = d2[r].min()
                # squared chord from the dot product carries absolute errors near 1e-16; every station within 1e-12 of the
                # minimum (a few metres for close pairs) is decided by the exact haversine of the published coordinates
                cand = np.flatnonzero(d2[r] <= m + 1e-12)
                best = min((haversine(members[i]['lon'], members[i]['lat'], members[j]['lon'], members[j]['lat']), ids[j]) for j in cand)
                out[ids[i]] = best
    return out


def mutual_pairs(stations, group_key=None, tier_bounds=(50.0, 100.0)):
    """Mutual nearest-neighbour pairs with distance <= the last tier bound, as (id0, id1, distance, tier), id0 < id1;
    tier 1 for distance <= tier_bounds[0], tier 2 for tier_bounds[0] < distance <= tier_bounds[1]."""
    nn = nearest_neighbours(stations, group_key)
    pairs = set()
    for a, (d, b) in nn.items():
        if nn.get(b, (None, None))[1] == a:
            pairs.add((min(a, b), max(a, b), d))
    out = []
    for a, b, d in sorted(pairs):
        if d <= tier_bounds[0]:
            out.append((a, b, d, 1))
        elif d <= tier_bounds[1]:
            out.append((a, b, d, 2))
    return out


def candidate_order(pairs, master):
    """Tier 1 in canonical order (sorted by (smaller id, larger id)) permuted with key [5, 1], then tier 2 with [5, 2]."""
    ordered = []
    for tier in (1, 2):
        t = sorted((p for p in pairs if p[3] == tier), key=lambda p: (p[0], p[1]))
        perm = rng(master, 5, tier).permutation(len(t)) if t else []
        ordered += [t[int(i)] for i in perm]
    return ordered


def shift_date(iso, days):
    return (date.fromisoformat(iso) - timedelta(days=days)).isoformat()


def shift_windows(windows, days):
    """Every date of a (nested) window specification shifted back by `days` (rehearsal)."""
    if isinstance(windows, dict):
        return {k: shift_windows(v, days) for k, v in windows.items()}
    if isinstance(windows, list):
        return [shift_windows(v, days) for v in windows]
    if isinstance(windows, str) and len(windows) == 10 and windows[4] == '-' and windows[7] == '-':
        return shift_date(windows, days)
    return windows


def dates(a, b):
    d, end = date.fromisoformat(a), date.fromisoformat(b)
    out = []
    while d <= end:
        out.append(d.isoformat()); d += timedelta(days=1)
    return out


def values_in(series, a, b):
    """Values of a daily series over [a, b] (None where there is no record)."""
    return [series.get(d) for d in dates(a, b)]


def complete(series, a, b):
    return all(v is not None for v in values_in(series, a, b))


def completeness(series, a, b):
    v = values_in(series, a, b)
    return sum(x is not None for x in v) / len(v)


def lag7_mae(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(np.abs(x[7:] - x[:-7])))


def longest_identical_run(x):
    best = run = 1
    for i in range(1, len(x)):
        run = run + 1 if x[i] == x[i - 1] else 1
        best = max(best, run)
    return best if len(x) else 0


def screen(series, rules, s2):
    """S1-S4 for one series. rules: dict(full=[(a, b), ...], overall=(a, b), overall_min=0.95, context=(a, b)). s2(context
    values) -> (passed, detail). Returns (passed, {rule: passed}) without reading any date outside the given windows."""
    res = {}
    res['S1'] = all(complete(series, a, b) for a, b in rules['full']) and completeness(series, *rules['overall']) >= rules['overall_min']
    ctx = values_in(series, *rules['context'])
    if any(v is None for v in ctx):
        res.update(S2=False, S3=False, S4=False)
    else:
        res['S2'] = bool(s2(ctx))
        res['S3'] = lag7_mae(ctx) > 0
        res['S4'] = longest_identical_run(ctx) < 10
    return all(res.values()), res


def degenerate(series_a, series_b, a, b, nonzero_only=True):
    """Share of days with identical values (non-zero if nonzero_only) among days on which both have records >= 50%."""
    both = [(x, y) for x, y in zip(values_in(series_a, a, b), values_in(series_b, a, b)) if x is not None and y is not None]
    if not both:
        return True
    same = sum(1 for x, y in both if x == y and (not nonzero_only or x != 0))
    return same / len(both) >= 0.5


def available(series, a, b):
    """Rule A: a record on every date of [a, b]; values are not read."""
    return all(d in series and series[d] is not None for d in dates(a, b))


def missing_dates(series, a, b):
    """Dates of [a, b] without a record (for the report of units removed by rule A)."""
    return [d for d in dates(a, b) if series.get(d) is None]


def reserve_rules(W, shift):
    """Main-reserve and bridge-reserve S rules of the designs ('screening_rules_reserve') from the shifted windows, and the
    bridge label window that rule A checks (existence only)."""
    d0, cutoff = W['data_range'][0], shift_date('2026-04-30', shift)
    bg, py, sd = W['train_background_reserve'], W['train_probe_slot_previous_year'], W['train_probe_slot_same_date_bridge']
    main = dict(full=[(bg['context'][0], bg['label'][1]), (py['context'][0], py['label'][1])], overall=(d0, cutoff), overall_min=0.95,
                context=tuple(py['context']))
    bridge = dict(full=[tuple(sd['context'])], overall=tuple(sd['context']), overall_min=1.0, context=tuple(sd['context']))
    return main, bridge, tuple(sd['label'])


def feasibility_trial(pairs, stations, master, fetch, s2, ev, reserve_main, deg_window, nonzero_only, errors, batch_pairs=5, batch_stations=10,
                      transform=None):
    """Feasibility trial of the designs: 200 candidate pairs (key [7, 1], over the candidate order) and 200 tier-1 reserve
    stations (stations in no candidate pair, sorted by id; key [7, 2]). fetch(ids) returns (published values, screening view,
    duplicate flags) through the screening cutoff only. Returns pass counts per rule; nothing else is kept."""
    in_pairs = {m for p in pairs for m in p[:2]}
    pool = sorted(s['id'] for s in stations if s['id'] not in in_pairs)
    sample = [pairs[i] for i in sorted(int(i) for i in rng(master, 7, 1).permutation(len(pairs))[:200])]
    reserves = [pool[i] for i in sorted(int(i) for i in rng(master, 7, 2).permutation(len(pool))[:200])]
    pc = dict(S1=0, S2=0, S3=0, S4=0, member_passed=0, duplicate_dates=0, both_members_S=0, not_degenerate=0, not_copied=0, not_time_shifted=0,
              pair_passed=0, fetch_failed=0)
    for k in range(0, len(sample), batch_pairs):
        batch = sample[k:k + batch_pairs]
        try:
            _, view, dup = fetch(sorted({p[0] for p in batch} | {p[1] for p in batch}))
        except errors:
            pc['fetch_failed'] += len(batch)
            continue
        for p in batch:
            res = []
            for s in p[:2]:
                if dup[s] or view[s] is None:
                    pc['duplicate_dates'] += bool(dup[s]); res.append(False); continue
                ok, r = screen(view[s], ev, s2)
                for name in ('S1', 'S2', 'S3', 'S4'):
                    pc[name] += r[name]
                pc['member_passed'] += ok; res.append(ok)
            nd = not any(dup[s] for s in p[:2]) and not degenerate(view[p[0]], view[p[1]], *deg_window, nonzero_only=nonzero_only)
            nc = not any(dup[s] for s in p[:2]) and not copied_record(view[p[0]], view[p[1]], *deg_window, nonzero_only=nonzero_only)
            na = not any(dup[s] for s in p[:2]) and not alignment(view[p[0]], view[p[1]], *deg_window, transform=transform)[0]
            pc['both_members_S'] += all(res); pc['not_degenerate'] += nd; pc['not_copied'] += nc; pc['not_time_shifted'] += na
            pc['pair_passed'] += all(res) and nd and nc and na
    rc = dict(S1=0, S2=0, S3=0, S4=0, passed=0, duplicate_dates=0, fetch_failed=0)
    for k in range(0, len(reserves), batch_stations):
        ids = reserves[k:k + batch_stations]
        try:
            _, view, dup = fetch(ids)
        except errors:
            rc['fetch_failed'] += len(ids)
            continue
        for s in ids:
            if dup[s] or view[s] is None:
                rc['duplicate_dates'] += bool(dup[s]); continue
            ok, r = screen(view[s], reserve_main, s2)
            for name in ('S1', 'S2', 'S3', 'S4'):
                rc[name] += r[name]
            rc['passed'] += ok
    return dict(sampled_pairs=len(sample), sampled_members=2 * len(sample), pair_counts=pc, sampled_reserves=len(reserves), reserve_counts=rc,
                reserve_pool=len(pool), note='member counts are out of sampled_members; pair counts out of sampled_pairs; rule A is not '
                                             'checked (values after the screening cutoff are not requested)')


def longest_lagged_identical_run(series_a, series_b, a, b, max_lag=3, nonzero_only=False):
    """Longest run of consecutive days in [a, b] on which A's value equals B's value lag days earlier, over lags -max_lag..max_lag
    (missing values break a run; with nonzero_only, so do zeros). Detects shared or copied records, such as a cooperative
    observer's morning reading of a neighbouring station's maximum (lag 1)."""
    x = np.array([np.nan if v is None else v for v in values_in(series_a, a, b)], dtype=float)
    y = np.array([np.nan if v is None else v for v in values_in(series_b, a, b)], dtype=float)
    best = 0
    for lag in range(-max_lag, max_lag + 1):
        u, v = (x[lag:], y[:len(y) - lag]) if lag >= 0 else (x[:lag], y[-lag:])
        eq = (u == v) & ~np.isnan(u)
        if nonzero_only:
            eq &= u != 0
        if eq.any():
            edges = np.flatnonzero(np.diff(np.concatenate([[0], eq.astype(np.int8), [0]])))
            best = max(best, int((edges[1::2] - edges[0::2]).max()))
    return best


def copied_record(series_a, series_b, a, b, nonzero_only=False, min_run=8, max_lag=3):
    """Pair rule added after the 2020 rehearsal: a run of min_run or more consecutive days with identical values at some lag
    in -max_lag..max_lag over the screening period marks a shared or copied record; such a pair is dropped as degenerate."""
    return longest_lagged_identical_run(series_a, series_b, a, b, max_lag, nonzero_only) >= min_run


def lag_correlations(series_a, series_b, a, b, transform=None):
    """Pearson correlation of the members' first differences over [a, b] on the same day (0) and one day apart (-1: A's
    change against B's change one day later; +1: one day earlier); missing values (and differences touching them) are
    left out; 0 when a correlation is undefined."""
    f = transform or (lambda x: x)
    x = np.diff(f(np.array([np.nan if v is None else v for v in values_in(series_a, a, b)], dtype=float)))
    y = np.diff(f(np.array([np.nan if v is None else v for v in values_in(series_b, a, b)], dtype=float)))

    def corr(u, v):
        ok = ~np.isnan(u) & ~np.isnan(v)
        if ok.sum() < 3:
            return 0.0
        u, v = u[ok] - u[ok].mean(), v[ok] - v[ok].mean()
        den = float(np.sqrt((u * u).sum() * (v * v).sum()))
        return float((u * v).sum() / den) if den > 0 else 0.0
    return {-1: corr(x[:-1], y[1:]), 0: corr(x, y), 1: corr(x[1:], y[:-1])}


TIME_SHIFT_MARGIN = 0.1   # about three standard errors of a correlation over the screening period (~850 days)


def time_shifted(lags, margin=TIME_SHIFT_MARGIN):
    """Time-alignment rule added after the review of the 2020 rehearsal: a pair whose first differences correlate more
    strongly one day apart than on the same day, by more than the margin, is a time-shifted record (observation-day
    convention, travel time); the margin keeps pairs unrelated at every lag from being dropped by chance."""
    return max(lags[-1], lags[1]) > lags[0] + margin


RECENT_DAYS = 365


def alignment(series_a, series_b, a, b, transform=None):
    """Time-alignment check over the whole screening period [a, b] and over its last 365 days (an observation-time change
    shortly before the cutoff is not averaged away); returns (time_shifted, record)."""
    full = lag_correlations(series_a, series_b, a, b, transform)
    recent = lag_correlations(series_a, series_b, shift_date(b, RECENT_DAYS - 1), b, transform)
    return time_shifted(full) or time_shifted(recent), dict(full={str(k): v for k, v in full.items()}, recent={str(k): v for k, v in recent.items()})
