"""GHCN-Daily TMAX acquisition and screening for the TPAMI climate domain (protocol/ghcn_design_v01.json): draft.

Steps (requests cached byte for byte with URL, UTC time and SHA-256, never re-requested): ghcnd-stations.txt,
ghcnd-inventory.txt and ghcnd-version.txt; candidate stations (TMAX first year <= 2023, last year >= 2026, coordinates;
a station with more than one TMAX inventory line is excluded); global mutual-nearest-neighbour pairs, tiers and order
(scripts/tpami_domain_common_v01.py); evaluation values from the NCEI Access Data Service (daily-summaries, TMAX, metric,
attributes) in batches of at most 10 stations, screened in the logical candidate order until 512 pairs pass. A value
with a non-empty QFLAG counts as missing in S; A and the evaluation arrays use the published value.
Modes: 'formal', 'rehearsal' (dates shifted back by 2191 days; inventory years <= 2017 and >= 2020), 'feasibility'.
Usage: python3 acquire_ghcn_v01.py --mode MODE --out DIR [--limit-pairs N]
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, sys, urllib.parse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U   # cached client with the same retry and rate-limit rules

DESIGN = ROOT / 'protocol/ghcn_design_v01.json'
FILES = 'https://www.ncei.noaa.gov/pub/data/ghcn/daily/'
VALUES = 'https://www.ncei.noaa.gov/access/services/data/v1?'
BATCH_STATIONS = 10
TARGET_PAIRS = 512
DEADLINE_HOURS = 72
DOWNLOAD_DAY = '2026-11-20'   # Perth (design source.download_day)
require = U.require


def now():
    return datetime.now(timezone.utc).isoformat()


def valid_ads_csv(body):
    """A CSV whose header starts with STATION and DATE and that holds at least one data row (an HTML error page, an empty
    body or a header-only body with status 200 is rejected)."""
    lines = body[:65536].decode('utf-8', 'replace').splitlines()
    return len(lines) >= 2 and lines[0].replace('"', '').startswith('STATION,DATE')


def formal_deadline(raw, download_day, now=None):
    """GHCN download window: the formal acquisition starts on the design's download day (Perth) and has 72 hours; the start
    time is written once to raw/formal_start.json and reused after any restart (and by the world builder)."""
    now = now or datetime.now(timezone.utc)
    f = Path(raw) / 'formal_start.json'
    if f.exists():
        start = datetime.fromisoformat(json.loads(f.read_text())['start_utc'])
    else:
        perth = (now + timedelta(hours=8)).date().isoformat()
        require(perth == download_day, f'The formal GHCN acquisition starts on {download_day} (Perth), not {perth}')
        Path(raw).mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(start_utc=now.isoformat(), download_day_perth=download_day)) + '\n')
        start = now
    return start + timedelta(hours=DEADLINE_HOURS)


def stations_file(client):
    out = {}
    for line in client.get(FILES + 'ghcnd-stations.txt').decode('latin-1').splitlines():
        if len(line) < 30:
            continue
        sid, lat, lon = line[0:11].strip(), line[12:20].strip(), line[21:30].strip()
        try:
            out[sid] = (float(lat), float(lon))
        except ValueError:
            continue
    return out


def inventory_tmax(client):
    lines = {}
    for line in client.get(FILES + 'ghcnd-inventory.txt').decode('latin-1').splitlines():
        if len(line) >= 45 and line[31:35] == 'TMAX':
            lines.setdefault(line[0:11].strip(), []).append((int(line[36:40]), int(line[41:45])))
    return lines


def candidate_stations(client, first_max, last_min):
    st, inv = stations_file(client), inventory_tmax(client)
    out = []
    for sid, spans in inv.items():
        if len(spans) != 1 or sid not in st:
            continue
        first, last = spans[0]
        if first <= first_max and last >= last_min:
            lat, lon = st[sid]
            out.append(dict(id=sid, lat=lat, lon=lon))
    return sorted(out, key=lambda s: s['id'])


def daily(client, stations, start, end):
    """Published TMAX values {station: {date: value or None}}, QFLAG-flagged dates, duplicate-date flags."""
    q = urllib.parse.urlencode(dict(dataset='daily-summaries', stations=','.join(stations), startDate=start, endDate=end,
                                    dataTypes='TMAX', includeAttributes='true', units='metric', format='csv'))
    rows = list(csv.DictReader(io.StringIO(client.get(VALUES + q, validate=valid_ads_csv).decode('utf-8'))))
    out = {s: {} for s in stations}
    flagged = {s: set() for s in stations}
    dup = {s: False for s in stations}
    for r in rows:
        s, d = r.get('STATION'), (r.get('DATE') or '')[:10]
        if s not in out:
            continue
        if d in out[s]:
            dup[s] = True
        out[s][d] = U.parse_value(r.get('TMAX'))
        attrs = (r.get('TMAX_ATTRIBUTES') or '').split(',')
        if len(attrs) > 1 and attrs[1].strip():
            flagged[s].add(d)
    return out, flagged, dup


def screening_view(series, flagged):
    """S rules: a flagged value counts as missing."""
    return {d: (None if d in flagged else v) for d, v in series.items()}


def s2_ghcn(ctx):
    return True   # covered by S4 (design)


def screen_pair(pair, values, flagged, dup, ev, avail, deg_window):
    a, b = pair[0], pair[1]
    rec = dict(pair=[a, b], distance_km=pair[2], tier=pair[3])
    view = {s: screening_view(values[s], flagged[s]) for s in (a, b)}
    for name, s in (('member_0', a), ('member_1', b)):
        if dup[s]:
            rec[name] = dict(passed=False, duplicate_dates=True)
            continue
        ok, res = C.screen(view[s], ev, s2_ghcn)
        rec[name] = dict(passed=ok, **res, A=C.available(values[s], *avail))
    clean = not (dup[a] or dup[b])
    rec['degenerate'] = C.degenerate(view[a], view[b], *deg_window, nonzero_only=False) if clean else None
    rec['longest_lagged_identical_run'] = C.longest_lagged_identical_run(view[a], view[b], *deg_window) if clean else None
    rec['copied'] = rec['longest_lagged_identical_run'] >= U.C_RUN if clean else None
    shifted, lags = C.alignment(view[a], view[b], *deg_window) if clean else (None, None)
    rec['lag_correlations'] = lags
    rec['time_shifted'] = shifted
    rec['passed'] = bool(rec['member_0'].get('passed') and rec['member_1'].get('passed') and rec['degenerate'] is False
                         and rec['copied'] is False and rec['time_shifted'] is False and rec['member_0'].get('A') and rec['member_1'].get('A'))
    return rec


def acquire(client, design, mode, limit_pairs=None, collect=None, after_candidates=None):
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    master = design['master_seed']
    shift = C.REHEARSAL_SHIFT_DAYS if mode == 'rehearsal' else 0
    W, ev, avail, deg_window = U.rules(design, shift)
    years = (2017, 2020) if mode == 'rehearsal' else (2023, 2026)
    version = client.get(FILES + 'ghcnd-version.txt').decode('latin-1').strip().splitlines()[0]
    stations = candidate_stations(client, *years)
    if after_candidates:
        after_candidates()   # formal mode: the candidate stage must have come from the frozen snapshot
    pairs = C.candidate_order(C.mutual_pairs(stations), master)
    report = dict(mode=mode, shift_days=shift, started_utc=now(), ghcnd_version=version, stations=len(stations), candidate_pairs=len(pairs),
                  tier_counts={t: sum(p[3] == t for p in pairs) for t in (1, 2)})
    if mode == 'feasibility':
        end = W['pre_context'][1]   # values only through the screening cutoff

        def fetch(ids):
            values, flagged, dup = daily(client, ids, W['data_range'][0], end)
            return values, {s: screening_view(values[s], flagged[s]) for s in ids}, dup
        report.update(C.feasibility_trial(pairs, stations, master, fetch, s2_ghcn, ev, C.reserve_rules(W, shift)[0], deg_window, False,
                                          (U.FetchError,)), finished_utc=now())
        return report
    log, passed, k = [], [], 0
    target = limit_pairs or TARGET_PAIRS
    while k < len(pairs) and len(passed) < target:
        batch = pairs[k:k + BATCH_STATIONS // 2]
        ids = sorted({p[0] for p in batch} | {p[1] for p in batch})
        try:
            values, flagged, dup = daily(client, ids, *W['data_range'])
        except U.FetchError as e:
            log += [dict(pair=[p[0], p[1]], passed=False, fetch_error=str(e), order=k + j) for j, p in enumerate(batch)]
            k += len(batch)
            continue
        for j, p in enumerate(batch):
            if len(passed) >= target:
                log += [dict(pair=[q[0], q[1]], fetched_after_stop=True) for q in batch[j:]]
                break
            rec = screen_pair(p, values, flagged, dup, ev, avail, deg_window)
            rec['order'] = k + j
            log.append(rec)
            if rec['passed']:
                passed.append(dict(order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3], series={s: values[s] for s in p[:2]},
                                   flagged_dates={s: sorted(flagged[s]) for s in p[:2]}))
            elif collect is not None and U.removed_by_a_only(rec):
                collect.setdefault('a_removed', []).append(dict(
                    order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3], series={s: values[s] for s in p[:2]},
                    flagged_dates={s: sorted(flagged[s]) for s in p[:2]}, missing_target_dates={s: C.missing_dates(values[s], *avail) for s in p[:2]}))
        k += len(batch)
    report.update(screened=sum(1 for r in log if 'fetched_after_stop' not in r), passed=len(passed), finished_utc=now(), exhausted=len(passed) < target)
    candidates = dict(stations=stations, pairs=[dict(order=i, pair=[p[0], p[1]], distance_km=p[2], tier=p[3]) for i, p in enumerate(pairs)])
    return report, log, passed, candidates


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('formal', 'rehearsal', 'feasibility'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit-pairs', type=int)
    a = ap.parse_args(argv)
    require(a.mode != 'formal' or a.limit_pairs is None, '--limit-pairs is not allowed in formal mode')
    design = json.loads(DESIGN.read_text())
    rec, deadline = None, None
    if a.mode == 'formal':
        import station_freeze_v01 as F   # checks design, code and numpy against the freeze record; seeds the pinned snapshot
        require(design['status'].startswith('frozen'), 'The GHCN design is not frozen')
        rec = F.formal_setup('ghcn', a.out / 'raw')
        deadline = formal_deadline(a.out / 'raw', DOWNLOAD_DAY)   # design source.download_day; persisted across restarts
    client = U.Client(a.out / 'raw', deadline=deadline)
    collect = {}
    hook = (lambda: F.snapshot_check('ghcn', a.out / 'raw', rec)) if rec is not None else None
    res = acquire(client, design, a.mode, a.limit_pairs, collect, after_candidates=hook)
    if a.mode == 'feasibility':
        (a.out / 'feasibility_report.json').write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res, indent=1)); return
    report, log, passed, candidates = res
    for name, value in (('candidates.json', candidates), ('acquisition_report.json', report), ('screening_log.json', log), ('passed_pairs.json', passed),
                        ('a_removed_pairs.json', collect.get('a_removed', []))):
        (a.out / name).write_text(json.dumps(value, indent=1 if name == 'acquisition_report.json' else None) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
