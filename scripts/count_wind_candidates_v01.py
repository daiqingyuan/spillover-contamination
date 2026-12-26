"""Pre-freeze count for the AEMO wind domain (design v03 section 5, option B): exploratory draft.

Uses only data through the screening cutoff 2025-12-31: the MMSDM registration tables of the December 2025 archive
(DUDETAILSUMMARY, DUALLOC, GENUNITS) and DISPATCH_UNIT_SCADA for October 2024 .. December 2025. Candidate units: stations
(STATIONID) with at least one semi-scheduled generating DUID whose energy source is wind and whose registration is in
effect on 2025-12-31; the DUIDs of a station are summed per 5-minute interval (an interval is missing when any of them is
missing); day d = intervals ending in (d 00:00, d+1 00:00] NEM time; a day is valid with at least 274 of 288 intervals;
daily value = mean of the available intervals (MW). Rules: S1 = valid on every day of 2024-10-26..2025-07-08 and
2025-08-10..2025-12-31; S2 (provisional; the design does not define it yet) = daily mean > 0 on at least 90% of the days of
2025-08-26..2025-12-31; S3 = lag-7 seasonal-naive MAE > 0 and S4 = no run of 10 identical daily values, both on that
window. Pairs: greedy matching on the Pearson correlation of first differences of the daily means over 2025-08-26..
2025-12-31 (descending; ties by the (smaller id, larger id) strings). Rule A needs 2026 data and is not applied: the
reported P is an upper bound for the pairs that will pass A. Output: counts only (n, P, stratum sizes) and the list of
pairs with their correlations. Responses are cached byte for byte with URL, time and SHA-256.
Usage: python3 count_wind_candidates_v01.py --out DIR
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, sys, urllib.parse, zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import acquire_usgs_v01 as U   # cached client (atomic writes, retries)

BASE = 'https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/'
NAME = 'PUBLIC_ARCHIVE#{t}#FILE01#{y}{m:02d}010000.zip'
CUTOFF = '2025-12-31'
S1_WINDOWS = (('2024-10-26', '2025-07-08'), ('2025-08-10', '2025-12-31'))
CTX = ('2025-08-26', '2025-12-31')
MONTHS = [(2024, 10), (2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 13)]


def url(table, y, m):
    return BASE.format(y=y, m=m) + urllib.parse.quote(NAME.format(t=table, y=y, m=m))


def table_rows(blob):
    """Rows of an MMSDM CSV (inside the zip) as dicts keyed by the 'I' header of the table."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
        with z.open(name) as f:
            head = None
            for row in csv.reader(io.TextIOWrapper(f, encoding='latin-1')):
                if not row:
                    continue
                if row[0] == 'I':
                    head = row[4:]
                elif row[0] == 'D' and head:
                    yield dict(zip(head, row[4:]))


def effective(rows, key, day):
    """Latest registration row per key whose START_DATE <= day < END_DATE (EFFECTIVEDATE/VERSIONNO where present)."""
    out = {}
    for r in rows:
        start = (r.get('START_DATE') or r.get('EFFECTIVEDATE') or '')[:10].replace('/', '-')
        end = (r.get('END_DATE') or '9999-12-31')[:10].replace('/', '-') or '9999-12-31'
        if start and start <= day < end:
            k = r[key]
            if k not in out or (start, r.get('VERSIONNO', ''), r.get('LASTCHANGED', '')) >= out[k][0]:
                out[k] = ((start, r.get('VERSIONNO', ''), r.get('LASTCHANGED', '')), r)
    return {k: v[1] for k, v in out.items()}


def wind_units(client):
    dud = effective(table_rows(client.get(url('DUDETAILSUMMARY', 2025, 12))), 'DUID', CUTOFF)
    alloc = list(table_rows(client.get(url('DUALLOC', 2025, 12))))
    gen = {r['GENSETID']: r for r in sorted(table_rows(client.get(url('GENUNITS', 2025, 12))), key=lambda r: r.get('LASTCHANGED', ''))}   # no dates: latest row
    dual = effective(alloc, 'DUID', CUTOFF) if alloc and 'EFFECTIVEDATE' in alloc[0] else {r['DUID']: r for r in alloc}
    stations = {}
    for duid, r in dud.items():
        if (r.get('SCHEDULE_TYPE') or '').upper() != 'SEMI-SCHEDULED' or (r.get('DISPATCHTYPE') or '').upper() != 'GENERATOR':
            continue
        g = gen.get((dual.get(duid) or {}).get('GENSETID', ''))
        if g is None or (g.get('CO2E_ENERGY_SOURCE') or '').strip().lower() != 'wind':
            continue
        stations.setdefault(r['STATIONID'], dict(duids=[], region=r.get('REGIONID')))['duids'].append(duid)
    return {s: dict(v, duids=sorted(v['duids'])) for s, v in sorted(stations.items())}


def daily_means(client, stations):
    duid_station = {d: s for s, v in stations.items() for d in v['duids']}
    need = {s: len(v['duids']) for s, v in stations.items()}
    acc = {}   # (station, interval end) -> [sum, count]
    for y, m in MONTHS:
        for r in table_rows(client.get(url('DISPATCH_UNIT_SCADA', y, m))):
            s = duid_station.get(r.get('DUID'))
            if s is None:
                continue
            try:
                v = float(r['SCADAVALUE'])
            except (TypeError, ValueError):
                continue
            a = acc.setdefault((s, r['SETTLEMENTDATE']), [0.0, 0])
            a[0] += v; a[1] += 1
    days = {}
    for (s, t), (v, c) in acc.items():
        if c != need[s]:
            continue           # an interval with any DUID missing is missing
        ts = datetime.strptime(t[:19].replace('/', '-'), '%Y-%m-%d %H:%M:%S')
        d = (ts - timedelta(seconds=1)).date().isoformat()   # interval ending at 00:00 belongs to the previous day
        x = days.setdefault((s, d), [0.0, 0])
        x[0] += v; x[1] += 1
    out = {s: {} for s in stations}
    for (s, d), (v, c) in days.items():
        if d <= CUTOFF:
            out[s][d] = v / c if c >= 274 else None
    return out


def dates(a, b):
    d, e = date.fromisoformat(a), date.fromisoformat(b)
    return [(d + timedelta(days=i)).isoformat() for i in range((e - d).days + 1)]


def screen(x):
    s1 = all(x.get(d) is not None for a, b in S1_WINDOWS for d in dates(a, b))
    ctx = [x.get(d) for d in dates(*CTX)]
    if any(v is None for v in ctx):
        return dict(S1=s1, S2=False, S3=False, S4=False)
    c = np.array(ctx)
    run, best = 1, 1
    for i in range(1, len(c)):
        run = run + 1 if c[i] == c[i - 1] else 1
        best = max(best, run)
    return dict(S1=s1, S2=bool(np.mean(c > 0) >= 0.9), S3=bool(np.mean(np.abs(c[7:] - c[:-7])) > 0), S4=best < 10)


def greedy_pairs(series):
    ids = sorted(series)
    diffs = {s: np.diff(np.array([series[s][d] for d in dates(*CTX)])) for s in ids}
    cand = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            u, v = diffs[a] - diffs[a].mean(), diffs[b] - diffs[b].mean()
            den = float(np.sqrt((u * u).sum() * (v * v).sum()))
            cand.append((-(float((u * v).sum() / den) if den > 0 else 0.0), a, b))
    cand.sort()
    used, pairs = set(), []
    for r, a, b in cand:
        if a not in used and b not in used:
            used |= {a, b}; pairs.append(dict(pair=[a, b], r=-r))
    return pairs, [s for s in ids if s not in used]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    client = U.Client(a.out / 'raw')
    stations = wind_units(client)
    series = daily_means(client, stations)
    res = {s: screen(series[s]) for s in stations}
    passed = {s: series[s] for s in stations if all(res[s].values())}
    pairs, odd = greedy_pairs(passed)
    P = len(pairs)
    strata = [len(range(s * P // 4, (s + 1) * P // 4)) for s in range(4)]
    report = dict(count='AEMO wind pre-freeze count', created_utc=datetime.now(timezone.utc).isoformat(), cutoff=CUTOFF,
                  stations_registered_wind_semischeduled=len(stations), regions={rg: sum(v['region'] == rg for v in stations.values())
                                                                               for rg in sorted({v['region'] for v in stations.values()})},
                  rule_pass={k: sum(r[k] for r in res.values()) for k in ('S1', 'S2', 'S3', 'S4')}, n_passing_S=len(passed),
                  P_before_A=P, stratum_sizes=strata, eight_pairs_per_stratum_possible=min(strata) >= 8 if strata else False,
                  unpaired=odd, pairs=pairs, failures={s: [k for k, v in r.items() if not v] for s, r in res.items() if not all(r.values())},
                  note='S2 is provisional (not yet defined in the design); rule A needs 2026 data and is not applied, so P is an upper bound',
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.out / 'wind_count_report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('stations_registered_wind_semischeduled', 'regions', 'rule_pass', 'n_passing_S', 'P_before_A',
                                             'stratum_sizes', 'eight_pairs_per_stratum_possible')}, indent=1))


if __name__ == '__main__':
    main()
