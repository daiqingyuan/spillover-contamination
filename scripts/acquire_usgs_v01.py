"""USGS daily discharge acquisition and screening for the TPAMI hydrology domain (protocol/usgs_design_v01.json): draft.

Steps (each request cached byte for byte with URL, UTC time and SHA-256; never re-requested):
  1. series metadata (time-series-metadata, parameter 00060, statistic 00003) and monitoring locations of the stations
     that pass the series rule;
  2. candidate stations (series and station rules), mutual-nearest-neighbour pairs within HUC8, tiers and order
     (scripts/tpami_domain_common_v01.py);
  3. evaluation values in physical batches of at most 10 stations (5 consecutive pairs), screened in the logical
     candidate order (S1-S4, degenerate pair, A) until 512 pairs pass or the candidates run out.
Modes: 'formal' (the design calendar), 'rehearsal' (every date shifted back by 2191 days), 'feasibility' (key [7] sample
of 200 pairs, values only through the screening cutoff, pass rates only). No model, no outcomes.
Usage: python3 acquire_usgs_v01.py --mode MODE --out DIR [--limit-pairs N]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, email.utils, hashlib, http.client, json, os, ssl, sys, time, urllib.error, urllib.parse, urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C

DESIGN = ROOT / 'protocol/usgs_design_v01.json'
API = 'https://api.waterdata.usgs.gov/ogcapi/v0/collections'
USER_AGENT = 'tpami-exposure-audit/0.1 (research data acquisition)'
BATCH_STATIONS = 10
MIN_RATE_PAUSE = 30.0   # seconds, used when Retry-After is under 1 s (e.g. a date already past), so the 6-hour cap is reached
TARGET_PAIRS = 512
C_RUN = 8   # copied-record rule (design 'degenerate_pair'): identical values on 8 consecutive days at a lag of -3..+3


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def now():
    return datetime.now(timezone.utc).isoformat()


class Client:
    """HTTPS GET with exponential backoff (at most 10 attempts) and a byte-for-byte cache keyed by URL (written atomically, so an
    interrupted run can be restarted and continues from the cache). A request that finally fails is recorded in
    failures.jsonl and is never sent again, also after a restart. An optional validate(body) callback rejects a 200
    response that is not the expected content; such a body is never cached."""

    def __init__(self, cache, opener=None, sleep=time.sleep, deadline=None):
        self.cache = Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        self.deadline = deadline   # datetime (UTC): a request not completed by then is a fetch failure
        self.log = self.cache / 'requests.jsonl'
        self.failures_log = self.cache / 'failures.jsonl'
        self.failed = {}
        if self.failures_log.exists():
            for line in self.failures_log.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.failed[rec['url']] = rec['error']
        self.opener = opener or self._open
        self.sleep = sleep

    def _open(self, url):
        headers = {'User-Agent': USER_AGENT, 'Accept': 'application/geo+json, application/json'}
        key = os.environ.get('USGS_API_KEY')
        if key:
            headers['X-Api-Key'] = key   # supplied at run time only; never written to any file
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
            return r.status, r.read()

    def _fail(self, url, error):
        self.failed[url] = error
        with open(self.failures_log, 'a') as f:
            f.write(json.dumps(dict(url=url, utc=now(), error=error)) + '\n')
        raise FetchError(f'{error}: {url}')

    @staticmethod
    def retry_after(value):
        """Seconds to wait from a Retry-After header (delta-seconds or HTTP date); 60 when absent or unreadable."""
        if not value:
            return 60.0
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, (email.utils.parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                return 60.0

    def get(self, url, validate=None):
        """HTTP 429: wait as the Retry-After header says (60 s if absent), not counted as an attempt, at most 6 hours of
        such waiting per request; 5xx, network errors and rejected bodies: exponential backoff, at most 10 attempts; then
        a recorded fetch failure."""
        name = hashlib.sha256(url.encode()).hexdigest()[:24]
        path = self.cache / (name + '.bin')
        if path.exists():
            return path.read_bytes()
        if url in self.failed:
            raise FetchError(f'recorded failure ({self.failed[url]}): {url}')
        if self.deadline is not None and datetime.now(timezone.utc) > self.deadline:
            self._fail(url, 'download deadline passed')
        last, attempt, waited = None, 0, 0.0
        while attempt < 10:
            try:
                status, body = self.opener(url)
                if status == 200 and (validate is None or validate(body)):
                    tmp = path.with_suffix('.part')   # atomic: a killed run never leaves a truncated cache file
                    tmp.write_bytes(body)
                    os.replace(tmp, path)
                    with open(self.log, 'a') as f:
                        f.write(json.dumps(dict(url=url, file=path.name, utc=now(), bytes=len(body), sha256=hashlib.sha256(body).hexdigest(),
                                                rate_limit_wait_seconds=waited)) + '\n')
                    return body
                last = f'HTTP {status}' if status != 200 else 'unexpected response body'
            except urllib.error.HTTPError as e:
                last = f'HTTP {e.code}'
                if e.code == 429:
                    pause = self.retry_after(e.headers.get('Retry-After'))
                    pause = pause if pause >= 1 else MIN_RATE_PAUSE   # a date already past must not spin without waiting
                    self._note(url, last, attempt, pause)
                    if waited + pause > 6 * 3600:
                        self._fail(url, 'rate limited for more than 6 hours')
                    self.sleep(pause); waited += pause
                    continue
                if not 500 <= e.code <= 599:
                    self._note(url, last, attempt, 0)
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ssl.SSLError) as e:
                last = type(e).__name__
            self._note(url, last, attempt, min(2 ** attempt, 300))
            self.sleep(min(2 ** attempt, 300))
            attempt += 1
        self._fail(url, f'{last} after retries')

    def _note(self, url, error, attempt, pause):
        with open(self.cache / 'errors.jsonl', 'a') as f:
            f.write(json.dumps(dict(url=url, utc=now(), error=error, attempt=attempt, pause_seconds=pause)) + '\n')

    def pages(self, url):
        """Follow OGC 'next' links; returns the list of features of all pages."""
        feats = []
        while url:
            d = json.loads(self.get(url, validate=valid_json))
            feats += d.get('features', [])
            nxt = [l['href'] for l in d.get('links', []) if l.get('rel') == 'next']
            url = nxt[0] if nxt and d.get('features') else None
        return feats


class FetchError(RuntimeError):
    pass


def valid_json(body):
    try:
        return isinstance(json.loads(body), dict)
    except ValueError:
        return False


def valid_daily_csv(body):
    """A CSV whose header names the requested columns and that holds at least one data row: an HTML error page, an empty
    body or a header-only body with status 200 is rejected (batches are candidates with series, so a real batch has rows)."""
    lines = body[:65536].decode('utf-8', 'replace').splitlines()
    return len(lines) >= 2 and 'monitoring_location_id' in lines[0] and 'value' in lines[0]


def url(collection, fmt='json', **params):
    return f'{API}/{collection}/items?' + urllib.parse.urlencode(dict(f=fmt, **params))


def series_metadata(client):
    return client.pages(url('time-series-metadata', limit=10000, parameter_code='00060', statistic_id='00003',
                            properties='monitoring_location_id,primary,sublocation_identifier,begin,end,hydrologic_unit_code'))


def candidate_series(feats, begin_max, end_min):
    """Series rule; a station with more than one passing series is excluded. Returns {station: series dict}."""
    passing = {}
    count = {}
    for f in feats:
        p = f['properties']
        if p.get('primary') != 'Primary' or p.get('sublocation_identifier') is not None:
            continue
        b, e = (p.get('begin') or '')[:10], (p.get('end') or '')[:10]
        if not b or not e or b > begin_max or e < end_min:
            continue
        sid = p['monitoring_location_id']
        count[sid] = count.get(sid, 0) + 1
        passing[sid] = dict(series_id=f['id'], huc=p.get('hydrologic_unit_code') or '', begin=b, end=e)
    return {s: v for s, v in passing.items() if count[s] == 1}


def locations(client, stations):
    out = {}
    ids = sorted(stations)
    for k in range(0, len(ids), 100):
        for f in client.pages(url('monitoring-locations', limit=1000, id=','.join(ids[k:k + 100]),
                                  properties='site_type_code,hydrologic_unit_code')):
            g = f.get('geometry') or {}
            c = g.get('coordinates') if g.get('type') == 'Point' else None
            out[f['id']] = dict(site_type=f['properties'].get('site_type_code'), huc=f['properties'].get('hydrologic_unit_code') or '',
                                lon=c[0] if c else None, lat=c[1] if c else None)
    return out


def candidate_stations(series, locs):
    """Station rule: site type exactly ST, published point coordinates, HUC of at least 8 digits."""
    out = []
    for sid, s in series.items():
        loc = locs.get(sid)
        if not loc or loc['site_type'] != 'ST' or loc['lon'] is None or loc['lat'] is None:
            continue
        huc = loc['huc'] or s['huc']
        if len(huc) < 8 or not huc[:8].isdigit():
            continue
        out.append(dict(id=sid, lon=float(loc['lon']), lat=float(loc['lat']), huc8=huc[:8], series_id=s['series_id']))
    return sorted(out, key=lambda s: s['id'])


def parse_value(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float('inf') else None


def daily(client, stations, series_ids, start, end):
    """Values of the stations' primary series over [start, end]: {station: {date: value or None}}, plus duplicate-date
    and qualifier information. One CSV request (geometry not requested); rows of other series are ignored; a response
    that reaches the page limit is refused (requests are sized far below it)."""
    import csv, io
    body = client.get(validate=valid_daily_csv, url=url('daily', fmt='csv', limit=50000, skipGeometry='true', parameter_code='00060', statistic_id='00003',
                          monitoring_location_id=','.join(stations), time=f'{start}/{end}',
                          properties='monitoring_location_id,time,value,approval_status,qualifier,time_series_id'))
    rows = list(csv.DictReader(io.StringIO(body.decode('utf-8'))))
    require(len(rows) < 50000, 'Daily response reached the page limit')
    out = {s: {} for s in stations}
    dup = {s: False for s in stations}
    qual = {s: {} for s in stations}
    for p in rows:
        s = p.get('monitoring_location_id')
        if s not in out or p.get('time_series_id') != series_ids[s]:
            continue
        d = (p.get('time') or '')[:10]
        if d in out[s]:
            dup[s] = True
        out[s][d] = parse_value(p.get('value'))
        if p.get('qualifier'):
            qual[s][d] = p.get('qualifier')
    return out, dup, qual


def rules(design, shift):
    W = C.shift_windows(design['windows'], shift)
    data_start = W['data_range'][0]
    cutoff = C.shift_date('2026-04-30', shift)
    ev = dict(full=[(C.shift_date('2025-02-23', shift), C.shift_date('2025-07-16', shift)), (C.shift_date('2025-12-08', shift), cutoff)],
              overall=(data_start, cutoff), overall_min=0.95, context=tuple(W['pre_context']))
    avail = (C.shift_date('2026-05-01', shift), C.shift_date('2026-10-16', shift))
    return W, ev, avail, (data_start, cutoff)


def s2_usgs(ctx):
    zeros = sum(1 for v in ctx if v == 0) / len(ctx)
    return zeros <= 0.10 and sum(ctx) / len(ctx) >= 1.0


def log1p0(x):
    return np.log1p(np.clip(x, 0.0, None))   # the similarity transform of discharge (negative published values at tidal sites)


def removed_by_a_only(rec):
    """True when a screened pair passed S1-S4 (both members), the degenerate, copied and time-alignment rules, and failed
    only rule A."""
    m0, m1 = rec.get('member_0') or {}, rec.get('member_1') or {}
    return (not rec.get('passed') and m0.get('passed') is True and m1.get('passed') is True and rec.get('degenerate') is False
            and rec.get('copied') is False and rec.get('time_shifted') is False and not (m0.get('A') and m1.get('A')))


def screen_pair(pair, values, dup, ev, avail, deg_window):
    a, b = pair[0], pair[1]
    rec = dict(pair=[a, b], distance_km=pair[2], tier=pair[3])
    for name, s in (('member_0', a), ('member_1', b)):
        if dup[s]:
            rec[name] = dict(passed=False, duplicate_dates=True)
            continue
        ok, res = C.screen(values[s], ev, s2_usgs)
        rec[name] = dict(passed=ok, **res, A=C.available(values[s], *avail))
    clean = all(not dup[s] for s in (a, b))
    rec['degenerate'] = C.degenerate(values[a], values[b], *deg_window, nonzero_only=True) if clean else None
    rec['longest_lagged_identical_run'] = C.longest_lagged_identical_run(values[a], values[b], *deg_window, nonzero_only=True) if clean else None
    rec['copied'] = rec['longest_lagged_identical_run'] >= C_RUN if clean else None
    shifted, lags = C.alignment(values[a], values[b], *deg_window, transform=log1p0) if clean else (None, None)
    rec['lag_correlations'] = lags
    rec['time_shifted'] = shifted
    rec['passed'] = bool(rec['member_0'].get('passed') and rec['member_1'].get('passed') and rec['degenerate'] is False
                         and rec['copied'] is False and rec['time_shifted'] is False and rec['member_0'].get('A') and rec['member_1'].get('A'))
    return rec


def acquire(client, design, mode, out, limit_pairs=None, collect=None, after_candidates=None):
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    master = design['master_seed']
    shift = C.REHEARSAL_SHIFT_DAYS if mode == 'rehearsal' else 0
    W, ev, avail, deg_window = rules(design, shift)
    series = candidate_series(series_metadata(client), C.shift_date('2023-12-31', shift), C.shift_date('2026-04-30', shift))
    stations = candidate_stations(series, locations(client, series))
    if after_candidates:
        after_candidates()   # formal mode: the candidate stage must have come from the frozen snapshot
    pairs = C.candidate_order(C.mutual_pairs(stations, 'huc8'), master)
    sid = {s['id']: s['series_id'] for s in stations}
    report = dict(mode=mode, shift_days=shift, started_utc=now(), series_passing=len(series), stations=len(stations),
                  candidate_pairs=len(pairs), tier_counts={t: sum(p[3] == t for p in pairs) for t in (1, 2)})
    if mode == 'feasibility':
        end = W['pre_context'][1]   # values only through the screening cutoff

        def fetch(ids):
            values, dup, _ = daily(client, ids, sid, W['data_range'][0], end)
            return values, values, dup
        report.update(C.feasibility_trial(pairs, stations, master, fetch, s2_usgs, ev, C.reserve_rules(W, shift)[0], deg_window, True,
                                          (FetchError,), transform=log1p0), finished_utc=now())
        return report
    log, passed, k = [], [], 0
    target = limit_pairs or TARGET_PAIRS
    while k < len(pairs) and len(passed) < target:
        batch = pairs[k:k + BATCH_STATIONS // 2]
        ids = sorted({p[0] for p in batch} | {p[1] for p in batch})
        try:
            values, dup, qual = daily(client, ids, sid, W['data_range'][0], W['data_range'][1])
        except FetchError as e:
            for j, p in enumerate(batch):
                log.append(dict(pair=[p[0], p[1]], passed=False, fetch_error=str(e), order=k + j))
            k += len(batch)
            continue
        for j, p in enumerate(batch):
            if len(passed) >= target:
                log += [dict(pair=[q[0], q[1]], fetched_after_stop=True) for q in batch[j:]]
                break
            rec = screen_pair(p, values, dup, ev, avail, deg_window)
            rec['order'] = k + j
            log.append(rec)
            if rec['passed']:
                passed.append(dict(order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3],
                                   series={s: values[s] for s in p[:2]}, qualified_dates={s: sorted(qual[s]) for s in p[:2]}))
            elif collect is not None and removed_by_a_only(rec):
                collect.setdefault('a_removed', []).append(dict(
                    order=k + j, pair=[p[0], p[1]], distance_km=p[2], tier=p[3], series={s: values[s] for s in p[:2]},
                    missing_target_dates={s: C.missing_dates(values[s], *avail) for s in p[:2]}))
        k += len(batch)
    report.update(screened=sum(1 for r in log if 'fetched_after_stop' not in r), passed=len(passed), finished_utc=now(),
                  exhausted=len(passed) < target)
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
    rec = None
    if a.mode == 'formal':
        import station_freeze_v01 as F   # checks design, code and numpy against the freeze record; seeds the pinned snapshot
        require(design['status'].startswith('frozen'), 'The USGS design is not frozen')
        rec = F.formal_setup('usgs', a.out / 'raw')
    client = Client(a.out / 'raw')
    collect = {}
    hook = (lambda: F.snapshot_check('usgs', a.out / 'raw', rec)) if rec is not None else None
    res = acquire(client, design, a.mode, a.out, a.limit_pairs, collect, after_candidates=hook)
    if a.mode == 'feasibility':
        (a.out / 'feasibility_report.json').write_text(json.dumps(res, indent=1) + '\n')
        print(json.dumps(res, indent=1))
        return
    report, log, passed, candidates = res
    (a.out / 'candidates.json').write_text(json.dumps(candidates) + '\n')
    (a.out / 'acquisition_report.json').write_text(json.dumps(report, indent=1) + '\n')
    (a.out / 'screening_log.json').write_text(json.dumps(log) + '\n')
    (a.out / 'passed_pairs.json').write_text(json.dumps(passed) + '\n')
    (a.out / 'a_removed_pairs.json').write_text(json.dumps(collect.get('a_removed', [])) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
