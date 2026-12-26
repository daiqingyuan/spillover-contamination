"""AEMO wind domain: registration snapshot, monthly DISPATCH_UNIT_SCADA files, daily station means, screening S1-S4,
pair rules, greedy matching and rule A (protocol/wind_design_v01.json): draft for review.

Steps (every response cached byte for byte with URL, UTC time and SHA-256 by the cached client of
scripts/acquire_usgs_v01.py; never re-requested):
  1. registration snapshot (DUDETAILSUMMARY, DUALLOC, GENUNITS of the cutoff month): wind candidate stations and solar
     stations (candidate_set);
  2. monthly DISPATCH_UNIT_SCADA files: DUID-intervals (values.interval_present), station-intervals, valid days and
     float32 daily means (values), with the file-assignment rule at the cutoff and the month-coverage rule
     (fetch_failures);
  3. S1-S4 per wind station, degenerate station pairs removed, greedy matching on the first-difference correlation
     (pure Python, math.fsum), lag correlations of every formed pair, rule A on the formed pairs.
Modes:
  'recount'   pre-freeze recount (pre_freeze_tasks): the design calendar (p_w = 2026-01-01 + 16w), 2025-12 snapshot,
              monthly files up to 2025-12 only; rule A is not evaluated.
  'rehearsal' the design's one-year shift (rehearsal): p_w = 2025-01-01 + 16w, cutoff 2024-12-31, 2024-12 snapshot,
              monthly files 2020-08..2025-10.
  'formal'    after freezing only (scripts/wind_freeze_v01.py): pinned snapshot and pre-cutoff files; 2026 files. Every start
              first passes the newest-month gate (newest_month: the 2026-10 DATA listing is never cached; not yet published
              -> stop without caching or recording, exit 4); the pins are checked right after the candidate stage; before any
              2026 file is parsed the candidates, daily values and selection up to the cutoff must equal the pinned recount.
Outside formal mode the client refuses every URL that is not an MMSDM archive month up to 2025-12 (post-cutoff guard).
The screening log records the statistics behind S2-S4 per station and r, identical share and lagged run for every station
pair; acquisition_manifest.json holds the SHA-256 of every output and load() refuses outputs that differ from it.
Archive file names: from 2024-08 on the archive names its files 'PUBLIC_ARCHIVE#<TABLE>#FILE01#<YYYYMM>010000.zip' (the
design's pattern); earlier months are published as 'PUBLIC_DVD_<TABLE>_<YYYYMM>010000.zip' only, so those months use that
name (a departure from source.archive, recorded in the rehearsal report and the design's changes_after_rehearsal).
Usage: python3 acquire_wind_v01.py --mode {recount,rehearsal,formal} --out DIR [--cache RAW] [--parse-cache DIR] [--workers N]
       [--max-seconds S]   (exit code 3: time budget used, rerun to continue; 4: newest month not yet published; 5: stop)
No model, no outcomes.
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse, csv, hashlib, http.client, io, json, math, os, re, ssl, sys, time, urllib.error, urllib.parse, urllib.request, zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U   # cached client: atomic writes, retries, failures.jsonl, validate callback

DESIGN = ROOT / 'protocol/wind_design_v01.json'
BASE = 'https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/'
ARCHIVE_NAME = 'PUBLIC_ARCHIVE#{t}#FILE{n:02d}#{y}{m:02d}010000.zip'
DVD_NAME = 'PUBLIC_DVD_{t}_{y}{m:02d}010000.zip'
FIRST_ARCHIVE_NAME_MONTH = (2024, 8)   # earlier months exist only under DVD_NAME (departure from source.archive)
LAST_PRE_FREEZE_MONTH = (2025, 12)     # outside formal mode no later archive month is requested or opened
FORMAL_NEWEST_MONTH = (2026, 10)       # a 404 for this month means 'not yet published' (formal_acquisition_start)
SCADA, REGISTRATION = 'DISPATCH_UNIT_SCADA', ('DUDETAILSUMMARY', 'DUALLOC', 'GENUNITS')
WIND_SOURCE, SOLAR_SOURCE = 'wind', 'solar'   # CO2E_ENERGY_SOURCE stripped and lower-cased (candidate_set)
INTERVALS, VALID_MIN = 288, 274
EPOCH = datetime(2015, 1, 1)           # slot s = interval ending EPOCH + 5 s minutes
SLOT_SPAN = 1 << 22
MODES = dict(recount=dict(p0='2026-01-01', last_month=(2025, 12), rule_a=False),
             rehearsal=dict(p0='2025-01-01', last_month=(2025, 10), rule_a=True),
             formal=dict(p0='2026-01-01', last_month=(2026, 10), rule_a=True))
RUN_MIN = 8   # degenerate_pair: identical non-zero daily means on 8 or more consecutive days at a lag of -3..+3
OFFSETS = dict(pre=((-128, -1), (0, 15)), post_near=((-112, 15), (16, 31)), post_far=((25, 152), (153, 168)))
OWN = dict(train_internal_pre_context_eval=((-144, -17), (-16, -1)), train_early_history_eval=((-432, -305), (-304, -289)))
BACKGROUND_LABEL_OFFSET = -669
PROBE_YEARS, BACKGROUND_YEARS = (1, 2, 3, 4), (0, 1, 2)
require = U.require
CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class DomainStop(RuntimeError):
    """A stop condition of the design ('stop'): the outcome is reported and no rule is changed."""


class PostCutoffRefused(RuntimeError):
    pass


class NotYetPublished(RuntimeError):
    """The newest month is not yet complete (formal start gate): nothing cached, no failure recorded; start again later.
    info holds what the start saw (listing SHA-256 and part list) when the listing could be read."""

    def __init__(self, msg, info=None):
        super().__init__(msg)
        self.info = info or {}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def master_seed(design):
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    return design['master_seed']


# ----------------------------------------------------------------------------------------------------------------- calendar
def iso(d):
    return d.isoformat()


def years_back(d, k):
    require(not (d.month == 2 and d.day == 29), f'A calendar-aligned label day falls on 29 February ({d})')
    return date(d.year - k, d.month, d.day)


def aligned(label_first, k):
    """Calendar-aligned fragment: label first day moved back k calendar years; the 128 days before it plus 16 days."""
    f = years_back(label_first, k)
    return dict(context=[iso(f - timedelta(128)), iso(f - timedelta(1))], label=[iso(f), iso(f + timedelta(15))])


def world_windows(w, p):
    """Every window of world w with pre start p, in the layout of the design's windows.by_world."""
    out = dict(w=w, world_key=f'world_{w + 1:02d}', p=iso(p))
    for name, ((a, b), (c, d)) in OFFSETS.items():
        out[name + '_context'] = [iso(p + timedelta(a)), iso(p + timedelta(b))]
        out[name + '_target'] = [iso(p + timedelta(c)), iso(p + timedelta(d))]
    for name, ((a, b), (c, d)) in OWN.items():
        out[name] = dict(context=[iso(p + timedelta(a)), iso(p + timedelta(b))], label=[iso(p + timedelta(c)), iso(p + timedelta(d))])
    bg = p + timedelta(BACKGROUND_LABEL_OFFSET)
    out['background_pool'] = {f'k{k}': aligned(bg, k) for k in BACKGROUND_YEARS}
    out['probe_pool'] = {f'k{k}': aligned(p, k) for k in PROBE_YEARS}
    return out


def merge_days(days):
    days = sorted(days)
    out = []
    for d in days:
        if out and date.fromisoformat(d) - date.fromisoformat(out[-1][1]) == timedelta(1):
            out[-1][1] = d
        else:
            out.append([d, d])
    return out


def month_of(d):
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return (d.year, d.month)


def months(a, b):
    out, (y, m) = [], a
    while (y, m) <= b:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def calendar(mode):
    """Calendar of a mode: worlds, cutoff, shared screening window, S1 union, rule-A range, pair-rule period, months."""
    p0 = date.fromisoformat(MODES[mode]['p0'])
    worlds = [world_windows(w, p0 + timedelta(16 * w)) for w in range(8)]
    cutoff = iso(p0 - timedelta(1))
    s1 = set()
    for W in worlds:
        for a, b in ((W['train_early_history_eval']['context'][0], W['train_early_history_eval']['label'][1]),
                     (W['train_internal_pre_context_eval']['context'][0], W['train_internal_pre_context_eval']['label'][1]),
                     (W['pre_context'][0], W['pre_target'][1])):
            s1 |= {d for d in C.dates(a, b) if d <= cutoff}
    avail = [iso(p0), max(W['post_far_target'][1] for W in worlds)]
    first_eval = min(W['train_early_history_eval']['context'][0] for W in worlds)
    frag_first = min(v['context'][0] for W in worlds for pool in ('probe_pool', 'background_pool') for v in W[pool].values())
    last_month = MODES[mode]['last_month']
    return dict(mode=mode, p0=iso(p0), worlds=worlds, cutoff=cutoff, cutoff_month=month_of(cutoff),
                shared_window=[iso(p0 - timedelta(128)), cutoff], s1_union=merge_days(s1), availability_range=avail,
                evaluation_data_range=[first_eval, avail[1]], pair_rule_period=[first_eval, cutoff],
                recent_window=[C.shift_date(cutoff, 364), cutoff], snapshot_month=month_of(cutoff),
                months=months(month_of(frag_first), last_month), stop_months=months(month_of(first_eval), max(last_month, month_of(cutoff))),
                rule_a=MODES[mode]['rule_a'])


# ------------------------------------------------------------------------------------------------------------------ client
def file_name(table, y, m, part=1):
    if (y, m) >= FIRST_ARCHIVE_NAME_MONTH:
        return ARCHIVE_NAME.format(t=table, n=part, y=y, m=m)
    require(part == 1, 'DVD-named months have one file per table')
    return DVD_NAME.format(t=table, y=y, m=m)


def month_url(table, y, m, part=1):
    return BASE.format(y=y, m=m) + urllib.parse.quote(file_name(table, y, m, part))


def listing_url(y, m):
    return BASE.format(y=y, m=m)


URL_MONTH = re.compile(r'^https://nemweb\.com\.au/Data_Archive/Wholesale_Electricity/MMSDM/(\d{4})/MMSDM_(\d{4})_(\d{2})/MMSDM_Historical_Data_SQLLoader/DATA/')


def archive_month(url):
    """(year, month) of an MMSDM archive URL; None for any other URL."""
    m = URL_MONTH.match(url)
    if not m or m.group(1) != m.group(2):
        return None
    return int(m.group(2)), int(m.group(3))


def guard(url, formal):
    """Post-cutoff guard: outside formal mode only MMSDM archive months up to 2025-12 may be requested or read; formal mode
    allows the design's months up to 2026-10. Any other URL is refused in every mode."""
    ym = archive_month(url)
    if ym is None:
        raise PostCutoffRefused('not an MMSDM monthly archive URL: ' + url)
    if ym > (FORMAL_NEWEST_MONTH if formal else LAST_PRE_FREEZE_MONTH):
        raise PostCutoffRefused(f'archive month {ym[0]}-{ym[1]:02d} is after the pre-freeze limit: {url}')
    return ym


def csv_member(z):
    names = [n for n in z.namelist() if n.lower().endswith('.csv')]
    return names[0] if names else None


def valid_mmsdm_zip(body):
    """A 200 body is accepted only if it is a ZIP whose first .csv member holds an 'I' row and at least one 'D' row after it."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            name = csv_member(z)
            if name is None:
                return False
            with z.open(name) as f:
                seen_i = False
                for row in csv.reader(io.TextIOWrapper(f, encoding='latin-1')):
                    if row and row[0] == 'I':
                        seen_i = True
                    elif row and row[0] == 'D' and seen_i:
                        return True
    except (zipfile.BadZipFile, OSError, ValueError, EOFError, csv.Error):
        return False
    return False


def valid_listing(body):
    text = body[:4096].decode('latin-1', 'replace')
    return '<title>' in text.lower() and '/Data_Archive/Wholesale_Electricity/MMSDM/' in text and b'HREF=' in body.upper()


FORMAL_ATTEMPTS, FORMAL_MAX_PAUSE = 20, 900   # 2026 requests of the formal run: up to 20 attempts, pauses up to 15 min (about 2.8 h)


class NotFound(RuntimeError):
    """HTTP 404 of a request made with missing_ok (the newest month): never cached, never recorded."""


class WindClient(U.Client):
    """The cached client of acquire_usgs_v01 for NEMWEB: no API-key header, generic project User-Agent, the post-cutoff
    guard before any cache or network access, ZIP/CSV body validation. Archive months up to 2025-12 use the frozen client's
    get() unchanged. Requests of the 2026 months (formal mode only) use fetch(): the same retry rules with a longer budget
    (FORMAL_ATTEMPTS, FORMAL_MAX_PAUSE); the newest month is read only through newest_month(), which never caches its
    DATA listing and caches its parts only after its checks (fetch_failures). A 404 of any other month is a recorded failure."""

    def __init__(self, cache, formal=False, opener=None, sleep=time.sleep, deadline=None):
        super().__init__(cache, opener=opener, sleep=sleep, deadline=deadline)
        self.formal = formal

    def _open(self, url):
        req = urllib.request.Request(url, headers={'User-Agent': U.USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read()

    def path(self, url):
        return self.cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + '.bin')

    def store(self, url, body):
        """Atomic write of a validated body and its line in requests.jsonl, as the frozen client writes them."""
        path = self.path(url)
        tmp = path.with_suffix('.part')
        tmp.write_bytes(body)
        os.replace(tmp, path)
        with open(self.log, 'a') as f:
            f.write(json.dumps(dict(url=url, file=path.name, utc=now(), bytes=len(body), sha256=sha(body), rate_limit_wait_seconds=0.0)) + '\n')

    def fetch(self, url, validate=None, cache=True, record_failure=True, missing_ok=False, attempts=10, max_pause=300):
        """The retry rules of acquire_usgs_v01.Client.get (HTTP 429 waits as Retry-After says, 60 s if absent, 30 s if under
        1 s, at most 6 hours per request; every 5xx, network error and rejected body: exponential backoff), copied here so
        that the frozen client stays unchanged, with options: cache=False returns the validated body without writing it (logged
        with its SHA-256 in uncached_requests.jsonl); record_failure=False raises FetchError without writing failures.jsonl;
        missing_ok raises NotFound on HTTP 404; attempts and max_pause set the backoff budget."""
        guard(url, self.formal)
        path = self.path(url)
        if cache and path.exists():
            return path.read_bytes()
        if url in self.failed:
            raise U.FetchError(f'recorded failure ({self.failed[url]}): {url}')
        last, attempt, waited = None, 0, 0.0
        while attempt < attempts:
            try:
                status, body = self.opener(url)
                if status == 404 and missing_ok:
                    raise NotFound(url)
                if status == 200 and (validate is None or validate(body)):
                    if cache:
                        self.store(url, body)
                    else:
                        with open(self.cache / 'uncached_requests.jsonl', 'a') as f:
                            f.write(json.dumps(dict(url=url, utc=now(), bytes=len(body), sha256=sha(body))) + '\n')
                    return body
                last = f'HTTP {status}' if status != 200 else 'unexpected response body'
            except urllib.error.HTTPError as e:
                last = f'HTTP {e.code}'
                if e.code == 404 and missing_ok:
                    raise NotFound(url)
                if e.code == 429:
                    pause = self.retry_after(e.headers.get('Retry-After'))
                    pause = pause if pause >= 1 else U.MIN_RATE_PAUSE
                    self._note(url, last, attempt, pause)
                    if waited + pause > 6 * 3600:
                        return self._final(url, 'rate limited for more than 6 hours', record_failure)
                    self.sleep(pause)
                    waited += pause
                    continue
                if not 500 <= e.code <= 599:
                    self._note(url, last, attempt, 0)
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ssl.SSLError) as e:
                last = type(e).__name__
            pause = min(2 ** attempt, max_pause)
            self._note(url, last, attempt, pause)
            self.sleep(pause)
            attempt += 1
        return self._final(url, f'{last} after retries', record_failure)

    def _final(self, url, error, record_failure):
        if record_failure:
            self._fail(url, error)   # records and raises FetchError
        raise U.FetchError(f'{error} (not recorded): {url}')

    def get(self, url, validate=None):
        ym = guard(url, self.formal)
        if ym <= LAST_PRE_FREEZE_MONTH:
            return super().get(url, validate)
        if ym == FORMAL_NEWEST_MONTH and not self.path(url).exists():
            raise RuntimeError('the newest month is read only through newest_month(): ' + url)
        return self.fetch(url, validate, attempts=FORMAL_ATTEMPTS, max_pause=FORMAL_MAX_PAUSE)


# ------------------------------------------------------------------------------------------------------------ registration
def table_rows(blob):
    """Rows of an MMSDM CSV: the first member of the ZIP ending in .csv (case-insensitive), latin-1; an 'I' row gives the
    column names (fields from the fifth on), 'D' rows are data (fields from the fifth on), as the count script."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = csv_member(z)
        require(name is not None, 'No CSV member in the archive file')
        with z.open(name) as f:
            head = None
            for row in csv.reader(io.TextIOWrapper(f, encoding='latin-1')):
                if not row:
                    continue
                if row[0] == 'I':
                    head = row[4:]
                elif row[0] == 'D' and head:
                    yield dict(zip(head, row[4:]))


def date_part(v):
    return (v or '')[:10].replace('/', '-')


def version(v, as_string=False):
    if as_string:
        return v or ''
    v = (v or '').strip()
    return int(v) if v else 0


def in_effect(rows, key, day, start_field='START_DATE', versionno_as_string=False):
    """Rows with start <= day < END_DATE (date parts; empty END_DATE open); per key the row with the largest
    (start, VERSIONNO as an integer, LASTCHANGED); exact ties: the later row in file order. Returns ({key: row}, ties)."""
    out, ties = {}, {}
    for r in rows:
        start = date_part(r.get(start_field))
        end = date_part(r.get('END_DATE')) or '9999-12-31'
        if not start or not start <= day < end:
            continue
        k = (start, version(r.get('VERSIONNO'), versionno_as_string), r.get('LASTCHANGED') or '')
        cur = out.get(r[key])
        if cur is None or k > cur[0]:
            out[r[key]] = (k, r)
            ties.pop(r[key], None)
        elif k == cur[0]:
            ties.setdefault(r[key], [cur[1]]).append(r)
            out[r[key]] = (k, r)   # exact tie: the later row in file order
    return {k: v[1] for k, v in out.items()}, ties


def snapshot_urls(cal):
    y, m = cal['snapshot_month']
    return {t: month_url(t, y, m) for t in REGISTRATION}


def stations_from_snapshot(dud_blob, alloc_blob, gen_blob, day, versionno_as_string=False):
    """Wind candidate stations and solar stations of a registration snapshot (candidate_set): {'wind': {station:
    {duids, region}}, 'solar': {...}, 'notes': {...}}."""
    dud, _ = in_effect(table_rows(dud_blob), 'DUID', day, 'START_DATE', versionno_as_string)
    alloc = list(table_rows(alloc_blob))
    if alloc and 'EFFECTIVEDATE' in alloc[0]:
        dual, alloc_ties = in_effect(alloc, 'DUID', day, 'EFFECTIVEDATE', versionno_as_string)
    else:
        dual, alloc_ties = {}, {}
        for r in alloc:
            dual[r['DUID']] = r   # the last row of the DUID in file order
    gen = {}
    for r in sorted(table_rows(gen_blob), key=lambda r: r.get('LASTCHANGED') or ''):   # stable: ties keep file order
        gen[r['GENSETID']] = r
    source = {}
    for duid, r in dud.items():
        if (r.get('SCHEDULE_TYPE') or '').upper() != 'SEMI-SCHEDULED' or (r.get('DISPATCHTYPE') or '').upper() != 'GENERATOR':
            continue
        g = gen.get((dual.get(duid) or {}).get('GENSETID', ''))
        src = (g.get('CO2E_ENERGY_SOURCE') or '').strip().lower() if g else ''
        if src in (WIND_SOURCE, SOLAR_SOURCE):
            source[duid] = (src, r['STATIONID'], r.get('REGIONID'))
    out = {WIND_SOURCE: {}, SOLAR_SOURCE: {}}
    for duid, (src, st, region) in sorted(source.items()):
        e = out[src].setdefault(st, dict(duids=[], regions=set()))
        e['duids'].append(duid); e['regions'].add(region)
    hybrid = sorted(set(out[SOLAR_SOURCE]) & set(out[WIND_SOURCE]))
    for st in hybrid:
        del out[SOLAR_SOURCE][st]   # a STATIONID that also holds wind candidate DUIDs is left out of the solar set
    for src in out:
        out[src] = {st: dict(duids=sorted(v['duids']), region=sorted(r for r in v['regions'] if r)[0] if any(v['regions']) else None,
                             regions=sorted(r for r in v['regions'] if r)) for st, v in sorted(out[src].items())}
    tie_sources = {}
    for duid, rows in alloc_ties.items():
        if duid in source:
            tie_sources[duid] = sorted({((gen.get(r['GENSETID']) or {}).get('CO2E_ENERGY_SOURCE') or '').strip().lower() for r in rows})
    notes = dict(dualloc_tied_candidate_duids={d: dict(gensetids=[r['GENSETID'] for r in alloc_ties[d]], sources=s) for d, s in tie_sources.items()},
                 dualloc_ties_change_source=sorted(d for d, s in tie_sources.items() if len(s) > 1),
                 hybrid_stations_left_out_of_solar=hybrid,
                 stations_with_several_regions=sorted(st for src in out for st, v in out[src].items() if len(v['regions']) > 1))
    return dict(wind=out[WIND_SOURCE], solar=out[SOLAR_SOURCE], notes=notes)


def candidates(client, cal):
    urls = snapshot_urls(cal)
    blobs = {t: client.get(u, validate=valid_mmsdm_zip) for t, u in urls.items()}
    st = stations_from_snapshot(blobs['DUDETAILSUMMARY'], blobs['DUALLOC'], blobs['GENUNITS'], cal['cutoff'])
    as_string = stations_from_snapshot(blobs['DUDETAILSUMMARY'], blobs['DUALLOC'], blobs['GENUNITS'], cal['cutoff'], versionno_as_string=True)
    st['notes']['versionno_as_string_changes_wind_set'] = as_string['wind'] != st['wind']
    st['notes']['versionno_as_string_changes_solar_set'] = as_string['solar'] != st['solar']
    st['snapshot'] = {t: dict(url=u, sha256=sha(blobs[t]), bytes=len(blobs[t])) for t, u in urls.items()}
    return st


# --------------------------------------------------------------------------------------------------------- monthly values
def slot_day(s):
    """Day of the interval ending at slot s: an interval ending at 00:00 belongs to the previous day."""
    return EPOCH.date() + timedelta((s - 1) // INTERVALS)


def day_first_slot(d):
    return ((datetime.combine(date.fromisoformat(d), datetime.min.time()) - EPOCH).days) * INTERVALS + 1


def parse_slot(ts):
    """SETTLEMENTDATE (interval end, NEM time as published): first 19 characters, '/' read as '-'; None when unparseable or
    not on a 5-minute boundary."""
    try:
        t = datetime.strptime(ts[:19].replace('/', '-'), '%Y-%m-%d %H:%M:%S')
    except ValueError:
        return None
    if t.second or t.minute % 5:
        return None
    s = int((t - EPOCH).total_seconds()) // 300
    return s if 0 < s < SLOT_SPAN else None


CONFLICT = object()


def finite(s):
    try:
        x = float(s)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _float_or_nan(s):
    x = finite(s)
    return np.nan if x is None else x


def perturbed_value(salt, duid, ts, s):
    """Invariance test: a finite replacement value determined by the key-[97] salt, the DUID, the SETTLEMENTDATE and the
    original string, so identical repeated rows stay identical and conflicting rows stay conflicting."""
    h = hashlib.blake2b(f'{duid}|{ts}|{s}'.encode(), key=salt, digest_size=8).digest()
    return f'{-50.0 + 1050.0 * int.from_bytes(h, "big") / 2 ** 64:.6f}'


def scan(blobs, duid_index, month, cutoff, perturb=None, drop=None, keep_days=None, bump=None):
    """Rows of the DISPATCH_UNIT_SCADA parts of one archive month. Returns (seen, log): seen maps a DUID-interval key
    (duid index * SLOT_SPAN + slot) of an in-range interval (a day of the archive month) to its value string or CONFLICT
    (identical repeated rows count once); rows of days outside the month are returned in log['out_of_range'].
    perturb (invariance test): the SCADAVALUE of every row dated after the cutoff day, and of every row of a month after
    the cutoff month, is replaced (perturbed_value) when it parses as a finite number; other values stay (still missing).
    drop (negative control): rows of the given DUIDs on the given day are removed. bump (value-based negative control,
    (DUIDs, day, salt)): the finite values of those DUIDs on that day are replaced, presence kept. keep_days: only rows of
    these days."""
    y, m = month
    m_first, m_last = date(y, m, 1), (date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)) - timedelta(1)
    cutoff_d = date.fromisoformat(cutoff)
    post_month = month > month_of(cutoff)
    ts_slot, seen, out_of_range = {}, {}, []
    log = dict(rows=0, candidate_rows=0, off_grid_rows=0, off_grid_examples=[], conflicts=0, conflict_examples=[], identical_repeats=0,
               perturbed_rows=0, dropped_rows=0, bumped_rows=0)
    covered = set()
    max_day = None
    for blob in blobs:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            name = csv_member(z)
            require(name is not None, 'No CSV member in the archive file')
            with z.open(name) as f:
                cols = None
                for row in csv.reader(io.TextIOWrapper(f, encoding='latin-1')):
                    if not row:
                        continue
                    k = row[0]
                    if k == 'D':
                        if cols is None:
                            continue
                        log['rows'] += 1
                        ts = row[cols[1]]
                        s = ts_slot.get(ts, -1)
                        if s == -1:
                            s = ts_slot[ts] = parse_slot(ts)
                            if s is not None:
                                d = slot_day(s)
                                covered.add(d)
                                max_day = d if max_day is None or d > max_day else max_day
                        if s is None:
                            log['off_grid_rows'] += 1
                            if len(log['off_grid_examples']) < 5:
                                log['off_grid_examples'].append(ts)
                            continue
                        di = duid_index.get(row[cols[0]])
                        if di is None:
                            continue
                        d = slot_day(s)
                        if keep_days is not None and d not in keep_days:
                            continue
                        if drop is not None and d == drop[1] and row[cols[0]] in drop[0]:
                            log['dropped_rows'] += 1
                            continue
                        log['candidate_rows'] += 1
                        v = row[cols[2]]
                        if bump is not None and d == bump[1] and row[cols[0]] in bump[0] and finite(v) is not None:
                            v = perturbed_value(bump[2], row[cols[0]], ts, v)
                            log['bumped_rows'] += 1
                        if perturb is not None and (post_month or d > cutoff_d) and finite(v) is not None:
                            v = perturbed_value(perturb, row[cols[0]], ts, v)
                            log['perturbed_rows'] += 1
                        if not m_first <= d <= m_last:
                            out_of_range.append((di, s, v))
                            continue
                        key = di * SLOT_SPAN + s
                        old = seen.get(key)
                        if old is None:
                            seen[key] = v
                        elif old is CONFLICT:
                            pass
                        elif old == v:
                            log['identical_repeats'] += 1
                        else:
                            seen[key] = CONFLICT
                            log['conflicts'] += 1
                            if len(log['conflict_examples']) < 5:
                                log['conflict_examples'].append([row[cols[0]], ts, old, v])
                    elif k == 'I':
                        head = row[4:]
                        cols = tuple(4 + head.index(c) for c in ('DUID', 'SETTLEMENTDATE', 'SCADAVALUE')) if all(
                            c in head for c in ('DUID', 'SETTLEMENTDATE', 'SCADAVALUE')) else None
    log['out_of_range'] = out_of_range
    log['days_without_rows'] = [iso(m_first + timedelta(i)) for i in range((m_last - m_first).days + 1) if m_first + timedelta(i) not in covered]
    log['max_row_day'] = iso(max_day) if max_day else None
    return seen, log


def aggregate(seen, station_duids, duid_index, first_day, n_days):
    """Station-day interval counts and float32 daily means over n_days from first_day: a DUID-interval is present when its
    value string parses as a finite float (CONFLICT and non-finite strings are missing); a station-interval is present
    when every DUID of the station is present, its value the exactly rounded float64 sum (math.fsum); a day is valid with
    at least 274 present station-intervals; its value is the mean of the present station-intervals (math.fsum / count,
    float64) stored as float32."""
    n_duid = len(duid_index)
    s0 = day_first_slot(first_day)
    vals = np.full((n_duid, n_days * INTERVALS), np.nan)
    keys = np.fromiter(seen.keys(), dtype=np.int64, count=len(seen))
    xs = np.fromiter((np.nan if v is CONFLICT else _float_or_nan(v) for v in seen.values()), dtype=np.float64, count=len(seen))
    conflict = np.fromiter((v is CONFLICT for v in seen.values()), dtype=bool, count=len(seen))
    di, j = keys // SLOT_SPAN, keys % SLOT_SPAN - s0
    inside = (j >= 0) & (j < n_days * INTERVALS)
    nonfinite = int((np.isnan(xs) & inside & ~conflict).sum())   # unparseable or non-finite value strings (missing)
    ok = inside & ~np.isnan(xs)
    vals[di[ok], j[ok]] = xs[ok]
    present_duid = ~np.isnan(vals).reshape(n_duid, n_days, INTERVALS)
    archive = dict(max_duid=present_duid.sum(axis=2).max(axis=0).astype(np.int16) if n_duid else np.zeros(n_days, np.int16),
                   any_duid=present_duid.any(axis=0).sum(axis=1).astype(np.int16) if n_duid else np.zeros(n_days, np.int16))
    count = np.zeros((len(station_duids), n_days), dtype=np.int16)
    mean = np.full((len(station_duids), n_days), np.nan, dtype=np.float32)
    for i, duids in enumerate(station_duids):
        rows = vals[[duid_index[d] for d in duids]]
        present = ~np.isnan(rows).any(axis=0)
        if len(duids) == 1:
            st = rows[0]
        else:
            st = np.full(rows.shape[1], np.nan)
            for j in np.flatnonzero(present):
                st[j] = math.fsum(rows[:, j].tolist())
        per_day = present.reshape(n_days, INTERVALS)
        count[i] = per_day.sum(axis=1)
        st = st.reshape(n_days, INTERVALS)
        for dd in np.flatnonzero(count[i] >= VALID_MIN):
            x = st[dd][per_day[dd]]
            mean[i, dd] = np.float32(math.fsum(x.tolist()) / len(x))
    return count, mean, nonfinite, archive


def read_month(paths, month, stations, cutoff, perturb=None, drop=None, bump=None):
    """One archive month (its parts) -> station-day counts and float32 means for the days of the month, the archive-wide
    interval counts per day (the largest number of present intervals of any candidate DUID, and the number of intervals in
    which any candidate DUID is present), with the log."""
    duids = sorted({d for _, ds in stations for d in ds})
    index = {d: i for i, d in enumerate(duids)}
    blobs = [Path(p).read_bytes() for p in paths]
    seen, log = scan(blobs, index, month, cutoff, perturb, drop, bump=bump)
    y, m = month
    first = date(y, m, 1)
    n_days = ((date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)) - first).days
    count, mean, nonfinite, archive = aggregate(seen, [ds for _, ds in stations], index, iso(first), n_days)
    log['nonfinite_duid_intervals'] = nonfinite
    log['out_of_range'] = [[duids[di], s, v] for di, s, v in log['out_of_range']]
    return dict(month=list(month), first_day=iso(first), count=count, mean=mean, archive_max=archive['max_duid'],
                archive_any=archive['any_duid'], log=log)


def _read_month_job(args):
    return read_month(*args)


def variant_spec(perturb, drop, bump):
    return dict(perturb=perturb.hex() if perturb else None, drop=[sorted(drop[0]), iso(drop[1])] if drop else None,
                bump=[sorted(bump[0]), iso(bump[1]), bump[2].hex()] if bump else None)


def parse_key(paths, month, stations, cutoff, perturb, drop, bump=None):
    spec = dict(files=[sha(Path(p).read_bytes()) for p in paths], month=list(month), stations=stations, cutoff=cutoff,
                code=CODE_SHA, **variant_spec(perturb, drop, bump))
    return sha(json.dumps(spec, sort_keys=True).encode())[:32]


def load_parsed(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(month=[int(x) for x in z['month']], first_day=str(z['first_day']), count=z['count'], mean=z['mean'],
                    archive_max=z['archive_max'], archive_any=z['archive_any'], log=json.loads(str(z['log'])))


def save_parsed(path, res):
    tmp = path.with_name(path.name + '.part')
    with open(tmp, 'wb') as f:
        np.savez(f, month=np.array(res['month']), first_day=np.array(res['first_day']), count=res['count'], mean=res['mean'],
                 archive_max=res['archive_max'], archive_any=res['archive_any'], log=np.array(json.dumps(res['log'])))
    os.replace(tmp, path)


class Budget:
    def __init__(self, seconds):
        self.stop = None if seconds is None else time.monotonic() + seconds

    def left(self):
        return self.stop is None or time.monotonic() < self.stop


class Interrupted(RuntimeError):
    """The time budget of this call is used; every finished file is cached, a rerun continues."""


def days_without_rows(blobs, month):
    """Days of an archive month without a DISPATCH_UNIT_SCADA row (any DUID, on-grid time) in the given parts together."""
    return scan(blobs, {}, month, iso(date(*month, 1)))[1]['days_without_rows']


def newest_month(client, ym=FORMAL_NEWEST_MONTH):
    """Formal start gate (fetch_failures, formal_acquisition_start). The DATA listing of the newest month is never cached: it
    is read on every start. The month counts as not yet published, and the run stops without caching a part and without
    recording a failure (NotYetPublished; it may start again later), when the listing or a listed part gives HTTP 404, when
    the listing names no DISPATCH_UNIT_SCADA FILE01, when the listed parts together do not hold a row on every day of the
    month, when the listing read again after all parts are fetched names a different part list, or when a request still
    fails after its retries. Otherwise the parts are cached and the gate record (listing SHA-256 of both reads, part list,
    part SHA-256, UTC) is returned for the acquisition report."""
    y, m = ym

    def read(url, validate):
        if client.path(url).exists() and url != listing_url(y, m):
            return client.path(url).read_bytes()   # a part cached by an earlier start that passed every check
        try:
            return client.fetch(url, validate, cache=False, record_failure=False, missing_ok=True, attempts=FORMAL_ATTEMPTS,
                                max_pause=FORMAL_MAX_PAUSE)
        except NotFound:
            raise NotYetPublished('HTTP 404: ' + url)
        except U.FetchError as e:
            raise NotYetPublished('unavailable after its retries: ' + str(e)[:300])
    first = read(listing_url(y, m), valid_listing)
    parts = sorted(set(listed_parts(first, SCADA, y, m)))
    info = dict(listing_sha256=sha(first), parts=parts)
    if not parts or parts[0] != 1:
        raise NotYetPublished(f'the {y}-{m:02d} listing names no {SCADA} FILE01 (parts {parts})', info)
    urls = [month_url(SCADA, y, m, n) for n in parts]
    try:
        bodies = [read(u, valid_mmsdm_zip) for u in urls]
    except NotYetPublished as e:
        raise NotYetPublished(str(e), info)
    missing = days_without_rows(bodies, ym)
    if missing:
        raise NotYetPublished(f'the listed parts {parts} hold no row on ' + ', '.join(missing[:5]) + (' ...' if len(missing) > 5 else ''), info)
    second = read(listing_url(y, m), valid_listing)
    again = sorted(set(listed_parts(second, SCADA, y, m)))
    if again != parts:
        raise NotYetPublished(f'the part list changed while the parts were fetched: {parts} then {again}', dict(info, listing_sha256_again=sha(second)))
    for u, b in zip(urls, bodies):
        if not client.path(u).exists():
            client.store(u, b)
    return dict(month=f'{y}-{m:02d}', utc=now(), listing_sha256=[sha(first), sha(second)], parts=parts, urls=urls,
                part_sha256=[sha(b) for b in bodies])


def month_parts(client, ym, cal, newest=None):
    """URLs of the DISPATCH_UNIT_SCADA parts of a month. Pre-cutoff months: the one file of the month (FILE01 or the DVD
    name). The newest month: the parts of the start gate (newest_month). Other 2026 months (formal mode, rule written into
    fetch_failures before freezing): FILE01 and every further part the month's DATA listing names."""
    y, m = ym
    if ym <= LAST_PRE_FREEZE_MONTH:
        return [month_url(SCADA, y, m)]
    if ym == FORMAL_NEWEST_MONTH:
        require(newest is not None and newest['month'] == f'{y}-{m:02d}', 'The newest month is read only after its start gate')
        return list(newest['urls'])
    body = client.get(listing_url(y, m), validate=valid_listing)
    parts = sorted(set(listed_parts(body, SCADA, y, m)))
    if not parts or parts[0] != 1:   # the month's file is FILE01; without it the month is a failed file
        raise U.FetchError(f'no {SCADA} FILE01 listed for {y}-{m:02d}')
    return [month_url(SCADA, y, m, n) for n in parts]


def listed_names(body):
    return [urllib.parse.unquote(h).rsplit('/', 1)[-1] for h in re.findall(rb'HREF="([^"]+)"', body, re.I) for h in [h.decode('latin-1')]]


def listed_parts(body, table, y, m):
    """Part numbers of a table in a month's DATA listing (1 for a DVD-named file)."""
    out = []
    pat_a = re.compile(r'^PUBLIC_ARCHIVE#' + re.escape(table) + r'#FILE(\d+)#' + f'{y}{m:02d}' + r'010000\.zip$', re.I)
    pat_d = re.compile(r'^PUBLIC_DVD_' + re.escape(table) + '_' + f'{y}{m:02d}' + r'010000\.zip$', re.I)
    for n in listed_names(body):
        a = pat_a.match(n)
        if a:
            out.append(int(a.group(1)))
        elif pat_d.match(n):
            out.append(1)
    return out


def layout_check(client, cal, budget=None):
    """Pre-freeze check (pre_freeze_tasks): each pre-cutoff month's DATA listing names exactly one DISPATCH_UNIT_SCADA file
    (FILE01 or the DVD name) and that file is the one requested; registration tables likewise for the snapshot month."""
    out = {}
    for ym in cal['months']:
        if ym > LAST_PRE_FREEZE_MONTH:
            continue
        if budget is not None and not budget.left():
            raise Interrupted('time budget used during the layout check')
        y, m = ym
        body = client.get(listing_url(y, m), validate=valid_listing)
        names = listed_names(body)
        scada = [n for n in names if SCADA in n.upper() and n.upper().endswith('.ZIP')]
        parts = listed_parts(body, SCADA, y, m)
        out[f'{y}-{m:02d}'] = dict(parts=parts, scada_like_names=scada, expected=file_name(SCADA, y, m),
                                   ok=parts == [1] and file_name(SCADA, y, m) in names)
        if ym == tuple(cal.get('snapshot_month', ())):
            out[f'{y}-{m:02d}']['registration_parts'] = {t: listed_parts(body, t, y, m) for t in REGISTRATION}
            out[f'{y}-{m:02d}']['ok'] &= all(v == [1] for v in out[f'{y}-{m:02d}']['registration_parts'].values())
    return out


def month_key(ym):
    return f'{ym[0]}-{ym[1]:02d}'


def key_month(key):
    return tuple(int(x) for x in key.split('-'))


def values(client, cal, cand, workers=1, cache_dir=None, budget=None, perturb=None, drop=None, bump=None, newest=None,
           before_post_cutoff=None, failed_months_override=None):
    """Daily station series (wind and solar candidates) over the months of the calendar. Fetch failures and months without
    a row on every day are failed files: in the stop range (months of the evaluation data range) they stop the domain;
    earlier they make their days invalid for every station. The months up to the cutoff month are parsed first; then
    before_post_cutoff(daily up to the cutoff) runs (formal mode: the pre-cutoff selection must equal the recount's) before
    any later month is parsed. Returns (Daily, record of files, failures, logs, issues and archive-wide interval counts)."""
    stations = [(s, v['duids']) for s, v in cand['wind'].items()] + [(s, v['duids']) for s, v in cand['solar'].items()]
    files, failed = {}, {}
    for ym in cal['months']:
        if budget is not None and not budget.left():
            raise Interrupted('time budget used during the downloads')
        key = month_key(ym)
        try:
            urls = month_parts(client, ym, cal, newest)
            for u in urls:
                client.get(u, validate=valid_mmsdm_zip)
            files[key] = [dict(url=u, file=client.path(u).name, sha256=sha(client.path(u).read_bytes())) for u in urls]
        except U.FetchError as e:
            failed[key] = 'fetch failure: ' + str(e)[:300]
    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    def parse(keys):
        jobs = []
        for key in keys:
            ym = key_month(key)
            paths = [client.cache / r['file'] for r in files[key]]
            pk = parse_key(paths, ym, stations, cal['cutoff'], perturb, drop, bump) if cache_dir else None
            if cache_dir and (cache_dir / f'{key}_{pk}.npz').exists():
                results[key] = load_parsed(cache_dir / f'{key}_{pk}.npz')
            else:
                jobs.append((key, pk, (paths, ym, stations, cal['cutoff'], perturb, drop, bump)))

        def done(key, pk, res):
            results[key] = res
            if cache_dir:
                save_parsed(cache_dir / f'{key}_{pk}.npz', res)
        if workers > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(workers) as pool:
                pending = {}
                for job in jobs:
                    if budget is not None and not budget.left():
                        break
                    pending[job[0]] = (job[1], pool.apply_async(_read_month_job, (job[2],)))
                    if len(pending) >= workers:
                        k0 = next(iter(pending))
                        pk0, r0 = pending.pop(k0)
                        done(k0, pk0, r0.get())
                for k0, (pk0, r0) in list(pending.items()):
                    done(k0, pk0, r0.get())
        else:
            for key, pk, args in jobs:
                if budget is not None and not budget.left():
                    break
                done(key, pk, read_month(*args))
        missing = [k for k in keys if k not in results]
        if missing:
            raise Interrupted(f'time budget used: {len(results)} of {len(files)} months parsed')

    def check(keys):
        for key in keys:
            if results[key]['log']['days_without_rows']:
                failed[key] = 'month not covered: no row on ' + ', '.join(results[key]['log']['days_without_rows'][:5])
        failed.update({k: v for k, v in (failed_months_override or {}).items() if k in keys or k not in files})
        stop = sorted(k for k in failed if key_month(k) in {tuple(x) for x in cal['stop_months']})
        if stop:
            raise DomainStop('failed files in the stop range (fetch_failures): ' + ', '.join(f'{k} ({failed[k]})' for k in stop))
    cutoff_month = month_of(cal['cutoff'])
    pre = [k for k in files if key_month(k) <= cutoff_month]
    post = [k for k in files if key_month(k) > cutoff_month]
    parse(pre)
    check(pre)
    if before_post_cutoff is not None:
        pre_months = [ym for ym in cal['months'] if ym <= cutoff_month]
        before_post_cutoff(assemble(results, pre_months, failed, client, files, stations, cal, perturb, drop, bump)[0])
    parse(post)
    check(post)
    daily, amax, aany, merged = assemble(results, cal['months'], failed, client, files, stations, cal, perturb, drop, bump)
    logs = {k: {x: v for x, v in r['log'].items() if x != 'out_of_range'} for k, r in sorted(results.items())}
    issues = dict(conflicting_duid_intervals=sum(l['conflicts'] for l in logs.values()), identical_repeated_rows=sum(l['identical_repeats'] for l in logs.values()),
                  nonfinite_duid_intervals=sum(l['nonfinite_duid_intervals'] for l in logs.values()),
                  off_grid_rows=sum(l['off_grid_rows'] for l in logs.values()), out_of_range_rows=sum(len(r['log']['out_of_range']) for r in results.values()),
                  out_of_range_rows_used=merged, perturbed_rows=sum(l['perturbed_rows'] for l in logs.values()),
                  dropped_rows=sum(l['dropped_rows'] for l in logs.values()), bumped_rows=sum(l.get('bumped_rows', 0) for l in logs.values()))
    archive = dict(definition='per day: the largest number of present intervals of any candidate DUID (max_duid) and the number of '
                              'intervals in which any candidate DUID is present (any_duid); a day with max_duid below 274 is invalid '
                              'for every station (availability_rule)',
                   days=len(daily.days), days_complete=int((amax == INTERVALS).sum()),
                   below_288={d: [int(amax[i]), int(aany[i])] for i, d in enumerate(daily.days) if amax[i] < INTERVALS},
                   below_274=[d for i, d in enumerate(daily.days) if amax[i] < VALID_MIN])
    return daily, dict(files=files, failed=failed, month_logs=logs, issues=issues, archive_intervals=archive)


def assemble(results, months_, failed, client, files, stations, cal, perturb, drop, bump):
    """Daily values and archive-wide interval counts over the given months from the parsed months (failed files: invalid
    days), with the rows dated outside their file's month merged under the file-assignment rule."""
    first = date(*months_[0], 1)
    ly, lm = months_[-1]
    n_days = ((date(ly + 1, 1, 1) if lm == 12 else date(ly, lm + 1, 1)) - first).days
    count = np.zeros((len(stations), n_days), dtype=np.int16)
    mean = np.full((len(stations), n_days), np.nan, dtype=np.float32)
    amax, aany = np.zeros(n_days, dtype=np.int16), np.zeros(n_days, dtype=np.int16)
    inside = {month_key(ym) for ym in months_}
    use = {k: r for k, r in results.items() if k in inside}
    for key, res in use.items():
        if key in failed:
            continue   # a failed file: its days are invalid for every station
        a = (date.fromisoformat(res['first_day']) - first).days
        n = res['count'].shape[1]
        count[:, a:a + n], mean[:, a:a + n] = res['count'], res['mean']
        amax[a:a + n], aany[a:a + n] = res['archive_max'], res['archive_any']
    merged = merge_out_of_range(use, client, files, stations, cal, failed, count, mean, amax, aany, first, perturb, drop, bump)
    return Daily([s for s, _ in stations], iso(first), count, mean), amax, aany, merged


def merge_out_of_range(results, client, files, stations, cal, failed, count, mean, amax, aany, first, perturb, drop, bump=None):
    """Rows dated outside their file's month (normally none). Under the file-assignment rule a day up to the cutoff uses only
    files of months up to the cutoff month and a later day every file; a used row is resolved together with the rows of the
    day's own file (identical rows once, conflicting rows missing) and the affected station-days are recomputed."""
    by_day = {}
    for key, res in results.items():
        if key in failed:
            continue
        fm = tuple(res['month'])
        for duid, s, v in res['log']['out_of_range']:
            d = iso(slot_day(s))
            if d <= cal['cutoff'] and fm > month_of(cal['cutoff']):
                continue
            by_day.setdefault(d, []).append((duid, s, v))
    used = 0
    duids = sorted({d for _, ds in stations for d in ds})
    index = {d: i for i, d in enumerate(duids)}
    for d, rows in sorted(by_day.items()):
        key = f'{d[:4]}-{d[5:7]}'
        if key in failed or key not in files or not (0 <= (date.fromisoformat(d) - first).days < count.shape[1]):
            continue   # the day's own file failed or lies outside the range: its days stay invalid
        blobs = [(client.cache / r['file']).read_bytes() for r in files[key]]
        ym = (int(d[:4]), int(d[5:7]))
        seen, _ = scan(blobs, index, ym, cal['cutoff'], perturb, drop, keep_days={date.fromisoformat(d)}, bump=bump)
        for duid, s, v in rows:
            k = index[duid] * SLOT_SPAN + s
            old = seen.get(k)
            seen[k] = v if old is None else (old if old is CONFLICT or old == v else CONFLICT)
            used += 1
        c, mnew, _, arch = aggregate(seen, [ds for _, ds in stations], index, d, 1)
        j = (date.fromisoformat(d) - first).days
        count[:, j], mean[:, j] = c[:, 0], mnew[:, 0]
        amax[j], aany[j] = arch['max_duid'][0], arch['any_duid'][0]
    return used


class Daily:
    """Daily station values: count of present station-intervals and the stored float32 mean (NaN unless valid)."""

    def __init__(self, stations, first_day, count, mean):
        self.stations, self.first_day, self.count, self.mean = list(stations), first_day, count, mean
        self.row = {s: i for i, s in enumerate(self.stations)}
        self._series = {}
        self.days = [iso(date.fromisoformat(first_day) + timedelta(i)) for i in range(count.shape[1])]
        self.col = {d: i for i, d in enumerate(self.days)}
        require(np.isfinite(mean[count >= VALID_MIN]).all() and np.isnan(mean[count < VALID_MIN]).all(), 'Daily values malformed')

    def series(self, s):
        """{iso date: stored float32 value as a Python float, or None when the day is not valid}."""
        if s not in self._series:
            i = self.row[s]
            self._series[s] = {d: (float(self.mean[i, j]) if self.count[i, j] >= VALID_MIN else None) for j, d in enumerate(self.days)}
        return self._series[s]

    def counts(self, s, a, b):
        return [int(self.count[self.row[s], self.col[d]]) if d in self.col else 0 for d in C.dates(a, b)]

    def save(self, path):
        with open(path, 'wb') as f:
            np.savez_compressed(f, stations=np.array(self.stations), first_day=np.array(self.first_day), count=self.count, mean=self.mean)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls([str(s) for s in z['stations']], str(z['first_day']), z['count'], z['mean'])


# --------------------------------------------------------------------------------------------------------------- screening
def s2_wind(ctx):
    """Daily mean > 0 MW on at least 90% of the days of the window (116 of 128; decisions: s2_definition)."""
    return 10 * sum(1 for v in ctx if v > 0) >= 9 * len(ctx)


def s_statistics(ctx):
    """The values behind S2-S4 of a complete window: days with a daily mean > 0 MW, the lag-7 seasonal-naive MAE and the
    longest run of identical daily values (recorded, so that the invariance test compares them, not only the decisions)."""
    return dict(days=len(ctx), positive_days=sum(1 for v in ctx if v > 0), lag7_mae=float(C.lag7_mae(ctx)),
                longest_identical_run=int(C.longest_identical_run(ctx)))


def s_rules(ctx, stats=None):
    """S2-S4 decided from the statistics of the window (S2 equals s2_wind)."""
    st = stats or s_statistics(ctx)
    return dict(S2=bool(10 * st['positive_days'] >= 9 * st['days']), S3=bool(st['lag7_mae'] > 0), S4=bool(st['longest_identical_run'] < 10))


def screen_station(series, cal):
    """S1 on the union windows (no completeness clause); S2-S4 on the shared screening window. Returns (passed, rules,
    statistics behind S2-S4, or None when the window is not complete)."""
    res = dict(S1=all(C.complete(series, a, b) for a, b in cal['s1_union']))
    ctx = C.values_in(series, *cal['shared_window'])
    st = None
    if any(v is None for v in ctx):
        res.update(S2=False, S3=False, S4=False)
    else:
        st = s_statistics(ctx)
        res.update(s_rules(ctx, st))
    return all(res.values()), res, st


def diff_corr(x, y):
    """Pearson correlation of first differences in pure Python (pairing.computation): math.fsum for means, centred
    cross-products and squares; 0 when either variance is 0."""
    x, y = [float(v) for v in x], [float(v) for v in y]
    dx = [x[i + 1] - x[i] for i in range(len(x) - 1)]
    dy = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    mx, my = math.fsum(dx) / len(dx), math.fsum(dy) / len(dy)
    u = [a - mx for a in dx]
    v = [b - my for b in dy]
    suu, svv = math.fsum(a * a for a in u), math.fsum(b * b for b in v)
    if suu == 0 or svv == 0:
        return 0.0
    return math.fsum(a * b for a, b in zip(u, v)) / math.sqrt(suu * svv)


def identical_share(sa, sb, a, b):
    both = [(x, y) for x, y in zip(C.values_in(sa, a, b), C.values_in(sb, a, b)) if x is not None and y is not None]
    return (sum(1 for x, y in both if x == y and x != 0) / len(both)) if both else None


def degenerate_pair(sa, sb, period):
    """degenerate_pair: identical non-zero daily means on >= 50% of the common valid days, or on >= 8 consecutive days at a
    lag of -3..+3 (a missing or zero day ends a run)."""
    share = identical_share(sa, sb, *period)
    run = C.longest_lagged_identical_run(sa, sb, *period, nonzero_only=True)
    return bool(C.degenerate(sa, sb, *period, nonzero_only=True) or run >= RUN_MIN), share, run


def greedy(ids, r, excluded=()):
    """Station pairs (smaller id, larger id) sorted by r descending, ties by the ids ascending; a pair is taken when neither
    station is taken yet. Returns the formed pairs in formation order and the stations left over."""
    excluded = set(excluded)
    cand = sorted((-r[(a, b)], a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if (a, b) not in excluded)
    used, pairs = set(), []
    for nr, a, b in cand:
        if a not in used and b not in used:
            used |= {a, b}
            pairs.append((a, b, -nr))
    return pairs, [s for s in ids if s not in used]


def screen_and_match(daily, cand, cal):
    """S1-S4 per wind station, degenerate pairs removed, greedy matching, lag correlations and rule A of the formed pairs."""
    wind = sorted(cand['wind'])
    series = {s: daily.series(s) for s in wind}
    stations = {}
    for s in wind:
        ok, res, st = screen_station(series[s], cal)
        stations[s] = dict(passed=ok, **res, statistics=st)
    ids = sorted(s for s in wind if stations[s]['passed'])
    ctx = {s: C.values_in(series[s], *cal['shared_window']) for s in ids}
    r, degenerate, deg_stats, pair_stats = {}, [], {}, {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            deg, share, run = degenerate_pair(series[a], series[b], cal['pair_rule_period'])
            deg_stats[(a, b)] = (share, run)
            if deg:
                degenerate.append(dict(pair=[a, b], identical_nonzero_share=share, longest_lagged_identical_run=run))
            r[(a, b)] = diff_corr(ctx[a], ctx[b])
            pair_stats[f'{a}|{b}'] = [r[(a, b)], share, run]   # every station pair: r, identical non-zero share, longest lagged run
    formed, unpaired = greedy(ids, r, {tuple(d['pair']) for d in degenerate})
    pairs = []
    for order, (a, b, rr) in enumerate(formed):
        share, run = deg_stats[(a, b)]
        rec = dict(order=order, pair=[a, b], r=rr, identical_nonzero_share=share, longest_lagged_identical_run=run,
                   lag_correlations=dict(full={str(k): v for k, v in C.lag_correlations(series[a], series[b], *cal['pair_rule_period']).items()},
                                         recent={str(k): v for k, v in C.lag_correlations(series[a], series[b], *cal['recent_window']).items()}),
                   level_correlation=level_corr(ctx[a], ctx[b]), weekday_removed_r=weekday_removed_diff_corr(ctx[a], ctx[b]))
        if cal['rule_a']:
            rec['A'] = {m: C.available(series[m], *cal['availability_range']) for m in (a, b)}
            rec['missing_target_dates'] = {m: C.missing_dates(series[m], *cal['availability_range']) for m in (a, b)}
            rec['passed'] = all(rec['A'].values())
        else:
            rec['A'], rec['passed'] = None, None
        pairs.append(rec)
    return dict(stations=stations, n=len(ids), passing_ids=ids, degenerate_pairs=degenerate, formed_pairs=pairs, unpaired=unpaired,
                pair_statistics=pair_stats)


def selection_log(sm):
    """The screening log: per station S1-S4 and their statistics, degenerate pairs, formed pairs, stations left over, and r,
    identical share and longest lagged run of every station pair."""
    return dict(stations=sm['stations'], degenerate_pairs=sm['degenerate_pairs'], formed_pairs=sm['formed_pairs'], unpaired=sm['unpaired'],
                pair_statistics=sm['pair_statistics'])


def level_corr(x, y):
    u, v = np.asarray(x, np.float64), np.asarray(y, np.float64)
    u, v = u - u.mean(), v - v.mean()
    den = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / den) if den > 0 else 0.0


def weekday_removed_diff_corr(x, y):
    """similarity_bins measure of protocol/tpami_analysis_plan_v01.json for wind (raw MW): within the window subtract the mean
    of each day of the week (position modulo 7), take first differences, Pearson correlation; 0 if either variance is 0.
    Reported only (similarity.also_reported); never used for a selection."""
    def prep(v):
        v = np.asarray(v, np.float64).copy()
        pos = np.arange(len(v)) % 7
        for k in range(7):
            v[pos == k] -= v[pos == k].mean()
        return np.diff(v)
    u, v = prep(x), prep(y)
    u, v = u - u.mean(), v - v.mean()
    den = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / den) if den > 0 else 0.0


# ----------------------------------------------------------------------------------------------------------------- driver
OUTPUTS = ('daily.npz', 'candidates.json', 'screening_log.json', 'passed_pairs.json', 'a_removed_pairs.json', 'acquisition_report.json')


def check_calendar(design, mode='formal'):
    """formal_mode (review N9): the calendar of the code equals the design's window table and ranges."""
    cal = calendar(mode)
    W = design['windows']
    require(cal['worlds'] == W['by_world'], 'Calendar: windows.by_world differs from the code')
    for mine, field in (('shared_window', 'shared_screening_window'), ('s1_union', 's1_union'), ('availability_range', 'availability_range'),
                        ('evaluation_data_range', 'evaluation_data_range'), ('pair_rule_period', 'pair_rule_period')):
        require(cal[mine] == W[field], f'Calendar: windows.{field} differs from the code')
    return cal


def pre_cutoff_check(recount):
    """formal_mode (review S4): before any 2026 file is parsed, the candidate stations, the daily values up to the cutoff and
    the pre-cutoff selection (screening log: S1-S4 with their statistics, degenerate pairs, formed pairs, every pair's r)
    must equal those of the pinned recount; otherwise the domain stops."""
    def check(daily_pre, cand, cal):
        diffs = []
        if json.dumps({g: cand[g] for g in ('wind', 'solar')}, sort_keys=True) != json.dumps({g: recount['candidates'][g] for g in ('wind', 'solar')}, sort_keys=True):
            diffs.append('candidate stations')
        r = recount['daily']
        if (daily_pre.first_day, daily_pre.stations) != (r.first_day, r.stations) or not np.array_equal(daily_pre.count, r.count) \
                or not np.array_equal(daily_pre.mean, r.mean, equal_nan=True):
            diffs.append('daily values up to the cutoff')
        mine = selection_log(screen_and_match(daily_pre, cand, dict(cal, rule_a=False)))
        if json.dumps(mine, sort_keys=True) != json.dumps(recount['log'], sort_keys=True):
            diffs.append('pre-cutoff selection')
        if diffs:
            raise DomainStop('the formal pre-cutoff stage differs from the recount: ' + ', '.join(diffs))
    return check


def acquire(client, design, mode, workers=1, cache_dir=None, budget=None, perturb=None, drop=None, bump=None, check_layout=True,
            after_candidates=None, before_post_cutoff=None, newest=None):
    """Registration snapshot, values, screening and matching of a mode. Returns the acquisition record (in memory). Formal
    mode: after_candidates(cand) runs right after the candidate stage (pin check), before_post_cutoff(daily, cand, cal)
    before any 2026 file is parsed (pin check, equality with the recount), newest is the start-gate record."""
    master_seed(design)
    cal = calendar(mode)
    started = now()
    cand = candidates(client, cal)
    if after_candidates is not None:
        after_candidates(cand)
    layout = layout_check(client, cal, budget) if check_layout and mode != 'formal' else None
    hook = None if before_post_cutoff is None else (lambda daily_pre: before_post_cutoff(daily_pre, cand, cal))
    daily, files = values(client, cal, cand, workers, cache_dir, budget, perturb, drop, bump, newest, hook)
    return finish(design, mode, cal, cand, daily, files, layout, started, newest)


def finish(design, mode, cal, cand, daily, files, layout, started, newest=None):
    sm = screen_and_match(daily, cand, cal)
    formed = sm['formed_pairs']
    passed = [p for p in formed if p['passed'] or not cal['rule_a']]
    removed = [p for p in formed if cal['rule_a'] and not p['passed']]
    st = sm['stations']
    regions = {}
    for v in cand['wind'].values():
        regions[v['region']] = regions.get(v['region'], 0) + 1
    report = dict(mode=mode, started_utc=started, finished_utc=now(), design_sha256=sha(DESIGN.read_bytes()), code_sha256=CODE_SHA,
                  numpy_version=np.__version__, calendar={k: v for k, v in cal.items() if k != 'worlds'},
                  snapshot=cand['snapshot'], wind_stations=len(cand['wind']), wind_regions=dict(sorted(regions.items())),
                  wind_duids=sum(len(v['duids']) for v in cand['wind'].values()), solar_stations=len(cand['solar']),
                  solar_duids=sum(len(v['duids']) for v in cand['solar'].values()), registration_notes=cand['notes'],
                  rule_pass={k: sum(1 for r in st.values() if r[k]) for k in ('S1', 'S2', 'S3', 'S4')}, n=sm['n'],
                  failures={s: [k for k in ('S1', 'S2', 'S3', 'S4') if not r[k]] for s, r in st.items() if not r['passed']},
                  degenerate_station_pairs=len(sm['degenerate_pairs']), P_greedy=len(formed), unpaired=sm['unpaired'],
                  P=len(passed) if cal['rule_a'] else None, pairs_removed_by_A=len(removed) if cal['rule_a'] else None,
                  archive_layout_check=layout, newest_month_gate=newest, files=files['files'], failed_files=files['failed'],
                  data_issues=files['issues'], archive_intervals=files.get('archive_intervals'), month_logs=files['month_logs'])
    return dict(report=report, log=selection_log(sm), passed=passed, a_removed=removed, candidates=cand, daily=daily, calendar=cal)


def write(acq, out):
    """The acquisition outputs and acquisition_manifest.json with the SHA-256 of each (checked by load and the world builder)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    acq['daily'].save(out / 'daily.npz')
    for name, value in (('candidates.json', {k: v for k, v in acq['candidates'].items()}), ('screening_log.json', acq['log']),
                        ('passed_pairs.json', acq['passed']), ('a_removed_pairs.json', acq['a_removed']),
                        ('acquisition_report.json', acq['report'])):
        (out / name).write_text(json.dumps(value, indent=1 if name == 'acquisition_report.json' else None) + '\n')
    manifest = dict(mode=acq['report']['mode'], created_utc=now(), code_sha256=CODE_SHA, design_sha256=acq['report']['design_sha256'],
                    files={n: sha((out / n).read_bytes()) for n in OUTPUTS})
    (out / 'acquisition_manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def load(acq_dir, mode=None):
    """The acquisition outputs, each checked against the SHA-256 in acquisition_manifest.json (refused on any difference)."""
    d = Path(acq_dir)
    mpath = d / 'acquisition_manifest.json'
    require(mpath.exists(), f'No acquisition_manifest.json in {d}: the outputs carry no SHA-256 record')
    man = json.loads(mpath.read_text())
    bad = [n for n in OUTPUTS if not (d / n).exists() or sha((d / n).read_bytes()) != man['files'].get(n)]
    require(not bad, 'Acquisition outputs differ from their manifest: ' + ', '.join(bad))
    report = json.loads((d / 'acquisition_report.json').read_text())
    mode = mode or report['mode']
    return dict(report=report, log=json.loads((d / 'screening_log.json').read_text()), passed=json.loads((d / 'passed_pairs.json').read_text()),
                a_removed=json.loads((d / 'a_removed_pairs.json').read_text()), candidates=json.loads((d / 'candidates.json').read_text()),
                daily=Daily.load(d / 'daily.npz'), calendar=calendar(mode), manifest=man, manifest_sha256=sha(mpath.read_bytes()))


def log_start(out, rec):
    """One line per formal start in OUT/starts.jsonl: the outcome and the start-gate record (listing SHA-256, parts)."""
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / 'starts.jsonl', 'a') as f:
        f.write(json.dumps(dict(utc=now(), **rec)) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=sorted(MODES))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, help='response cache (default OUT/raw); refused in formal mode')
    ap.add_argument('--parse-cache', type=Path, help='per-month parse results (default OUT/parsed); refused in formal mode')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--max-seconds', type=float)
    a = ap.parse_args(argv)
    design = json.loads(DESIGN.read_text())
    raw = a.out / 'raw'
    rec, hooks = None, {}
    if a.mode == 'formal':
        import wind_freeze_v01 as F   # design, code, numpy, master seed and calendar against the freeze record; pins copied
        require(a.cache is None and a.parse_cache is None, '--cache and --parse-cache are not allowed in formal mode')
        require(design['status'].startswith('frozen'), 'The wind design is not frozen')
        rec = F.formal_setup(raw)
        recount = F.recount_from_record(rec)
        check = pre_cutoff_check(recount)

        def before_post_cutoff(daily_pre, cand, cal):
            F.snapshot_check(raw, rec)
            check(daily_pre, cand, cal)
        hooks = dict(after_candidates=lambda cand: F.snapshot_check(raw, rec), before_post_cutoff=before_post_cutoff)
    cache = a.cache or raw
    client = WindClient(cache, formal=a.mode == 'formal')
    budget = Budget(a.max_seconds)
    try:
        newest = None
        if a.mode == 'formal':
            newest = newest_month(client)   # requested first, on every start (formal_acquisition_start)
            log_start(a.out, dict(status='gate_passed', gate=newest))
        acq = acquire(client, design, a.mode, a.workers, a.parse_cache or a.out / 'parsed', budget, newest=newest, **hooks)
        if rec is not None:
            F.snapshot_check(raw, rec)
    except Interrupted as e:
        print(json.dumps(dict(status='interrupted', note=str(e))))
        sys.exit(3)
    except NotYetPublished as e:
        if a.mode == 'formal':
            log_start(a.out, dict(status='not_yet_published', reason=str(e)[:500], **e.info))
        print(json.dumps(dict(status='not_yet_published', reason=str(e)[:500], note='no part cached, no failure recorded; start again later')))
        sys.exit(4)
    except (DomainStop, U.FetchError) as e:   # a stop of the design, or a request that failed for good (review N8)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'stop_report.json').write_text(json.dumps(dict(status='stopped', kind=type(e).__name__, reason=str(e), utc=now()), indent=1) + '\n')
        print(json.dumps(dict(status='stopped', reason=str(e))))
        sys.exit(5)
    write(acq, a.out)
    r = acq['report']
    print(json.dumps({k: r[k] for k in ('mode', 'wind_stations', 'wind_regions', 'solar_stations', 'rule_pass', 'n', 'degenerate_station_pairs',
                                        'P_greedy', 'unpaired', 'P', 'pairs_removed_by_A', 'failed_files', 'data_issues')}, indent=1))
    print(json.dumps(dict(archive_days_below_288=r['archive_intervals']['below_288'], archive_days_below_274=r['archive_intervals']['below_274'])))


if __name__ == '__main__':
    main()
