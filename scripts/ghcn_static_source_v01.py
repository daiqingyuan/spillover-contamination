"""GHCN-Daily TMAX from the by_year static files, answered in the form of the NCEI Access Data Service: draft, not frozen
(second attempt of the station domains, protocol/STATION_SECOND_ATTEMPT_DRAFT_v03.md, section 4.4).

The first attempt asked the Access Data Service (dataset daily-summaries, dataTypes TMAX, units metric, attributes) for
batches of stations. The same data set is published as one gzip file per year (by_year/YYYY.csv.gz: station, date,
element, value in tenths of a degree, M flag, Q flag, S flag, observation time; every element of every station). This
module reads those files once into a local index and then answers a request of the first attempt's form with the body the
service gives: a header, then for every requested station in the order of the request one row per date on which the
station has any element, with the TMAX value in degrees (one decimal) and the three flags, or with two empty fields when
that date has no TMAX. The frozen parsing and screening functions therefore run unchanged on its answers.
"""
from pathlib import Path
import gzip, hashlib, json, urllib.parse

HEADER = b'"STATION","DATE","TMAX","TMAX_ATTRIBUTES"\n'
BUCKETS = 256
VALUES_PREFIX = 'https://www.ncei.noaa.gov/access/services/data/v1?'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def bucket(station):
    return hashlib.sha256(station).digest()[0] if isinstance(station, bytes) else hashlib.sha256(station.encode()).digest()[0]


def extract_year(path, stations, work_dir):
    """One by_year file -> for the wanted stations, appended to bucket files: b'ID,YYYYMMDD,value,M,Q,S' for every TMAX
    line and b'ID,YYYYMMDD' once per run of other elements of a station and date. The order of the file is not relied
    on (the 2020 file is not in date order throughout); finish_index() joins the lines of a station and date."""
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    wanted = {s.encode(): bucket(s) for s in stations}
    outs = [open(work / f'bucket_{i:03d}.txt', 'ab') for i in range(BUCKETS)]
    counts = dict(lines=0, wanted_lines=0, tmax=0, date_steps_back=0)
    last, day = None, b''
    with gzip.open(path, 'rb') as f:
        for line in f:
            counts['lines'] += 1
            b = wanted.get(line[:11])
            if b is None:
                continue
            counts['wanted_lines'] += 1
            key = line[:20]
            require(line[11:12] == b',' and line[20:21] == b',' and key[12:].isdigit(), f'{path}: unexpected line {line!r}')
            if key[12:] < day:
                counts['date_steps_back'] += 1
            day = key[12:]
            if line[21:25] == b'TMAX':
                p = line.rstrip(b'\n').split(b',')
                require(len(p) == 8 and p[3] not in (b'', b'-9999'), f'{path}: unexpected TMAX line {line!r}')
                outs[b].write(key + b',' + b','.join(p[3:7]) + b'\n'); counts['tmax'] += 1
            elif key != last:
                outs[b].write(key + b'\n')
            last = key
    for o in outs:
        o.close()
    return counts


def finish_index(work_dir, index_dir):
    """Bucket files -> values.txt, one record per station and date with any element, ordered by station and date
    (b'ID,YYYYMMDD,value,M,Q,S' or b'ID,YYYYMMDD' when the date has no TMAX), and index.json {station: [offset, bytes]}.
    Two TMAX lines for one station and date stop the build."""
    work, out = Path(work_dir), Path(index_dir); out.mkdir(parents=True, exist_ok=True)
    index, pos, records, tmax = {}, 0, 0, 0
    with open(out / 'values.txt', 'wb') as f:
        for i in range(BUCKETS):
            p = work / f'bucket_{i:03d}.txt'
            merged = {}
            for r in (p.read_bytes().splitlines() if p.exists() else []):
                key, rest = r[:20], r[21:]
                require(not (rest and merged.get(key)), f'Two TMAX lines for {key!r}')
                merged[key] = rest or merged.get(key, b'')
            start, sid = pos, None
            for key in sorted(merged):
                if key[:11] != sid:
                    if sid is not None:
                        index[sid.decode()] = [start, pos - start]
                    sid, start = key[:11], pos
                r = key + (b',' + merged[key] if merged[key] else b'')
                f.write(r + b'\n'); pos += len(r) + 1; records += 1; tmax += bool(merged[key])
            if sid is not None:
                index[sid.decode()] = [start, pos - start]
    (out / 'index.json').write_text(json.dumps(index))
    return dict(stations=len(index), records=records, tmax=tmax, bytes=pos)


def degrees(tenths):
    """b'-5' -> b'-0.5', b'184' -> b'18.4': the service prints degrees with one decimal."""
    n = int(tenths)
    return (b'-' if n < 0 else b'') + str(abs(n) // 10).encode() + b'.' + str(abs(n) % 10).encode()


class StaticValues:
    def __init__(self, index_dir):
        self.dir = Path(index_dir)
        self.index = json.loads((self.dir / 'index.json').read_text())
        self.f = open(self.dir / 'values.txt', 'rb')

    def rows(self, station):
        if station not in self.index:
            return []
        off, n = self.index[station]
        self.f.seek(off)
        return self.f.read(n).splitlines()

    def response(self, stations, start, end):
        """The body the service gives for these stations and dates (ISO dates, both ends included)."""
        a, b = start.replace('-', '').encode(), end.replace('-', '').encode()
        out = [HEADER]
        for s in stations:
            sid = s.encode()
            for r in self.rows(s):
                d = r[12:20]
                if d < a or d > b:
                    continue
                iso = d[:4] + b'-' + d[4:6] + b'-' + d[6:8]
                if len(r) == 20:
                    out.append(b'"' + sid + b'","' + iso + b'",,\n')
                else:
                    v, m, q, sf = r[21:].split(b',')
                    out.append(b'"' + sid + b'","' + iso + b'","' + degrees(v) + b'","' + m + b',' + q + b',' + sf + b'"\n')
        return b''.join(out)


def parse_request(url):
    """Stations and dates of a values request of the frozen acquisition; anything else is refused."""
    require(url.startswith(VALUES_PREFIX), 'Not a values request: ' + url)
    q = urllib.parse.parse_qs(url[len(VALUES_PREFIX):], keep_blank_values=True)
    require(q.get('dataset') == ['daily-summaries'] and q.get('dataTypes') == ['TMAX'] and q.get('units') == ['metric']
            and q.get('includeAttributes') == ['true'] and q.get('format') == ['csv'], 'A values request of another form: ' + url)
    return q['stations'][0].split(','), q['startDate'][0], q['endDate'][0]


class StaticClient:
    """Stands in for the frozen cached client: values requests are answered from the static index; every other request
    (the station list, the inventory, the version file) comes from `files`, a client that serves the pinned snapshot.
    A body the caller's validate() rejects raises the frozen FetchError, as a request that finally failed does; nothing
    is written."""
    def __init__(self, values, files, fetch_error):
        self.values, self.files, self.fetch_error, self.answered = values, files, fetch_error, 0

    def get(self, url, validate=None):
        if not url.startswith(VALUES_PREFIX):
            return self.files.get(url, validate=validate)
        stations, start, end = parse_request(url)
        body = self.values.response(stations, start, end)
        self.answered += 1
        if validate is not None and not validate(body):
            raise self.fetch_error('unexpected response body (static files): ' + url)
        return body
