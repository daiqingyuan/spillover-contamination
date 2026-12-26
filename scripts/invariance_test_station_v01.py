"""Invariance test of the station-domain selection (designs 'invariance_test'): draft for review.

Offline, on the cache of a 2020 rehearsal: every value and every QFLAG dated after the (shifted) screening cutoff, and every
field that plays no role in S or A anywhere (USGS qualifier and approval status; GHCN MFLAG and SFLAG), are replaced at random
while the positions of missing records are kept. Acquisition and world construction are re-run on the unperturbed and on the
perturbed responses; the screening decisions, passed pairs, world count, strata boundaries, worlds, main reserves and bridge
reserves must be identical. A negative control removes one pre-cutoff record of the first selected pair and must change the
selection. No request reaches the network: a request that is not in the cache stops the test.
Usage: python3 invariance_test_station_v01.py --domain {usgs,ghcn} --acq DIR --out REPORT.json
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, sys, tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G
import prepare_station_worlds_v01 as PW

PERTURB_KEY = 97   # not one of the design keys
QFLAGS = ['', 'D', 'G', 'I', 'K', 'L', 'M', 'N', 'O', 'R', 'S', 'T', 'W', 'X', 'Z']
MFLAGS, SFLAGS = ['', 'B', 'D', 'H', 'K', 'L', 'O', 'P', 'T', 'U'], ['', '0', '6', '7', 'H', 'K', 'W', 'X', 'Z']
QUALIFIERS, APPROVALS = ['', 'Ice', 'Eqp', 'Bkw', 'Dis', 'Mnt', 'Ssn', 'Fld'], ['Approved', 'Provisional']


class NotCached(RuntimeError):
    pass


class OfflineClient:
    """Serves cached responses only, optionally transformed; records every URL it served."""

    def __init__(self, cache, transform=None):
        self.cache, self.transform, self.urls = Path(cache), transform, []

    def get(self, url, validate=None):
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + '.bin')
        if not path.exists():
            raise NotCached(url)
        self.urls.append(url)
        body = path.read_bytes()
        return self.transform(url, body) if self.transform else body

    def pages(self, url):
        return U.Client.pages(self, url)   # the same OGC 'next'-link paging over this client's get


def usgs_transform(cutoff, rng, drop=None):
    def f(url, body):
        if '/collections/daily/items' not in url:
            return body
        rows = list(csv.DictReader(io.StringIO(body.decode('utf-8'))))
        if not rows:
            return body
        fields = list(rows[0].keys())
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            d = (r.get('time') or '')[:10]
            if drop and r.get('monitoring_location_id') == drop[0] and d == drop[1]:
                continue
            if (r.get('value') or '').strip() and d > cutoff:
                r['value'] = f'{rng.uniform(0.01, 1e5):.2f}'
            r['qualifier'] = QUALIFIERS[int(rng.integers(len(QUALIFIERS)))]
            r['approval_status'] = APPROVALS[int(rng.integers(len(APPROVALS)))]
            w.writerow(r)
        return out.getvalue().encode()
    return f


def ghcn_transform(cutoff, rng, drop=None):
    def f(url, body):
        if 'access/services/data' not in url:
            return body
        rows = list(csv.reader(io.StringIO(body.decode('utf-8'))))
        if len(rows) < 2:
            return body
        head, out = rows[0], io.StringIO()
        i_s, i_d, i_v, i_a = (head.index(k) for k in ('STATION', 'DATE', 'TMAX', 'TMAX_ATTRIBUTES'))
        w = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator='\n')
        w.writerow(head)
        for r in rows[1:]:
            d = r[i_d][:10]
            if drop and r[i_s] == drop[0] and d == drop[1]:
                continue
            attrs = r[i_a].split(',')
            while len(attrs) < 3:
                attrs.append('')
            attrs[0] = MFLAGS[int(rng.integers(len(MFLAGS)))]
            attrs[2] = SFLAGS[int(rng.integers(len(SFLAGS)))]
            if d > cutoff:
                if r[i_v].strip():
                    r[i_v] = f'{rng.uniform(-50, 50):.1f}'
                attrs[1] = QFLAGS[int(rng.integers(len(QFLAGS)))]
            r[i_a] = ','.join(attrs)
            w.writerow(r)
        return out.getvalue().encode()
    return f


def run(domain, design, cache, transform=None):
    """Acquisition (rehearsal mode) and world construction on the given client; returns the selection summary."""
    client = OfflineClient(cache, transform)
    acq = (U if domain == 'usgs' else G).acquire
    res = acq(client, design, 'rehearsal', None) if domain == 'usgs' else acq(client, design, 'rehearsal')
    report, log, passed, candidates = res
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name, value in (('candidates.json', candidates), ('screening_log.json', log), ('passed_pairs.json', passed)):
            (t / name).write_text(json.dumps(value))
        built = PW.construct(design, 'rehearsal', t, client, domain)
    decisions = [dict({k: r.get(k) for k in ('order', 'pair', 'passed', 'degenerate', 'copied', 'fetched_after_stop')},
                      **{m: ({k: v for k, v in r[m].items()} if isinstance(r.get(m), dict) else None) for m in ('member_0', 'member_1')})
                 for r in log]
    return dict(decisions=decisions, passed=[(p['order'], p['pair']) for p in passed], W=built['W'], history=built['history'],
                cuts=built['cuts'], worlds=[[(p['pair'], p['stratum']) for p in wp] for wp in built['worlds']],
                main=built['main'], bridge=built['bridge'], requests=len(client.urls))


def compare(a, b):
    keys = ('decisions', 'passed', 'W', 'history', 'cuts', 'worlds', 'main', 'bridge')
    return {k: json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True) for k in keys}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # the code that runs, read before anything else
    design_bytes = (U.DESIGN if a.domain == 'usgs' else G.DESIGN).read_bytes()
    design = json.loads(design_bytes)
    cutoff = C.shift_date('2026-04-30', C.REHEARSAL_SHIFT_DAYS)
    cache = a.acq / 'raw'
    T = usgs_transform if a.domain == 'usgs' else ghcn_transform
    base = run(a.domain, design, cache)
    stored = [(p['order'], p['pair']) for p in json.loads((a.acq / 'passed_pairs.json').read_text())]
    pert = run(a.domain, design, cache, T(cutoff, C.rng(design['master_seed'], PERTURB_KEY, 1)))
    first = base['passed'][0][1]
    W = C.shift_windows(design['windows'], C.REHEARSAL_SHIFT_DAYS)
    drop_day = C.shift_date('2025-03-03', C.REHEARSAL_SHIFT_DAYS)   # inside the first full-record window of S1
    try:
        neg = run(a.domain, design, cache, T(cutoff, C.rng(design['master_seed'], PERTURB_KEY, 2), drop=(first[0], drop_day)))
        neg_same, neg_note = compare(base, neg), 'completed on cached responses'
    except NotCached as e:   # the selected pair failed and screening had to go past the cached candidates: the selection changed
        neg_same, neg_note = dict(passed=False), 'stopped: needed an uncached request (' + str(e)[:120] + '...)'
    same = compare(base, pert)
    report = dict(test='station selection invariance', domain=a.domain, created_utc=datetime.now(timezone.utc).isoformat(),
                  cutoff=cutoff, perturbed=('every value and QFLAG after the cutoff; MFLAG and SFLAG everywhere' if a.domain == 'ghcn'
                                            else 'every value after the cutoff; qualifier and approval status everywhere'),
                  baseline_matches_stored_rehearsal=base['passed'] == stored, baseline_requests=base['requests'],
                  perturbed_requests=pert['requests'], identical=same, invariant=all(same.values()),
                  negative_control=dict(dropped_record=[first[0], drop_day], identical=neg_same, selection_changed=not all(neg_same.values()),
                                        note=neg_note),
                  worlds=base['W'], strata_upper_bounds=base['cuts'], passed_pairs=len(base['passed']),
                  script_sha256=script_sha, design_sha256=hashlib.sha256(design_bytes).hexdigest())
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
