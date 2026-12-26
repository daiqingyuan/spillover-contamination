"""Block 1 data acquisition: Wikipedia en/de page pairs (protocol/real_exposure_design_v01.json).

Resumable and deterministic: candidate order, screening and the stop rule depend only on the frozen
design and on the fetched data up to 2026-04-30. Raw API responses are cached once (gzip) and never
overwritten; re-running continues from the cache. No model, no outcome analysis.
Usage: python3 acquire_real_exposure_v01.py --expected-design-sha256 SHA [--seconds 150] [--finalize]
"""
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
import argparse, csv, gzip, hashlib, json, os, time, urllib.parse, urllib.request, urllib.error
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/real_exposure_design_v01.json'
RAW = ROOT / 'data/raw/real_exposure_v01'
OUT = ROOT / 'data/real_exposure_v01'
START, END, SCREEN_END = date(2024, 1, 1), date(2026, 10, 31), date(2026, 4, 30)
DAYS = [START + timedelta(days=k) for k in range((END - START).days + 1)]
IDX = {d: k for k, d in enumerate(DAYS)}


def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)


class Client:
    """Sequential requests with per-host spacing (as in the project's earlier boundary client) and Retry-After."""
    INTERVAL = {'en.wikipedia.org': 1.0, 'wikimedia.org': 0.25}

    def __init__(self, ua, per_second):
        self.headers = {'User-Agent': ua}; self.ceiling = 1.0 / per_second; self.last = {}; self.requests = 0; self.retries = 0
    def get(self, url):
        host = urllib.parse.urlsplit(url).hostname
        gap = max(self.ceiling, self.INTERVAL.get(host, 1.0))
        for attempt in range(6):
            wait = gap - (time.monotonic() - self.last.get(host, 0.0))
            if wait > 0: time.sleep(wait)
            self.last[host] = time.monotonic(); self.requests += 1
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=self.headers), timeout=60) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404: return 404, e.read()
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    ra = e.headers.get('Retry-After', '')
                    self.retries += 1; time.sleep(min(60, int(ra)) if ra.isdigit() else 2 ** (attempt + 2)); continue
                raise
            except urllib.error.URLError:
                if attempt < 5: self.retries += 1; time.sleep(2 ** (attempt + 2)); continue
                raise
        raise RuntimeError('unreachable')


def cached(path, fetch):
    """Return raw bytes for a cache path; fetch exactly once if absent. Records status in a sidecar."""
    meta = path.with_suffix('.meta.json')
    if path.exists():
        return json.loads(meta.read_text())['status'], gzip.decompress(path.read_bytes())
    status, body = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_bytes(gzip.compress(body, mtime=0)); tmp.replace(path)
    meta.write_text(json.dumps(dict(status=status, sha256=sha(body), bytes=len(body),
                                    fetched_utc=datetime.now(timezone.utc).isoformat())) + '\n')
    return status, body


def sample_titles(design):
    rows = list(csv.DictReader((ROOT / design['candidate_pool']['path']).open(encoding='utf-8')))
    require(len(rows) == 100000, 'Pool size changed')
    order = np.random.default_rng(np.random.SeedSequence([design['master_seed'], 1])).permutation(100000)[:3000]
    return [rows[int(i)]['page_name'] for i in order]


def resolve(client, titles):
    """Original title -> (final en title, de title) or a drop reason, in candidate order."""
    out = []
    for b in range(0, len(titles), 50):
        batch = titles[b:b + 50]
        usable = [t for t in batch if '|' not in t and t.strip()]
        q = urllib.parse.urlencode(dict(action='query', redirects=1, prop='langlinks|info', lllang='de', lllimit='max',
                                        format='json', titles='|'.join(usable)))
        status, body = cached(RAW / 'resolve' / f'batch_{b // 50:03d}.json.gz', lambda: client.get('https://en.wikipedia.org/w/api.php?' + q))
        require(status == 200, 'Title resolution failed')
        data = json.loads(body); qd = data.get('query', {})
        require('continue' not in data, 'Unexpected continuation in title resolution')
        norm = {x['from']: x['to'] for x in qd.get('normalized', [])}
        redir = {x['from']: x['to'] for x in qd.get('redirects', [])}
        pages = {p['title']: p for p in qd.get('pages', {}).values()}
        for t in batch:
            if t not in usable: out.append(dict(original=t, drop='invalid_title')); continue
            n = norm.get(t, t); f = redir.get(n, n); p = pages.get(f)
            if p is None or 'missing' in p or 'invalid' in p: out.append(dict(original=t, drop='missing_page')); continue
            de = [l['*'] for l in p.get('langlinks', []) if l.get('lang') == 'de']
            if not de: out.append(dict(original=t, en=f, drop='no_de_langlink')); continue
            out.append(dict(original=t, en=f, de=de[0]))
    return out


def pv_path(project, title):
    return RAW / 'pageviews' / project / (hashlib.sha1(title.encode()).hexdigest() + '.json.gz')


def series(client, project, title):
    url = ('https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/' + project + '/all-access/user/'
           + urllib.parse.quote(title.replace(' ', '_'), safe='') + '/daily/20240101/20261031')
    status, body = cached(pv_path(project, title), lambda: client.get(url))
    x = np.zeros(len(DAYS), dtype=np.float64); present = np.zeros(len(DAYS), dtype=bool)
    if status == 200:
        for it in json.loads(body)['items']:
            d = datetime.strptime(it['timestamp'][:8], '%Y%m%d').date()
            if d in IDX: x[IDX[d]] = it['views']; present[IDX[d]] = True
    return status, x, present


def screen(design, xe, pe, xd, pd_):
    w = design['windows']['pre_context']; a, b = IDX[date.fromisoformat(w[0])], IDX[date.fromisoformat(w[1])] + 1
    s_end = IDX[SCREEN_END] + 1; reasons = []
    for name, x, p in (('en', xe, pe), ('de', xd, pd_)):
        if not (p[:s_end].all() and (x[:s_end] > 0).all()): reasons.append(name + ':S1')
        ctx = x[a:b]
        if ctx.mean() < 30: reasons.append(name + ':S2')
        if np.mean(np.abs(ctx[7:] - ctx[:-7])) <= 0: reasons.append(name + ':S3')
    return reasons


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True)
    ap.add_argument('--seconds', type=float, default=150.0); ap.add_argument('--finalize', action='store_true'); a = ap.parse_args()
    require(sha(DESIGN.read_bytes()) == a.expected_design_sha256, 'Frozen design changed')
    design = json.loads(DESIGN.read_text()); require(np.__version__ == design['numpy_version'], 'NumPy version differs')
    deadline = time.monotonic() + a.seconds
    # Wikimedia's User-Agent policy asks for contact details. The contact is supplied at run time only
    # (WIKIMEDIA_CONTACT) and is never written to project files; the manifest records only that one was used.
    contact = os.environ.get('WIKIMEDIA_CONTACT', '').strip()
    ua = design['pageviews']['user_agent'] if not contact else design['pageviews']['user_agent'][:-1] + '; ' + contact + ') python-urllib'
    client = Client(ua, design['pageviews']['max_requests_per_second'])
    titles = sample_titles(design); resolved = resolve(client, titles)
    seen, pairs = set(), []
    for r in resolved:
        if 'drop' in r or r['en'] in seen: continue
        seen.add(r['en']); pairs.append(r)
    log, passing = [], 0
    for k, pr in enumerate(pairs):
        if passing == 512: break
        if time.monotonic() > deadline and not (pv_path('en.wikipedia', pr['en']).exists() and pv_path('de.wikipedia', pr['de']).exists()):
            print(json.dumps(dict(status='paused', pairs_screened=k, passing=passing, requests=client.requests, retries=client.retries))); return
        se, xe, pe = series(client, 'en.wikipedia', pr['en']); sd, xd, pd_ = series(client, 'de.wikipedia', pr['de'])
        reasons = (['en:http' + str(se)] if se != 200 else []) + (['de:http' + str(sd)] if sd != 200 else [])
        reasons += screen(design, xe, pe, xd, pd_) if not reasons else []
        passing += not reasons
        log.append(dict(order=k, original=pr['original'], en=pr['en'], de=pr['de'], passed=not reasons, reasons=reasons))
    status = 'complete_512_passing' if passing == 512 else 'candidates_exhausted'
    print(json.dumps(dict(status=status, pairs_screened=len(log), passing=passing, requests=client.requests, retries=client.retries)))
    if a.finalize:
        require(not OUT.exists(), 'Never overwrite frozen acquisition output'); OUT.mkdir(parents=True)
        files = {str(p.relative_to(ROOT)): dict(sha256=sha(p.read_bytes()), bytes=p.stat().st_size) for p in sorted(RAW.rglob('*')) if p.is_file()}
        drops = {}
        for r in resolved:
            if 'drop' in r: drops[r['drop']] = drops.get(r['drop'], 0) + 1
        (OUT / 'screening_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1) + '\n')
        manifest = dict(status=status, created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=a.expected_design_sha256,
                        script_sha256=sha(Path(__file__).read_bytes()), candidates_sampled=len(titles), resolution_drops=drops,
                        unique_candidate_pairs=len(pairs), pairs_screened=len(log), passing_pairs=passing,
                        screening_log_sha256=sha((OUT / 'screening_log.json').read_bytes()), raw_files=len(files), raw_file_records=files,
                        data_used_for_screening_through=str(SCREEN_END), request_spacing_seconds=Client.INTERVAL, retry_after_honored=True, user_agent_contact_included=bool(contact), sequential_requests=True, model_execution=False, outcome_analysis=False)
        (OUT / 'acquisition_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')
        print('finalized', OUT)


if __name__ == '__main__':
    main()
