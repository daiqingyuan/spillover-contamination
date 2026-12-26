"""Feasibility count for the language-model module (protocol/LLM_MODULE_FEASIBILITY_COUNT_PLAN_v01.md); metadata only.

Estimates, from a random sample, how many German Wikipedia articles created in 2026 have an English version that was
also created in 2026. Phases (resumable; one invocation works for at most --seconds):
  log     the page-creation log of German Wikipedia, main namespace, from 2026-01-01 to the count time fixed at the
          first invocation (log id, page id, timestamp)
  sample  a uniform sample of SAMPLE creation records (numpy default_rng(SEED) over the records sorted by log id)
  de      metadata of the sampled pages: missing, namespace, redirect, disambiguation, length, English language link
  en      metadata of the linked English pages (redirects followed): missing, namespace, disambiguation, length,
          timestamp of the first revision
  final   counts at the length thresholds, totals extrapolated with Wilson intervals, the plan's decision rule;
          the result files are written once (--finalize OUT_DIR)
No article text is requested or stored. The contact for the User-Agent is read from WIKIMEDIA_CONTACT at run time and
is written nowhere; the result records only that one was used. Working files live in --state (outside the project).
Usage: WIKIMEDIA_CONTACT=... python3 scripts/count_llm_module_feasibility_v01.py --state DIR [--seconds 120] [--finalize OUT_DIR]
"""
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, gzip, hashlib, json, math, os, threading, time, urllib.error, urllib.parse, urllib.request

import numpy as np

START = '2026-01-01T00:00:00Z'
SAMPLE, SEED = 5000, 20261110
THRESHOLDS = (2000, 4000, 8000)
DECISION_THRESHOLD, FEASIBLE_LOWER, INFEASIBLE_POINT = 4000, 1000, 600
NEEDED_PAIRS = 512
API = {'de': 'https://de.wikipedia.org/w/api.php', 'en': 'https://en.wikipedia.org/w/api.php'}
MIN_INTERVAL = 0.2          # at most five requests per second, over all threads
THREADS = 4
Z = 1.959963984540054


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Client:
    def __init__(self, contact):
        require(contact != '', 'WIKIMEDIA_CONTACT is required (Wikimedia User-Agent policy); it is used in memory only')
        self.headers = {'User-Agent': f'PretrainingExposureAudit/0.1 (feasibility count of page metadata; {contact}) python-urllib',
                        'Accept-Encoding': 'gzip'}
        self.last, self.requests, self.retries, self.lock = 0.0, 0, 0, threading.Lock()

    def throttle(self):
        with self.lock:
            wait = MIN_INTERVAL - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.requests += 1

    def get(self, wiki, params):
        params = dict(params, format='json', formatversion='2', maxlag='5')
        url = API[wiki] + '?' + urllib.parse.urlencode(params)
        for attempt in range(6):
            self.throttle()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=self.headers), timeout=30) as resp:
                    raw = resp.read()
                    if resp.headers.get('Content-Encoding') == 'gzip':
                        raw = gzip.decompress(raw)
                data = json.loads(raw)
                if 'error' in data:
                    require(data['error'].get('code') == 'maxlag', 'API error: ' + json.dumps(data['error'])[:300])
                    time.sleep(5)
                else:
                    return data
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                code = getattr(exc, 'code', None)
                require(code in (None, 429, 500, 502, 503, 504), f'HTTP error {code}')
                time.sleep(min(60, 2 ** attempt * 2))
            with self.lock:
                self.retries += 1
        raise RuntimeError('Request failed repeatedly: ' + wiki)


def load_state(folder):
    p = folder / 'state.json'
    if p.exists():
        return json.loads(p.read_text())
    return dict(count_time=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:00Z'), phase='log', log_continue=None, requests={})


def save_state(folder, state):
    tmp = folder / 'state.json.tmp'
    tmp.write_text(json.dumps(state, indent=1) + '\n')
    tmp.replace(folder / 'state.json')


def read_jsonl(path):
    """Rows of an append-only file; a last line cut off by an interrupted invocation is removed from the file."""
    if not path.exists():
        return []
    text = path.read_text()
    if text and not text.endswith('\n'):
        text = text[:text.rfind('\n') + 1]
        path.write_text(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def phase_log(client, folder, state, deadline):
    with open(folder / 'log.csv', 'a') as f:
        while time.monotonic() < deadline:
            params = dict(action='query', list='logevents', letype='create', lenamespace='0', lestart=START, leend=state['count_time'],
                          ledir='newer', lelimit='max', leprop='ids|timestamp')
            if state['log_continue']:
                params.update(state['log_continue'])
            data = client.get('de', params)
            for e in data['query']['logevents']:
                f.write(f"{e['logid']},{e.get('pageid', 0)},{e['timestamp']}\n")
            f.flush()
            if 'continue' not in data:
                state['phase'] = 'sample'
                return
            state['log_continue'] = {k: v for k, v in data['continue'].items() if k != 'continue'}
            save_state(folder, state)


def log_records(folder):
    rows = {}
    with open(folder / 'log.csv') as f:
        for line in f:
            logid, pageid, ts = line.strip().split(',')
            rows[int(logid)] = (int(pageid), ts)
    return sorted((k, v[0], v[1]) for k, v in rows.items())


def phase_sample(folder, state):
    records = log_records(folder)
    require(len(records) >= SAMPLE and all(START <= r[2] <= state['count_time'] for r in records), 'Creation log malformed or too short')
    pick = np.sort(np.random.default_rng(SEED).choice(len(records), size=SAMPLE, replace=False))
    digest = hashlib.sha256('\n'.join(f'{a},{b},{c}' for a, b, c in records).encode()).hexdigest()
    (folder / 'sample.json').write_text(json.dumps([records[i] for i in pick]))
    state.update(phase='de', log_records=len(records), log_sha256=digest, first_record=records[0][2], last_record=records[-1][2])


def german_batch(client, batch):
    pages, cont = {}, {}
    while True:
        data = client.get('de', dict(action='query', pageids='|'.join(map(str, batch)), prop='info|pageprops|langlinks',
                                     ppprop='disambiguation', lllang='en', lllimit='max', **cont))
        for p in data['query']['pages']:
            row = pages.setdefault(p['pageid'], dict(pageid=p['pageid'], missing=bool(p.get('missing', False)), ns=p.get('ns'),
                                                     redirect=bool(p.get('redirect', False)), length=p.get('length'),
                                                     disambiguation=False, en_title=None))
            if 'disambiguation' in p.get('pageprops', {}):
                row['disambiguation'] = True
            for link in p.get('langlinks', []):
                if link['lang'] == 'en':
                    row['en_title'] = link['title']
        if 'continue' not in data:
            break
        cont = {k: v for k, v in data['continue'].items() if k != 'continue'}
    require(sorted(pages) == sorted(batch), 'German metadata incomplete for a batch')
    return [pages[i] for i in batch]


def phase_de(client, folder, state, deadline):
    sample = json.loads((folder / 'sample.json').read_text())
    ids = sorted({r[1] for r in sample if r[1] > 0})
    done = {row['pageid'] for row in read_jsonl(folder / 'de.jsonl')}
    todo = [i for i in ids if i not in done]
    batches = [todo[k:k + 50] for k in range(0, len(todo), 50)]
    with open(folder / 'de.jsonl', 'a') as f, ThreadPoolExecutor(THREADS) as pool:
        while batches and time.monotonic() < deadline:
            now, batches = batches[:THREADS], batches[THREADS:]
            for rows in pool.map(lambda b: german_batch(client, b), now):
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
    if not batches:
        state['phase'] = 'en'


def english_page(client, title):
    data = client.get('en', dict(action='query', titles=title, redirects='1', prop='info|pageprops|revisions', ppprop='disambiguation',
                                 rvlimit='1', rvdir='newer', rvprop='timestamp'))
    pages = data['query'].get('pages', [])
    require(len(pages) == 1, 'Unexpected English response for a title')
    p = pages[0]
    revs = p.get('revisions') or []
    return dict(asked=title, title=p.get('title'), followed_redirect=bool(data['query'].get('redirects')),
                missing=bool(p.get('missing', False) or p.get('invalid', False)), ns=p.get('ns'), length=p.get('length'),
                disambiguation='disambiguation' in p.get('pageprops', {}), first_revision=revs[0]['timestamp'] if revs else None)


def phase_en(client, folder, state, deadline):
    de = read_jsonl(folder / 'de.jsonl')
    titles = sorted({row['en_title'] for row in de if row['en_title']})
    done = {row['asked'] for row in read_jsonl(folder / 'en.jsonl')}
    todo = [t for t in titles if t not in done]
    with open(folder / 'en.jsonl', 'a') as f, ThreadPoolExecutor(THREADS) as pool:
        while todo and time.monotonic() < deadline:
            now, todo = todo[:4 * THREADS], todo[4 * THREADS:]
            for row in pool.map(lambda t: english_page(client, t), now):
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
    if not todo:
        state['phase'] = 'final'


def wilson(k, n):
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(folder, state):
    sample = json.loads((folder / 'sample.json').read_text())
    de = {row['pageid']: row for row in read_jsonl(folder / 'de.jsonl')}
    en = {row['asked']: row for row in read_jsonl(folder / 'en.jsonl')}
    N, n = state['log_records'], len(sample)
    rows, counts = [], {}
    for logid, pageid, created in sample:
        d = de.get(pageid) if pageid > 0 else None
        e = en.get(d['en_title']) if d and d['en_title'] else None
        article = bool(d and not d['missing'] and d['ns'] == 0 and not d['redirect'] and not d['disambiguation'])
        english = bool(article and e and not e['missing'] and e['ns'] == 0 and not e['disambiguation'])
        new_english = bool(english and e['first_revision'] is not None and e['first_revision'] >= START)
        rows.append(dict(logid=logid, pageid=pageid, created=created, de_missing=d is None or d['missing'], de_ns=d['ns'] if d else None,
                         de_redirect=bool(d and d['redirect']), de_disambiguation=bool(d and d['disambiguation']), de_length=d['length'] if d else None,
                         has_en_link=bool(d and d['en_title']), en_missing=bool(e['missing']) if e else None, en_ns=e['ns'] if e else None,
                         en_disambiguation=bool(e['disambiguation']) if e else None, en_length=e['length'] if e else None,
                         en_first_revision=e['first_revision'] if e else None, en_followed_redirect=bool(e['followed_redirect']) if e else None,
                         de_article=article, en_article=english, en_created_2026=new_english))
    flow = dict(sampled=n, page_still_exists=sum(not r['de_missing'] for r in rows), german_article=sum(r['de_article'] for r in rows),
                with_english_link=sum(r['de_article'] and r['has_en_link'] for r in rows), english_article=sum(r['en_article'] for r in rows),
                english_created_2026=sum(r['en_created_2026'] for r in rows))

    def estimate(k):
        low, high = wilson(k, n)
        return dict(sample_count=k, estimated_total=N * k / n, interval_95=[N * low, N * high])
    for th in THRESHOLDS:
        pairs = sum(r['en_created_2026'] and r['de_length'] >= th and r['en_length'] >= th for r in rows)
        only = sum(r['de_article'] and not r['has_en_link'] and r['de_length'] >= th for r in rows)
        counts[str(th)] = dict(pairs_both_created_2026=estimate(pairs), german_only_articles=estimate(only))
    main = counts[str(DECISION_THRESHOLD)]['pairs_both_created_2026']
    decision = ('feasible' if main['interval_95'][0] >= FEASIBLE_LOWER else 'not_feasible_with_this_unit_definition' if main['estimated_total'] < INFEASIBLE_POINT
                else 'undecided_full_census_needed')
    result = dict(
        record_id='llm_module_feasibility_count_v01', plan='protocol/LLM_MODULE_FEASIBILITY_COUNT_PLAN_v01.md', created_utc=datetime.now(timezone.utc).isoformat(),
        population=dict(wiki='de.wikipedia.org', log='create', namespace=0, start=START, end=state['count_time'], records=N,
                        first_record=state['first_record'], last_record=state['last_record'], records_sha256=state['log_sha256'],
                        note=('creation-log records of the main namespace; pages drafted in user space and moved into the main namespace are not in this '
                              'log, so the totals are lower bounds for new articles')),
        sample=dict(size=n, seed=SEED, generator='numpy.random.default_rng(SEED).choice over the records sorted by log id, without replacement'),
        english_side='langlinks of the German page (lllang=en); redirects followed; created in 2026 = first revision at or after ' + START,
        eligibility=('German page exists in the main namespace, is neither a redirect nor a disambiguation page; English page likewise, first revision '
                     'in 2026; both lengths in bytes at or above the threshold'),
        sample_flow=flow, by_length_threshold=counts, interval='Wilson score interval for the sample proportion, times the number of records',
        decision_rule=dict(threshold=DECISION_THRESHOLD, feasible_if_interval_lower_at_least=FEASIBLE_LOWER, not_feasible_if_point_below=INFEASIBLE_POINT,
                           pairs_needed_for_16_worlds=NEEDED_PAIRS),
        decision=decision, requests=state['requests'], contact_supplied=True, article_text_requested=False,
        environment=dict(numpy=np.__version__))
    return result, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=120.0)
    ap.add_argument('--finalize', type=Path)
    a = ap.parse_args(argv)
    a.state.mkdir(parents=True, exist_ok=True)
    state = load_state(a.state)
    deadline = time.monotonic() + a.seconds
    client = Client(os.environ.get('WIKIMEDIA_CONTACT', '').strip())
    while state['phase'] != 'final' and time.monotonic() < deadline:
        phase = state['phase']
        if phase == 'log':
            phase_log(client, a.state, state, deadline)
        elif phase == 'sample':
            phase_sample(a.state, state)
        elif phase == 'de':
            phase_de(client, a.state, state, deadline)
        elif phase == 'en':
            phase_en(client, a.state, state, deadline)
        state['requests'][phase] = state['requests'].get(phase, 0) + client.requests
        state['requests']['retries'] = state['requests'].get('retries', 0) + client.retries
        client.requests = client.retries = 0
        save_state(a.state, state)
    progress = dict(phase=state['phase'], count_time=state['count_time'], requests=state['requests'],
                    log_lines=sum(1 for _ in open(a.state / 'log.csv')) if (a.state / 'log.csv').exists() else 0,
                    de_done=len(read_jsonl(a.state / 'de.jsonl')), en_done=len(read_jsonl(a.state / 'en.jsonl')))
    if state['phase'] == 'final' and a.finalize is not None:
        result, rows = summarize(a.state, state)
        out = a.finalize
        require(not (out / 'feasibility_count_v01.json').exists(), 'The count was already written')
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'feasibility_count_v01_sample.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            wr.writeheader(); wr.writerows(rows)
        result['sample_file'] = dict(path='feasibility_count_v01_sample.csv', sha256=hashlib.sha256((out / 'feasibility_count_v01_sample.csv').read_bytes()).hexdigest(),
                                     note='page ids and metadata only; no titles of English pages, no text')
        (out / 'feasibility_count_v01.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
        progress.update(decision=result['decision'], by_length_threshold=result['by_length_threshold'], sample_flow=result['sample_flow'])
    print(json.dumps(progress, indent=1))


if __name__ == '__main__':
    main()
