"""Acquisition of the pilot texts of the language-model module (protocol/llm_module_pilot_acquisition_design_v01.json).

Phases (resumable; one invocation works for about --seconds and always makes at least one step):
  logs        the creation log of German Wikipedia (main namespace, pilot window; one chain of requests per month), a sample of
              the creation log of English Wikipedia (one request per day at a seeded time of day) and the English id floor
  pairs       German creation records in their seeded order: page checks (L1), text, screening (L2-L4), until the number of
              passing pairs of the design is reached or the records are exhausted
  en, de      background: creation records of that wiki in their seeded order, single-language articles, same screening
  final       --finalize OUT writes the acquisition files (once)
Decisions are made one candidate at a time in the candidate order and appended to a file; an interrupted run continues after
the last decision. The response of every text request is stored once under --raw and read from there afterwards.
The contact for the User-Agent is read from WIKIMEDIA_CONTACT at run time and written nowhere. Tokenizers are loaded from
local files (HF_HOME; scripts/prepare_llm_module_worlds_v01.py --fetch downloads the tokenizer files at the pinned revisions).
Working files live in --state (outside the project).
Usage: WIKIMEDIA_CONTACT=... HF_HOME=... python3 scripts/acquire_llm_module_pilot_v01.py --state DIR [--seconds 150] [--finalize]
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse, gzip, hashlib, json, os, threading, time

import numpy as np
import requests

import count_llm_module_feasibility_v01 as C          # API addresses, read_jsonl, require
import llm_module_text_v01 as T

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/llm_module_pilot_acquisition_design_v01.json'
DESIGN_SHA = 'e2199eac8d3cd6dd621182e7f58830bd8457ac820b0760936b99c5c96b50dc6f'      # frozen acquisition design (protocol/llm_module_pilot_acquisition_freeze_record_v01.json)
OUT = ROOT / 'data/llm_module_v01/pilot/acquisition'
RAW = ROOT / 'data/llm_module_v01/pilot/raw'
BATCH, THREADS, TITLES = 50, 10, 25
MIN_INTERVAL = 0.2          # at most five requests per second, over all threads
UNAVAILABLE = ('nosuchpageid', 'missingtitle', 'permissiondenied', 'nosuchrevid')
LANG = ('en', 'de')                                   # language index of the seed keys: 0 = en, 1 = de
OTHER = dict(en='de', de='en')
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'tokenizer.model')
WRITE_LOCK = threading.Lock()
require = C.require


class Client:
    """Requests to the two wikis over kept-alive connections; at most one request per MIN_INTERVAL seconds over all threads."""

    def __init__(self, contact):
        require(contact != '', 'WIKIMEDIA_CONTACT is required (Wikimedia User-Agent policy); it is used in memory only')
        self.session = requests.Session()
        self.session.mount('https://', requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2 * THREADS))
        self.session.headers.update({'User-Agent': 'PretrainingExposureAudit/0.1 (text of newly created articles for a study of language models; '
                                                   f'{contact}) python-requests', 'Accept-Encoding': 'gzip'})
        self.last, self.requests, self.retries, self.lock = 0.0, 0, 0, threading.Lock()

    def throttle(self):
        with self.lock:
            wait = MIN_INTERVAL - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.requests += 1

    def ask(self, wiki, params, accept=()):
        """The JSON answer of a request; an API error whose code is in accept is returned as dict(error=code), any other is raised."""
        params = dict(params, format='json', formatversion='2', maxlag='5')
        for attempt in range(6):
            self.throttle()
            try:
                resp = self.session.get(C.API[wiki], params=params, timeout=60)
                require(resp.status_code in (200, 429, 500, 502, 503, 504), f'HTTP error {resp.status_code}')
                if resp.status_code == 200:
                    data = resp.json()
                    code = data.get('error', {}).get('code')
                    if code is None:
                        return data
                    if code in accept:
                        return dict(error=code)
                    require(code == 'maxlag', 'API error: ' + json.dumps(data['error'])[:300])
                time.sleep(5 if resp.status_code == 200 else min(60, 2 ** attempt * 2))
            except (requests.ConnectionError, requests.Timeout):
                time.sleep(min(60, 2 ** attempt * 2))
            with self.lock:
                self.retries += 1
        raise RuntimeError('Request failed repeatedly: ' + wiki)

    def get(self, wiki, params):
        return self.ask(wiki, params)


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design():
    raw = DESIGN.read_bytes()
    require(DESIGN_SHA is None or hashlib.sha256(raw).hexdigest() == DESIGN_SHA, 'The acquisition design differs from the frozen one')
    return json.loads(raw)


# ---- requests ---------------------------------------------------------------------------------------------------------

def query(client, wiki, params):
    """All parts of a query (continuation followed): the pages merged by page id or title, and the title maps."""
    pages, maps, cont = {}, dict(normalized={}, redirects={}), {}
    while True:
        data = client.get(wiki, dict(params, action='query', **cont))
        q = data.get('query', {})
        for kind in maps:
            maps[kind].update({m['from']: m['to'] for m in q.get(kind, [])})
        for p in q.get('pages', []):
            row = pages.setdefault(('id', p['pageid']) if 'pageid' in p else ('title', p.get('title')), dict(langlinks=[], pageprops={}))
            row['langlinks'] += p.get('langlinks', [])
            row['pageprops'].update(p.get('pageprops', {}))
            row.update({k: v for k, v in p.items() if k not in ('langlinks', 'pageprops')})
        if 'continue' not in data:
            return list(pages.values()), maps
        cont = {k: v for k, v in data['continue'].items() if k != 'continue'}


def page_row(p, other=None):
    links = [link['title'] for link in p['langlinks'] if link['lang'] == other]
    return dict(pageid=p.get('pageid', 0), title=p.get('title'), missing=bool(p.get('missing') or p.get('invalid')), ns=p.get('ns'),
                redirect=bool(p.get('redirect')), disambiguation='disambiguation' in p['pageprops'], length=p.get('length') or 0,
                revid=p.get('lastrevid') or 0, other=links[0] if links else None)


def page_fault(row, min_bytes):
    """The first part of the page rule that the page fails, or None."""
    for name, bad in (('missing', row['missing']), ('namespace', row['ns'] != 0), ('redirect', row['redirect']),
                      ('disambiguation', row['disambiguation']), ('short', row['length'] < min_bytes)):
        if bad:
            return name
    return None


def page_batch(client, wiki, ids):
    """Metadata of pages by id, with the language link to the other wiki: {page id: row}."""
    pages, _ = query(client, wiki, dict(pageids='|'.join(map(str, ids)), prop='info|pageprops|langlinks', ppprop='disambiguation',
                                        lllang=OTHER[wiki], lllimit='max'))
    rows = {p['pageid']: page_row(p, OTHER[wiki]) for p in pages if 'pageid' in p}
    require(sorted(rows) == sorted(ids), 'Page metadata incomplete for a batch')
    return rows


def title_batch(client, wiki, titles):
    """Metadata of pages by title, redirects followed: {asked title: row or None}."""
    out = {}
    for k in range(0, len(titles), TITLES):
        part = titles[k:k + TITLES]
        pages, maps = query(client, wiki, dict(titles='|'.join(part), redirects='1', prop='info|pageprops', ppprop='disambiguation'))
        by_title = {p.get('title'): p for p in pages}
        for t in part:
            final = maps['normalized'].get(t, t)
            for _ in range(5):
                if final not in maps['redirects']:
                    break
                final = maps['redirects'][final]
            out[t] = page_row(by_title[final]) if final in by_title else None
    return out


def first_revision(client, wiki, pageid):
    data = client.get(wiki, dict(action='query', pageids=str(pageid), prop='revisions', rvlimit='1', rvdir='newer', rvprop='ids|timestamp'))
    pages = data.get('query', {}).get('pages', [])
    revs = pages[0].get('revisions') if pages else None
    return revs[0]['timestamp'] if revs else None


def page_text(client, wiki, pageid, revid, raw):
    """The stored response of the text request of a page; requested (for revision revid) and stored when not there. None when
    the revision is not available."""
    path = raw / wiki / f'{pageid}.json.gz'
    if not path.exists():
        data = client.ask(wiki, dict(action='parse', oldid=str(revid), prop='text|revid', disablelimitreport='1', disableeditsection='1',
                                     disabletoc='1'), accept=UNAVAILABLE) if revid > 0 else dict(error='norevision')
        if 'error' in data:
            return None
        p = data['parse']
        require(p['pageid'] == pageid and p['revid'] == revid and isinstance(p['text'], str), 'Unexpected text response')
        row = dict(wiki=wiki, pageid=pageid, title=p['title'], revid=p['revid'], requested_utc=now(), html=p['text'])
        with WRITE_LOCK:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.parent / f'{pageid}.tmp'
                tmp.write_bytes(gzip.compress(json.dumps(row, ensure_ascii=False).encode(), mtime=0))
                os.replace(tmp, path)
    return json.loads(gzip.decompress(path.read_bytes()))


# ---- logs and candidates ------------------------------------------------------------------------------------------------

def log_slices(d):
    """The requests of the log phase: {name: dict(wiki, start, end, chain)}.

    German: the whole window, one chain of requests per calendar month. English: for day k of the window one request for the
    first creation events at or after second s_k of that day, s = default_rng(SeedSequence([master_seed, 7])).integers(0, 86400, days)."""
    fmt = '%Y-%m-%dT%H:%M:%SZ'
    t0, t1 = (datetime.strptime(x, fmt) for x in d['window'])
    out, start = {}, t0
    while start <= t1:
        following = (start.replace(day=1) + timedelta(days=32)).replace(day=1, hour=0, minute=0, second=0)
        out[f'de_{start:%Y%m}'] = dict(wiki='de', start=start.strftime(fmt), end=min(t1, following - timedelta(seconds=1)).strftime(fmt), chain=True)
        start = following
    days = (t1.date() - t0.date()).days + 1
    seconds = np.random.default_rng(np.random.SeedSequence([d['master_seed'], 7])).integers(0, 86400, size=days)
    for k in range(days):
        s = datetime(t0.year, t0.month, t0.day) + timedelta(days=k, seconds=int(seconds[k]))
        if t0 <= s <= t1:
            out[f'en_{k:03d}'] = dict(wiki='en', start=s.strftime(fmt), end=d['window'][1], chain=False)
    return out


def phase_logs(client, folder, state, deadline, d):
    slices, lock, first = log_slices(d), threading.Lock(), [True]
    state['log_continue'] = {name: state['log_continue'].get(name) for name in slices}

    def work(name):
        s = slices[name]
        while state['log_continue'][name] != 'done' and (first.pop() if first else time.monotonic() < deadline):
            params = dict(action='query', list='logevents', letype='create', lenamespace='0', lestart=s['start'], leend=s['end'],
                          ledir='newer', lelimit='max', leprop='ids|timestamp')
            params.update(state['log_continue'][name] or {})
            data = client.get(s['wiki'], params)
            text = ''.join(f"{e.get('logid', 0)},{e.get('logpage', 0)},{e.get('timestamp', '')}\n" for e in data['query']['logevents'])
            with lock:
                with open(folder / f"log_{s['wiki']}.csv", 'a') as f:
                    f.write(text)
                more = s['chain'] and 'continue' in data
                state['log_continue'][name] = {k: v for k, v in data['continue'].items() if k != 'continue'} if more else 'done'
                save_state(folder, state)

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(work, [name for name in slices if state['log_continue'][name] != 'done']))
    if all(v == 'done' for v in state['log_continue'].values()):
        data = client.get('en', dict(action='query', list='logevents', letype='create', lestart=d['window'][0], ledir='newer', lelimit='50',
                                     leprop='ids|timestamp'))
        ids = [e['logpage'] for e in data['query']['logevents'] if e.get('logpage', 0) > 0]
        require(len(ids) > 0, 'No creation event for the English id floor')
        for wiki in ('de', 'en'):                         # the order of arrival is replaced by the order of the log ids, every event once
            rows = log_rows(folder, wiki)
            (folder / f'log_{wiki}.csv').write_text(''.join(f'{logid},{rows[logid][0]},{rows[logid][1]}\n' for logid in sorted(rows)))
        state.update(english_id_floor=min(ids) - d['logs']['floor_margin'], phase='pairs',
                     log_sha256={wiki: file_sha(folder / f'log_{wiki}.csv') for wiki in ('de', 'en')})


def log_rows(folder, wiki):
    """{log id: (page id, timestamp)} of the well-formed lines of a log file (a line cut off by an interruption is skipped)."""
    rows = {}
    with open(folder / f'log_{wiki}.csv') as f:
        for line in f:
            part = line.rstrip('\n').split(',')
            if len(part) == 3 and part[0].isdigit() and part[1].isdigit() and len(part[2]) == 20:
                rows[int(part[0])] = (int(part[1]), part[2])
    return rows


def records(folder, wiki, window):
    """(log id, page id, timestamp) of the creation records: one per page (smallest log id), inside the window, by log id."""
    rows, seen, out = log_rows(folder, wiki), set(), []
    for logid in sorted(rows):
        page, ts = rows[logid]
        if logid > 0 and page > 0 and page not in seen and window[0] <= ts <= window[1]:
            seen.add(page)
            out.append((logid, page, ts))
    return out


def ordered(recs, master, key):
    perm = np.random.default_rng(np.random.SeedSequence([master, *key])).permutation(len(recs))
    return [recs[int(j)] for j in perm]


def candidates(folder, state, d, walk_name):
    for wiki in ('de', 'en'):
        require(file_sha(folder / f'log_{wiki}.csv') == state['log_sha256'][wiki], 'A creation log changed after the log phase')
    if walk_name == 'pairs':
        return ordered(records(folder, 'de', d['window']), d['master_seed'], (1,))
    return ordered(records(folder, walk_name, d['window']), d['master_seed'], (6, LANG.index(walk_name)))


# ---- evidence (requests, in worker threads) and decisions (in order, in the main thread) -----------------------------

def fetch_pair_batch(client, d, floor, raw, batch):
    win, min_bytes = d['window'], d['page_rule']['min_bytes']
    meta = page_batch(client, 'de', [r[1] for r in batch])
    titles = sorted({m['other'] for m in meta.values() if page_fault(m, min_bytes) is None and m['other'] and '#' not in m['other']})
    en = title_batch(client, 'en', titles)
    out = []
    for logid, pid, created in batch:
        m = meta[pid]
        ev = dict(logid=logid, de=pid, created=created, de_length=m['length'])
        fault = page_fault(m, min_bytes)
        if fault:
            ev.update(status='de_page', fault=fault)
        elif m['other'] is None:
            ev.update(status='no_en_link')
        else:
            e = en.get(m['other'])
            ev['en_title'] = m['other']
            fault = 'section_link' if '#' in m['other'] else 'missing' if e is None else page_fault(e, min_bytes)
            if fault:
                ev.update(status='en_page', fault=fault)
            else:
                ev.update(en=e['pageid'], en_length=e['length'])
                if e['pageid'] < floor:
                    ev.update(status='en_older')
                else:
                    ev['en_first'] = first_revision(client, 'en', e['pageid'])
                    if ev['en_first'] is None or not win[0] <= ev['en_first'] <= win[1]:
                        ev.update(status='en_outside_window')
                    else:
                        ev['texts'] = dict(de=page_text(client, 'de', pid, m['revid'], raw), en=page_text(client, 'en', e['pageid'], e['revid'], raw))
                        if None in ev['texts'].values():
                            ev.update(status='text_unavailable')
        out.append(ev)
    return out


def fetch_background_batch(client, d, wiki, pair_pages, raw, batch):
    meta = page_batch(client, wiki, [r[1] for r in batch])
    out = []
    for logid, pid, created in batch:
        m = meta[pid]
        ev = dict(logid=logid, pageid=pid, created=created, length=m['length'])
        fault = page_fault(m, d['page_rule']['min_bytes'])
        if fault:
            ev.update(status='page', fault=fault)
        elif m['other'] is not None:
            ev.update(status='linked')
        elif pid in pair_pages:
            ev.update(status='pair_page')
        else:
            ev['texts'] = {wiki: page_text(client, wiki, pid, m['revid'], raw)}
            if ev['texts'][wiki] is None:
                ev.update(status='text_unavailable')
        out.append(ev)
    return out


def screened(text_row, tokenizers):
    """L2 and L3 of one page: (record, failed rule or None, chunk or None)."""
    try:
        prose = T.prose(text_row['html'])
    except RuntimeError:
        prose = ''
    info = dict(title=text_row['title'], revid=text_row['revid'], html_sha256=T.sha(text_row['html']), prose_chars=len(prose))
    cut = T.chunk(prose)
    if cut is None:
        return info, 'L2', None
    info.update(bounds=cut[1], chunk_sha256=T.sha(cut[0]), tokens=T.token_counts(cut[0], tokenizers))
    return info, None if T.passes_tokens(info['tokens']) else 'L3', cut[0]


def decide(ev, langs, tokenizers, overlap, chunk_file):
    """The decision row of a candidate. langs = ('de', 'en') for a pair, (wiki,) for a background page."""
    row = {k: v for k, v in ev.items() if k != 'texts'}
    if 'status' in row:
        return row
    done = {lang: screened(ev['texts'][lang], tokenizers) for lang in langs}
    row['pages'] = {lang: done[lang][0] for lang in langs}
    failed = [(rule, lang) for rule in ('L2', 'L3') for lang in langs if done[lang][1] == rule]
    if failed:
        rule, lang = failed[0]
        row['status'] = f'{rule}_{lang}' if rule == 'L2' and len(langs) == 2 else rule
        return row
    chunks = {lang: done[lang][2] for lang in langs}
    if any(overlap.shared(lang, chunks[lang]) for lang in langs) or (len(langs) == 2 and T.shares_window(*chunks.values())):
        row['status'] = 'L4'
        return row
    for lang in langs:
        page = ev[lang] if len(langs) == 2 else ev['pageid']
        chunk_file.write(json.dumps(dict(lang=lang, pageid=page, bounds=done[lang][0]['bounds'], chunk=chunks[lang]), ensure_ascii=False) + '\n')
        overlap.add(lang, chunks[lang])
    chunk_file.flush()
    row['status'] = 'pass'
    return row


def accepted(folder):
    """State rebuilt from the files: the L4 windows, the page ids of accepted pair pages, the passing rows per walk, the chunks."""
    chunks = {(r['lang'], r['pageid'], T.sha(r['chunk'])): r for r in C.read_jsonl(folder / 'chunks.jsonl')}
    overlap, pair_pages, passed, used = T.Overlap(), dict(de=set(), en=set()), {}, []
    for name, langs in (('pairs', ('de', 'en')), ('en', ('en',)), ('de', ('de',))):
        rows = C.read_jsonl(folder / f'decisions_{name}.jsonl')
        require([r['i'] for r in rows] == list(range(len(rows))), 'A decision file is not a sequence from 0')
        passed[name] = [r for r in rows if r['status'] == 'pass']
        for r in passed[name]:
            for lang in langs:
                page = r[lang] if name == 'pairs' else r['pageid']
                key = (lang, page, r['pages'][lang]['chunk_sha256'])
                require(key in chunks, 'The chunk of an accepted page is missing')
                overlap.add(lang, chunks[key]['chunk'])
                used.append(chunks[key])
                if name == 'pairs':
                    pair_pages[lang].add(page)
    return overlap, pair_pages, passed, used


def walk(folder, name, cands, target, fetch, langs, tokenizers, deadline):
    """Decide candidates in order from the end of the decision file until target pass or none is left; 'target', 'exhausted' or None."""
    overlap, _, passed, _ = accepted(folder)
    n, pos, first = len(passed[name]), len(C.read_jsonl(folder / f'decisions_{name}.jsonl')), True
    with open(folder / f'decisions_{name}.jsonl', 'a') as f, open(folder / 'chunks.jsonl', 'a') as cf, ThreadPoolExecutor(THREADS) as pool:
        while n < target and pos < len(cands) and (first or time.monotonic() < deadline):
            first = False
            groups = [cands[k:k + BATCH] for k in range(pos, min(len(cands), pos + THREADS * BATCH), BATCH)]
            for evidence in pool.map(fetch, groups):
                for ev in evidence:
                    if n < target:
                        row = dict(i=pos, **decide(ev, langs, tokenizers, overlap, cf))
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        pos, n = pos + 1, n + (row['status'] == 'pass')
            f.flush()
    return 'target' if n >= target else 'exhausted' if pos >= len(cands) else None


# ---- state, run, final files ---------------------------------------------------------------------------------------------

def load_state(folder, test):
    p, sha = folder / 'state.json', file_sha(DESIGN)
    if p.exists():
        state = json.loads(p.read_text())
        require(state['design_sha256'] == sha and state['test'] == test, 'The design or the mode changed since this acquisition started')
        return state
    return dict(design_sha256=sha, test=test, started_utc=now(), phase='logs', log_continue={}, english_id_floor=None,
                log_sha256=None, requests=0, retries=0, invocations=0, done=dict(pairs=None, en=None, de=None))


def save_state(folder, state):
    (folder / 'state.json').write_text(json.dumps(state, indent=1) + '\n')


def run(client, folder, raw, tokenizers, seconds, test):
    d = design()
    folder.mkdir(parents=True, exist_ok=True)
    state, deadline = load_state(folder, test), time.monotonic() + seconds
    try:
        if state['phase'] == 'logs':
            phase_logs(client, folder, state, deadline, d)
        for name in ('pairs', 'en', 'de'):
            if state['phase'] == name:
                cands = candidates(folder, state, d, name)
                if name == 'pairs':
                    fetch, langs, target = (lambda b: fetch_pair_batch(client, d, state['english_id_floor'], raw, b)), ('de', 'en'), d['stop']['pairs']
                else:
                    pages = accepted(folder)[1][name]
                    fetch, langs = (lambda b: fetch_background_batch(client, d, name, pages, raw, b)), (name,)
                    target = d['stop']['background_per_language']
                state['done'][name] = walk(folder, name, cands, target, fetch, langs, tokenizers, deadline)
                if state['done'][name]:
                    state['phase'] = dict(pairs='en', en='de', de='final')[name]
    finally:
        state.update(requests=state['requests'] + client.requests, retries=state['retries'] + client.retries, invocations=state['invocations'] + 1)
        client.requests = client.retries = 0
        save_state(folder, state)
    return state


def tokenizer_files(d):
    from huggingface_hub import hf_hub_download
    out = {}
    for family, f in d['families'].items():
        out[family] = {}
        for name in TOKENIZER_FILES:
            try:
                out[family][name] = file_sha(hf_hub_download(f['repo'], name, revision=f['revision'], local_files_only=True))
            except Exception:
                pass
        require(len(out[family]) > 0, 'No tokenizer file found locally for ' + family)
    return out


def load_tokenizers(d):
    from transformers import AutoTokenizer
    return {family: AutoTokenizer.from_pretrained(f['repo'], revision=f['revision'], local_files_only=True) for family, f in d['families'].items()}


def library_versions():
    import tokenizers, transformers
    try:
        import sentencepiece
        sp = sentencepiece.__version__
    except ImportError:
        sp = None
    return dict(T.versions(), numpy=np.__version__, transformers=transformers.__version__, tokenizers=tokenizers.__version__, sentencepiece=sp)


def finalize(folder, raw, out, tokenizers, token_files, versions):
    """Write the acquisition files. Every accepted chunk is derived again from its stored response and must be the same."""
    d, state = design(), json.loads((folder / 'state.json').read_text())
    require(state['phase'] == 'final' and state['design_sha256'] == file_sha(DESIGN), 'The acquisition is not complete')
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    _, _, passed, used = accepted(folder)
    raw_files = {}
    for c in used:
        path = raw / c['lang'] / f"{c['pageid']}.json.gz"
        info, failed, chunk = screened(json.loads(gzip.decompress(path.read_bytes())), tokenizers)
        require(failed is None and chunk == c['chunk'] and info['bounds'] == c['bounds'], 'A stored response no longer gives the accepted chunk')
        raw_files[f"{c['lang']}/{c['pageid']}.json.gz"] = file_sha(path)
    require(len(raw_files) == len(used), 'A page was accepted twice')
    out.mkdir(parents=True, exist_ok=True)
    pairs = [dict(pair=k, candidate=r['i'], created=dict(de=r['created'], en=r['en_first']), de=dict(pageid=r['de'], **r['pages']['de']),
                  en=dict(pageid=r['en'], **r['pages']['en'])) for k, r in enumerate(passed['pairs'])]
    background = {wiki: [dict(index=k, candidate=r['i'], created=r['created'], pageid=r['pageid'], **r['pages'][wiki])
                         for k, r in enumerate(passed[wiki])] for wiki in LANG}
    (out / 'pairs.json').write_text(json.dumps(pairs, indent=1, ensure_ascii=False) + '\n')
    (out / 'background.json').write_text(json.dumps(background, indent=1, ensure_ascii=False) + '\n')
    (out / 'chunks.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in used))
    counts = {}
    for name in ('pairs', 'en', 'de'):
        rows = C.read_jsonl(folder / f'decisions_{name}.jsonl')
        target = 'decisions_pairs.jsonl' if name == 'pairs' else f'decisions_background_{name}.jsonl'
        (out / target).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        counts[name] = dict(decided=len(rows), candidates=len(candidates(folder, state, d, name)), ended=state['done'][name], statuses={})
        for r in rows:
            counts[name]['statuses'][r['status']] = counts[name]['statuses'].get(r['status'], 0) + 1
    for wiki in ('de', 'en'):
        (out / f'log_{wiki}.csv.gz').write_bytes(gzip.compress((folder / f'log_{wiki}.csv').read_bytes(), mtime=0))
    here = Path(__file__).resolve().parent
    report = dict(design_id=d['design_id'], design_sha256=state['design_sha256'], design_frozen=DESIGN_SHA is not None, test=state['test'],
                  master_seed=d['master_seed'], window=d['window'], started_utc=state['started_utc'], finished_utc=now(),
                  english_id_floor=state['english_id_floor'], log_sha256=state['log_sha256'],
                  log_records={wiki: len(records(folder, wiki, d['window'])) for wiki in ('de', 'en')}, counts=counts,
                  accepted=dict(pairs=len(pairs), background={wiki: len(background[wiki]) for wiki in LANG}),
                  requests=state['requests'], retries=state['retries'], invocations=state['invocations'], contact_used=True,
                  scripts={name: file_sha(here / name) for name in ('acquire_llm_module_pilot_v01.py', 'llm_module_text_v01.py',
                                                                    'count_llm_module_feasibility_v01.py')},
                  versions=versions, tokenizer_files=token_files, responses_stored=sum(1 for _ in raw.glob('*/*.json.gz')))
    (out / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    files = {p.name: dict(sha256=file_sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir())}
    (out / 'manifest.json').write_text(json.dumps(dict(design_sha256=state['design_sha256'], files=files, responses_of_accepted_pages=raw_files),
                                                  indent=1) + '\n')
    state['phase'] = 'finalized'
    save_state(folder, state)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--seconds', type=float, default=150)
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--test', action='store_true', help='run with a design that is not frozen; refuses the project data folder')
    args = ap.parse_args(argv)
    folder, raw, out = Path(args.state).resolve(), Path(args.raw).resolve(), Path(args.out).resolve()
    require(DESIGN_SHA is not None or args.test, 'The acquisition design is not frozen (a run with --test is not evidence)')
    require(not args.test or not any((ROOT / 'data') in (p, *p.parents) for p in (raw, out)), 'A test run does not write into the project data')
    require(ROOT not in (folder, *folder.parents), 'The state folder must be outside the project')
    d = design()
    tokenizers = load_tokenizers(d)
    if args.finalize:
        report = finalize(folder, raw, out, tokenizers, tokenizer_files(d), library_versions())
        print(json.dumps(dict(accepted=report['accepted'], counts=report['counts']), ensure_ascii=False))
        return
    state = run(Client(os.environ.get('WIKIMEDIA_CONTACT', '')), folder, raw, tokenizers, args.seconds, args.test)
    progress = {name: len(C.read_jsonl(folder / f'decisions_{name}.jsonl')) for name in ('pairs', 'en', 'de')}
    print(json.dumps(dict(phase=state['phase'], done=state['done'], decided=progress, requests=state['requests'], retries=state['retries'])))


if __name__ == '__main__':
    main()
