"""Tests of scripts/acquire_llm_module_pilot_v01.py with a small simulated pair of wikis (no network)."""
from datetime import datetime, timedelta
import gzip, json, random

import numpy as np
import pytest

import acquire_llm_module_pilot_v01 as A
import llm_module_text_v01 as T

FLOOR_PAGE, MARGIN = 4000, 1000


def words(seed, chars, low=2, high=9):
    rng, out = random.Random(seed), []
    while sum(len(w) + 1 for w in out) < chars:
        out.append(''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.randint(low, high))))
    return ' '.join(out)


def html(*paragraphs):
    return '<div class="mw-parser-output">' + ''.join(f'<p>{p}</p>' for p in paragraphs) + '</div>'


class Tok:
    def __call__(self, text, add_special_tokens):
        return dict(input_ids=[0] * (2 * len(text.split()) + 1))


class Wiki:
    """Two wikis: pages, language links, creation events, first revisions, HTML. Counts requests and text requests."""

    def __init__(self, page_size=7):
        self.pages, self.events = dict(de={}, en={}), dict(de=[], en=[])
        self.requests = self.retries = 0
        self.parsed, self.page_size, self.logid = [], page_size, 100

    def add(self, wiki, pageid, title, ts=None, text=None, ns=0, length=5000, redirect_to=None, disambiguation=False,
            link=None, first=None, missing=False, event_ns=0):
        self.logid += 1
        if ts is None:                                    # German: one day; English: one event every second day, so that the daily
            day = datetime(2025, 7, 2, 12) + timedelta(days=2 * len(self.events['en']))       # requests of the sample reach all of them
            ts = '2025-08-01T00:00:00Z' if wiki == 'de' else day.strftime('%Y-%m-%dT%H:%M:%SZ')
        self.events[wiki].append(dict(logid=self.logid, logpage=pageid, timestamp=ts, ns=event_ns))
        if not missing:
            self.pages[wiki][pageid] = dict(pageid=pageid, title=title, ns=ns, length=length, redirect_to=redirect_to, disambiguation=disambiguation,
                                            link=link, first=first or ts, html=html(text if text is not None else words(f'{wiki}{pageid}', 1500)))

    def info(self, wiki, p, lllang=None):
        out = dict(pageid=p['pageid'], title=p['title'], ns=p['ns'], length=p['length'], lastrevid=p['pageid'] * 10)
        if p['redirect_to']:
            out['redirect'] = True
        if p['disambiguation']:
            out['pageprops'] = dict(disambiguation='')
        if lllang and p['link']:
            out['langlinks'] = [dict(lang=lllang, title=p['link'])]
        return out

    def get(self, wiki, params):
        self.requests += 1
        assert params.get('action') in ('query', 'parse')
        if params.get('list') == 'logevents':
            rows = [e for e in sorted(self.events[wiki], key=lambda e: e['logid'])
                    if e['timestamp'] >= params['lestart'] and e['timestamp'] <= params.get('leend', '9') and ('lenamespace' not in params or e['ns'] == 0)]
            start = int(params.get('lecontinue', 0))
            size = self.page_size if params['lelimit'] == 'max' else int(params['lelimit'])
            data = dict(query=dict(logevents=[{k: v for k, v in e.items() if k != 'ns'} for e in rows[start:start + size]]))
            if start + size < len(rows):
                data['continue'] = dict(lecontinue=str(start + size), **{'continue': '-||'})
            return data
        if 'pageids' in params and params.get('prop') == 'revisions':
            p = self.pages[wiki].get(int(params['pageids']))
            assert params['rvdir'] == 'newer' and params['rvlimit'] == '1'
            return dict(query=dict(pages=[dict(pageid=p['pageid'], revisions=[dict(revid=1, timestamp=p['first'])])] if p else [dict(missing=True)]))
        if 'pageids' in params:
            ids = [int(i) for i in params['pageids'].split('|')]
            assert len(ids) <= 50
            return dict(query=dict(pages=[self.info(wiki, self.pages[wiki][i], params['lllang']) if i in self.pages[wiki] else dict(pageid=i, missing=True)
                                          for i in ids]))
        if 'titles' in params:
            asked = params['titles'].split('|')
            assert len(asked) <= A.TITLES and params['redirects'] == '1'
            by_title = {p['title']: p for p in self.pages[wiki].values()}
            q = dict(normalized=[], redirects=[], pages=[])
            for t in asked:
                final = t.replace('_', ' ')
                if final != t:
                    q['normalized'].append({'from': t, 'to': final})
                if final in by_title and by_title[final]['redirect_to']:
                    q['redirects'].append({'from': final, 'to': by_title[final]['redirect_to']})
                    final = by_title[final]['redirect_to']
                q['pages'].append(self.info(wiki, by_title[final]) if final in by_title else dict(title=final, missing=True))
            return dict(query=q)
        raise AssertionError('unexpected request')

    def ask(self, wiki, params, accept=()):
        self.requests += 1
        assert params['action'] == 'parse' and 'redirects' not in params and 'pageid' not in params and params['prop'] == 'text|revid'
        p = self.pages[wiki].get(int(params['oldid']) // 10)
        if p is None or p.get('hidden'):
            assert 'nosuchrevid' in accept
            return dict(error='nosuchrevid')
        self.parsed.append((wiki, p['pageid']))
        return dict(parse=dict(pageid=p['pageid'], title=p['title'], revid=p['pageid'] * 10, text=p['html']))


def build():
    w = Wiki()
    w.add('en', FLOOR_PAGE, 'User:X/draft', ts='2025-07-01T00:00:05Z', ns=2, event_ns=2)       # first creation event of the window, any namespace
    w.add('en', 10, 'Old article', ts='2019-01-01T00:00:00Z', link='Alt')
    w.add('en', 5900, 'Late article', ts='2025-12-30T00:00:00Z', first='2026-01-05T00:00:00Z')
    de = iter(range(1000, 2000))

    def pair(en_id, en_title, link=None, de_text=None, en_text=None, back=True, **en_more):
        i = next(de)
        w.add('de', i, f'De {i}', link=link or en_title, text=de_text)
        if en_id is not None:
            w.add('en', en_id, en_title, text=en_text, link=f'De {i}' if back else None, **en_more)
        return i

    for k in range(30):
        pair(5000 + k, f'En good {k}', back=k % 2 == 0)
    w.add('de', next(de), 'De redirect', redirect_to='De 1000')
    w.add('de', next(de), 'De gone', missing=True)
    w.add('de', next(de), 'De disambiguation', disambiguation=True, link='En good 1')
    w.add('de', next(de), 'De short', length=900, link='En good 2')
    w.add('de', next(de), 'Benutzer:Y/Entwurf', ns=2, link='En good 3')
    for k in range(10):                                   # German single-language articles
        text = words('x', 400) if k in (0, 1) else None
        w.add('de', next(de), f'De only {k}', text=text)
    pair(None, 'Old article')
    pair(None, 'Late article')
    pair(None, 'No such article')
    pair(None, 'En good 4#Section')
    w.add('en', 5100, 'Old name', redirect_to='En via redirect')
    pair(5101, 'En via redirect', link='Old name')
    pair(5102, 'En with spaces', link='En_with_spaces')
    pair(5103, 'En thin', en_text=words('thin', 400))
    pair(5104, 'En of thin German', de_text=words('thin de', 400))
    pair(5105, 'En many tokens', en_text=words('tokens', 1500, low=1, high=1))
    same = words('same english', 1500)
    pair(5106, 'En twin a', en_text=same)
    pair(5107, 'En twin b', en_text=same)
    quote = words('quote', 150)
    pair(5108, 'En with German quote', de_text=words('q1', 300) + ' ' + quote + ' ' + words('q2', 1200),
         en_text=words('q3', 200) + ' ' + quote + ' ' + words('q4', 1200))
    hidden = pair(5109, 'En hidden')
    w.pages['en'][5109]['hidden'] = True
    for k in range(12):                                   # English single-language articles
        w.add('en', 6000 + k, f'En only {k}', text=words('y', 400) if k == 0 else None, redirect_to='En only 1' if k == 2 else None,
              link='De 1000' if k == 3 else None)
    w.add('en', 6100, 'En copy of a pair page', text=w.pages['en'][5000]['html'].split('<p>')[1].split('</p>')[0])
    return w


@pytest.fixture
def env(tmp_path, monkeypatch):
    d = json.loads(A.DESIGN.read_text())
    d['stop'] = dict(pairs=6, background_per_language=5)
    d['families'] = dict(a={}, b={})
    d['logs']['floor_margin'] = MARGIN
    path = tmp_path / 'design.json'
    path.write_text(json.dumps(d))
    monkeypatch.setattr(A, 'DESIGN', path)
    monkeypatch.setattr(A, 'DESIGN_SHA', None)             # the temporary design of the tests is not the frozen one
    monkeypatch.setattr(A, 'BATCH', 4)
    monkeypatch.setattr(A, 'THREADS', 2)
    return dict(tmp=tmp_path, design=d, path=path, tok=dict(a=Tok(), b=Tok()))


def acquire(env, name, seconds=1e9, wiki=None, stop=None):
    wiki = wiki or build()
    folder, raw, out = env['tmp'] / name / 'state', env['tmp'] / name / 'raw', env['tmp'] / name / 'out'
    runs = 0
    while True:
        state = A.run(wiki, folder, raw, env['tok'], seconds, True)
        runs += 1
        if state['phase'] == 'final' or (stop and stop(state)):
            return wiki, folder, raw, out, runs


def final(env, folder, raw, out):
    return A.finalize(folder, raw, out, env['tok'], dict(a={}), dict(test='versions'))


def stable(report):
    return {k: v for k, v in report.items() if k not in ('started_utc', 'finished_utc', 'requests', 'invocations')}


def test_one_run_and_many_runs_give_the_same_files(env):
    w1, f1, r1, o1, n1 = acquire(env, 'one')
    w2, f2, r2, o2, n2 = acquire(env, 'many', seconds=0)
    assert n1 == 1 and n2 > 8
    rep1, rep2 = final(env, f1, r1, o1), final(env, f2, r2, o2)
    assert stable(rep1) == stable(rep2)
    for name in env['design']['outputs']['files']:
        if name not in ('report.json', 'manifest.json'):
            assert (o1 / name).read_bytes() == (o2 / name).read_bytes(), name
    assert sorted(p.name for p in o1.iterdir()) == sorted(env['design']['outputs']['files'])
    assert len(w2.parsed) == len(set(w2.parsed)) and sorted(w1.parsed) == sorted(w2.parsed)
    assert rep1['accepted'] == dict(pairs=6, background=dict(en=5, de=5)) and rep1['english_id_floor'] == FLOOR_PAGE - MARGIN
    assert rep1['counts']['pairs']['ended'] == 'target' and rep1['test'] is True and rep1['design_frozen'] is False
    manifest = json.loads((o1 / 'manifest.json').read_text())
    assert set(manifest['files']) == set(env['design']['outputs']['files']) - {'manifest.json'}
    assert all(manifest['files'][p.name]['sha256'] == A.file_sha(p) for p in o1.iterdir() if p.name != 'manifest.json')
    assert len(manifest['responses_of_accepted_pages']) == 2 * 6 + 5 + 5
    assert all(A.file_sha(r1 / k) == v for k, v in manifest['responses_of_accepted_pages'].items())


def test_candidate_order_and_stop(env):
    w, folder, raw, out, _ = acquire(env, 'order')
    d = env['design']
    rows = A.C.read_jsonl(folder / 'decisions_pairs.jsonl')
    recs = A.records(folder, 'de', d['window'])
    perm = np.random.default_rng(np.random.SeedSequence([d['master_seed'], 1])).permutation(len(recs))
    assert [r['logid'] for r in rows] == [recs[int(j)][0] for j in perm][:len(rows)]
    assert rows[-1]['status'] == 'pass' and sum(r['status'] == 'pass' for r in rows) == 6 and len(rows) < len(recs)
    for wiki, key in (('en', 0), ('de', 1)):
        rows = A.C.read_jsonl(folder / f'decisions_{wiki}.jsonl')
        recs = A.records(folder, wiki, d['window'])
        perm = np.random.default_rng(np.random.SeedSequence([d['master_seed'], 6, key])).permutation(len(recs))
        assert [r['logid'] for r in rows] == [recs[int(j)][0] for j in perm][:len(rows)] and rows[-1]['status'] == 'pass'
    final(env, folder, raw, out)
    pairs = json.loads((out / 'pairs.json').read_text())
    chunks = {(c['lang'], c['pageid']): c for c in map(json.loads, (out / 'chunks.jsonl').read_text().splitlines())}
    for p in pairs:
        for lang in ('de', 'en'):
            c = chunks[(lang, p[lang]['pageid'])]
            assert T.sha(c['chunk']) == p[lang]['chunk_sha256'] and c['bounds'] == p[lang]['bounds'] and len(c['chunk']) == c['bounds'][-1] <= 512
            assert p[lang]['tokens'] == dict(a=2 * len(c['chunk'].split()) + 1, b=2 * len(c['chunk'].split()) + 1) and p[lang]['revid'] == p[lang]['pageid'] * 10
        assert d['window'][0] <= p['created']['en'] <= d['window'][1] and d['window'][0] <= p['created']['de'] <= d['window'][1]


def test_every_status_when_the_candidates_run_out(env):
    env['design']['stop'] = dict(pairs=100, background_per_language=100)
    env['path'].write_text(json.dumps(env['design']))
    w, folder, raw, out, _ = acquire(env, 'all')
    rep = final(env, folder, raw, out)
    pairs = rep['counts']['pairs']
    assert pairs['ended'] == 'exhausted' and pairs['decided'] == pairs['candidates'] == 58
    assert pairs['statuses'] == {'pass': 33, 'de_page': 5, 'no_en_link': 10, 'en_older': 1, 'en_outside_window': 1, 'en_page': 2, 'L2_en': 1,
                                 'L2_de': 1, 'L3': 1, 'L4': 2, 'text_unavailable': 1}
    rows = {r['de']: r for r in A.C.read_jsonl(folder / 'decisions_pairs.jsonl')}
    faults = sorted(r['fault'] for r in rows.values() if r['status'] in ('de_page', 'en_page'))
    assert faults == ['disambiguation', 'missing', 'missing', 'namespace', 'redirect', 'section_link', 'short']
    by_title = {r.get('en_title'): r for r in rows.values()}
    twins = [by_title['En twin a'], by_title['En twin b']]
    assert sorted(t['status'] for t in twins) == ['L4', 'pass'] and min(twins, key=lambda r: r['i'])['status'] == 'pass'
    assert by_title['En with German quote']['status'] == 'L4' and by_title['Old name']['status'] == 'pass' and by_title['Old name']['en'] == 5101
    assert by_title['En_with_spaces']['status'] == 'pass' and by_title['En many tokens']['pages']['en']['tokens']['a'] > 256
    assert 'en_first' not in by_title['Old article'] and by_title['Late article']['en_first'] == '2026-01-05T00:00:00Z'
    en, de = rep['counts']['en'], rep['counts']['de']
    # English records in the window, main namespace: 30 + 10 pair pages (5100 is a redirect), 12 single-language, 1 copy
    assert en['ended'] == de['ended'] == 'exhausted' and de['statuses'] == {'page': 5, 'linked': 43, 'L2': 2, 'pass': 8}
    assert en['decided'] == 54 and en['statuses'] == {'page': 2, 'linked': 25, 'pair_page': 15, 'L2': 1, 'L4': 1, 'pass': 10}
    rows = {r['pageid']: r for r in A.C.read_jsonl(folder / 'decisions_en.jsonl')}
    assert rows[6100]['status'] == 'L4' and rows[6003]['status'] == 'linked' and rows[6002]['fault'] == 'redirect' and rows[5900]['status'] == 'pass'
    assert 10 not in rows and 5900 in rows and FLOOR_PAGE not in rows                # outside the window; inside; not in the main namespace
    assert ('en', 5109) not in w.parsed and not (raw / 'en' / '5109.json.gz').exists()


def test_interrupted_run_continues_without_asking_twice(env):
    stop = lambda s: s['phase'] == 'en'
    w, folder, raw, out, _ = acquire(env, 'cut', seconds=0, stop=stop)
    path = folder / 'decisions_pairs.jsonl'
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(''.join(lines[:-3]) + lines[-3][:25])                            # three decisions lost, the last line cut off
    state = json.loads((folder / 'state.json').read_text())
    state.update(phase='pairs', done=dict(pairs=None, en=None, de=None))
    (folder / 'state.json').write_text(json.dumps(state))
    acquire(env, 'cut', seconds=0, wiki=w)
    w0, f0, r0, o0, _ = acquire(env, 'reference')
    final(env, folder, raw, out), final(env, f0, r0, o0)
    assert (out / 'chunks.jsonl').read_bytes() == (o0 / 'chunks.jsonl').read_bytes()
    assert (out / 'decisions_pairs.jsonl').read_bytes() == (o0 / 'decisions_pairs.jsonl').read_bytes()
    assert len(w.parsed) == len(set(w.parsed))


def test_changed_inputs_are_refused(env):
    stop = lambda s: s['phase'] == 'pairs'
    w, folder, raw, out, _ = acquire(env, 'tamper', seconds=0, stop=stop)
    with pytest.raises(RuntimeError, match='not complete'):
        final(env, folder, raw, out)
    log = folder / 'log_de.csv'
    keep = log.read_text()
    log.write_text(keep + '999999,1234,2025-08-01T00:00:00Z\n')
    with pytest.raises(RuntimeError, match='creation log changed'):
        A.run(w, folder, raw, env['tok'], 0, True)
    log.write_text(keep)
    with pytest.raises(RuntimeError, match='design or the mode changed'):
        A.run(w, folder, raw, env['tok'], 0, False)
    env['path'].write_text(json.dumps(dict(env['design'], note='changed')))
    with pytest.raises(RuntimeError, match='design or the mode changed'):
        A.run(w, folder, raw, env['tok'], 0, True)
    env['path'].write_text(json.dumps(env['design']))
    acquire(env, 'tamper', wiki=w)
    out.mkdir()
    (out / 'x').write_text('x')
    with pytest.raises(RuntimeError, match='not empty'):
        final(env, folder, raw, out)
    first = json.loads((folder / 'chunks.jsonl').read_text().splitlines()[0])
    stored = raw / first['lang'] / f"{first['pageid']}.json.gz"
    row = json.loads(gzip.decompress(stored.read_bytes()))
    stored.write_bytes(gzip.compress(json.dumps(dict(row, html=row['html'].replace('<p>', '<p>changed ', 1))).encode()))
    with pytest.raises(RuntimeError, match='no longer gives'):
        A.finalize(folder, raw, env['tmp'] / 'other', env['tok'], {}, {})


def test_log_requests(env):
    d = env['design']
    slices = A.log_slices(d)
    de = [s for s in slices.values() if s['wiki'] == 'de']
    en = [s for s in slices.values() if s['wiki'] == 'en']
    assert len(de) == 6 and de[0]['start'] == d['window'][0] and de[-1]['end'] == d['window'][1] and all(s['chain'] for s in de)
    fmt = '%Y-%m-%dT%H:%M:%SZ'
    for a, b in zip(de, de[1:]):
        assert datetime.strptime(b['start'], fmt) - datetime.strptime(a['end'], fmt) == timedelta(seconds=1)
    seconds = np.random.default_rng(np.random.SeedSequence([d['master_seed'], 7])).integers(0, 86400, size=184)
    assert len(en) == 184 and not any(s['chain'] for s in en) and all(s['end'] == d['window'][1] for s in en)
    assert [s['start'] for s in en] == [(datetime(2025, 7, 1) + timedelta(days=k, seconds=int(seconds[k]))).strftime(fmt) for k in range(184)]
    w = Wiki()
    w.add('en', FLOOR_PAGE, 'User:X', ts='2025-07-01T00:00:05Z', ns=2, event_ns=2)
    for k in range(40):                                                              # forty creations on one day: the sample takes some of them
        w.add('en', 7000 + k, f'Busy day {k}', ts=(datetime(2025, 9, 10) + timedelta(seconds=2000 * k)).strftime(fmt))
    for k in range(20):
        w.add('de', 1000 + k, f'De {k}', ts=f'2025-{7 + k % 6:02d}-15T00:00:00Z')
    folder = env['tmp'] / 'logs'
    folder.mkdir()
    state = A.load_state(folder, True)
    A.phase_logs(w, folder, state, 1e18, d)
    events = sorted((e for e in w.events['en'] if e['ns'] == 0), key=lambda e: e['logid'])
    expected = set()
    for s in en:
        expected |= {e['logid'] for e in [e for e in events if e['timestamp'] >= s['start']][:w.page_size]}
    got = A.records(folder, 'en', d['window'])
    assert {r[0] for r in got} == expected and 7 < len(expected) < 40
    assert len(A.records(folder, 'de', d['window'])) == 20 and state['phase'] == 'pairs' and state['english_id_floor'] == FLOOR_PAGE - MARGIN
    assert set(state['log_continue'].values()) == {'done'} and len(state['log_continue']) == 190


def test_records(tmp_path):
    (tmp_path / 'log_de.csv').write_text('5,50,2025-07-02T00:00:00Z\n3,30,2025-07-01T00:00:00Z\n7,50,2025-07-03T00:00:00Z\n8,0,2025-07-03T00:00:00Z\n'
                                         '9,90,2025-06-30T23:59:59Z\n10,91,2026-01-01T00:00:00Z\n11,92,2025-07-0'
                                         '11,92,2025-07-04T00:00:00Z\n5,50,2025-07-02T00:00:00Z\n12,93,2025-12-31T23:59:59Z\n')
    assert A.records(tmp_path, 'de', ['2025-07-01T00:00:00Z', '2025-12-31T23:59:59Z']) == [
        (3, 30, '2025-07-01T00:00:00Z'), (5, 50, '2025-07-02T00:00:00Z'), (12, 93, '2025-12-31T23:59:59Z')]


def test_client_and_main(monkeypatch, tmp_path, capsys):
    client = A.Client('someone@example.org')
    assert 'someone@example.org' in client.session.headers['User-Agent']
    monkeypatch.setattr(A, 'MIN_INTERVAL', 0)
    monkeypatch.setattr(A.time, 'sleep', lambda s: None)
    answers = []

    class Response:
        def __init__(self, status, data):
            self.status_code, self.data = status, data

        def json(self):
            return self.data

    def get(url, params, timeout):
        assert url == 'https://de.wikipedia.org/w/api.php' and params['maxlag'] == '5' and params['formatversion'] == '2'
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Response(*answer)
    monkeypatch.setattr(client.session, 'get', get)
    answers += [(200, dict(error=dict(code='maxlag'))), (503, None), A.requests.ConnectionError(), (200, dict(parse=dict(pageid=1)))]
    assert client.get('de', dict(action='parse')) == dict(parse=dict(pageid=1)) and client.retries == 3 and client.requests == 4
    answers += [(200, dict(error=dict(code='nosuchpageid')))]
    assert client.ask('de', dict(action='parse'), accept=A.UNAVAILABLE) == dict(error='nosuchpageid')
    answers += [(200, dict(error=dict(code='nosuchpageid')))]
    with pytest.raises(RuntimeError, match='API error'):
        client.ask('de', dict(action='parse'))
    answers += [(404, None)]
    with pytest.raises(RuntimeError, match='HTTP error 404'):
        client.get('de', dict(action='parse'))
    answers += [(503, None)] * 6
    with pytest.raises(RuntimeError, match='failed repeatedly'):
        client.get('de', dict(action='parse'))
    with pytest.raises(RuntimeError, match='WIKIMEDIA_CONTACT'):
        A.Client('')
    if A.DESIGN_SHA is not None:                           # after the freeze: the script pins the frozen design
        assert A.file_sha(A.DESIGN) == A.DESIGN_SHA and A.design()['status'] == 'frozen_before_pilot_acquisition'
    monkeypatch.setattr(A, 'DESIGN_SHA', None)
    monkeypatch.setattr(A, 'load_tokenizers', lambda d: {})
    with pytest.raises(RuntimeError, match='not frozen'):
        A.main(['--state', str(tmp_path / 's')])
    with pytest.raises(RuntimeError, match='does not write into the project data'):
        A.main(['--state', str(tmp_path / 's'), '--test'])
    with pytest.raises(RuntimeError, match='outside the project'):
        A.main(['--state', str(A.ROOT / 'data' / 's'), '--test', '--raw', str(tmp_path / 'r'), '--out', str(tmp_path / 'o')])


def test_no_contact_in_any_file(env):
    w, folder, raw, out, _ = acquire(env, 'contact')
    final(env, folder, raw, out)
    for p in [*folder.rglob('*'), *out.rglob('*')]:
        if p.is_file():
            data = gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes()
            assert b'@' not in data and b'User-Agent' not in data, p
