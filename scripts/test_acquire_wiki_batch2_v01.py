"""Offline tests of the batch-2 acquisition (fake client, temporary RAW2/OUT/design; needs the frozen Block-1 cache).
Run from the project root: python3 -m pytest -q scripts/test_acquire_wiki_batch2_v01.py"""
import hashlib, json, os, re, sys, urllib.error, urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
B1_RAW = ROOT / 'data/raw/real_exposure_v01'
pytestmark = pytest.mark.skipif(not (ROOT / 'data/real_exposure_v01/acquisition_manifest.json').exists() or not B1_RAW.exists(),
                                reason='Block-1 acquisition or cache not present')
CONTACT = 'contact-test-string-7f3a9'


def make_client(bad_request=(), broken=(), all_zero=False):
    import acquire_real_exposure_v01 as base

    class FakeClient:
        def __init__(self, ua, per_second):
            assert CONTACT in ua
            self.requests = 0; self.retries = 0

        def get(self, url):
            self.requests += 1
            m = re.search(r'/per-article/([^/]+)/all-access/user/([^/]+)/daily/', url)
            project, title = m.group(1), urllib.parse.unquote(m.group(2)).replace('_', ' ')
            if title in bad_request:
                return 400, b'{"type": "bad request"}'
            if title in broken:
                raise urllib.error.URLError('synthetic network error')
            h = int(hashlib.sha1((project + title).encode()).hexdigest()[:8], 16)
            items = []
            for k, day in enumerate(base.DAYS):
                v = 0 if all_zero else 100 + (7 * k + h) % 37
                if h % 9 == 0 and k % 50 == 0:
                    v = 0
                items.append(dict(timestamp=day.strftime('%Y%m%d00'), views=v))
            return 200, json.dumps(dict(items=items)).encode()
    return FakeClient


@pytest.fixture
def env(tmp_path, monkeypatch):
    import acquire_wiki_batch2_v01 as A2
    d = json.loads((ROOT / 'protocol/wiki_batch2_design_v01.json').read_text())
    d['status'] = 'frozen_test'
    design = tmp_path / 'design.json'; design.write_text(json.dumps(d))
    digest = hashlib.sha256(design.read_bytes()).hexdigest()
    monkeypatch.setattr(A2, 'DESIGN', design)
    monkeypatch.setattr(A2, 'RAW2', tmp_path / 'raw2')
    monkeypatch.setattr(A2, 'OUT', tmp_path / 'out')
    monkeypatch.setenv('WIKIMEDIA_CONTACT', CONTACT)
    return A2, digest, tmp_path


def snapshot(directory):
    return sorted((str(p.relative_to(directory)), p.stat().st_size, p.stat().st_mtime_ns) for p in directory.rglob('*') if p.is_file())


def first_candidates(A2, n):
    d = json.loads(A2.DESIGN.read_text())
    pairs, _ = A2.candidate_order(d)
    exclusion, _ = A2.block1_exclusion(d)
    return [(k, pairs[k]) for k in range(A2.START, len(pairs)) if not A2.excluded(pairs[k], exclusion)][:n]


def test_complete_run_finalizes_and_touches_nothing_else(env, monkeypatch):
    A2, digest, tmp = env
    monkeypatch.setattr(A2, 'Client2', make_client())
    before = snapshot(B1_RAW)
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])
    assert snapshot(B1_RAW) == before                      # Block-1 cache never written
    man = json.loads((tmp / 'out/acquisition_manifest.json').read_text())
    log = json.loads((tmp / 'out/screening_log.json').read_text())
    assert man['status'] == 'complete_512_passing' and man['passing_pairs'] == 512 and man['continuation_start'] == 736
    assert man['exclusion_set']['en'] == 777 and man['exclusion_set']['de'] == 777 and man['user_agent_contact_included'] is True
    assert log[0]['order'] >= 736 and sum(r['passed'] for r in log) == 512 and log[-1]['passed']
    assert [r['order'] for r in log] == sorted(r['order'] for r in log)
    import gzip
    for f in list((tmp / 'out').rglob('*')) + list((tmp / 'raw2').rglob('*')):   # the contact is never written
        if f.is_file():
            data = f.read_bytes()
            if f.name.endswith('.gz'):
                data = gzip.decompress(data)
            assert CONTACT.encode() not in data, f
    with pytest.raises(RuntimeError):                       # never overwrite
        A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])


def test_pause_and_resume_give_the_same_log(env, monkeypatch, tmp_path_factory):
    A2, digest, tmp = env
    monkeypatch.setattr(A2, 'Client2', make_client())
    A2.main(['--expected-design-sha256', digest, '--seconds', '0'])     # pauses at the first uncached candidate
    assert not (tmp / 'out').exists()
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])
    resumed = (tmp / 'out/screening_log.json').read_bytes()
    other = tmp_path_factory.mktemp('oneshot')
    monkeypatch.setattr(A2, 'RAW2', other / 'raw2'); monkeypatch.setattr(A2, 'OUT', other / 'out')
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])
    assert (other / 'out/screening_log.json').read_bytes() == resumed


def test_title_related_400_is_cached_and_fails_the_pair(env, monkeypatch):
    A2, digest, tmp = env
    k, pair = first_candidates(A2, 1)[0]
    monkeypatch.setattr(A2, 'Client2', make_client(bad_request={pair['en']}))
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9'])
    meta = json.loads(A2.pv_path2('en.wikipedia', pair['en']).with_suffix('.meta.json').read_text())
    assert meta['status'] == 400


@pytest.mark.parametrize('code,cached', [(400, True), (410, True), (403, False), (401, False), (407, False)])
def test_client2_branches_on_http_errors(monkeypatch, code, cached):
    import io, urllib.request
    import acquire_wiki_batch2_v01 as A2
    def fake_urlopen(request, timeout=60):
        raise urllib.error.HTTPError(request.full_url, code, 'synthetic', {}, io.BytesIO(b'{}'))
    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    client = A2.Client2('ua (test)', 5)
    if cached:
        assert client.get('https://wikimedia.org/x') == (code, b'{}')
    else:
        with pytest.raises(urllib.error.HTTPError):
            client.get('https://wikimedia.org/x')


def test_missing_contact_is_refused(env, monkeypatch):
    A2, digest, tmp = env
    monkeypatch.setattr(A2, 'Client2', make_client())
    monkeypatch.delenv('WIKIMEDIA_CONTACT')
    with pytest.raises(RuntimeError, match='WIKIMEDIA_CONTACT'):
        A2.main(['--expected-design-sha256', digest, '--seconds', '1e9'])


def test_three_aborted_runs_mark_fetch_failed(env, monkeypatch, capsys):
    A2, digest, tmp = env
    k, pair = first_candidates(A2, 3)[2]
    monkeypatch.setattr(A2, 'Client2', make_client(broken={pair['de']}))
    for attempt in range(3):
        with pytest.raises(urllib.error.URLError):
            A2.main(['--expected-design-sha256', digest, '--seconds', '1e9'])
        entry = json.loads((tmp / 'raw2/fetch_aborts.json').read_text())[str(k)]
        assert entry['count'] == attempt + 1 and 'URLError' in entry['events'][-1]['error'] and entry['events'][-1]['utc']
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])
    log = json.loads((tmp / 'out/screening_log.json').read_text())
    entry = [r for r in log if r['order'] == k][0]
    assert entry['reasons'] == ['fetch_failed'] and json.loads((tmp / 'out/acquisition_manifest.json').read_text())['fetch_failed'] == 1


def test_orphan_response_is_moved_aside_and_refetched(env, monkeypatch):
    A2, digest, tmp = env
    k, pair = first_candidates(A2, 1)[0]
    orphan = A2.pv_path2('en.wikipedia', pair['en']); orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b'partial')
    monkeypatch.setattr(A2, 'Client2', make_client())
    A2.main(['--expected-design-sha256', digest, '--seconds', '1e9'])
    moved = json.loads((tmp / 'raw2/orphans_moved.json').read_text())
    assert moved and moved[0]['title'] == pair['en'] and orphan.with_suffix('.meta.json').exists()


def test_exhausted_candidates_refuse_finalize_and_write_a_report(env, monkeypatch):
    A2, digest, tmp = env
    monkeypatch.setattr(A2, 'Client2', make_client(all_zero=True))
    with pytest.raises(RuntimeError):
        A2.main(['--expected-design-sha256', digest, '--seconds', '1e9', '--finalize'])
    assert json.loads((tmp / 'raw2/candidates_exhausted_report.json').read_text())['passing'] == 0
    assert not (tmp / 'out').exists()


def test_exclusion_set_and_rebuild(env):
    A2, digest, tmp = env
    d = json.loads(A2.DESIGN.read_text())
    exclusion, record = A2.block1_exclusion(d)
    assert record['en'] == record['de'] == 777 and len(exclusion) == 1554
    log1 = json.loads((ROOT / 'data/real_exposure_v01/screening_log.json').read_text())
    assert all(A2.excluded(r, exclusion) for r in log1)       # every Block-1 screened pair is in the set
