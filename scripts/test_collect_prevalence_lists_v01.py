"""Tests of scripts/collect_prevalence_lists_v01.py on a temporary project root with a fake web; no network."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, io, json, sys, urllib.error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_prevalence_lists_v01 as C

REG_INFO = dict(record='protocol/prevalence_registration_record_v01.json', sha256='0' * 64,
                url='https://osf.io/abcde', effective_utc='2026-01-01T00:00:00+00:00')
REV_A, REV_B = 'a' * 40, 'b' * 40


class Web:
    def __init__(self, pages):
        self.pages, self.calls = dict(pages), []

    def __call__(self, url, dest, timeout=300):
        self.calls.append(url)
        if url not in self.pages:
            raise urllib.error.HTTPError(url, 404, 'Not Found', {}, None)
        b = self.pages[url]
        if isinstance(b, list):
            b = b.pop(0) if len(b) > 1 else b[0]
        if isinstance(b, Exception):
            dest.write(b'partial bytes')
            raise b
        dest.write(b)
        return dict(http_status=200, final_url=url, content_type='application/octet-stream', bytes=len(b),
                    sha256=hashlib.sha256(b).hexdigest(), headers={})


class Clock:
    def __init__(self):
        self.t = datetime(2026, 1, 2, tzinfo=timezone.utc)

    def __call__(self):
        self.t += timedelta(seconds=1)
        return self.t


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(C.REG, 'verify_registered', lambda root=None: dict(REG_INFO))


def hf_pages(rev=REV_A, extra=None):
    pages = {f'https://huggingface.co/api/datasets/o/n/revision/main?blobs=true':
                 json.dumps(dict(sha=rev, siblings=[dict(rfilename='README.md', size=4)])).encode(),
             f'https://huggingface.co/datasets/o/n/resolve/{rev}/README.md': b'card',
             f'https://huggingface.co/datasets/o/n/resolve/{rev}/data/x.csv': b'id,t\n1,2\n'}
    pages.update(extra or {})
    return pages


def collector(tmp_path, web, **kw):
    return C.Collector(tmp_path, getter=web, tmpdir=tmp_path, clock=Clock(), sleep=lambda s: None, **kw)


def test_refuses_before_registration(tmp_path, monkeypatch):
    def fail(root=None):
        raise RuntimeError('The prevalence design has no registration record')
    monkeypatch.setattr(C.REG, 'verify_registered', fail)
    with pytest.raises(RuntimeError):
        collector(tmp_path, Web({}))
    assert not (tmp_path / C.DATA).exists() and not (tmp_path / 'evidence').exists()


def test_hf_pins_and_keeps_files(tmp_path, registered):
    c = collector(tmp_path, Web(hf_pages()))
    rev, out = c.hf('dataset', 'o/n', ['README.md'], purpose='dataset card')
    assert rev == REV_A
    kept = tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/README.md'
    assert kept.read_bytes() == b'card'
    entries = C.read_jsonl(tmp_path / C.MANIFEST)
    assert [e['record'] for e in entries] == ['snapshot', 'file']
    assert entries[1]['revision'] == REV_A and entries[1]['sha256'] == hashlib.sha256(b'card').hexdigest()
    assert entries[1]['registration_record_sha256'] == REG_INFO['sha256']
    assert entries[1]['collector_sha256'] == C.file_sha(Path(C.__file__).resolve())
    pins = C.read_jsonl(tmp_path / C.PINS)
    assert len(pins) == 1 and pins[0]['revision'] == REV_A and pins[0]['evidence'] == entries[0]['path']
    assert C.verify(tmp_path)['files'] == 2


def test_reuses_pin_and_skips_recorded_files(tmp_path, registered):
    web = Web(hf_pages())
    collector(tmp_path, web).hf('dataset', 'o/n', ['README.md'], purpose='card')
    web.calls.clear()
    c = collector(tmp_path, web)
    c.hf('dataset', 'o/n', ['README.md', 'data/x.csv'], purpose='list')
    assert web.calls == [f'https://huggingface.co/datasets/o/n/resolve/{REV_A}/data/x.csv']
    assert len(C.read_jsonl(tmp_path / C.PINS)) == 1


def test_never_replaces_an_unlisted_file(tmp_path, registered):
    web = Web(hf_pages())
    c = collector(tmp_path, web)
    c.hf('dataset', 'o/n', [], purpose='pin only')
    target = tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/README.md'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'other')
    with pytest.raises(C.CollectionError, match='not in the manifest'):
        c.hf('dataset', 'o/n', ['README.md'], purpose='card')
    assert target.read_bytes() == b'other'


def test_manifest_is_append_only_and_verify_detects_changes(tmp_path, registered):
    web = Web(hf_pages())
    collector(tmp_path, web).hf('dataset', 'o/n', ['README.md'], purpose='card')
    first = (tmp_path / C.MANIFEST).read_bytes()
    collector(tmp_path, web).hf('dataset', 'o/n', ['data/x.csv'], purpose='list')
    assert (tmp_path / C.MANIFEST).read_bytes().startswith(first)
    C.verify(tmp_path)
    (tmp_path / C.RAW / 'stray.txt').write_bytes(b'x')
    with pytest.raises(C.CollectionError, match='not in the manifest'):
        C.verify(tmp_path)
    (tmp_path / C.RAW / 'stray.txt').rename(tmp_path / 'stray.txt')
    (tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/README.md').write_bytes(b'CARD')
    with pytest.raises(C.CollectionError, match='differ from the manifest'):
        C.verify(tmp_path)


def test_failed_request_is_logged_and_nothing_is_kept(tmp_path, registered):
    c = collector(tmp_path, Web(hf_pages()))
    with pytest.raises(C.CollectionError, match='HTTP 404'):
        c.hf('dataset', 'o/n', ['missing.csv'], purpose='list')
    log = C.read_jsonl(tmp_path / C.REQUESTS)
    assert log[-1]['http_status'] == 404 and log[-1]['url'].endswith('/missing.csv')
    assert [r['attempt'] for r in log if r['url'].endswith('/missing.csv')] == [1]
    assert not (tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/missing.csv').exists()
    assert [e['file'] for e in C.read_jsonl(tmp_path / C.MANIFEST)] == [None]
    assert list(tmp_path.glob('prevalence_collect_*')) == []


def test_transient_failures_are_retried_and_logged(tmp_path, registered):
    url = f'https://huggingface.co/datasets/o/n/resolve/{REV_A}/README.md'
    busy = urllib.error.HTTPError(url, 503, 'Service Unavailable', {}, None)
    c = collector(tmp_path, Web(hf_pages(extra={url: [ConnectionResetError('reset'), busy, b'card']})))
    c.hf('dataset', 'o/n', ['README.md'], purpose='card')
    assert (tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/README.md').read_bytes() == b'card'
    log = [r for r in C.read_jsonl(tmp_path / C.REQUESTS) if r['url'] == url]
    assert [r['attempt'] for r in log] == [1, 2, 3] and 'error' in log[0] and log[1]['http_status'] == 503
    assert log[2]['http_status'] == 200
    gone = 'https://huggingface.co/datasets/o/n/resolve/' + REV_A + '/gone.csv'
    c2 = collector(tmp_path, Web(hf_pages(extra={gone: [ConnectionResetError('reset')] * 4})))
    with pytest.raises(C.CollectionError, match='reset'):
        c2.hf('dataset', 'o/n', ['gone.csv'], purpose='list')
    assert [r['attempt'] for r in C.read_jsonl(tmp_path / C.REQUESTS) if r['url'] == gone] == [1, 2, 3]


def test_direct_mode_moves_a_partial_file_aside(tmp_path, registered):
    pages = hf_pages(extra={f'https://huggingface.co/datasets/o/n/resolve/{REV_A}/big.arrow': ConnectionResetError('reset')})
    c = collector(tmp_path, Web(pages))
    with pytest.raises(C.CollectionError, match='reset'):
        c.hf('dataset', 'o/n', ['big.arrow'], purpose='data', direct=True)
    assert not (tmp_path / C.RAW / f'huggingface/datasets/o__n/{REV_A}/big.arrow').exists()
    moved = list((tmp_path / C.PARTIAL).iterdir())
    assert len(moved) == 1 and moved[0].read_bytes() == b'partial bytes'
    C.verify(tmp_path)


def test_github_pin_tree_and_files(tmp_path, registered):
    pages = {'https://api.github.com/repos/o/r/commits/main': json.dumps(dict(sha=REV_B)).encode(),
             f'https://api.github.com/repos/o/r/git/trees/{REV_B}?recursive=1': json.dumps(dict(tree=[], truncated=False)).encode(),
             f'https://raw.githubusercontent.com/o/r/{REV_B}/configs/a.yaml': b'name: a\n'}
    rev, out = collector(tmp_path, Web(pages)).github('o/r', 'main', ['configs/a.yaml'], purpose='config', tree=True)
    assert rev == REV_B
    assert (tmp_path / C.RAW / f'github/o__r/{REV_B}/configs/a.yaml').read_bytes() == b'name: a\n'
    assert (tmp_path / C.RAW / f'github/o__r/_api/tree_{REV_B}.json').is_file()
    C.verify(tmp_path)


def test_truncated_tree_is_refused(tmp_path, registered):
    pages = {'https://api.github.com/repos/o/r/commits/main': json.dumps(dict(sha=REV_B)).encode(),
             f'https://api.github.com/repos/o/r/git/trees/{REV_B}?recursive=1': json.dumps(dict(tree=[], truncated=True)).encode()}
    with pytest.raises(C.CollectionError, match='truncated'):
        collector(tmp_path, Web(pages)).github('o/r', 'main', [], purpose='tree', tree=True)


def test_arxiv_pins_the_latest_version(tmp_path, registered):
    feed = b'<feed><entry><id>http://arxiv.org/abs/2501.00001v3</id></entry></feed>'
    pages = {'https://export.arxiv.org/api/query?id_list=2501.00001': feed,
             'https://arxiv.org/pdf/2501.00001v3': b'%PDF-1.5'}
    rev, out = collector(tmp_path, Web(pages)).arxiv('2501.00001', purpose='technical report')
    assert rev == 'v3' and out[0]['path'].endswith('raw/arxiv/2501.00001v3.pdf')
    C.verify(tmp_path)


def test_several_pins_need_a_named_revision(tmp_path, registered):
    pages = hf_pages()
    pages[f'https://huggingface.co/api/datasets/o/n/revision/{REV_B}?blobs=true'] = json.dumps(dict(sha=REV_B)).encode()
    c = collector(tmp_path, Web(pages))
    c.hf('dataset', 'o/n', [], purpose='current')
    c.hf('dataset', 'o/n', [], purpose='older', revision=REV_B)
    with pytest.raises(C.CollectionError, match='several pinned revisions'):
        c.hf('dataset', 'o/n', ['README.md'], purpose='card')
    with pytest.raises(C.CollectionError, match='full commit hash'):
        c.hf('dataset', 'o/n', ['README.md'], purpose='card', revision='main')


def test_a_reported_commit_must_match_the_named_revision(tmp_path, registered):
    pages = {f'https://huggingface.co/api/models/o/m/revision/{REV_B}?blobs=true': json.dumps(dict(sha=REV_A)).encode()}
    with pytest.raises(C.CollectionError, match='not ' + REV_B):
        collector(tmp_path, Web(pages)).hf('model', 'o/m', [], purpose='card', revision=REV_B)
    assert C.read_jsonl(tmp_path / C.PINS) == []


def test_unsafe_paths_and_names_are_refused():
    for rel in ('../x', 'a/../../x', '/etc/passwd', 'a\\b', ''):
        with pytest.raises(C.CollectionError):
            C.safe_rel(rel)
    assert C.safe_rel('a//b/./c') == 'a/b/c'
    for repo in ('o', 'o/n/x', '../n', 'o/'):
        with pytest.raises(C.CollectionError):
            C.flat(repo)


class Resp(io.BytesIO):
    def __init__(self, data, status, headers, fail=None):
        super().__init__(data)
        self.status, self.headers, self.fail = status, headers, fail

    def read(self, size=-1):
        b = super().read(size)
        if not b and self.fail is not None:
            raise self.fail
        return b

    def geturl(self):
        return 'https://example.org/x'

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def server(body, etag='"e1"', cut=4, honour_range=True, start_shift=0, fail=None, refuse=0, length=True):
    """A server whose connections end after `cut` bytes, cleanly or by raising `fail`; range requests are honoured
    when If-Range matches, after `refuse` refused connections."""
    calls, refused, sent = [], [], []

    def open_url(url, headers, timeout):
        rng, if_range = headers.get('Range'), headers.get('If-Range')
        calls.append((rng, if_range))
        sent.append(dict(headers))
        if rng and len(refused) < refuse:
            refused.append(rng)
            raise ConnectionRefusedError('refused')
        if rng and honour_range and if_range == etag:
            start = int(rng[len('bytes='):-1])
            shown = start + start_shift
            return Resp(body[start:start + cut], 206, {'Content-Range': f'bytes {shown}-{len(body) - 1}/{len(body)}',
                                                       'Content-Length': str(len(body) - start), 'ETag': etag},
                        fail if start + cut < len(body) else None)
        headers = {'Content-Type': 'text/plain'}
        if length:
            headers['Content-Length'] = str(len(body))
        if etag:
            headers['ETag'] = etag
        return Resp(body[:cut], 200, headers, fail if cut < len(body) else None)
    open_url.sent = sent
    return open_url, calls


def test_http_get_resumes_after_a_stall_or_a_lost_connection(monkeypatch):
    body = b'1234567890'
    for fail in (TimeoutError('timed out'), ConnectionResetError('reset')):
        open_url, calls = server(body, fail=fail)
        monkeypatch.setattr(C, 'open_url', open_url)
        out = io.BytesIO()
        info = C.http_get('https://example.org/x', out, sleep=lambda s: None)
        assert out.getvalue() == body and info['resumes'] == 2 and calls[1] == ('bytes=4-', '"e1"')
    open_url, calls = server(body, refuse=2)
    monkeypatch.setattr(C, 'open_url', open_url)
    out = io.BytesIO()
    assert C.http_get('https://example.org/x', out, sleep=lambda s: None)['resumes'] == 4 and out.getvalue() == body


def test_http_get_gives_up_after_resumptions_without_progress(monkeypatch):
    open_url, calls = server(b'1234567890', refuse=100)
    monkeypatch.setattr(C, 'open_url', open_url)
    waits = []
    with pytest.raises(C.CollectionError, match='received 4 bytes of 10'):
        C.http_get('https://example.org/x', io.BytesIO(), sleep=waits.append)
    assert len(calls) == 1 + C.MAX_IDLE and len(waits) == C.MAX_IDLE - 1


def test_http_get_raises_failures_it_cannot_resume(monkeypatch):
    def refused(url, headers, timeout):
        raise ConnectionResetError('reset before the response')
    monkeypatch.setattr(C, 'open_url', refused)
    with pytest.raises(ConnectionResetError):
        C.http_get('https://example.org/x', io.BytesIO(), sleep=lambda s: None)
    open_url, _ = server(b'1234567890', fail=TimeoutError('timed out'), length=False)
    monkeypatch.setattr(C, 'open_url', open_url)
    with pytest.raises(TimeoutError):
        C.http_get('https://example.org/x', io.BytesIO(), sleep=lambda s: None)


def test_http_get_resumes_a_cut_transfer(monkeypatch):
    body = b'1234567890'
    open_url, calls = server(body)
    monkeypatch.setattr(C, 'open_url', open_url)
    out = io.BytesIO()
    info = C.http_get('https://example.org/x', out)
    assert out.getvalue() == body and info['bytes'] == 10 and info['resumes'] == 2
    assert info['sha256'] == hashlib.sha256(body).hexdigest() and info['http_status'] == 200
    assert calls == [(None, None), ('bytes=4-', '"e1"'), ('bytes=8-', '"e1"')]
    assert info['headers'] == {'ETag': '"e1"', 'Content-Length': '10'}
    open_url, _ = server(body, cut=100)
    monkeypatch.setattr(C, 'open_url', open_url)
    assert C.http_get('https://example.org/x', io.BytesIO())['resumes'] == 0


def test_http_get_refuses_what_it_cannot_resume_safely(monkeypatch):
    body = b'1234567890'
    for kw, msg in ((dict(etag=None, cut=5), 'received 5 bytes of 10'),
                    (dict(etag='W/"e1"', cut=5), 'received 5 bytes of 10'),
                    (dict(honour_range=False), 'resumed transfer answered 200'),
                    (dict(start_shift=-4), 'resumed transfer answered 206')):
        open_url, _ = server(body, **kw)
        monkeypatch.setattr(C, 'open_url', open_url)
        with pytest.raises(C.CollectionError, match=msg):
            C.http_get('https://example.org/x', io.BytesIO())
    open_url, _ = server(body, cut=1)
    monkeypatch.setattr(C, 'open_url', open_url)
    with pytest.raises(C.CollectionError, match='received 4 bytes of 10'):
        C.http_get('https://example.org/x', io.BytesIO(), max_resumes=3)


def test_http_get_asks_for_raw_bytes_and_keeps_the_connection_header_out(monkeypatch):
    open_url, _ = server(b'1234567890')
    monkeypatch.setattr(C, 'open_url', open_url)
    C.http_get('https://example.org/x', io.BytesIO(), sleep=lambda s: None)
    assert all(h.get('Accept-Encoding') == 'identity' and 'Connection' not in h for h in open_url.sent)


class FakeRaw:
    def __init__(self, data):
        self.data, self.calls = data, []

    def read(self, size, decode_content=True):
        self.calls.append(decode_content)
        out, self.data = self.data[:size], self.data[size:]
        return out


class FakeReply:
    def __init__(self, status, data=b''):
        self.status_code, self.reason, self.url = status, 'Reason', 'https://cdn.example.org/x'
        self.headers, self.raw, self.closed = {'Content-Length': str(len(data))}, FakeRaw(data), False

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def get(self, url, headers, timeout, stream):
        self.calls.append(dict(url=url, headers=headers, timeout=timeout, stream=stream))
        return self.reply


def test_open_url_streams_raw_bytes_and_raises_http_errors(monkeypatch):
    ok = FakeSession(FakeReply(200, b'abc'))
    monkeypatch.setattr(C, '_SESSION', ok)
    with C.open_url('https://example.org/x', {'User-Agent': C.USER_AGENT}, 7) as r:
        assert r.status == 200 and r.geturl() == 'https://cdn.example.org/x' and r.read(10) == b'abc'
    assert ok.reply.closed and ok.reply.raw.calls == [False]
    assert ok.calls == [dict(url='https://example.org/x', headers={'User-Agent': C.USER_AGENT}, timeout=7, stream=True)]
    missing = FakeSession(FakeReply(404))
    monkeypatch.setattr(C, '_SESSION', missing)
    with pytest.raises(urllib.error.HTTPError) as e:
        C.open_url('https://example.org/y', {}, 7)
    assert e.value.code == 404 and missing.reply.closed
