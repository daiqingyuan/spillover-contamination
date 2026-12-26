# Public copy (2026-12-23); the original, SHA-256 9fe535e9b17b3421d6c00055ab91c5c35b8483ae341f8dde56ff83ee478247f8, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Collection of the lists of the prevalence study (design prevalence_v01, registered at OSF).

Before any retrieval the script checks the registration record and the freeze (verify_registered(), which runs
verify_frozen()). Each retrieved file is kept byte for byte under data/prevalence_v01/raw/ and is never overwritten. The
append-only manifest data/prevalence_v01/MANIFEST.jsonl gives for each file its path, the source, the repository or paper,
the pinned revision, the file within the repository, the URL, the URL after redirects, the UTC retrieval time, the HTTP
status, the content type, the size, the SHA-256, selected response headers, the purpose and the SHA-256 of this script. Every request, failed ones
included, is logged in evidence/prevalence_v01/REQUESTS.jsonl. After the first response, a transfer that ends before its
Content-Length, sends nothing for 60 seconds or loses its connection is resumed with range requests bound to the strong
ETag of that response. A failure before the first response, a transfer that cannot be resumed and HTTP 429 or 5xx are
retried twice from the start; other HTTP errors are not. Requests are made with the requests
library, which does not send 'Connection: close' (some CDN objects drop requests that carry it).

Revisions are pinned before any file of a repository or paper is retrieved, and each pin is recorded in the append-only
data/prevalence_v01/PINS.jsonl with the retrieved response that establishes it: a Hugging Face repository by the commit its
API reports, a GitHub repository by the commit of the named branch, an arXiv paper by its latest version. Later retrievals
from the same repository or paper reuse the pinned revision; a repository with several pins needs --revision. A file at a
pinned revision is retrieved once: when its path is in the manifest the file is checked against its entry and kept. API
responses and web pages are snapshots and carry their retrieval time in their name. A file on disk that is not in the
manifest is never replaced. With --direct a large file is written in place; after a failed transfer the partial file is
moved to _to_delete/prevalence_v01_partial/.

Usage (project root):
  python3 scripts/collect_prevalence_lists_v01.py hf model|dataset OWNER/NAME [PATH ...] --purpose TEXT [--revision SHA] [--direct]
  python3 scripts/collect_prevalence_lists_v01.py github OWNER/NAME BRANCH [PATH ...] --purpose TEXT [--tree] [--revision SHA]
  python3 scripts/collect_prevalence_lists_v01.py arxiv ID --purpose TEXT [--version N]
  python3 scripts/collect_prevalence_lists_v01.py web URL --purpose TEXT
  python3 scripts/collect_prevalence_lists_v01.py verify
"""
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import argparse, hashlib, http.client, json, os, re, shutil, sys, tempfile, time, urllib.error, urllib.parse

import requests
import urllib3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

DATA = 'data/prevalence_v01'
RAW = DATA + '/raw'
MANIFEST = DATA + '/MANIFEST.jsonl'
PINS = DATA + '/PINS.jsonl'
REQUESTS = 'evidence/prevalence_v01/REQUESTS.jsonl'
PARTIAL = '_to_delete/prevalence_v01_partial'
USER_AGENT = 'prevalence-v01-list-collection'
CHUNK = 1 << 20
ATTEMPTS, RETRY_WAIT, RETRY_STATUS = 3, 10, (429, 500, 502, 503, 504)
MAX_RESUMES, MAX_IDLE = 200, 5
STALL_TIMEOUT = 60
STRONG_ETAG = re.compile(r'"[^"]*"')
KEPT_HEADERS = ('ETag', 'Last-Modified', 'X-Repo-Commit', 'X-Linked-Etag', 'X-Linked-Size', 'Content-Length')
SHA40 = re.compile(r'[0-9a-f]{40}')
REPO = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*')
ARXIV = re.compile(r'\d{4}\.\d{4,5}')


class CollectionError(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise CollectionError(msg)


def utc_now():
    return datetime.now(timezone.utc)


def stamp(t):
    return t.strftime('%Y%m%dT%H%M%S%fZ')


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(CHUNK), b''):
            h.update(b)
    return h.hexdigest()


def flat(repo):
    require(isinstance(repo, str) and REPO.fullmatch(repo), f'Not a repository name: {repo!r}')
    return repo.replace('/', '__')


def safe_name(text):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', text).strip('_')[:150] or 'index'


def safe_rel(rel):
    require(isinstance(rel, str) and rel and not rel.startswith('/') and '\\' not in rel, f'Unsafe path: {rel!r}')
    parts = PurePosixPath(rel).parts
    require(parts and all(p not in ('.', '..') for p in parts), f'Unsafe path: {rel!r}')
    return '/'.join(parts)


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        require(line.strip(), f'{path}: empty line {i}')
        out.append(json.loads(line))
    return out


def append_jsonl(path, obj):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


_SESSION = None


class Response:
    """The part of a streamed response that http_get uses: status, headers, final URL and raw reads."""

    def __init__(self, r):
        self.r, self.status, self.headers = r, r.status_code, r.headers

    def geturl(self):
        return self.r.url

    def read(self, size):
        return self.r.raw.read(size, decode_content=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.r.close()
        return False


def open_url(url, headers, timeout):
    """GET url, following redirects, streamed and without 'Connection: close' (some
    CDN objects drop such requests); HTTP errors are raised as urllib.error.HTTPError."""
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
    r = _SESSION.get(url, headers=headers, timeout=timeout, stream=True)
    if r.status_code >= 400:
        r.close()
        raise urllib.error.HTTPError(url, r.status_code, r.reason, r.headers, None)
    return Response(r)


def http_get(url, dest, timeout=STALL_TIMEOUT, max_resumes=MAX_RESUMES, sleep=time.sleep):
    """GET url into the open binary file dest. After the first response, a transfer that ends before its
    Content-Length, stalls for `timeout` seconds or loses its connection is resumed with range requests bound by
    If-Range to the strong ETag of the first response. It is refused without a strong ETag, after max_resumes
    resumptions, or after MAX_IDLE resumptions in a row that bring no byte; a failure before the first response, or
    of a transfer without Content-Length, is raised. Returns the status, final URL and content type of the first
    response, the size, the SHA-256, the kept headers and the number of resumptions."""
    h, n, resumes, idle, first = hashlib.sha256(), 0, 0, 0, None
    while True:
        headers = {'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'}
        if first is not None:
            headers.update({'Range': f'bytes={n}-', 'If-Range': first['etag']})
        before = n
        try:
            with open_url(url, headers, timeout) as r:
                if first is None:
                    length = r.headers.get('Content-Length')
                    first = dict(http_status=r.status, final_url=r.geturl(), content_type=r.headers.get('Content-Type'),
                                 total=None if length is None else int(length), etag=r.headers.get('ETag'),
                                 headers={k: r.headers[k] for k in KEPT_HEADERS if r.headers.get(k) is not None})
                else:
                    rng = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', (r.headers.get('Content-Range') or '').strip())
                    require(r.status == 206 and rng is not None and int(rng.group(1)) == n
                            and int(rng.group(3)) == first['total'],
                            f"{url}: the resumed transfer answered {r.status} {r.headers.get('Content-Range')!r}")
                for b in iter(lambda: r.read(CHUNK), b''):
                    dest.write(b)
                    h.update(b)
                    n += len(b)
        except (TimeoutError, ConnectionError, http.client.IncompleteRead, urllib.error.URLError,
                requests.exceptions.RequestException, urllib3.exceptions.HTTPError):
            if first is None or first['total'] is None:
                raise
        total = first['total']
        if total is None or n == total:
            break
        idle = 0 if n > before else idle + 1
        require(n < total and STRONG_ETAG.fullmatch(first['etag'] or '') and resumes < max_resumes and idle < MAX_IDLE,
                f'{url}: received {n} bytes of {total}')
        if idle:
            sleep(RETRY_WAIT * idle)
        resumes += 1
    return dict(http_status=first['http_status'], final_url=first['final_url'], content_type=first['content_type'],
                bytes=n, sha256=h.hexdigest(), headers=first['headers'], resumes=resumes)


def key_of(entry):
    if entry['source'] == 'huggingface':
        return f"huggingface:{entry['kind']}:{entry['repo']}"
    return f"{entry['source']}:{entry['repo']}"


class Collector:
    def __init__(self, root=ROOT, getter=None, tmpdir=None, clock=None, sleep=None):
        self.root = Path(root)
        self.registration = REG.verify_registered(self.root)
        self.get = getter or http_get
        self.tmpdir = tmpdir
        self.clock = clock or utc_now
        self.sleep = sleep or time.sleep
        self.script_sha = file_sha(Path(__file__).resolve())
        for d in (RAW, str(PurePosixPath(REQUESTS).parent)):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.entries = read_jsonl(self.root / MANIFEST)
        self.pins = read_jsonl(self.root / PINS)
        self.by_path = {e['path']: e for e in self.entries}

    # -- requests and files --------------------------------------------------------------------------------------
    def log(self, t, url, **kw):
        append_jsonl(self.root / REQUESTS, dict(utc=t.isoformat(), url=url, **kw))

    def _fetch(self, url, f, t):
        """GET url into f; a dropped connection, a short transfer or HTTP 429/5xx is retried, other HTTP errors are not."""
        for attempt in range(1, ATTEMPTS + 1):
            f.seek(0)
            f.truncate()
            try:
                info = self.get(url, f)
            except urllib.error.HTTPError as e:
                self.log(self.clock(), url, http_status=e.code, error=str(e.reason), attempt=attempt)
                if e.code in RETRY_STATUS and attempt < ATTEMPTS:
                    self.sleep(RETRY_WAIT * attempt)
                    continue
                raise CollectionError(f'{url}: HTTP {e.code} {e.reason}') from e
            except Exception as e:
                self.log(self.clock(), url, error=repr(e), attempt=attempt)
                if attempt < ATTEMPTS:
                    self.sleep(RETRY_WAIT * attempt)
                    continue
                raise CollectionError(f'{url}: {e!r}') from e
            self.log(self.clock(), url, http_status=info['http_status'], bytes=info['bytes'], sha256=info['sha256'],
                     attempt=attempt, resumes=info.get('resumes', 0))
            require(info['http_status'] == 200, f"{url}: HTTP {info['http_status']}")
            return info

    def _via_temp(self, url, path, t):
        fd, tmp = tempfile.mkstemp(dir=self.tmpdir, prefix='prevalence_collect_')
        try:
            with os.fdopen(fd, 'wb') as f:
                info = self._fetch(url, f, t)
            with open(tmp, 'rb') as src, open(path, 'xb') as dst:
                shutil.copyfileobj(src, dst, CHUNK)
        finally:
            os.unlink(tmp)
        require(file_sha(path) == info['sha256'], f'{path}: the kept copy differs from the retrieved bytes')
        return info

    def _direct(self, url, path, t):
        try:
            with open(path, 'xb') as f:
                return self._fetch(url, f, t)
        except BaseException:
            if path.exists():
                rel = path.relative_to(self.root / RAW).as_posix()
                dest = self.root / PARTIAL / f"{rel.replace('/', '__')}.{stamp(t)}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, dest)
            raise

    def retrieve(self, url, rel, meta, direct=False, t=None):
        """Keep url at RAW/rel and record it; a path already in the manifest is checked and kept as it is."""
        path_s = f'{RAW}/{safe_rel(rel)}'
        path = self.root / path_s
        if path_s in self.by_path:
            e = self.by_path[path_s]
            require(path.is_file() and file_sha(path) == e['sha256'], f'{path_s} differs from its manifest entry')
            return e, False
        require(not path.exists(), f'{path_s} exists but is not in the manifest; refused')
        path.parent.mkdir(parents=True, exist_ok=True)
        t = t or self.clock()
        info = (self._direct if direct else self._via_temp)(url, path, t)
        entry = dict(n=len(self.entries) + 1, path=path_s, **meta, url=url, final_url=info['final_url'],
                     retrieved_utc=t.isoformat(), http_status=info['http_status'], content_type=info['content_type'],
                     bytes=info['bytes'], sha256=info['sha256'], headers=info.get('headers', {}),
                     registration_record_sha256=self.registration['sha256'], collector_sha256=self.script_sha)
        append_jsonl(self.root / MANIFEST, entry)
        self.entries.append(entry)
        self.by_path[path_s] = entry
        return entry, True

    def content(self, entry):
        return (self.root / entry['path']).read_bytes()

    # -- pins ----------------------------------------------------------------------------------------------------
    def pinned(self, key, revision=None):
        revs = sorted({p['revision'] for p in self.pins if p['key'] == key})
        if revision is not None:
            return revision if revision in revs else None
        require(len(revs) <= 1, f"{key} has several pinned revisions ({', '.join(revs)}); name one")
        return revs[0] if revs else None

    def pin(self, key, revision, ref, evidence):
        p = dict(n=len(self.pins) + 1, key=key, revision=revision, ref=ref, pinned_utc=evidence['retrieved_utc'],
                 evidence=evidence['path'], evidence_sha256=evidence['sha256'])
        append_jsonl(self.root / PINS, p)
        self.pins.append(p)
        return p

    # -- sources -------------------------------------------------------------------------------------------------
    def hf(self, kind, repo, paths=(), purpose='', revision=None, direct=False):
        require(kind in ('model', 'dataset'), f'Unknown Hugging Face repository kind: {kind!r}')
        require(revision is None or SHA40.fullmatch(revision), f'A revision is a full commit hash: {revision!r}')
        key, base = f'huggingface:{kind}:{repo}', f'huggingface/{kind}s/{flat(repo)}'
        meta = dict(source='huggingface', repo=repo, kind=kind)
        rev = self.pinned(key, revision)
        if rev is None:
            ref, t = revision or 'main', self.clock()
            url = f'https://huggingface.co/api/{kind}s/{repo}/revision/{ref}?blobs=true'
            snap, _ = self.retrieve(url, f'{base}/_api/{stamp(t)}_revision_{safe_name(ref)}.json',
                                    dict(meta, revision=None, file=None, record='snapshot',
                                         purpose=f'commit and file list of the repository at {ref}; {purpose}'), t=t)
            rev = json.loads(self.content(snap)).get('sha')
            require(isinstance(rev, str) and SHA40.fullmatch(rev), f'{url}: no commit in the response')
            require(revision is None or rev == revision, f'{url}: reports {rev}, not {revision}')
            self.pin(key, rev, ref, snap)
        prefix = '' if kind == 'model' else 'datasets/'
        out = []
        for p in paths:
            url = f'https://huggingface.co/{prefix}{repo}/resolve/{rev}/{urllib.parse.quote(p)}'
            out.append(self.retrieve(url, f'{base}/{rev}/{p}', dict(meta, revision=rev, file=p, record='file',
                                                                     purpose=purpose), direct=direct)[0])
        return rev, out

    def github(self, repo, branch, paths=(), purpose='', revision=None, tree=False):
        require(revision is None or SHA40.fullmatch(revision), f'A revision is a full commit hash: {revision!r}')
        key, base = f'github:{repo}', f'github/{flat(repo)}'
        meta = dict(source='github', repo=repo, kind='repository')
        rev = self.pinned(key, revision)
        if rev is None:
            ref, t = revision or branch, self.clock()
            url = f"https://api.github.com/repos/{repo}/commits/{urllib.parse.quote(ref, safe='')}"
            snap, _ = self.retrieve(url, f'{base}/_api/{stamp(t)}_commit_{safe_name(ref)}.json',
                                    dict(meta, revision=None, file=None, record='snapshot',
                                         purpose=f'commit of {ref}; {purpose}'), t=t)
            rev = json.loads(self.content(snap)).get('sha')
            require(isinstance(rev, str) and SHA40.fullmatch(rev), f'{url}: no commit in the response')
            require(revision is None or rev == revision, f'{url}: reports {rev}, not {revision}')
            self.pin(key, rev, ref, snap)
        out = []
        if tree:
            url = f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1'
            e, _ = self.retrieve(url, f'{base}/_api/tree_{rev}.json',
                                 dict(meta, revision=rev, file=None, record='snapshot',
                                      purpose=f'file tree at the pinned commit; {purpose}'))
            require(not json.loads(self.content(e)).get('truncated'), f'{url}: the tree is truncated')
            out.append(e)
        for p in paths:
            url = f'https://raw.githubusercontent.com/{repo}/{rev}/{urllib.parse.quote(p)}'
            out.append(self.retrieve(url, f'{base}/{rev}/{p}', dict(meta, revision=rev, file=p, record='file',
                                                                     purpose=purpose))[0])
        return rev, out

    def arxiv(self, aid, purpose='', version=None):
        require(isinstance(aid, str) and ARXIV.fullmatch(aid), f'Not an arXiv identifier: {aid!r}')
        require(version is None or (isinstance(version, int) and version >= 1), f'Not a version: {version!r}')
        key = f'arxiv:{aid}'
        meta = dict(source='arxiv', repo=aid, kind='paper')
        rev = self.pinned(key, None if version is None else f'v{version}')
        if rev is None:
            q, t = aid if version is None else f'{aid}v{version}', self.clock()
            url = f'https://export.arxiv.org/api/query?id_list={q}'
            snap, _ = self.retrieve(url, f'arxiv/_api/{stamp(t)}_{q}.xml',
                                    dict(meta, revision=None, file=None, record='snapshot',
                                         purpose=f'arXiv metadata of {q}; {purpose}'), t=t)
            found = re.findall(r'<id>https?://arxiv\.org/abs/(\d{4}\.\d{4,5})v(\d+)</id>', self.content(snap).decode('utf-8'))
            require(len(found) == 1 and found[0][0] == aid, f'{url}: expected one entry for {aid}, found {found}')
            require(version is None or int(found[0][1]) == version, f'{url}: reports v{found[0][1]}, not v{version}')
            rev = f'v{found[0][1]}'
            self.pin(key, rev, 'latest' if version is None else rev, snap)
        e, _ = self.retrieve(f'https://arxiv.org/pdf/{aid}{rev}', f'arxiv/{aid}{rev}.pdf',
                             dict(meta, revision=rev, file='pdf', record='file', purpose=purpose))
        return rev, [e]

    def web(self, url, purpose=''):
        u = urllib.parse.urlsplit(url)
        require(u.scheme == 'https' and u.hostname, f'Not an https URL: {url!r}')
        t = self.clock()
        name = safe_name((u.path.strip('/') or 'index') + (f'?{u.query}' if u.query else ''))
        e, _ = self.retrieve(url, f'web/{u.hostname}/{name}__{stamp(t)}',
                             dict(source='web', repo=u.hostname, kind='page', revision=None, file=u.path or '/',
                                  record='snapshot', purpose=purpose), t=t)
        return None, [e]


def verify(root=ROOT):
    """The registration and the freeze verify; every kept file matches the manifest and every revision is pinned."""
    root = Path(root)
    reg = REG.verify_registered(root)
    entries, pins = read_jsonl(root / MANIFEST), read_jsonl(root / PINS)
    require(entries, 'The manifest is empty')
    require([e['n'] for e in entries] == list(range(1, len(entries) + 1)), 'The manifest is not numbered 1..n')
    require([p['n'] for p in pins] == list(range(1, len(pins) + 1)), 'The pins are not numbered 1..n')
    paths = [e['path'] for e in entries]
    require(len(set(paths)) == len(paths), 'A path appears twice in the manifest')
    bad = [e['path'] for e in entries if not (root / e['path']).is_file()
           or (root / e['path']).stat().st_size != e['bytes'] or file_sha(root / e['path']) != e['sha256']]
    require(not bad, 'Files differ from the manifest: ' + ', '.join(bad))
    extra = sorted({p.relative_to(root).as_posix() for p in (root / RAW).rglob('*') if p.is_file()} - set(paths))
    require(not extra, 'Files not in the manifest: ' + ', '.join(extra))
    by_path = {e['path']: e for e in entries}
    for p in pins:
        e = by_path.get(p['evidence'])
        require(e is not None and e['sha256'] == p['evidence_sha256'], f"Pin {p['n']}: its evidence is missing or changed")
    pinned = {(p['key'], p['revision']) for p in pins}
    loose = [e['path'] for e in entries if e.get('revision') is not None and (key_of(e), e['revision']) not in pinned]
    require(not loose, 'Revisions without a pin: ' + ', '.join(loose))
    return dict(files=len(entries), bytes=sum(e['bytes'] for e in entries), pins=len(pins),
                manifest_sha256=file_sha(root / MANIFEST), pins_sha256=file_sha(root / PINS) if pins else None,
                registration_record_sha256=reg['sha256'])


def main(argv=None):
    ap = argparse.ArgumentParser(description='Collection of the lists of the prevalence study')
    sub = ap.add_subparsers(dest='cmd', required=True)
    h = sub.add_parser('hf')
    h.add_argument('kind', choices=('model', 'dataset'))
    h.add_argument('repo')
    h.add_argument('paths', nargs='*')
    h.add_argument('--purpose', required=True)
    h.add_argument('--revision')
    h.add_argument('--direct', action='store_true')
    g = sub.add_parser('github')
    g.add_argument('repo')
    g.add_argument('branch')
    g.add_argument('paths', nargs='*')
    g.add_argument('--purpose', required=True)
    g.add_argument('--revision')
    g.add_argument('--tree', action='store_true')
    x = sub.add_parser('arxiv')
    x.add_argument('id')
    x.add_argument('--purpose', required=True)
    x.add_argument('--version', type=int)
    w = sub.add_parser('web')
    w.add_argument('url')
    w.add_argument('--purpose', required=True)
    sub.add_parser('verify')
    a = ap.parse_args(argv)
    if a.cmd == 'verify':
        print(json.dumps(verify(), indent=1))
        return
    c = Collector()
    before = len(c.entries)
    if a.cmd == 'hf':
        rev, _ = c.hf(a.kind, a.repo, a.paths, a.purpose, a.revision, a.direct)
    elif a.cmd == 'github':
        rev, _ = c.github(a.repo, a.branch, a.paths, a.purpose, a.revision, a.tree)
    elif a.cmd == 'arxiv':
        rev, _ = c.arxiv(a.id, a.purpose, a.version)
    else:
        rev, _ = c.web(a.url, a.purpose)
    new = [dict(n=e['n'], path=e['path'], bytes=e['bytes'], sha256=e['sha256']) for e in c.entries[before:]]
    print(json.dumps(dict(revision=rev, new=new), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
