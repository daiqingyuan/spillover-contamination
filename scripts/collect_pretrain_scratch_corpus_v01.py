"""Downloads the base corpus of the from-scratch pretraining control and checks every file against the pinned SHA-256.

Files and hashes come from the corpus plan written by scripts/pretrain_scratch_corpus_v01.py. A file is fetched from the pinned
revision of the repository, written as <name>.part and resumed with a Range request on the next invocation; when its size is
complete its SHA-256 is compared with the plan and only then is it renamed to its final name and entered in the manifest
(append-only). A complete file whose hash differs is moved aside and reported. No file is read as data here.

The transfer itself may also be done by another client that resumes into the same <name>.part (for example `curl -C -`, several
files in parallel); `fetch 0` then makes no request and only checks and admits the files that are complete.

Usage: python3 scripts/collect_pretrain_scratch_corpus_v01.py fetch [seconds]   (stops after about `seconds`, default 150)
       python3 scripts/collect_pretrain_scratch_corpus_v01.py verify
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'protocol/PRETRAIN_SCRATCH_CORPUS_PLAN_DRAFT_v01.json'
OUT = ROOT / 'data/pretrain_scratch_v01'
RAW, MANIFEST, ASIDE = OUT / 'raw', OUT / 'MANIFEST.jsonl', ROOT / '_to_delete/pretrain_scratch_v01_partial'
CHUNK = 1 << 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def wanted():
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    files = [f for r in plan['real'] for f in r['files']] + plan['synthetic']['files']
    assert len({f['path'] for f in files}) == len(files)
    return plan, files


def url_of(plan, path):
    return f"https://huggingface.co/datasets/{plan['repository']}/resolve/{plan['revision']}/{path}"


def listed():
    return {json.loads(l)['path']: json.loads(l) for l in MANIFEST.read_text(encoding='utf-8').splitlines()} if MANIFEST.exists() else {}


def fetch(seconds):
    import requests
    plan, files = wanted()
    plan_sha, script_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest(), hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    deadline, done = time.monotonic() + seconds, listed()
    session = requests.Session()
    for f in files:
        dest, part = RAW / f['path'], RAW / (f['path'] + '.part')
        if f['path'] in done:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        have = part.stat().st_size if part.exists() else 0
        while have < f['bytes'] and time.monotonic() < deadline:
            try:
                with session.get(url_of(plan, f['path']), headers={'Range': f'bytes={have}-'} if have else {}, stream=True, timeout=(20, 60)) as r:
                    if have and r.status_code != 206:
                        raise RuntimeError(f'Range request answered with {r.status_code}')
                    r.raise_for_status()
                    with open(part, 'ab' if have else 'wb') as out:
                        for block in r.iter_content(CHUNK):
                            out.write(block)
                            have += len(block)
                            if time.monotonic() >= deadline:
                                break
            except Exception as e:                                   # resumed on the next pass or the next invocation
                print('  interrupted:', f['path'], type(e).__name__, str(e)[:80])
                time.sleep(2)
                have = part.stat().st_size if part.exists() else 0
        if have < f['bytes']:
            print(f"partial {f['path']} {have:,}/{f['bytes']:,}")
            continue
        digest = sha256_file(part)
        if have != f['bytes'] or digest != f['sha256']:
            ASIDE.mkdir(parents=True, exist_ok=True)
            part.rename(ASIDE / (f['path'].replace('/', '__') + f'.{int(time.time())}.bad'))
            print('HASH OR SIZE DIFFERS, moved aside:', f['path'])
            continue
        part.rename(dest)
        row = dict(path=f['path'], url=url_of(plan, f['path']), repository=plan['repository'], revision=plan['revision'], bytes=have, sha256=digest,
                   retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), plan_sha256=plan_sha, collector_sha256=script_sha)
        with open(MANIFEST, 'a', encoding='utf-8') as m:
            m.write(json.dumps(row) + '\n')
        print(f"ok {f['path']} {have:,}")
        if time.monotonic() >= deadline and seconds > 0:
            break
    done = listed()
    print(f"{len(done)}/{len(files)} files, {sum(r['bytes'] for r in done.values()):,} bytes in the manifest")
    return len(done) == len(files)


def verify():
    plan, files = wanted()
    done, want = listed(), {f['path']: f for f in files}
    assert set(done) == set(want), sorted(set(want) ^ set(done))[:5]
    for path, f in want.items():
        assert (RAW / path).stat().st_size == f['bytes'] and sha256_file(RAW / path) == f['sha256'] == done[path]['sha256'], path
    on_disk = {str(p.relative_to(RAW)) for p in RAW.rglob('*') if p.is_file()}
    assert on_disk == set(want), sorted(on_disk ^ set(want))[:5]
    print(f"verified {len(want)} files, {sum(f['bytes'] for f in files):,} bytes; nothing else under raw/")


if __name__ == '__main__':
    if sys.argv[1:2] == ['verify']:
        verify()
    elif sys.argv[1:2] == ['fetch']:
        sys.exit(0 if fetch(float(sys.argv[2]) if len(sys.argv) > 2 else 150.0) else 3)
    else:
        sys.exit(__doc__)
