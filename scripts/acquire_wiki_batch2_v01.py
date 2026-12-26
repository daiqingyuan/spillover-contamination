"""Wikipedia batch 2 acquisition (protocol/wiki_batch2_design_v01.json).

Rebuilds the amendment-A candidate order from the cached Block-1 responses only (no network for that step; serialised
exactly as Block 1 wrote it, it must equal data/real_exposure_v01/candidate_pairs.json byte for byte), continues at
position 736, skips every candidate with a page in the pinned Block-1 exclusion set (the 777 en.wikipedia and 777
de.wikipedia pageview responses listed in the pinned Block-1 acquisition manifest; en titles are looked up in the en
set, de titles in the de set), and screens with Block 1's own series parser and screening function until 512 pairs
pass. New responses are cached once under data/raw/wiki_batch2_v01/; Block-1 raw files are read, never written.

Fetch-error rules (design fetch_errors): the title-related responses 400, 410 and 414 are cached like a 404 and fail
the pair; every other 4xx (401, 403, 407, 408, ...), 429, 5xx and network errors abort the run after the Block-1
retries, are not cached, and count towards the abort rule: a candidate at which three runs stopped is recorded as
fetch_failed (not passing) and never fetched again; a response file without its sidecar (an interrupted write) is moved
aside and fetched again. Resumable; the Wikimedia contact is required in WIKIMEDIA_CONTACT at run time and never written
to project files.
Usage: python3 acquire_wiki_batch2_v01.py --expected-design-sha256 SHA [--seconds 150] [--finalize]
"""
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, re, time, urllib.error
import numpy as np
import acquire_real_exposure_v01 as base
import acquire_real_exposure_v01a as amend

ROOT = base.ROOT
DESIGN = ROOT / 'protocol/wiki_batch2_design_v01.json'
B1_DATA = ROOT / 'data/real_exposure_v01'
RAW2 = ROOT / 'data/raw/wiki_batch2_v01'
OUT = ROOT / 'data/wiki_batch2_v01'
START = 736
ABORT_LIMIT = 3
TITLE_4XX = (400, 410, 414)
require, sha = base.require, base.sha
B1_PAGEVIEW = re.compile(r'data/raw/real_exposure_v01/pageviews/(en|de)\.wikipedia/[0-9a-f]{40}\.json\.gz')


def rel(path):
    """Project-relative path (absolute only for directories outside the project, as in tests)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


class Offline:
    requests = 0
    def get(self, url): raise RuntimeError('Candidate rebuild must use cached Block-1 responses only: ' + url)


class Client2(base.Client):
    """Block-1 client (spacing, Retry-After, retries, 404 handling unchanged); the title-related responses 400, 410 and
    414 are returned as (status, body) so that they are cached and fail the pair; any other error still stops the run."""
    def get(self, url):
        try:
            return super().get(url)
        except urllib.error.HTTPError as e:
            if e.code in TITLE_4XX:
                return e.code, e.read()
            raise


def pv_path2(project, title):
    return RAW2 / 'pageviews' / project / (hashlib.sha1(title.encode()).hexdigest() + '.json.gz')


def series2(client, project, title):
    """Block-1 series() with the batch-2 cache path (same URL, parsing, missing-day handling)."""
    original = base.pv_path
    try:
        base.pv_path = pv_path2
        return base.series(client, project, title)
    finally:
        base.pv_path = original


def verify_design(design, expected_sha):
    require(sha(DESIGN.read_bytes()) == expected_sha, 'Frozen batch-2 design changed')
    require(design['status'].startswith('frozen'), 'Batch-2 design is not frozen')
    require(np.__version__ == design['numpy_version'], 'NumPy version differs')
    require(design['master_seed'] == int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16),
            'Master seed does not follow from the seed string')
    for key, pin in design['block1_pins'].items():
        require(sha((ROOT / pin['path']).read_bytes()) == pin['sha256'], 'Block-1 pin changed: ' + key)


def candidate_order(design):
    d1 = json.loads(base.DESIGN.read_text())
    titles = amend.top_articles(Offline()); cands = amend.resolve_de(Offline(), titles)
    order = np.random.default_rng(np.random.SeedSequence([d1['master_seed'], 5])).permutation(len(cands))
    pairs = [cands[int(i)] for i in order]
    frozen = (B1_DATA / 'candidate_pairs.json').read_bytes()
    require((json.dumps(pairs, ensure_ascii=False, indent=1) + '\n').encode() == frozen and len(pairs) == 5701,
            'Rebuilt candidate order differs from Block 1')
    log1 = json.loads((B1_DATA / 'screening_log.json').read_text())
    require(len(log1) == START and [(r['en'], r['de']) for r in log1] == [(p['en'], p['de']) for p in pairs[:START]],
            'Block-1 screening log does not match the first 736 candidates')
    return pairs, len(titles)


def block1_exclusion(design):
    """The pinned exclusion set: relative cache paths of every Block-1 pageview response, each verified by SHA-256."""
    man = json.loads((ROOT / design['block1_pins']['acquisition_manifest']['path']).read_text())
    paths = {}
    for rel, rec in man['raw_file_records'].items():
        m = B1_PAGEVIEW.fullmatch(rel)
        if m:
            require(sha((ROOT / rel).read_bytes()) == rec['sha256'], 'Block-1 pageview cache changed: ' + rel)
            paths[rel] = m.group(1)
    counts = Counter(paths.values())
    require(counts == Counter(en=777, de=777), f'Unexpected Block-1 exclusion set: {dict(counts)}')
    listing = '\n'.join(sorted(paths)) + '\n'
    return frozenset(paths), dict(sha256=sha(listing.encode()), en=counts['en'], de=counts['de'])


def b1_cache_rel(project, title):
    return base.pv_path(project, title).relative_to(ROOT).as_posix()


def excluded(pair, exclusion):
    return b1_cache_rel('en.wikipedia', pair['en']) in exclusion or b1_cache_rel('de.wikipedia', pair['de']) in exclusion


def heal_orphans(pair, record):
    """Move aside a cached response whose sidecar is missing (interrupted write); it is then fetched again."""
    for project, title in (('en.wikipedia', pair['en']), ('de.wikipedia', pair['de'])):
        p = pv_path2(project, title)
        if p.exists() and not p.with_suffix('.meta.json').exists():
            dest = p.with_name(p.name + '.orphan_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            p.rename(dest)
            record.append(dict(project=project, title=title, moved_to=rel(dest)))


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n'); tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--expected-design-sha256', required=True)
    ap.add_argument('--seconds', type=float, default=150.0); ap.add_argument('--finalize', action='store_true'); a = ap.parse_args(argv)
    design = json.loads(DESIGN.read_text())
    verify_design(design, a.expected_design_sha256)
    d1 = json.loads(base.DESIGN.read_text())
    pairs, n_titles = candidate_order(design)
    exclusion, exclusion_record = block1_exclusion(design)
    deadline = time.monotonic() + a.seconds
    contact = os.environ.get('WIKIMEDIA_CONTACT', '').strip()
    require(contact != '', 'WIKIMEDIA_CONTACT is required (Wikimedia User-Agent policy); it is used in memory only')
    ua = d1['pageviews']['user_agent'] if not contact else d1['pageviews']['user_agent'][:-1] + '; ' + contact + ') python-urllib'
    client = Client2(ua, d1['pageviews']['max_requests_per_second'])
    aborts_path, orphans_path = RAW2 / 'fetch_aborts.json', RAW2 / 'orphans_moved.json'
    aborts, orphans = read_json(aborts_path, {}), read_json(orphans_path, [])
    log, passing, skipped = [], 0, []
    for k in range(START, len(pairs)):
        pr = pairs[k]
        if passing == 512: break
        if excluded(pr, exclusion):
            skipped.append(dict(order=k, en=pr['en'], de=pr['de'], reason='page_in_block1_exclusion_set')); continue
        n_orphans = len(orphans)
        heal_orphans(pr, orphans)
        if len(orphans) != n_orphans: write_json(orphans_path, orphans)
        cached = pv_path2('en.wikipedia', pr['en']).exists() and pv_path2('de.wikipedia', pr['de']).exists()
        if not cached and aborts.get(str(k), {}).get('count', 0) >= ABORT_LIMIT:
            log.append(dict(order=k, en=pr['en'], de=pr['de'], passed=False, reasons=['fetch_failed'])); continue
        if time.monotonic() > deadline and not cached:
            print(json.dumps(dict(status='paused', candidates_considered=k - START, screened=len(log), passing=passing,
                                  skipped=len(skipped), requests=client.requests, retries=client.retries))); return
        try:
            se, xe, pe = series2(client, 'en.wikipedia', pr['en']); sd, xd, pd_ = series2(client, 'de.wikipedia', pr['de'])
        except Exception as exc:
            entry = aborts.setdefault(str(k), dict(count=0, events=[]))
            entry['count'] += 1
            entry['events'].append(dict(utc=datetime.now(timezone.utc).isoformat(), error=(type(exc).__name__ + ': ' + str(exc))[:300]))
            write_json(aborts_path, aborts)
            raise
        reasons = (['en:http' + str(se)] if se != 200 else []) + (['de:http' + str(sd)] if sd != 200 else [])
        reasons += base.screen(d1, xe, pe, xd, pd_) if not reasons else []
        passing += not reasons
        log.append(dict(order=k, en=pr['en'], de=pr['de'], passed=not reasons, reasons=reasons))
    status = 'complete_512_passing' if passing == 512 else 'candidates_exhausted'
    summary = dict(status=status, screened=len(log), passing=passing, skipped=len(skipped), requests=client.requests, retries=client.retries)
    print(json.dumps(summary))
    if status == 'candidates_exhausted':
        write_json(RAW2 / 'candidates_exhausted_report.json', dict(summary, created_utc=datetime.now(timezone.utc).isoformat(),
                                                                    note='stop rule: fewer than 512 passing pairs; reported, no rule changed'))
    if a.finalize:
        require(status == 'complete_512_passing', 'Stop rule: fewer than 512 passing pairs; report instead of finalizing')
        require(not OUT.exists(), 'Never overwrite frozen acquisition output'); OUT.mkdir(parents=True)
        (OUT / 'screening_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1) + '\n')
        (OUT / 'skipped_block1_pages.json').write_text(json.dumps(skipped, ensure_ascii=False, indent=1) + '\n')
        files = {rel(p): dict(sha256=sha(p.read_bytes()), bytes=p.stat().st_size) for p in sorted(RAW2.rglob('*')) if p.is_file()}
        manifest = dict(status=status, created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=a.expected_design_sha256,
                        script_sha256=sha(Path(__file__).read_bytes()), block1_script_sha256=sha(Path(base.__file__).read_bytes()),
                        amendment_script_sha256=sha(Path(amend.__file__).read_bytes()), top_titles=n_titles, candidate_pairs=len(pairs),
                        continuation_start=START, screened=len(log), passing_pairs=passing, skipped_block1_pages=len(skipped),
                        exclusion_set=exclusion_record, fetch_failed=sum(1 for r in log if r['reasons'] == ['fetch_failed']),
                        orphans_moved=len(orphans), fetch_aborts=aborts,
                        screening_log_sha256=sha((OUT / 'screening_log.json').read_bytes()),
                        skipped_sha256=sha((OUT / 'skipped_block1_pages.json').read_bytes()), raw_files=len(files), raw_file_records=files,
                        data_used_for_screening_through=str(base.SCREEN_END), request_spacing_seconds=base.Client.INTERVAL,
                        retry_after_honored=True, sequential_requests=True, user_agent_contact_included=bool(contact),
                        model_execution=False, outcome_analysis=False)
        (OUT / 'acquisition_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')
        print('finalized', OUT)


if __name__ == '__main__':
    main()
