"""Block 1 data acquisition under amendment A (protocol/real_exposure_design_v01_amendment_a.json).

Candidate pool: de.wikipedia monthly top-1000 lists 2025-01..2026-04 -> en langlinks. Screening, stop rule and
all later steps are unchanged from the frozen design. Resumable; raw responses cached once (gzip); the Wikimedia
contact is read from WIKIMEDIA_CONTACT at run time and never written to project files. No model, no outcomes.
Usage: python3 acquire_real_exposure_v01a.py --expected-design-sha256 SHA --expected-amendment-sha256 SHA [--seconds 150] [--finalize]
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, os, time, urllib.parse
import numpy as np
import acquire_real_exposure_v01 as base

ROOT = base.ROOT
AMEND = ROOT / 'protocol/real_exposure_design_v01_amendment_a.json'
RAW, OUT = base.RAW, base.OUT
MONTHS = [(y, m) for y in (2025, 2026) for m in range(1, 13) if (y, m) <= (2026, 4)]
require, sha = base.require, base.sha
base.Client.INTERVAL['de.wikipedia.org'] = 1.0


def top_articles(client):
    names = set()
    for y, m in MONTHS:
        url = f'https://wikimedia.org/api/rest_v1/metrics/pageviews/top/de.wikipedia/all-access/{y}/{m:02d}/all-days'
        status, body = base.cached(RAW / 'top_de' / f'{y}-{m:02d}.json.gz', lambda: client.get(url))
        require(status == 200, f'Top list unavailable for {y}-{m:02d}')
        for a in json.loads(body)['items'][0]['articles']:
            names.add(a['article'].replace('_', ' '))
    return sorted(names)


def resolve_de(client, titles):
    pairs = []
    for b in range(0, len(titles), 50):
        batch = [t for t in titles[b:b + 50] if '|' not in t and t.strip()]
        q = urllib.parse.urlencode(dict(action='query', redirects=1, prop='langlinks|info', lllang='en', lllimit='max',
                                        format='json', titles='|'.join(batch)))
        status, body = base.cached(RAW / 'resolve_de' / f'batch_{b // 50:04d}.json.gz', lambda: client.get('https://de.wikipedia.org/w/api.php?' + q))
        require(status == 200, 'de title resolution failed')
        data = json.loads(body); require('continue' not in data, 'Unexpected continuation')
        for p in data.get('query', {}).get('pages', {}).values():
            if p.get('ns') != 0 or 'missing' in p or 'invalid' in p: continue
            en = [l['*'] for l in p.get('langlinks', []) if l.get('lang') == 'en']
            if en: pairs.append((p['title'], en[0]))
    out, seen_de, seen_en = [], set(), set()
    for de, en in sorted(set(pairs)):
        if de in seen_de or en in seen_en: continue
        seen_de.add(de); seen_en.add(en); out.append(dict(de=de, en=en))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--expected-design-sha256', required=True); ap.add_argument('--expected-amendment-sha256', required=True)
    ap.add_argument('--seconds', type=float, default=150.0); ap.add_argument('--finalize', action='store_true'); a = ap.parse_args()
    require(sha(base.DESIGN.read_bytes()) == a.expected_design_sha256, 'Frozen design changed')
    require(sha(AMEND.read_bytes()) == a.expected_amendment_sha256, 'Amendment changed')
    design = json.loads(base.DESIGN.read_text()); amend = json.loads(AMEND.read_text())
    require(amend['amends_sha256'] == a.expected_design_sha256, 'Amendment does not bind this design')
    require(np.__version__ == design['numpy_version'], 'NumPy version differs')
    deadline = time.monotonic() + a.seconds
    contact = os.environ.get('WIKIMEDIA_CONTACT', '').strip()
    ua = design['pageviews']['user_agent'] if not contact else design['pageviews']['user_agent'][:-1] + '; ' + contact + ') python-urllib'
    client = base.Client(ua, design['pageviews']['max_requests_per_second'])
    titles = top_articles(client); cands = resolve_de(client, titles)
    order = np.random.default_rng(np.random.SeedSequence([design['master_seed'], 5])).permutation(len(cands))
    pairs = [cands[int(i)] for i in order]
    log, passing = [], 0
    for k, pr in enumerate(pairs):
        if passing == 512: break
        if time.monotonic() > deadline and not (base.pv_path('en.wikipedia', pr['en']).exists() and base.pv_path('de.wikipedia', pr['de']).exists()):
            print(json.dumps(dict(status='paused', top_titles=len(titles), candidate_pairs=len(pairs), pairs_screened=k, passing=passing,
                                  requests=client.requests, retries=client.retries))); return
        se, xe, pe = base.series(client, 'en.wikipedia', pr['en']); sd, xd, pd_ = base.series(client, 'de.wikipedia', pr['de'])
        reasons = (['en:http' + str(se)] if se != 200 else []) + (['de:http' + str(sd)] if sd != 200 else [])
        reasons += base.screen(design, xe, pe, xd, pd_) if not reasons else []
        passing += not reasons
        log.append(dict(order=k, en=pr['en'], de=pr['de'], passed=not reasons, reasons=reasons))
    status = 'complete_512_passing' if passing == 512 else 'candidates_exhausted'
    print(json.dumps(dict(status=status, top_titles=len(titles), candidate_pairs=len(pairs), pairs_screened=len(log), passing=passing,
                          requests=client.requests, retries=client.retries)))
    if a.finalize:
        require(status == 'complete_512_passing', 'Stop rule: fewer than 512 passing pairs; report instead of finalizing')
        require(not OUT.exists(), 'Never overwrite frozen acquisition output'); OUT.mkdir(parents=True)
        files = {str(p.relative_to(ROOT)): dict(sha256=sha(p.read_bytes()), bytes=p.stat().st_size) for p in sorted(RAW.rglob('*')) if p.is_file()}
        (OUT / 'screening_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1) + '\n')
        (OUT / 'candidate_pairs.json').write_text(json.dumps(pairs, ensure_ascii=False, indent=1) + '\n')
        manifest = dict(status=status, created_utc=datetime.now(timezone.utc).isoformat(), design_sha256=a.expected_design_sha256,
                        amendment_sha256=a.expected_amendment_sha256, script_sha256=sha(Path(__file__).read_bytes()),
                        base_script_sha256=sha(Path(base.__file__).read_bytes()), top_months=[f'{y}-{m:02d}' for y, m in MONTHS],
                        top_titles=len(titles), candidate_pairs=len(pairs), pairs_screened=len(log), passing_pairs=passing,
                        screening_log_sha256=sha((OUT / 'screening_log.json').read_bytes()),
                        candidate_pairs_sha256=sha((OUT / 'candidate_pairs.json').read_bytes()), raw_files=len(files), raw_file_records=files,
                        data_used_for_screening_through=str(base.SCREEN_END), request_spacing_seconds=base.Client.INTERVAL,
                        retry_after_honored=True, sequential_requests=True, user_agent_contact_included=bool(contact),
                        model_execution=False, outcome_analysis=False)
        (OUT / 'acquisition_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n')
        print('finalized', OUT)


if __name__ == '__main__':
    main()
