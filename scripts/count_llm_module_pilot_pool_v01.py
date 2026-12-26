"""Count of the pilot pool of the language-model module; metadata only.

Estimates, from a random sample, how many German Wikipedia articles created in the second half of 2025 have an English
version that was also created in the second half of 2025. These pairs are the candidate pool of the pilot (G1 of
protocol/NMI_UPGRADE_PLAN_v01.md): they are older than the 2026 pairs kept for the formal run and newer than the
release of every candidate model. The phases (creation log, sample, German metadata, English metadata) are those of
scripts/count_llm_module_feasibility_v01.py, used unchanged with the window below; the summary additionally requires
the first English revision to lie inside the window. No article text is requested or stored. The contact for the
User-Agent is read from WIKIMEDIA_CONTACT at run time and is written nowhere. Working files live in --state (outside
the project); the result is written once.
Usage: WIKIMEDIA_CONTACT=... python3 scripts/count_llm_module_pilot_pool_v01.py --state DIR [--seconds 120] [--finalize OUT_DIR]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, json, os, sys, time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_llm_module_feasibility_v01 as C

START, END = '2025-07-01T00:00:00Z', '2025-12-31T23:59:59Z'
SEED = 20261111
THRESHOLDS = C.THRESHOLDS
PAIRS_PER_WORLD = 32          # evaluation pairs of one world; the reserve pairs of a world are as many


def configure():
    """The phases of the feasibility count read these module constants."""
    C.START, C.SEED = START, SEED


def load_state(folder):
    p = folder / 'state.json'
    if p.exists():
        state = json.loads(p.read_text())
        C.require(state['count_time'] == END, 'The state folder belongs to another count')
        return state
    return dict(count_time=END, phase='log', log_continue=None, requests={})


def summarize(folder, state):
    sample = json.loads((folder / 'sample.json').read_text())
    de = {row['pageid']: row for row in C.read_jsonl(folder / 'de.jsonl')}
    en = {row['asked']: row for row in C.read_jsonl(folder / 'en.jsonl')}
    N, n = state['log_records'], len(sample)
    rows = []
    for logid, pageid, created in sample:
        d = de.get(pageid) if pageid > 0 else None
        e = en.get(d['en_title']) if d and d['en_title'] else None
        article = bool(d and not d['missing'] and d['ns'] == 0 and not d['redirect'] and not d['disambiguation'])
        english = bool(article and e and not e['missing'] and e['ns'] == 0 and not e['disambiguation'])
        first = e['first_revision'] if english else None
        rows.append(dict(logid=logid, pageid=pageid, created=created, de_article=article, de_length=d['length'] if d else None,
                         has_en_link=bool(d and d['en_title']), en_article=english, en_length=e['length'] if e else None, en_first_revision=first,
                         en_created_in_window=bool(first is not None and START <= first <= END),
                         en_created_before_window=bool(first is not None and first < START),
                         en_created_after_window=bool(first is not None and first > END)))
    flow = dict(sampled=n, german_article=sum(r['de_article'] for r in rows), with_english_link=sum(r['de_article'] and r['has_en_link'] for r in rows),
                english_article=sum(r['en_article'] for r in rows), english_created_before_window=sum(r['en_created_before_window'] for r in rows),
                english_created_in_window=sum(r['en_created_in_window'] for r in rows), english_created_after_window=sum(r['en_created_after_window'] for r in rows))

    def estimate(k):
        low, high = C.wilson(k, n)
        return dict(sample_count=k, estimated_total=N * k / n, interval_95=[N * low, N * high])
    counts = {}
    for th in THRESHOLDS:
        pairs = sum(r['en_created_in_window'] and r['de_length'] >= th and r['en_length'] >= th for r in rows)
        only = sum(r['de_article'] and not r['has_en_link'] and r['de_length'] >= th for r in rows)
        est = estimate(pairs)
        counts[str(th)] = dict(pairs_both_created_in_window=est, german_only_articles=estimate(only),
                               pilot_worlds_supported_at_interval_lower=int(est['interval_95'][0] // (2 * PAIRS_PER_WORLD)))
    result = dict(
        record_id='llm_module_pilot_pool_count_v01', created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='size of the candidate pool of the pilot of the language-model module (pairs created in the second half of 2025); metadata only',
        population=dict(wiki='de.wikipedia.org', log='create', namespace=0, start=START, end=END, records=N, first_record=state['first_record'],
                        last_record=state['last_record'], records_sha256=state['log_sha256'],
                        note='creation-log records of the main namespace; pages moved into the main namespace from a draft are not in this log'),
        sample=dict(size=n, seed=SEED, generator='numpy.random.default_rng(SEED).choice over the records sorted by log id, without replacement'),
        english_side='langlinks of the German page (lllang=en); redirects followed; created in the window = first revision from START to END',
        eligibility=('German page exists in the main namespace and is neither a redirect nor a disambiguation page; English page likewise, first '
                     'revision inside the window; both current lengths in bytes at or above the threshold'),
        sample_flow=flow, by_length_threshold=counts, interval='Wilson score interval for the sample proportion, times the number of records',
        pairs_per_pilot_world=dict(evaluation=PAIRS_PER_WORLD, reserve=PAIRS_PER_WORLD),
        requests=state['requests'], contact_supplied=True, article_text_requested=False, environment=dict(numpy=np.__version__),
        phases_from=dict(path='scripts/count_llm_module_feasibility_v01.py', sha256=hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()))
    return result, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=120.0)
    ap.add_argument('--finalize', type=Path)
    a = ap.parse_args(argv)
    configure()
    a.state.mkdir(parents=True, exist_ok=True)
    state = load_state(a.state)
    deadline = time.monotonic() + a.seconds
    client = C.Client(os.environ.get('WIKIMEDIA_CONTACT', '').strip())
    while state['phase'] != 'final' and time.monotonic() < deadline:
        phase = state['phase']
        if phase == 'log':
            C.phase_log(client, a.state, state, deadline)
        elif phase == 'sample':
            C.phase_sample(a.state, state)
        elif phase == 'de':
            C.phase_de(client, a.state, state, deadline)
        elif phase == 'en':
            C.phase_en(client, a.state, state, deadline)
        state['requests'][phase] = state['requests'].get(phase, 0) + client.requests
        state['requests']['retries'] = state['requests'].get('retries', 0) + client.retries
        client.requests = client.retries = 0
        C.save_state(a.state, state)
    progress = dict(phase=state['phase'], window=[START, END], requests=state['requests'],
                    log_lines=sum(1 for _ in open(a.state / 'log.csv')) if (a.state / 'log.csv').exists() else 0,
                    de_done=len(C.read_jsonl(a.state / 'de.jsonl')), en_done=len(C.read_jsonl(a.state / 'en.jsonl')))
    if state['phase'] == 'final' and a.finalize is not None:
        result, rows = summarize(a.state, state)
        out = a.finalize
        C.require(not (out / 'pilot_pool_count_v01.json').exists(), 'The count was already written')
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'pilot_pool_count_v01_sample.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            wr.writeheader(); wr.writerows(rows)
        result['sample_file'] = dict(path='pilot_pool_count_v01_sample.csv', sha256=hashlib.sha256((out / 'pilot_pool_count_v01_sample.csv').read_bytes()).hexdigest(),
                                     note='page ids and metadata only; no titles, no text')
        (out / 'pilot_pool_count_v01.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n')
        progress.update(by_length_threshold=result['by_length_threshold'], sample_flow=result['sample_flow'])
    print(json.dumps(progress, indent=1))


if __name__ == '__main__':
    main()
