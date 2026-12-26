"""Acquire two independent hosts in a bounded history-to-pageviews pipeline.

The input must already be initialized by boundary_screen.py --stage candidates.
Only one thread requests en.wikipedia.org; only one requests wikimedia.org.
Both reuse Client's cache, spacing, finite retries, and Retry-After behavior.
Do not run this writer concurrently with any other writer of the same input.
"""
from __future__ import annotations

import argparse
import copy
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
import time
from urllib.parse import quote

from boundary_screen import (Client, MW, ROOT, classify_history, describe_dates,
                             features, response_semantics, write_json)
from summarize_boundary_expansion import verify_nesting

TERMINAL_VIEWS = {'retrieved', 'http_404_ambiguous', 'response_semantics_unresolved'}
NOT_REQUESTED = 'not_requested_without_old_visible_revision'
NO_MOVE_QUERY = 'not_queried_in_bounded_diagnostic'
IDENTITY_FIELDS = ('boundary', 'anchor', 'side', 'rank_from_boundary',
                   'expected_included_side', 'current_pageid', 'current_title',
                   'exact_api_title_key', 'released_corpus_membership', 'corpus_id',
                   'checkpoint_exposure_status', 'historical_title_identity',
                   'original_dump_eligibility')


def project_path(path):
    return path if path.is_absolute() else ROOT / path


def requires_move_probe(row):
    return row['released_corpus_membership'] == 'included' or row['rank_from_boundary'] < 3


def history_ready(row, config):
    if 'earliest_visible_revision_timestamp' not in row:
        return False
    if row.get('old_revision_screen') != classify_history(row, config):
        return False
    if row['old_revision_screen'] == 'supported_before_start' and requires_move_probe(row):
        return 'current_title_move_log' in row
    return ('current_title_move_log' in row
            or row.get('current_title_move_log_status') == NO_MOVE_QUERY)


def validate_input(path, bundle):
    """Check fixed config, source identity, and every immutable parent field."""
    config = bundle['config']
    width = config['pages_per_side']
    if width not in [20, 40, 80]:
        raise RuntimeError('Input is not one of the fixed 20/40/80 candidate plans')
    config_name = 'boundary_screen_config.json' if width == 20 else f'boundary_screen_config_n{width}.json'
    raw_config = (ROOT / 'protocol' / config_name).read_bytes()
    if hashlib.sha256(raw_config).hexdigest() != bundle['config_sha256'] or json.loads(raw_config) != config:
        raise RuntimeError('Input configuration differs from its pinned file')
    raw_members = (ROOT / 'data/manifests/wiki_public_membership.csv').read_bytes()
    audit = json.loads((ROOT / 'evidence/WIKI_MANIFEST_AUDIT.json').read_text())
    source = {'revision': audit['source_revision'],
              'membership_csv_sha256': hashlib.sha256(raw_members).hexdigest()}
    if source['membership_csv_sha256'] != audit['csv_sha256'] or bundle.get('public_corpus_source') != source:
        raise RuntimeError('Public source identity differs from the pinned audit')
    rows = bundle['rows']
    if len(rows) != 2*len(config['boundaries'])*width or len({r['current_pageid'] for r in rows}) != len(rows):
        raise RuntimeError('Initialized candidate snapshot is incomplete or has duplicate page IDs')
    for boundary in config['boundaries']:
        for side in ['lower', 'upper']:
            group = [r for r in rows if r['boundary'] == boundary['id'] and r['side'] == side]
            if sorted(r['rank_from_boundary'] for r in group) != list(range(width)):
                raise RuntimeError('Initialized candidate ranks are not contiguous')
            if any(r['expected_included_side'] != (side == boundary['included_side']) for r in group):
                raise RuntimeError('Direction labels differ from fixed configuration')
    verify_nesting(bundle, path)
    protected = {}
    if bundle.get('parent_snapshot'):
        parent_path = project_path(Path(bundle['parent_snapshot']['path']))
        parent = json.loads(parent_path.read_text())
        old = {(r['boundary'], r['side'], r['rank_from_boundary']): r for r in parent['rows']}
        for index, row in enumerate(rows):
            key = (row['boundary'], row['side'], row['rank_from_boundary'])
            if key in old:
                protected[index] = copy.deepcopy(old[key])
    return protected


def run_pipeline(bundle, output_path, *, client_factory=Client,
                 history_log=None, views_log=None, history_start_delay=0,
                 protected_parent_rows=None):
    """Run acquisition on a validated bundle; injectable clients support offline tests."""
    if not math.isfinite(history_start_delay) or history_start_delay < 0:
        raise ValueError('History start delay must be a finite nonnegative duration')
    if history_log is not None and views_log is not None and Path(history_log).resolve() == Path(views_log).resolve():
        raise ValueError('History and views must use different request logs')
    lock, stop = Lock(), Event()
    queue, errors = Queue(), Queue()
    sentinel = object()
    config = copy.deepcopy(bundle['config'])
    top_level = copy.deepcopy({key: value for key, value in bundle.items() if key != 'rows'})
    identities = [{key: copy.deepcopy(row.get(key)) for key in IDENTITY_FIELDS} for row in bundle['rows']]
    protected_parent_rows = copy.deepcopy(protected_parent_rows or {})
    history_deadline = time.monotonic()+history_start_delay

    def snapshot(index):
        with lock:
            return copy.deepcopy(bundle['rows'][index])

    def update(index, patch):
        # History and views never replace a whole copied row. A worker's patch
        # cannot erase another row's concurrently completed work.
        with lock:
            current = bundle['rows'][index]
            if any(key in patch and patch[key] != value for key, value in identities[index].items()):
                raise RuntimeError('Acquisition attempted to mutate a fixed identity field')
            parent = protected_parent_rows.get(index, {})
            if any(key in patch and patch[key] != value for key, value in parent.items()):
                raise RuntimeError('Acquisition attempted to mutate a parent snapshot field')
            changed = {key: copy.deepcopy(value) for key, value in patch.items()
                       if key not in current or current[key] != value}
            if changed:
                current.update(changed)
                write_json(output_path, bundle)

    def history_get(client, params):
        # Existing completed-history rows may enter the views queue immediately;
        # only a history-host request waits for a prior process's cooldown.
        remaining = history_deadline-time.monotonic()
        if remaining > 0 and stop.wait(remaining):
            return None
        if stop.is_set():
            return None
        return client.get(MW, params)

    def history_worker():
        try:
            client = client_factory(log_path=history_log)
            for index in range(len(bundle['rows'])):
                if stop.is_set():
                    break
                row = snapshot(index)
                if history_ready(row, config):
                    queue.put(index)
                    continue
                if 'earliest_visible_revision_timestamp' not in row:
                    params = {'action': 'query', 'pageids': str(row['current_pageid']),
                              'prop': 'info|revisions|pageprops', 'rvlimit': 1, 'rvdir': 'newer',
                              'rvprop': 'timestamp|ids', 'ppprop': 'disambiguation|wikibase_item',
                              'format': 'json', 'formatversion': 2}
                    response = history_get(client, params)
                    if response is None:
                        break
                    data, _ = response
                    pages = data.get('query', {}).get('pages', [])
                    page = pages[0] if len(pages) == 1 else {}
                    revisions = page.get('revisions', [])
                    patch = {
                        'earliest_visible_revision_timestamp': revisions[0].get('timestamp') if revisions else None,
                        'earliest_visible_revision_id': revisions[0].get('revid') if revisions else None,
                        'current_title_confirmed': page.get('title') == row['current_title'],
                        'current_redirect': bool(page.get('redirect', False)),
                        'current_missing': bool(page.get('missing', False)),
                        'wikidata_item': page.get('pageprops', {}).get('wikibase_item'),
                        'is_disambiguation': 'disambiguation' in page.get('pageprops', {}),
                    }
                    patch['old_revision_screen'] = classify_history({**row, **patch}, config)
                    update(index, patch)
                    row = snapshot(index)
                    print(json.dumps({'history': row['current_title'], 'screen': row['old_revision_screen']}, ensure_ascii=False), flush=True)
                else:
                    expected_screen = classify_history(row, config)
                    if row.get('old_revision_screen') != expected_screen:
                        update(index, {'old_revision_screen': expected_screen})
                        row = snapshot(index)
                if (row['old_revision_screen'] == 'supported_before_start'
                        and requires_move_probe(row) and 'current_title_move_log' not in row):
                    params = {'action': 'query', 'list': 'logevents', 'letype': 'move',
                              'letitle': row['current_title'], 'leprop': 'ids|title|timestamp|details',
                              'lelimit': 10, 'format': 'json', 'formatversion': 2}
                    response = history_get(client, params)
                    if response is None:
                        break
                    data, _ = response
                    update(index, {'current_title_move_log': {
                        'events': data.get('query', {}).get('logevents', []),
                        'more_available': bool(data.get('continue')),
                        'scope': 'current-title filter only; absence does not rule out incoming or suppressed moves'}})
                elif 'current_title_move_log' not in row:
                    update(index, {'current_title_move_log_status': NO_MOVE_QUERY})
                if not stop.is_set():
                    queue.put(index)
        except Exception as error:
            errors.put(('history', error))
            stop.set()
        finally:
            # Unbounded queue + sentinel avoids blocking if the consumer failed.
            queue.put(sentinel)

    def views_worker():
        try:
            client = client_factory(log_path=views_log)
            while not stop.is_set():
                try:
                    index = queue.get(timeout=.2)
                except Empty:
                    continue
                if index is sentinel:
                    break
                row = snapshot(index)
                if not history_ready(row, config):
                    raise RuntimeError('Views received a row before history processing completed')
                if row['old_revision_screen'] != 'supported_before_start':
                    update(index, {'pageview_status': NOT_REQUESTED})
                    continue
                if row.get('pageview_status') in TERMINAL_VIEWS:
                    continue
                s, e = config['historical_start'].replace('-', ''), config['historical_end'].replace('-', '')
                url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                       f"all-access/user/{quote(row['exact_api_title_key'], safe='')}/daily/{s}00/{e}00")
                data, meta = client.get(url, acceptable=(200, 404))
                patch = {'pageview_request': {'url': url, 'sha256': meta['sha256'], 'http_status': meta['status']}}
                if meta['status'] == 404:
                    patch['pageview_status'] = 'http_404_ambiguous'
                else:
                    problems = response_semantics(data, row)
                    if problems:
                        patch.update(pageview_status='response_semantics_unresolved', response_errors=problems)
                    else:
                        observation, values = describe_dates(data['items'], date.fromisoformat(config['historical_start']), date.fromisoformat(config['historical_end']))
                        patch.update(pageview_status='retrieved', historical_observation=observation,
                                     design_features=features(values, config))
                update(index, patch)
                print(json.dumps({'views': row['current_title'], 'status': patch['pageview_status'],
                                  'missing_days': patch.get('historical_observation', {}).get('missing_days')}, ensure_ascii=False), flush=True)
        except Exception as error:
            errors.put(('views', error))
            stop.set()

    threads = [Thread(target=history_worker, name='boundary-history'),
               Thread(target=views_worker, name='boundary-views')]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            thread.join()
    except BaseException:
        stop.set()
        for thread in threads:
            thread.join()
        raise
    failures = []
    while not errors.empty():
        failures.append(errors.get())
    if failures:
        print(json.dumps({'pipeline_status': 'failed', 'errors': [
            {'worker': worker, 'type': type(error).__name__, 'message': str(error)}
            for worker, error in failures]}, ensure_ascii=False), flush=True)
        worker, error = failures[0]
        raise RuntimeError(f'Boundary pipeline {worker} worker failed; partial progress remains saved') from error
    with lock:
        for index, row in enumerate(bundle['rows']):
            if not history_ready(row, config):
                raise RuntimeError(f'History work remains unfinished for row {index}')
            if row['old_revision_screen'] == 'supported_before_start':
                if row.get('pageview_status') not in TERMINAL_VIEWS:
                    raise RuntimeError(f'Pageview work remains unfinished for old row {index}')
            elif row.get('pageview_status') != NOT_REQUESTED:
                raise RuntimeError(f'Non-old row has an inconsistent acquisition status: {index}')
            if any(row.get(key) != value for key, value in identities[index].items()):
                raise RuntimeError('Fixed candidate identity changed during acquisition')
            if any(row.get(key) != value for key, value in protected_parent_rows.get(index, {}).items()):
                raise RuntimeError('A parent snapshot field changed during acquisition')
        if {key: value for key, value in bundle.items() if key != 'rows'} != top_level:
            raise RuntimeError('Acquisition changed fixed snapshot metadata')
        result = {'pipeline_status': 'completed', 'candidates': len(bundle['rows']),
                  'old_visible_history': sum(r['old_revision_screen'] == 'supported_before_start' for r in bundle['rows']),
                  'views_retrieved': sum(r.get('pageview_status') == 'retrieved' for r in bundle['rows']),
                  'views_404_ambiguous': sum(r.get('pageview_status') == 'http_404_ambiguous' for r in bundle['rows']),
                  'response_semantics_unresolved': sum(r.get('pageview_status') == 'response_semantics_unresolved' for r in bundle['rows'])}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--history-start-delay', type=float, default=0)
    parser.add_argument('--history-log', type=Path)
    parser.add_argument('--views-log', type=Path)
    args = parser.parse_args()
    path = project_path(args.input)
    bundle = json.loads(path.read_bytes())
    protected = validate_input(path, bundle)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    prefix = f'PIPELINE_{path.stem}_{stamp}'
    history_log = project_path(args.history_log) if args.history_log else ROOT / 'evidence' / f'{prefix}_history.json'
    views_log = project_path(args.views_log) if args.views_log else ROOT / 'evidence' / f'{prefix}_views.json'
    print(json.dumps({'input': str(path), 'history_log': str(history_log), 'views_log': str(views_log),
                      'history_start_delay_seconds': args.history_start_delay,
                      'parent_rows_protected': len(protected)}, ensure_ascii=False), flush=True)
    run_pipeline(bundle, path, history_log=history_log, views_log=views_log,
                 history_start_delay=args.history_start_delay, protected_parent_rows=protected)


if __name__ == '__main__':
    main()
