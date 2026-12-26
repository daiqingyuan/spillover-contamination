"""Classify missing-date locations from verified local responses, offline only."""
from collections import Counter
import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import requests

from boundary_screen import OUT, RAW, ROOT, describe_dates, response_semantics, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUT)
    parser.add_argument('--output', type=Path, default=ROOT / 'evidence/BOUNDARY_GAP_DIAGNOSTIC.json')
    args = parser.parse_args()
    snapshot = args.input.read_bytes()
    data = json.loads(snapshot)
    start = date.fromisoformat(data['config']['historical_start'])
    end = date.fromisoformat(data['config']['historical_end'])
    days = [(start + timedelta(days=i)).isoformat() for i in range((end-start).days+1)]
    result = []
    for row in data['rows']:
        if row.get('pageview_status') != 'retrieved':
            continue
        request = row['pageview_request']
        url = requests.Request('GET', request['url']).prepare().url
        key = hashlib.sha256(url.encode()).hexdigest()
        raw = (RAW / f'{key}.json').read_bytes()
        meta = json.loads((RAW / f'{key}.meta.json').read_text())
        digest = hashlib.sha256(raw).hexdigest()
        if digest != request['sha256'] or digest != meta['sha256'] or meta['status'] != 200:
            raise RuntimeError('Cached response differs from candidate provenance')
        payload = json.loads(raw)
        if response_semantics(payload, row):
            raise RuntimeError('Unexpected response semantics')
        check, values = describe_dates(payload['items'], start, end)
        if check != row['historical_observation']:
            raise RuntimeError('Coverage summary differs from source response')
        observed = [i for i, day in enumerate(days) if day in values]
        if not observed:
            raise RuntimeError('Successful response has no valid observations')
        leading, trailing = observed[0], len(days)-1-observed[-1]
        internal = check['missing_days']-leading-trailing
        components = [name for name, n in [('leading', leading), ('internal', internal), ('trailing', trailing)] if n]
        longest = run = 0
        runs = 0
        for day in days:
            if day not in values:
                if run == 0:
                    runs += 1
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        result.append({
            'boundary': row['boundary'], 'side': row['side'], 'current_title': row['current_title'],
            'exact_title_membership': row['released_corpus_membership'],
            'missing_days': check['missing_days'], 'leading_missing_days': leading,
            'internal_missing_days': internal, 'trailing_missing_days': trailing,
            'gap_pattern': '+'.join(components) if components else 'complete',
            'missing_runs': runs, 'longest_missing_run_days': longest,
            'zero_observations_returned': check['zero_observations_returned'],
        })
    report = {
        'candidate_snapshot_sha256': hashlib.sha256(snapshot).hexdigest(),
        'offline_only': True, 'responses_revalidated': len(result),
        'gap_pattern_counts': dict(Counter(r['gap_pattern'] for r in result)),
        'pages_with_any_leading_gap': sum(r['leading_missing_days'] > 0 for r in result),
        'pages_with_any_internal_gap': sum(r['internal_missing_days'] > 0 for r in result),
        'pages_with_any_trailing_gap': sum(r['trailing_missing_days'] > 0 for r in result),
        'zero_observations_returned': sum(r['zero_observations_returned'] for r in result),
        'complete_pages_with_explicit_zero': [r['current_title'] for r in result if r['gap_pattern'] == 'complete' and r['zero_observations_returned']],
        'complete_strictly_positive_by_exact_membership': dict(Counter(r['exact_title_membership'] for r in result if r['gap_pattern'] == 'complete' and not r['zero_observations_returned'])),
        'limitations': ['Gap location does not identify zero traffic, a rename, missing source data, or original-dump eligibility.',
                        'HTTP 404 and pages not requested are not assigned a gap pattern.'],
        'rows': result,
    }
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ['rows', 'limitations']}))


if __name__ == '__main__':
    main()
