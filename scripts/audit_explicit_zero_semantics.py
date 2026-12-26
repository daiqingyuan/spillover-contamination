"""Check all-agent counts at every explicit-zero date in the initial complete panel."""
import hashlib
import json
from pathlib import Path

import requests

from boundary_screen import Client, ROOT, RAW, write_json


def main():
    source = ROOT / 'data/manifests/boundary_candidates.json'
    original = source.read_bytes()
    selected = [r for r in json.loads(original)['rows']
                if r.get('historical_observation', {}).get('complete_observed_api_series')
                and r['historical_observation']['zero_observations_returned'] > 0]
    plan = {'selection': 'All initial n20 complete API pages with explicit user zero; all such dates, no subsampling',
            'candidate_sha256': hashlib.sha256(original).hexdigest(),
            'selected_titles': [r['current_title'] for r in selected]}
    plan_path = ROOT / 'data/manifests/explicit_zero_check_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError('Original diagnostic selection changed')
    write_json(plan_path, plan)
    client = Client(log_path=ROOT / 'evidence/EXPLICIT_ZERO_REQUEST_LOG.json')
    results = []
    for row in selected:
        request = row['pageview_request']
        url = requests.Request('GET', request['url']).prepare().url
        raw = (RAW / (hashlib.sha256(url.encode()).hexdigest()+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != request['sha256']:
            raise RuntimeError('User response no longer matches snapshot')
        user = json.loads(raw)
        zero_dates = [i['timestamp'] for i in user['items'] if i['views'] == 0]
        if len(zero_dates) != row['historical_observation']['zero_observations_returned']:
            raise RuntimeError('Explicit zero count changed')
        all_url = url.replace('/all-access/user/', '/all-access/all-agents/')
        if all_url == url:
            raise RuntimeError('Unexpected endpoint')
        other, meta = client.get(all_url)
        by_day = {}
        for item in other['items']:
            if item['agent'] != 'all-agents' or item['access'] != 'all-access' or item['project'] != 'en.wikipedia' or item['granularity'] != 'daily' or item['article'] != row['exact_api_title_key']:
                raise RuntimeError('Unexpected all-agent response')
            if item['timestamp'] in by_day:
                raise RuntimeError('Duplicate date')
            by_day[item['timestamp']] = item['views']
        comparisons = [{'timestamp': day, 'user_views': 0, 'all_agent_views': by_day.get(day),
                        'positive_all_agent_record': by_day.get(day, 0) > 0} for day in zero_dates]
        results.append({'current_title': row['current_title'], 'user_response_sha256': request['sha256'],
                        'all_agent_request': meta, 'comparisons': comparisons})
        print(json.dumps({'title': row['current_title'], 'zero_dates': len(comparisons),
                          'all_agent_positive': sum(r['positive_all_agent_record'] for r in comparisons)}), flush=True)
    report = {**plan, 'rows': results, 'user_zero_days': sum(len(r['comparisons']) for r in results),
              'all_agent_positive_on_user_zero_days': sum(c['positive_all_agent_record'] for r in results for c in r['comparisons']),
              'interpretation': 'Other traffic coexists with explicit user zero in these cases; this does not reconstruct Chronos preprocessing or determine why API dates are absent.'}
    write_json(ROOT / 'evidence/EXPLICIT_ZERO_SEMANTICS.json', report)


if __name__ == '__main__':
    main()
