"""Metadata-only probe: daily-mean discharge series (00060/00003) — begin/end dates, no values."""
import json, sys, time, urllib.request, urllib.parse
BASE = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/time-series-metadata/items'
params = dict(f='json', parameter_code='00060', statistic_id='00003', limit=10000,
              properties='monitoring_location_id,begin,end,primary,computation_identifier,computation_period_identifier,sublocation_identifier')
url = BASE + '?' + urllib.parse.urlencode(params)
rows, n = [], 0
while url:
    req = urllib.request.Request(url, headers={'User-Agent': 'PretrainingExposureAudit/0.1 (academic research client)'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r: d = json.load(r); break
        except Exception as e:
            print('retry', attempt, str(e)[:120], flush=True); time.sleep(10 * (attempt + 1))
    else: sys.exit('failed')
    for f in d['features']:
        p = f['properties']; rows.append(p)
    n += 1; print('page', n, len(rows), flush=True)
    url = next((l['href'] for l in d.get('links', []) if l.get('rel') == 'next'), None)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else 'usgs_tsmeta_00060_00003.json', 'w'))
print('done', len(rows))
