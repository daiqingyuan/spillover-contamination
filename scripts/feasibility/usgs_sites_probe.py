"""Metadata-only: stream monitoring locations (coordinates, HUC, drainage area). No values."""
import json, sys, time, urllib.request, urllib.parse
BASE = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/items'
params = dict(f='json', site_type_code='ST', limit=10000,
              properties='id,hydrologic_unit_code,drainage_area,state_name,site_type_code,agency_code')
url = BASE + '?' + urllib.parse.urlencode(params)
rows, n = [], 0
while url:
    req = urllib.request.Request(url, headers={'User-Agent': 'PretrainingExposureAudit/0.1 (academic research client)'})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=180) as r: d = json.load(r); break
        except Exception as e:
            print('retry', attempt, str(e)[:120], flush=True); time.sleep(15 * (attempt + 1))
    else: sys.exit('failed')
    for f in d['features']:
        p = f['properties']; g = f.get('geometry') or {}
        p['lon'], p['lat'] = (g.get('coordinates') or [None, None])[:2]; rows.append(p)
    n += 1; print('page', n, len(rows), flush=True)
    url = next((l['href'] for l in d.get('links', []) if l.get('rel') == 'next'), None)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else 'usgs_stream_sites.json', 'w'))
print('done', len(rows))
