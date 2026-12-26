"""Metadata-only feasibility counts for the new domains (no time-series values).
Inputs (fetched 2026-11-07): usgs_tsmeta_00060_00003.json, usgs_stream_sites.json,
ghcnd-inventory.txt, ghcnd-stations.txt."""
import collections, hashlib, json
import numpy as np

def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def mutual_nn(lat, lon, groups=None, block=1500):
    lat, lon = np.radians(lat), np.radians(lon)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    n = len(lat); nn = np.empty(n, int); nd = np.empty(n)
    g = np.array(groups) if groups is not None else None
    for i in range(0, n, block):
        d = 2 * np.arcsin(np.clip(np.linalg.norm(xyz[i:i + block, None, :] - xyz[None, :, :], axis=2) / 2, 0, 1)) * 6371.0
        for k in range(d.shape[0]):
            d[k, i + k] = np.inf
            if g is not None: d[k, g != g[i + k]] = np.inf
        nn[i:i + block] = d.argmin(1); nd[i:i + block] = d.min(1)
    return [(i, int(nn[i]), float(nd[i])) for i in range(n) if nn[nn[i]] == i and i < nn[i] and np.isfinite(nd[i])]

out = {}
ts = json.load(open('usgs_tsmeta_00060_00003.json'))
ok = {r['monitoring_location_id'] for r in ts if r.get('begin') and r.get('end') and r['begin'][:10] <= '2023-12-31'
      and r['end'][:10] >= '2026-04-30' and r.get('primary') == 'Primary' and r.get('sublocation_identifier') is None}
sites = {s['id']: s for s in json.load(open('usgs_stream_sites.json'))}
cand = sorted(i for i in ok if i in sites and sites[i]['lat'] is not None and sites[i].get('hydrologic_unit_code'))
pairs = mutual_nn([sites[s]['lat'] for s in cand], [sites[s]['lon'] for s in cand], [sites[s]['hydrologic_unit_code'][:8] for s in cand])
paired = {cand[i] for p in pairs if p[2] <= 50 for i in p[:2]}
out['usgs'] = dict(series_00060_00003=len(ts), sites_primary_covering_2024_01_01_to_2026_04_30=len(ok),
                   stream_sites_with_coords_and_huc=len(cand),
                   mutual_nn_same_huc8_pairs={str(D): sum(1 for p in pairs if p[2] <= D) for D in (25, 50, 100)},
                   unpaired_candidate_sites_for_reserve_at_50km=len(cand) - len(paired),
                   inputs_sha256=dict(tsmeta=sha('usgs_tsmeta_00060_00003.json'), sites=sha('usgs_stream_sites.json')))
inv = collections.defaultdict(dict)
for line in open('ghcnd-inventory.txt'):
    inv[line[0:11]][line[31:35]] = (int(line[36:40]), int(line[41:45]))
st = {line[0:11]: (float(line[12:20]), float(line[21:30])) for line in open('ghcnd-stations.txt')}
gc = sorted(s for s, e in inv.items() if 'TMAX' in e and e['TMAX'][0] <= 2023 and e['TMAX'][1] >= 2026 and s in st)
gp = mutual_nn([st[s][0] for s in gc], [st[s][1] for s in gc], block=2000)
gpaired = {gc[i] for p in gp if p[2] <= 50 for i in p[:2]}
out['ghcn'] = dict(tmax_stations_first_le_2023_last_ge_2026=len(gc),
                   mutual_nn_pairs={str(D): sum(1 for p in gp if p[2] <= D) for D in (25, 50, 100)},
                   unpaired_candidate_stations_for_reserve_at_50km=len(gc) - len(gpaired),
                   country_top10=collections.Counter(s[:2] for s in gc).most_common(10),
                   inputs_sha256=dict(inventory=sha('ghcnd-inventory.txt'), stations=sha('ghcnd-stations.txt')))
out['fetched_utc'] = '2026-11-07'
out['note'] = 'metadata only; no daily values were requested for 2021-2026'
json.dump(out, open('TPAMI_DOMAIN_METADATA_COUNTS_v01.json', 'w'), indent=1)
print(json.dumps({k: (v if k in ('fetched_utc', 'note') else {kk: vv for kk, vv in v.items() if kk != 'inputs_sha256'}) for k, v in out.items()}, indent=1))
