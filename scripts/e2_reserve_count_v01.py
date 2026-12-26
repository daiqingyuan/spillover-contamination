"""Feasibility count for the same-date control in every station world (E2; design draft protocol/STATION_SAME_DATE_DESIGN_DRAFT_v01.md,
not frozen). Not evidence: no world is written and no model is run.

Per non-bridge world kept in the second attempt: how many of its 64 main reserves pass the bridge rules of the frozen builder
(prepare_station_worlds_v01.Reserves.passes_bridge: the screening rules on the same-date context and labels present in the
same-date label window), so that their own same-date window can fill the probe slot; and whether the slots that fail can be
filled under the rule decided on 2026-11-26 (option A): in the candidate order of the construction (Reserves.sequence), the next
reserve that passes the bridge rules, lies 100 km or more from every unit of the world (the frozen far_enough) and is a main
reserve of no constructed world; a replacement serves one slot of one world; the worlds take replacements in turn, as the frozen
assignment of main reserves does. No request is sent: USGS values come from the request cache of the acquisition, GHCN values
from the static files; a candidate whose values are not in the cache is counted as not evaluable and passed over.
The worlds are rebuilt by the construction of the second attempt (scripts/prepare_station_worlds_v02.construct, which calls the
frozen functions) and must equal the formal build: the main reserves of every kept world as in its world_metadata.json.
Usage: python3 scripts/e2_reserve_count_v01.py --domain {usgs,ghcn}
Output: evidence/station_same_date_v01/feasibility/reserve_count_<domain>_v01.json (written once per domain).
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_station_worlds_v02 as V2
import station_second_attempt_v01 as SA

P, C, U = V2.P, V2.C, V2.U
OUT = ROOT / 'evidence/station_same_date_v01/feasibility'
require = P.require


def client_for(spec):
    if spec['values'] == 'static files':
        import ghcn_static_source_v01 as S
        return S.StaticClient(S.StaticValues(ROOT / spec['index']), files=None, fetch_error=U.FetchError)
    return V2.cache_client(ROOT / spec['acquisition'] / 'raw')


def bridge_ok(res, s):
    try:
        return bool(res.passes_bridge(s))
    except V2.NetworkBlocked:
        return None


def nearest_km(res, s, units):
    st = res.stations[s]
    return min(C.haversine(st['lon'], st['lat'], u['lon'], u['lat']) for u in units)


def count(domain):
    spec = SA.SPEC[domain]
    t0 = time.monotonic()
    design_path = ROOT / spec['design']
    design = json.loads(design_path.read_text())
    built = V2.construct(design, spec['shift'], ROOT / spec['acquisition'], client_for(spec), domain)
    res, main, worlds = built['reserves'], built['main'], built['worlds']
    man = json.loads((ROOT / spec['worlds'] / 'manifest.json').read_text())
    require(built['W'] == man['worlds_constructed'], 'The rebuilt construction has another number of worlds')
    kept = []
    for key in man['world_keys']:
        meta = json.loads((ROOT / spec['worlds'] / key / 'world_metadata.json').read_text())
        w = int(key.split('_')[1]) - 1
        require(main[w] == meta['reserves'], 'The rebuilt main reserves differ from the formal build: ' + key)
        kept.append(w)
    st = res.stations
    units = [[dict(id=p['pair'][j], lon=st[p['pair'][j]]['lon'], lat=st[p['pair'][j]]['lat']) for p in wp for j in (0, 1)] for wp in worlds]
    bridge = set(man['bridge_worlds'])
    nonbridge = [w for w in kept if w not in bridge]
    used_main = {s for o in main for s in o}
    passes = {w: [bridge_ok(res, s) for s in main[w]] for w in nonbridge}
    need = {w: [i for i, ok in enumerate(passes[w]) if ok is not True] for w in nonbridge}
    checked, used, repl, ptr, seq = {}, set(), {w: {} for w in nonbridge}, {w: 0 for w in nonbridge}, res.sequence
    passed_over = dict(main_reserve=0, used=0, too_close=0, fails_bridge=0, not_evaluable=0)

    def eligible(w, s):
        if s in used_main:
            passed_over['main_reserve'] += 1; return False
        if s in used:
            passed_over['used'] += 1; return False
        if not P.far_enough(res, s, units[w]):
            passed_over['too_close'] += 1; return False
        if s not in checked:
            checked[s] = bridge_ok(res, s)
        if checked[s] is None:
            passed_over['not_evaluable'] += 1; return False
        if not checked[s]:
            passed_over['fails_bridge'] += 1; return False
        return True
    progress = True
    while progress:
        progress = False
        for w in nonbridge:
            if len(repl[w]) == len(need[w]):
                continue
            while ptr[w] < len(seq):
                s = seq[ptr[w]]
                ptr[w] += 1
                if eligible(w, s):
                    repl[w][need[w][len(repl[w])]] = s
                    used.add(s)
                    progress = True
                    break
    rows = []
    for w in nonbridge:
        own = [main[w][i] for i, ok in enumerate(passes[w]) if ok is True]
        rows.append(dict(world=f'world_{w + 1:02d}', main_reserves=64, pass_bridge=sum(ok is True for ok in passes[w]),
                         fail_bridge=sum(ok is False for ok in passes[w]), not_evaluable=sum(ok is None for ok in passes[w]),
                         replaced=len(repl[w]), unfilled=len(need[w]) - len(repl[w]),
                         replacements={str(i): s for i, s in sorted(repl[w].items())},
                         nearest_unit_km=dict(own=sorted(round(nearest_km(res, s, units[w]), 1) for s in own),
                                              replacements=sorted(round(nearest_km(res, s, units[w]), 1) for s in repl[w].values()))))
    evaluable = [s for s in seq if s in res.cache]
    out = dict(record_id=f'e2_reserve_count_{domain}_v01', created_utc=datetime.now(timezone.utc).isoformat(), domain=domain,
               note='feasibility count for the E2 design (not evidence): no world written, no model run, no request sent',
               design=dict(path=spec['design'], sha256=hashlib.sha256(design_path.read_bytes()).hexdigest()),
               worlds_manifest_sha256=hashlib.sha256((ROOT / spec['worlds'] / 'manifest.json').read_bytes()).hexdigest(),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), values=spec['values'],
               rebuilt_equals_formal_build=True, worlds_constructed=built['W'], kept_worlds=[f'world_{w + 1:02d}' for w in kept],
               bridge_worlds=[f'world_{w + 1:02d}' for w in sorted(bridge)], candidate_sequence=len(seq), candidates_with_cached_values=len(evaluable),
               bridge_label_window=list(res.bridge_label), bridge_context=list(res.bridge_rules['context']),
               totals=dict(slots=64 * len(nonbridge), pass_bridge=sum(r['pass_bridge'] for r in rows), fail_bridge=sum(r['fail_bridge'] for r in rows),
                           not_evaluable=sum(r['not_evaluable'] for r in rows), replaced=sum(r['replaced'] for r in rows),
                           unfilled=sum(r['unfilled'] for r in rows),
                           worlds_without_replacement=[r['world'] for r in rows if r['replaced'] == 0 and r['unfilled'] == 0]),
               candidates_passed_over=passed_over, worlds=rows, seconds=round(time.monotonic() - t0, 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    a = ap.parse_args(argv)
    path = OUT / f'reserve_count_{a.domain}_v01.json'
    require(not path.exists(), 'Exists: ' + str(path))
    out = count(a.domain)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(dict(domain=a.domain, totals=out['totals'], passed_over=out['candidates_passed_over'], seconds=out['seconds'],
                          per_world={r['world']: (r['pass_bridge'], r['fail_bridge'], r['replaced'], r['unfilled']) for r in out['worlds']}), indent=1))


if __name__ == '__main__':
    main()
