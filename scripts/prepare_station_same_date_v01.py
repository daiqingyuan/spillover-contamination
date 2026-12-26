"""Inputs of the same-date control in every station world (E2): the policies C_sd, Z_sd and Q_sd of the non-bridge worlds of the
second attempt of the station domains. Design protocol/station_same_date_design_v01.json (draft until frozen).

For each domain the construction of the second attempt is rebuilt by scripts/prepare_station_worlds_v02.construct (the frozen
functions of scripts/prepare_station_worlds_v01.py). No request is sent: USGS values come from the request cache of the
acquisition (a request that is not cached stops the build), GHCN values from the static files, as in the formal build.
Same-date reserves of a non-bridge world (same_date_reserves), slot by slot: the main reserve of the slot when it passes the
bridge rules of the frozen builder (Reserves.passes_bridge: the screening rules on the same-date context, labels present in the
same-date label window); otherwise a replacement: in the candidate order of the construction (Reserves.sequence), the next reserve
that passes the main-reserve rules and the bridge rules (what the frozen assignment asks of a reserve of a bridge world), lies
100 km or more from every unit of the world (the frozen far_enough) and is not a main reserve of that world; a station serves at
most twice in all, main and replacement roles together and over every constructed world, as the frozen construction allows; a
replacement fills one slot; the worlds take replacements in turn, as the frozen assignment of main reserves does (decisions of
2026-11-26, design construction). A candidate that cannot be judged without a request stops the build.
Files of a world: the frozen world_blobs is called with the world treated as a bridge world and its same-date reserves in the
place of the bridge reserves (the constants BRIDGE_WORLDS of the two builders and built['bridge'] are set for that call only). It
builds the policies of the main grid of the world, C_sd (the control with its probe-slot block in the same-date window of the
same-date reserves), Z_sd and Q_sd (masks Z and Q of the world), their schedules, and runs the frozen Block-1 leak check on every
policy. Every file of the world that the formal build has (evaluation, target flags, policies of the main grid and their
schedules) must equal it: schedules byte for byte, .npz files array by array (names, types, shapes and bytes of every array; the
container bytes of an .npz depend on the Python and NumPy versions, which the manifest records together with whether the
containers were equal too). The masks of the main policies in assignments.npz must equal those of the formal build.
evaluation.npz and target_flags.npz are written as the bytes of the formal files.
A world whose same-date policies fail the leak check is judged as the second attempt judges a world (leak_findings of
scripts/prepare_station_worlds_v02.py: no planned exposure missing, at least one hit to record) and no policy of the main grid may
fail; it is left out of E2 and reported with its findings. The domain stops when fewer than 8 worlds, bridge worlds included,
keep the same-date control (the minimum of the second attempt). Any other failure stops the domain.
Written per domain (formal: data/domains_v02/<domain>/same_date_v01/; draft checks: any folder outside data/): per world
evaluation.npz and target_flags.npz (the formal files), assignments.npz (all masks, as the frozen function writes them), C_sd,
Z_sd, Q_sd (train.npz, schedule.json) and world_metadata.json (units, the same-date reserve of every slot with its role and its
distance to the nearest unit of the world, leak checks); and manifest.json.
Usage: python3 scripts/prepare_station_same_date_v01.py --domain {usgs,ghcn} --out DIR        draft check, outside data/
       python3 scripts/prepare_station_same_date_v01.py --domain {usgs,ghcn} --formal        once the design is frozen
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, collections, contextlib, hashlib, io, json, platform, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_station_worlds_v02 as V2
import station_second_attempt_v01 as SA

P, C, U, TP = V2.P, V2.C, V2.U, V2.TP
DESIGN = ROOT / 'protocol/station_same_date_design_v01.json'
DESIGN_SHA = '1fbe92534121f38e94a1a7695b0800b32e9705884556f4bb01a71b1f92443f41'   # frozen design (protocol/station_same_date_freeze_record_v01.json)
OUT = 'data/domains_v02/{domain}/same_date_v01'
SAME_DATE = ('C_sd', 'Z_sd', 'Q_sd')
MAX_USES = 2
require = P.require
sha = lambda b: hashlib.sha256(b).hexdigest()
file_sha = lambda p: sha(Path(p).read_bytes())


def npz_arrays(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_arrays(a, b):
    """Same names, and for every name the same type, shape and bytes."""
    return sorted(a) == sorted(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes() for k in a)


@contextlib.contextmanager
def every_world_a_bridge_world(built):
    """The frozen functions treat world w as a bridge world when w < BRIDGE_WORLDS and it has 64 bridge reserves; inside this
    block the constant of both builders is the number of constructed worlds."""
    saved = P.BRIDGE_WORLDS, V2.BRIDGE_WORLDS
    P.BRIDGE_WORLDS = V2.BRIDGE_WORLDS = built['W']
    try:
        yield
    finally:
        P.BRIDGE_WORLDS, V2.BRIDGE_WORLDS = saved


def client_for(spec):
    if spec['values'] == 'static files':
        import ghcn_static_source_v01 as S
        return S.StaticClient(S.StaticValues(ROOT / spec['index']), files=None, fetch_error=U.FetchError)
    return V2.cache_client(ROOT / spec['acquisition'] / 'raw')


def rebuild(domain):
    """The construction of the second attempt, rebuilt without requests; it must equal the formal build in the main reserves
    of every kept world (the files are compared in world_files)."""
    spec = SA.SPEC[domain]
    design = json.loads((ROOT / spec['design']).read_text())
    built = V2.construct(design, spec['shift'], ROOT / spec['acquisition'], client_for(spec), domain)
    wdir = ROOT / spec['worlds']
    man = json.loads((wdir / 'manifest.json').read_text())
    require(man['status'] == 'built' and man['mode'] == 'formal' and built['W'] == man['worlds_constructed'], 'Not the formal build of the second attempt')
    kept = [int(k.split('_')[1]) - 1 for k in man['world_keys']]
    for w in kept:
        meta = json.loads((wdir / f'world_{w + 1:02d}' / 'world_metadata.json').read_text())
        require(built['main'][w] == meta['reserves'], f'The rebuilt main reserves differ from the formal build: world_{w + 1:02d}')
    bridge = sorted(man['bridge_worlds'])
    require(bridge == [w for w in range(P.BRIDGE_WORLDS) if len(built['bridge'][w]) == 64], 'Bridge worlds differ from the formal build')
    return dict(spec=spec, built=built, manifest=man, kept=kept, bridge=bridge, nonbridge=[w for w in kept if w not in bridge])


def units_of(built):
    st = built['reserves'].stations
    return [[dict(id=p['pair'][j], lon=st[p['pair'][j]]['lon'], lat=st[p['pair'][j]]['lat']) for p in wp for j in (0, 1)] for wp in built['worlds']]


def nearest_km(built, s, units):
    st = built['reserves'].stations[s]
    return min(C.haversine(st['lon'], st['lat'], u['lon'], u['lat']) for u in units)


def same_date_reserves(built, nonbridge):
    """{world index: [64 dicts: slot, station, role, main_reserve]} by the rule of the design (module text)."""
    res, main = built['reserves'], built['main']
    units = units_of(built)
    bridge, reserve = {}, {}

    def bridge_ok(s):
        if s not in bridge:
            bridge[s] = bool(res.passes_bridge(s))
        return bridge[s]

    def reserve_ok(s):
        """What the frozen assignment asks of a reserve of a bridge world: the main-reserve rules and the bridge rules."""
        if s not in reserve:
            reserve[s] = bool(res.passes_main(s)) and bridge_ok(s)
        return reserve[s]
    uses = collections.Counter(s for w in range(built['W']) for s in main[w])
    out = {w: [dict(slot=i, station=s, role='main reserve', main_reserve=s) if bridge_ok(s) else None for i, s in enumerate(main[w])]
           for w in nonbridge}
    need = {w: [i for i, x in enumerate(out[w]) if x is None] for w in nonbridge}
    ptr, used, seq = {w: 0 for w in nonbridge}, set(), res.sequence
    filled = {w: 0 for w in nonbridge}

    def eligible(w, s):
        return s not in main[w] and s not in used and uses[s] < MAX_USES and P.far_enough(res, s, units[w]) and reserve_ok(s)
    progress = True
    while progress:
        progress = False
        for w in nonbridge:
            if filled[w] == len(need[w]):
                continue
            while ptr[w] < len(seq):
                s = seq[ptr[w]]
                ptr[w] += 1
                if eligible(w, s):
                    i = need[w][filled[w]]
                    out[w][i] = dict(slot=i, station=s, role='replacement', main_reserve=main[w][i])
                    used.add(s); uses[s] += 1; filled[w] += 1; progress = True
                    break
    short = {f'world_{w + 1:02d}': len(need[w]) - filled[w] for w in nonbridge if filled[w] < len(need[w])}
    require(not short, 'Slots without a same-date reserve: ' + json.dumps(short))
    for w in nonbridge:
        for x in out[w]:
            x['nearest_unit_km'] = round(nearest_km(built, x['station'], units[w]), 3)
    require(max(uses.values()) <= MAX_USES, 'A station serves more than twice')
    return out


def world_files(r, w, sd):
    """({relative path: bytes} of world w in E2, its metadata); (None, the findings of the leak check) when its same-date
    policies fail the frozen leak check."""
    built, man, spec = r['built'], r['manifest'], r['spec']
    key = f'world_{w + 1:02d}'
    bridge = list(built['bridge']) + [[] for _ in range(built['W'] - len(built['bridge']))]
    bridge[w] = [x['station'] for x in sd]
    as_bridge = dict(built, bridge=bridge)
    with every_world_a_bridge_world(built):
        try:
            blobs = P.world_blobs(as_bridge, w)
        except RuntimeError as e:
            if not str(e).startswith('Leak check failed'):
                raise
            found = V2.leak_findings(as_bridge, w)
            require(not found['incomplete_exposure'], f'A planned exposure is not complete ({key}): the domain stops for investigation')
            require(found['unexpected'] > 0, f'The leak check failed without a hit to record ({key})')
            require(set(found['policies']) <= set(SAME_DATE), f'The leak check fails in a policy of the main grid ({key})')
            return None, dict(found, replaced_slots=sum(x['role'] == 'replacement' for x in sd), same_date_reserves=sd)
    wdir = ROOT / spec['worlds']

    def formal(rel):
        data = (wdir / rel).read_bytes()
        require(man['files'].get(rel) == sha(data), 'A file of the formal build changed: ' + rel)
        return data
    own = SAME_DATE + ('world_metadata.json', 'assignments.npz')
    compared, containers_equal = 0, True
    for rel, data in blobs.items():
        if rel.split('/')[1] in own:
            continue
        require(rel in man['files'], 'A file that the formal build does not have: ' + rel)
        ref = formal(rel)
        if rel.endswith('.npz'):
            require(same_arrays(npz_arrays(data), npz_arrays(ref)), 'Arrays differ from the formal build: ' + rel)
            containers_equal = containers_equal and data == ref
        else:
            require(data == ref, 'A file differs from the formal build: ' + rel)
        compared += 1
    formal_names = [k for k in man['files'] if k.startswith(key + '/') and k.split('/')[1] not in ('world_metadata.json', 'assignments.npz')]
    require(sorted(formal_names) == sorted(k for k in blobs if k.split('/')[1] not in own), 'The rebuilt world has other files than the formal build: ' + key)
    z, f = npz_arrays(blobs[f'{key}/assignments.npz']), npz_arrays((wdir / key / 'assignments.npz').read_bytes())
    require(sorted(z) == sorted(list(f) + list(SAME_DATE)) and all(np.array_equal(z[k], f[k]) for k in f)
            and np.array_equal(z['C_sd'], f['C']) and np.array_equal(z['Z_sd'], f['Z']) and np.array_equal(z['Q_sd'], f['Q']),
            'Masks differ from the formal build: ' + key)
    frozen_meta = json.loads(blobs[f'{key}/world_metadata.json'])
    keep = {rel: data for rel, data in blobs.items() if rel.split('/')[1] in SAME_DATE + ('assignments.npz',)}
    for name in ('evaluation.npz', 'target_flags.npz'):
        if f'{key}/{name}' in man['files']:
            keep[f'{key}/{name}'] = formal(f'{key}/{name}')        # the formal files themselves
    units = units_of(built)[w]
    meta = dict(world=w + 1, world_key=key, local_index=w, master_seed=built['master'], training_seed=frozen_meta['training_seed'],
                units=frozen_meta['units'], formal_world_metadata_sha256=man['files'][f'{key}/world_metadata.json'],
                same_date_reserves=sd, replaced_slots=sum(x['role'] == 'replacement' for x in sd),
                nearest_unit_km=dict(main_reserves=round(float(np.median([nearest_km(built, s, units) for s in built['main'][w]])), 1),
                                     same_date_reserves=round(float(np.median([x['nearest_unit_km'] for x in sd])), 1)),
                leak_checks={p: frozen_meta['leak_checks'][p] for p in SAME_DATE},
                formal_files=dict(compared=compared, npz_containers_equal=containers_equal),
                evaluation_sha256=man['files'][f'{key}/evaluation.npz'], assignments_sha256=sha(blobs[f'{key}/assignments.npz']),
                policies={p: {'files': {n: {'sha256': sha(blobs[f'{key}/{p}/{n}'])} for n in ('train.npz', 'schedule.json')}} for p in SAME_DATE})
    keep[f'{key}/world_metadata.json'] = (json.dumps(meta, indent=1) + '\n').encode()
    return keep, meta


def build(domain):
    """(blobs of every E2 world of the domain, manifest without its file list)."""
    r = rebuild(domain)
    sd = same_date_reserves(r['built'], r['nonbridge'])
    blobs, worlds, excluded = {}, [], []
    for w in r['nonbridge']:
        got, info = world_files(r, w, sd[w])
        if got is None:
            excluded.append(info)
            continue
        blobs.update(got)
        worlds.append(dict(world_key=info['world_key'], replaced_slots=info['replaced_slots'], nearest_unit_km=info['nearest_unit_km'],
                           npz_containers_equal=info['formal_files']['npz_containers_equal']))
    require(len(r['bridge']) + len(worlds) >= V2.MIN_WORLDS, 'Fewer than 8 worlds keep the same-date control: the domain stops (no rule is changed)')
    spec = r['spec']
    man = dict(status='built', domain=domain, design_sha256=file_sha(DESIGN) if DESIGN.exists() else None, design_frozen=DESIGN_SHA is not None,
               builder_sha256=file_sha(__file__), second_attempt_builder_sha256=file_sha(ROOT / 'scripts/prepare_station_worlds_v02.py'),
               frozen_builder_sha256=file_sha(ROOT / 'scripts/prepare_station_worlds_v01.py'),
               formal_manifest=dict(path=spec['worlds'] + '/manifest.json', sha256=file_sha(ROOT / spec['worlds'] / 'manifest.json')),
               bridge_worlds=[f'world_{w + 1:02d}' for w in r['bridge']], world_keys=[x['world_key'] for x in worlds], worlds=worlds,
               excluded_worlds=excluded, replaced_slots=sum(x['replaced_slots'] for x in worlds), policies=list(SAME_DATE),
               station_uses=dict(max=MAX_USES), values=spec['values'], python=platform.python_version(), numpy=np.__version__)
    return blobs, man


def write(out, blobs, man):
    out = Path(out)
    require(not out.exists(), 'Output exists: ' + str(out))
    files = {}
    for rel, data in sorted(blobs.items()):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = sha(data)
    man = dict(man, created_utc=datetime.now(timezone.utc).isoformat(), files=files)
    (out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--formal', action='store_true')
    a = ap.parse_args(argv)
    if a.formal:
        require(a.out is None and DESIGN_SHA is not None and file_sha(DESIGN) == DESIGN_SHA, 'The formal build needs the frozen design')
        out = ROOT / OUT.format(domain=a.domain)
    else:
        require(a.out is not None and ROOT / 'data' not in a.out.resolve().parents, 'Draft checks write outside the data folder of the project')
        out = a.out
    blobs, man = build(a.domain)
    man = write(out, blobs, man)
    print(json.dumps({k: man[k] for k in ('domain', 'world_keys', 'excluded_worlds', 'replaced_slots', 'worlds')}, indent=1))


if __name__ == '__main__':
    main()
