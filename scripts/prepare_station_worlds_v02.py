"""Station worlds of the second attempt (protocol/station_second_attempt_v01.json): draft, not frozen.

Construction, arrays, policies, schedules, seeds and the leak check are those of the frozen builder
(scripts/prepare_station_worlds_v01.py): its functions are imported and called unchanged. Added here:
  - the calendar shift as a parameter (the frozen construct() takes it from the mode: 0 formal, 2191 rehearsal);
    construct() below is the frozen function with that one line removed (tested against its source);
  - the consequence of the leak check, world by world (rules: world_rule): a world with an unexpected hit that is not
    low-information is left out as a whole; a planned exposure that is not complete, and every other failure, stops
    the domain; the worlds that remain keep their numbers and are the files the frozen functions give;
  - the manifest of the remaining worlds (world_keys, excluded_worlds with every hit).
The domain goes on while at least 8 worlds remain. No request is sent: the client answers from the request cache of
the acquisition only, and a request that is not cached stops the build.
A formal build that ends with one of the two predefined stops (fewer than 8 worlds can be filled; fewer than 8 worlds
remain after the leak check) writes the stop record of the domain once and no world; the domain is then reported and
not trained. Any other failure writes nothing: its cause is investigated.
Usage:
  python3 prepare_station_worlds_v02.py --domain {usgs,ghcn} --mode formal
      after the start record of the second attempt; acquisition, shift and output come from the rules
      (scripts/station_second_attempt_v01.SPEC); writes the worlds and a build record with the environment, or, at a
      predefined stop, the stop record
  python3 prepare_station_worlds_v02.py --domain {usgs,ghcn} --mode {rehearsal,replay} --shift DAYS --acq DIR --out DIR
      checks outside the data folder of the project
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, os, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_station_worlds_v01 as P   # frozen; used unchanged

C, TP, U = P.C, P.TP, P.U
ADAPTERS, Reserves, build_worlds, assign_main, BRIDGE_WORLDS = P.ADAPTERS, P.Reserves, P.build_worlds, P.assign_main, P.BRIDGE_WORLDS
require, sha = P.require, P.sha
MIN_WORLDS = 8
BLOCKS = ('background_reserve', 'early_history_eval', 'internal_pre_context_eval', 'probe_slot')
STOP_FEW = 'Fewer than 8 worlds remain after the leak check: the domain stops (no rule is changed)'
STOP_FILL = 'Fewer than 8 worlds can be filled: the domain stops (no rule is changed)'       # message of the frozen construction
STOP_BRANCH = {STOP_FILL: 'construction', STOP_FEW: 'leak_check'}                             # the predefined stops and their branch
STOP_RULE = 'fewer_than_8_worlds'


class NetworkBlocked(Exception):
    """A request that the cache of the acquisition does not hold."""


def blocked(url):
    raise NetworkBlocked(url)


def cache_client(raw):
    """The frozen cached client with the network closed: cached responses only."""
    return U.Client(raw, opener=blocked)


def construct(design, shift, acq_dir, client, domain='usgs'):
    require(int(hashlib.sha256(design['master_seed_string'].encode()).hexdigest()[:8], 16) == design['master_seed'], 'Master seed rule fails')
    master = design['master_seed']
    acq = Path(acq_dir)
    candidates = json.loads((acq / 'candidates.json').read_text())
    adapter = ADAPTERS[domain](candidates['stations'])
    transform = adapter.transform
    log = json.loads((acq / 'screening_log.json').read_text())
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    W = C.shift_windows(design['windows'], shift)
    W_count = min(16, len(passed) // 32)
    history = []
    while W_count >= 8:
        worlds, cuts = build_worlds([dict(p) for p in passed], W_count, master, W['pre_context'], transform)
        eval_ids = {m for wp in worlds for p in wp for m in p['pair']}
        res = Reserves(client, design, shift, candidates, log, eval_ids, adapter)
        st = res.stations
        worlds_units = [[dict(id=p['pair'][j], lon=st[p['pair'][j]]['lon'], lat=st[p['pair'][j]]['lat']) for p in wp for j in (0, 1)] for wp in worlds]
        bridge_worlds = set(range(min(BRIDGE_WORLDS, W_count)))
        while True:
            main, taken = assign_main(res, W_count, worlds_units, bridge_worlds)
            short = {w for w in bridge_worlds if len(main[w]) < 64}
            if not short:
                break
            bridge_worlds -= short   # too few bridge-eligible reserves: that world loses its bridge, the domain keeps the world
        history.append(dict(W=W_count, filled=[len(o) for o in main], bridge_dropped=sorted(set(range(min(BRIDGE_WORLDS, W_count))) - bridge_worlds),
                            reserve_station_fetch_failures=sorted(res.station_failures)))
        if all(len(o) == 64 for o in main):
            break
        W_count -= 1
    require(W_count >= 8, 'Fewer than 8 worlds can be filled: the domain stops (no rule is changed)')
    bridge = [main[w] if w in bridge_worlds else [] for w in range(min(BRIDGE_WORLDS, W_count))]   # the same stations, same-date windows
    return dict(W=W_count, history=history, worlds=worlds, cuts=cuts, main=main, bridge=bridge, reserves=res, windows=W, master=master,
                domain=domain)


def policy_order(built, w):
    """Policies of world w in the order of the frozen leak check, with their exposure masks."""
    masks = TP.masks(built['master'], w)
    if w < BRIDGE_WORLDS and len(built['bridge'][w]) == 64:
        masks = dict(masks, C_sd=masks['C'], Z_sd=masks['Z'], Q_sd=masks['Q'])
        return list(TP.POLICIES) + ['C_sd', 'Z_sd', 'Q_sd'], masks
    return list(TP.POLICIES), masks


def leak_findings(built, w):
    """What the frozen leak check of world w finds, policy by policy. The frozen world_blobs runs with its own
    exact-hit search observed and its leak-check failure recorded instead of raised; the hits are sorted as the frozen
    check sorts them (unexpected post-target and pre-target hits outside low-information windows; planned exposures not
    found). The policies found failing here must be those the frozen check names."""
    calls, messages = [], []
    real_hits, real_require = P.b1.exact_hits, P.require

    def hits(fragments, targets):
        out = real_hits(fragments, targets)
        calls.append((np.array(targets, copy=True), list(out)))
        return out

    def recording_require(ok, msg):
        if not ok and str(msg).startswith('Leak check failed'):
            messages.append(str(msg))
            return
        real_require(ok, msg)

    P.b1.exact_hits, P.require = hits, recording_require
    try:
        P.world_blobs(built, w)
    finally:
        P.b1.exact_hits, P.require = real_hits, real_require
    pols, masks = policy_order(built, w)
    require(len(calls) == 2 * len(pols), 'The frozen leak check ran another number of searches than its policies need')
    Wn, units = built['windows'], [p['pair'][j] for p in built['worlds'][w] for j in (0, 1)]
    post_targets, pre_targets = calls[0][0], calls[1][0]
    require(post_targets.shape == (128, 16) and pre_targets.shape == (64, 16), 'Target arrays of another shape')
    low = {i for i, row in enumerate(np.concatenate([pre_targets, post_targets])) if len(set(row.tolist())) < 4}

    def fragment(pol, f):
        block, slot = BLOCKS[f // 64], f % 64
        if block == 'probe_slot':
            if masks[pol][slot]:
                return dict(block=block, slot=slot, station=units[slot], window='true pre window', first_date=Wn['pre_context'][0])
            key = 'train_probe_slot_same_date_bridge' if pol.endswith('_sd') else 'train_probe_slot_previous_year'
            station = (built['bridge'][w] if pol.endswith('_sd') else built['main'][w])[slot]
            return dict(block=block, slot=slot, station=station, window=key, first_date=Wn[key]['context'][0])
        key = 'train_' + block
        station = built['main'][w][slot] if block == 'background_reserve' else units[slot]
        return dict(block=block, slot=slot, station=station, window=key, first_date=Wn[key]['context'][0])

    def describe(pol, kind, h):
        f, start, i = (int(x) for x in h)
        period, unit = ('pre', i) if kind == 'pre' else (('post_near', i) if i < 64 else ('post_far', i - 64))
        fr = fragment(pol, f)
        a = C.shift_date(fr['first_date'], -start)
        row = (pre_targets if kind == 'pre' else post_targets)[i]
        return dict(fragment=f, start=start, fragment_block=fr['block'], fragment_slot=fr['slot'], fragment_station=fr['station'],
                    fragment_window=fr['window'], fragment_dates=[a, C.shift_date(a, -15)], target_period=period, target_unit=unit,
                    target_station=units[unit], target_dates=list(Wn[period + '_target']), distinct_values=len(set(row.tolist())))

    out, failing = {}, []
    for k, pol in enumerate(pols):
        post_hits, pre_hits = calls[2 * k][1], sorted(calls[2 * k + 1][1])
        expected = sorted((192 + int(i), 128, int(i)) for i in np.flatnonzero(masks[pol]))
        fatal_post = [h for h in post_hits if (64 + h[2]) not in low]
        fatal_pre = [h for h in pre_hits if h not in expected and h[2] not in low]
        missing = [h for h in expected if h not in pre_hits]
        if fatal_post or fatal_pre or missing:
            failing.append(pol)
            out[pol] = dict(unexpected_post_hits=[describe(pol, 'post', h) for h in fatal_post],
                            unexpected_pre_hits=[describe(pol, 'pre', h) for h in fatal_pre],
                            planned_exposures_not_found=[int(h[2]) for h in missing])
    named = [m[len('Leak check failed ('):].split(',')[0] for m in messages]
    require(failing == named, f'The findings differ from the frozen leak check (world {w + 1}): {failing} against {named}')
    return dict(world=w + 1, world_key=f'world_{w + 1:02d}', policies=out,
                unexpected=sum(len(v['unexpected_post_hits']) + len(v['unexpected_pre_hits']) for v in out.values()),
                incomplete_exposure=any(v['planned_exposures_not_found'] for v in out.values()))


def build(design, shift, acq_dir, client, domain):
    """Every world the frozen construction gives, judged one by one: kept {w: files in memory} and excluded
    {w: findings}. A world is left out only for unexpected hits that are not low-information; anything else stops."""
    built = construct(design, shift, acq_dir, client, domain)
    kept, excluded = {}, {}
    for w in range(built['W']):
        try:
            kept[w] = P.world_blobs(built, w)
        except RuntimeError as e:
            if not str(e).startswith('Leak check failed'):
                raise
            found = leak_findings(built, w)
            require(not found['incomplete_exposure'], f'A planned exposure is not complete (world {w + 1}): the domain stops for investigation')
            require(found['unexpected'] > 0, f'The leak check failed without a hit to record (world {w + 1})')
            found['pairs'] = [dict(order=p['order'], pair=p['pair'], stratum=p['stratum'], similarity=p['similarity'], distance_km=p['distance_km'])
                              for p in built['worlds'][w]]
            excluded[w] = found
    if len(kept) < MIN_WORLDS:
        stop = RuntimeError(STOP_FEW)
        stop.details = dict(worlds_constructed=built['W'], world_count_history=built['history'], world_keys=[f'world_{w + 1:02d}' for w in sorted(kept)],
                            excluded_worlds=[excluded[w] for w in sorted(excluded)])
        raise stop
    return built, kept, excluded


def manifest(built, kept, excluded, files, design_path, mode, shift):
    main = built['main']
    return dict(status='built', attempt=2, created_utc=datetime.now(timezone.utc).isoformat(), domain=built['domain'], mode=mode, shift_days=shift,
                worlds=len(kept), worlds_constructed=built['W'], world_keys=[f'world_{w + 1:02d}' for w in sorted(kept)],
                excluded_worlds=[excluded[w] for w in sorted(excluded)],
                world_count_history=built['history'], similarity_stratum_upper_bounds=built['cuts'], reserve_tiers=built['reserves'].tiers,
                reserves_used_twice=sum(1 for s in set(sum(main, [])) if sum(s in m for m in main) > 1),
                bridge_worlds=[w for w in range(min(BRIDGE_WORLDS, built['W'])) if len(built['bridge'][w]) == 64 and w in kept],
                design_sha256=sha(Path(design_path).read_bytes()), builder_sha256=sha(Path(__file__).read_bytes()),
                frozen_builder_sha256=sha(Path(P.__file__).read_bytes()), files=files)


def write(out_dir, built, kept, excluded, design_path, mode, shift):
    out_dir = Path(out_dir)
    require(not out_dir.exists(), 'Output exists')
    blobs = {}
    for w in sorted(kept):
        blobs.update(kept[w])
    out_dir.mkdir(parents=True)
    files = P.write_blobs(blobs, out_dir)
    man = manifest(built, kept, excluded, files, design_path, mode, shift)
    (out_dir / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    return man


def acquisition_digest(acq):
    """SHA-256 of the acquisition outputs and the names and sizes of the cached responses: equal before and after a build."""
    acq = Path(acq)
    files = {p.name: sha(p.read_bytes()) for p in sorted(acq.glob('*.json'))}
    raw = sorted((p.name, p.stat().st_size) for p in (acq / 'raw').iterdir()) if (acq / 'raw').is_dir() else []
    return dict(files=files, raw_entries=len(raw), raw_listing_sha256=sha(json.dumps(raw).encode()))


def write_once(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(record, indent=1) + '\n')


def formal(domain, root=ROOT, now=None):
    """The formal build of a domain in the second attempt: after the start record, from the acquisition and with the shift
    the rules fix, into the worlds folder of the second attempt; then the build record (written once). A build that ends
    with a predefined stop writes the stop record instead (once) and raises; another failure writes nothing."""
    import station_second_attempt_v01 as SA
    import station_freeze_v01 as F
    root = Path(root)
    start = SA.start_state(root)
    spec = SA.SPEC[domain]
    later = SA.later_outputs(root, domain)
    require(not later, 'Outputs of later steps of this domain exist: ' + ', '.join(later))
    F.check_record(domain, root)                   # design, frozen code and numpy as at the freeze of the station designs
    acq, out, record, stop_record = root / spec['acquisition'], root / spec['worlds'], root / spec['build_record'], root / spec['stop_record']
    require(not stop_record.exists(), 'The domain has stopped in the second attempt: ' + spec['stop_record'] + ' exists')
    require(not out.exists() and not record.exists(), 'The worlds or the build record of the second attempt exist')
    design_path = root / spec['design']
    design = json.loads(design_path.read_text())
    report = json.loads((acq / 'acquisition_report.json').read_text())
    require(report['mode'] == 'formal' and report.get('shift_days', 0) == spec['shift'], 'The acquisition is not the formal acquisition the rules name')
    if spec['values'] == 'static files':
        import ghcn_static_source_v01 as S
        client = S.StaticClient(S.StaticValues(root / spec['index']), files=None, fetch_error=U.FetchError)
    else:
        client = cache_client(acq / 'raw')
    before = acquisition_digest(acq)
    t0 = now or datetime.now(timezone.utc)
    end = lambda: now or datetime.now(timezone.utc)      # a time given by the caller (tests) stands for both ends
    common = dict(domain=domain, started_utc=t0.isoformat(), environment=SA.environment(), start_record_sha256=SA.file_sha(root / SA.START_RECORD),
                  acquisition=dict(path=spec['acquisition'], **before), shift_days=spec['shift'], values=spec['values'],
                  design_sha256=sha(design_path.read_bytes()), builder_sha256=sha(Path(__file__).read_bytes()),
                  frozen_builder_sha256=sha(Path(P.__file__).read_bytes()))
    try:
        built, kept, excluded = build(design, spec['shift'], acq, client, domain)
    except RuntimeError as e:
        branch = STOP_BRANCH.get(str(e))
        if branch is None or acquisition_digest(acq) != before:
            raise
        write_once(stop_record, dict(record_id=f'world_build_stop_v02_{domain}', **common, finished_utc=end().isoformat(),
                                     stop_rule=STOP_RULE, stop_branch=branch, message=str(e),
                                     passed_pairs=len(json.loads((acq / 'passed_pairs.json').read_text())), details=getattr(e, 'details', None),
                                     note='Predefined stop of the domain: no world is written, the domain is reported and not trained, no rule is changed.'))
        raise
    require(acquisition_digest(acq) == before, 'The acquisition folder changed during the build')
    man = write(out, built, kept, excluded, design_path, 'formal', spec['shift'])
    require(man['design_sha256'] == common['design_sha256'] and man['builder_sha256'] == common['builder_sha256']
            and man['frozen_builder_sha256'] == common['frozen_builder_sha256'], 'The manifest names other files than this build read')
    rec = dict(record_id=f'world_build_v02_{domain}', domain=domain, started_utc=t0.isoformat(), finished_utc=end().isoformat(),
               environment=common['environment'], start_record_sha256=common['start_record_sha256'], acquisition=common['acquisition'],
               shift_days=spec['shift'], values=spec['values'], worlds=dict(path=spec['worlds'], manifest_sha256=sha((out / 'manifest.json').read_bytes()),
                                                                        constructed=man['worlds_constructed'], world_keys=man['world_keys'],
                                                                        left_out=[e['world_key'] for e in man['excluded_worlds']]),
               design_sha256=man['design_sha256'], builder_sha256=man['builder_sha256'], frozen_builder_sha256=man['frozen_builder_sha256'])
    write_once(record, rec)
    return man, rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=sorted(ADAPTERS))
    ap.add_argument('--mode', required=True, choices=('rehearsal', 'replay', 'formal'))
    ap.add_argument('--shift', type=int)
    ap.add_argument('--acq', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    if a.mode == 'formal':
        require(a.shift is None and a.acq is None and a.out is None, 'The formal mode takes the acquisition, the shift and the output from the rules')
        man, _ = formal(a.domain)
    else:
        require(a.shift is not None and a.acq is not None and a.out is not None, '--shift, --acq and --out are required outside the formal mode')
        require(a.mode != 'rehearsal' or a.shift == C.REHEARSAL_SHIFT_DAYS, 'The rehearsal uses the rehearsal shift')
        require(ROOT / 'data' not in a.out.resolve().parents, 'Checks write outside the data folder of the project')
        design_path = ADAPTERS[a.domain].design_path
        design = json.loads(design_path.read_text())
        built, kept, excluded = build(design, a.shift, a.acq, cache_client(a.acq / 'raw'), a.domain)
        man = write(a.out, built, kept, excluded, design_path, a.mode, a.shift)
    print(json.dumps({k: man[k] for k in ('worlds', 'worlds_constructed', 'world_keys', 'excluded_worlds', 'world_count_history', 'bridge_worlds')}, indent=1))


if __name__ == '__main__':
    main()
