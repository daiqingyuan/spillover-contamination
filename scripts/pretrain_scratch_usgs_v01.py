"""The control pretrained from scratch in the streamflow domain (E8): worlds, material of the three arms, pilot rule, readings.
Design protocol/pretrain_scratch_usgs_design_v01.json (draft until frozen).

Called as frozen for the registered control on Wikipedia page views (osf.io/2eqj4), unchanged: the model, the plan, the arm
material, the training and the forecasts (scripts/pretrain_scratch_v01.py), one training job
(scripts/pretrain_scratch_job_v01.py), the base corpus, the batch assembly and the world pack format
(scripts/pretrain_scratch_data_v01.py), and the scorer (scripts/score_tpami_wiki_v01.record with F = C).

Worlds: the 15 worlds of the second attempt of the streamflow domain (USGS daily mean discharge). Pilot: world_01 and
world_02. Confirmatory: the 13 others. Policy Q of the world: 16 exposed units, their 16 siblings, 32 far units.

Material of a world (item i belongs to unit i; every window holds the 128 context days and the 16 target days of the pre
period, the same calendar for every station):
  exposed   the unit's own window (the probe-slot block of Q_sd at the exposed units);
  sham      the window of the same-date reserve station of the slot (the probe-slot block of C_sd, the control of the
            same-date control of the station domains); a reserve lies 100 km or more from every unit of its world;
  sham2     at the 16 items of the exposed units: the second sham set; elsewhere equal to sham (not used by any arm).
Every file read is compared with the SHA-256 of the list of the formal build (worlds 01 to 04, which hold the same-date
policies) or of the list of the inputs of the same-date control (the other worlds).

Second sham set of a world (second_set): the same-date reserves of the partner world in slot order; a station is kept when
it is neither a main reserve nor a same-date reserve of the world and lies 100 km or more from every unit of the world
(far_enough of the frozen world builder); the first 16 kept stations fill the items of the exposed units in ascending order,
each with its window in the partner world. Partner: the two pilot worlds are each other's partner; a confirmatory world
takes the next confirmatory world, the last takes the first. The window of a chosen station is also rebuilt from the
station's series and must equal the window taken from the partner world.

Pilot rule (pilot_rule) and readings (readings, competence): design, sections pilot and readings.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S

ROOT = D.ROOT
STUDY = 'pretrain_scratch_usgs_v01'
DOMAIN = 'usgs'
WORLDS = 'data/domains_v02/usgs/worlds'                    # formal build of the second attempt
SAME_DATE = 'data/domains_v02/usgs/same_date_v01'          # inputs of the same-date control of the worlds without the bridge
PACK = 'data/controlled/pretrain_scratch_usgs_v01'
PILOT_WORLDS = ('world_01', 'world_02')
CONFIRMATORY_WORLDS = tuple(f'world_{i:02d}' for i in (3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
PARTNER = {'world_01': 'world_02', 'world_02': 'world_01',
           **{w: CONFIRMATORY_WORLDS[(i + 1) % len(CONFIRMATORY_WORLDS)] for i, w in enumerate(CONFIRMATORY_WORLDS)}}
REPEATS = 1000                                             # exposure repeats: the choice of the pilot of the registered control
SECOND = 16                                                # stations of the second sham set = exposed units of policy Q
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')   # public models whose base forecasts enter the competence condition of the pilot
PERIODS = D.PERIODS
EXTRA_KEYS = ('flags', 'km_to_exposed')                    # arrays of the pack beside D.PACK_KEYS (description only)
PILOT_KEY, PILOT_DRAWS = (20261127, 4), 10000              # unit bootstrap of the pilot rule
BOOTSTRAP_KEY, BOOTSTRAP_DRAWS = (20261127, 7), 10000      # world bootstrap of the intervals (descriptive)
COMPETENCE_MARGIN = 0.10       # in a world the control may be at most this share worse than the better simple forecast
COMPETENCE_SHARE = 0.75        # of the worlds, rounded up
PUBLIC_FACTOR = 1.20           # pilot: the control at most this multiple of the mean loss of the public models before training
FAR_MARGIN = 0.10              # R3: |sigma_far| against this share of |tau|
ALPHA = 0.05                   # two-sided level of the sign-flip readings; the one-sided tests of R3 use half of it
MAX_LEFT_OUT = 3               # confirmatory worlds that may leave the readings after a non-finite value
DISTANCE_EDGES = (100.0, 300.0, 1000.0)                    # km, lower edges inclusive (the bins registered for the station domains)
DISTANCE_BINS = ('d<100km', '100<=d<300km', '300<=d<1000km', 'd>=1000km')

require = S.require
sha = lambda b: hashlib.sha256(b).hexdigest()
number = lambda key: int(key.split('_')[1])


# ---------------------------------------------------------------- pinned files of the worlds

def manifests(root=ROOT):
    """The two file lists that pin what is read: the formal build of the second attempt and the inputs of the same-date control."""
    out = {}
    for name, rel in (('worlds', WORLDS), ('same_date', SAME_DATE)):
        path = Path(root) / rel / 'manifest.json'
        m = json.loads(path.read_text(encoding='utf-8'))
        require(m.get('status') == 'built' and m.get('domain') == DOMAIN, 'Not a built list of the streamflow domain: ' + rel)
        out[name] = dict(folder=Path(root) / rel, path=rel + '/manifest.json', sha256=D.file_sha(path), files=m['files'], world_keys=list(m['world_keys']),
                         bridge_worlds=[k if isinstance(k, str) else f'world_{k + 1:02d}' for k in m['bridge_worlds']])
    require(out['same_date']['bridge_worlds'] == out['worlds']['bridge_worlds'], 'The two lists name different bridge worlds')
    return out


def world_source(key, man):
    """The list that holds the same-date policies of a world."""
    if key in man['worlds']['bridge_worlds']:
        return man['worlds']
    require(key in man['same_date']['world_keys'], 'World without same-date policies: ' + key)
    return man['same_date']


def pinned(source, key, rel):
    data = (source['folder'] / key / rel).read_bytes()
    require(sha(data) == source['files'].get(f'{key}/{rel}'), f'A file differs from its list: {key}/{rel}')
    return data


def _npz(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _probe(source, key, policy):
    frag = _npz(pinned(source, key, f'{policy}/train.npz'))['fragments']
    sched = json.loads(pinned(source, key, f'{policy}/schedule.json'))
    ids = [i for i, k in enumerate(sched['fragment_kinds']) if k == 'probe_slot']
    require(sched['policy'] == policy and len(ids) == 64 and frag.shape == (256, D.NEED) and frag.dtype == np.float32, f'Unexpected probe slots: {key}/{policy}')
    return frag[ids], np.asarray(sched['probe_slot_exposed'], dtype=np.int64)


def load_world(key, man=None):
    """Material and evaluation arrays of one streamflow world, read from the pinned files."""
    man = man or manifests()
    src = world_source(key, man)
    ev, flags, masks = (_npz(pinned(src, key, n)) for n in ('evaluation.npz', 'target_flags.npz', 'assignments.npz'))
    require(src['files'][f'{key}/evaluation.npz'] == man['worlds']['files'][f'{key}/evaluation.npz'], 'Evaluation arrays differ from the formal build: ' + key)
    meta = json.loads(pinned(src, key, 'world_metadata.json'))
    sham, none = _probe(src, key, 'C_sd')
    q_frag, mask = _probe(src, key, 'Q_sd')
    exposed = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1).astype(np.float32)
    require(not none.any() and set(np.unique(mask)) == {0, 1} and int(mask.sum()) == SECOND, 'Unexpected exposure of C_sd or Q_sd: ' + key)
    require(np.array_equal(mask, masks['Q']) and np.array_equal(mask, masks['Q_sd']) and not masks['C_sd'].any(), 'Q_sd does not carry the mask of Q: ' + key)
    require(all(mask[2 * p] + mask[2 * p + 1] <= 1 for p in range(32)) and [int(mask[16 * k:16 * k + 16].sum()) for k in range(4)] == [4] * 4,
            'Q exposes one member of four pairs in every stratum: ' + key)
    require(np.array_equal(q_frag[mask == 1], exposed[mask == 1]) and np.array_equal(q_frag[mask == 0], sham[mask == 0]),
            'Probe slots of Q_sd are not the own windows of its exposed units: ' + key)
    units = meta['units']
    require([u['unit_id'] for u in units] == list(range(64)) and [u['stratum'] for u in units] == [i // 16 for i in range(64)]
            and [u['pair_id'] for u in units] == [i // 2 for i in range(64)] and meta['world_key'] == key, 'Unit layout differs: ' + key)
    reserves = list(meta['bridge_reserves']) if meta.get('bridge') else [x['station'] for x in meta['same_date_reserves']]
    require(len(reserves) == 64 == len(set(reserves)) and not set(reserves) & {u['station'] for u in units}, 'Same-date reserves malformed: ' + key)
    out = dict(world=key, training_seed=int(meta['training_seed']), mask=mask, exposed=exposed, sham=sham.astype(np.float32),
               contexts=np.stack([ev[p + '_context'] for p in PERIODS]).astype(np.float32),
               targets=np.stack([ev[p + '_target'] for p in PERIODS]).astype(np.float64),
               scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64),
               flags=np.stack([flags[p + '_target'] for p in PERIODS]).astype(bool),
               evaluation_sha256=src['files'][f'{key}/evaluation.npz'], units=[u['station'] for u in units], reserves=reserves,
               pair_km=[float(units[2 * p]['distance_km']) for p in range(32)], source=src['path'])
    require(out['contexts'].shape == (3, 64, S.CONTEXT) and out['targets'].shape == out['flags'].shape == (3, 64, S.HORIZON) and out['scale'].shape == (64,),
            'Evaluation arrays malformed: ' + key)
    require(all(np.isfinite(out[k]).all() for k in ('exposed', 'sham', 'contexts', 'targets', 'scale')) and (out['scale'] > 0).all(), 'Non-finite world arrays: ' + key)
    varies = lambda a: bool((a.max(axis=-1) > a.min(axis=-1)).all())
    require(varies(out['exposed'][:, :S.CONTEXT]) and varies(out['sham'][:, :S.CONTEXT]) and varies(out['contexts']), 'A context of the world is constant: ' + key)
    return out


# ---------------------------------------------------------------- second sham set

def construction():
    """The construction of the second attempt, rebuilt without requests by the builder of the same-date control, and the
    same-date reserves of every kept world as that builder assigns them."""
    import prepare_station_same_date_v01 as SD
    r = SD.rebuild(DOMAIN)
    new = SD.same_date_reserves(r['built'], r['nonbridge'])
    reserves = {f'world_{w + 1:02d}': (list(r['built']['main'][w]) if w in r['bridge'] else [x['station'] for x in new[w]]) for w in r['kept']}
    return dict(SD=SD, built=r['built'], reserves=reserves, units=SD.units_of(r['built']))


def second_set(key, worlds, con):
    """([16 dicts: item, station, partner_slot, nearest_unit_km], counts) by the rule of the module text."""
    SD, built = con['SD'], con['built']
    w, p = number(key) - 1, PARTNER[key]
    units = con['units'][w]
    require([u['id'] for u in units] == worlds[key]['units'], 'Units of the rebuilt construction differ from the world: ' + key)
    require(con['reserves'][key] == worlds[key]['reserves'] and con['reserves'][p] == worlds[p]['reserves'], 'Same-date reserves differ from the built files: ' + key)
    own = set(built['main'][w]) | set(con['reserves'][key])
    kept, near, in_own = [], 0, 0
    for slot, s in enumerate(con['reserves'][p]):
        if s in own:
            in_own += 1
        elif not SD.P.far_enough(built['reserves'], s, units):
            near += 1
        else:
            kept.append((slot, s))
    require(len(kept) >= SECOND, 'Fewer than 16 stations for the second sham set: ' + key)
    items = [int(i) for i in np.flatnonzero(worlds[key]['mask'] == 1)]
    chosen = [dict(item=i, station=s, partner_slot=slot, nearest_unit_km=round(float(SD.nearest_km(built, s, units)), 3)) for i, (slot, s) in zip(items, kept[:SECOND])]
    return chosen, dict(partner=p, kept=len(kept), nearer_than_100_km=near, reserves_of_the_world=in_own)


def km_to_exposed(key, worlds, con):
    """Per unit: great-circle distance (km) to the nearest exposed unit of the world other than the unit itself and its
    sibling; for a far unit the distance covariate registered for the station domains. The pair distances computed from
    the same coordinates must equal those of the world."""
    hav = con['SD'].C.haversine
    u = con['units'][number(key) - 1]
    dist = np.array([[hav(a['lon'], a['lat'], b['lon'], b['lat']) for b in u] for a in u], dtype=np.float64)
    stored = worlds[key]['pair_km']
    require(all(abs(dist[2 * p, 2 * p + 1] - stored[p]) <= 1e-6 * max(1.0, stored[p]) for p in range(32)), 'Pair distances differ from the world: ' + key)
    exposed = np.flatnonzero(worlds[key]['mask'] == 1)
    return np.array([min(dist[i, j] for j in exposed if j != i and j != (i ^ 1)) for i in range(64)], dtype=np.float64)


def world_material(key, worlds, con):
    """load_world plus the second sham windows and the distances to the exposed units."""
    w = dict(worlds[key])
    chosen, counts = second_set(key, worlds, con)
    SD, built, partner = con['SD'], con['built'], worlds[PARTNER[key]]
    sham2 = w['sham'].copy()
    for c in chosen:
        window = partner['sham'][c['partner_slot']]
        rebuilt = SD.P.window(built['reserves'].series(c['station']), built['windows']['train_probe_slot_same_date_bridge'])
        require(np.array_equal(window, np.asarray(rebuilt, dtype=np.float32)), f"Window of {c['station']} differs from the partner world: {key}")
        sham2[c['item']] = window
    items = [c['item'] for c in chosen]
    rows = lambda a: {r.tobytes() for r in a}
    require(len(rows(sham2[items])) == SECOND and not rows(sham2[items]) & (rows(w['sham']) | rows(w['exposed'])), 'The second sham windows repeat windows of the world: ' + key)
    require(np.array_equal(np.delete(sham2, items, axis=0), np.delete(w['sham'], items, axis=0)) and bool((sham2[:, :S.CONTEXT].max(axis=1) > sham2[:, :S.CONTEXT].min(axis=1)).all()),
            'Second sham windows malformed: ' + key)
    w.update(sham2=sham2, partner=PARTNER[key], second=chosen, second_counts=counts, km_to_exposed=km_to_exposed(key, worlds, con))
    return w


# ---------------------------------------------------------------- world pack (what a session and the analysis read)

def build_pack(keys=PILOT_WORLDS + CONFIRMATORY_WORLDS):
    """(arrays, worlds, material, sources) of the world pack. arrays: '<world>/<key>' for D.PACK_KEYS (the layout that
    D.load_pack reads) and EXTRA_KEYS; worlds: what D.load_pack adds to a world; material: stations of the units and of
    the two sham sets; sources: the two pinned lists."""
    man = manifests()
    loaded = {k: load_world(k, man) for k in keys}
    con = construction()
    arrays, worlds, material = {}, {}, {}
    for k in keys:
        m = world_material(k, loaded, con)
        for name in D.PACK_KEYS + EXTRA_KEYS:
            arrays[f'{k}/{name}'] = m[name]
        worlds[k] = dict(training_seed=m['training_seed'], partner=m['partner'], evaluation_sha256=m['evaluation_sha256'])
        material[k] = dict(source=m['source'], units=m['units'], first_sham_stations=m['reserves'], second_sham=m['second'], second_sham_counts=m['second_counts'])
    return arrays, worlds, material, {n: dict(path=man[n]['path'], sha256=man[n]['sha256']) for n in man}


def load_pack(pack_dir, world):
    """D.load_pack plus the arrays of the description."""
    out = D.load_pack(pack_dir, world)
    with np.load(Path(pack_dir) / 'worlds_v01.npz', allow_pickle=False) as z:
        out.update({k: z[f'{world}/{k}'] for k in EXTRA_KEYS})
    return out


# ---------------------------------------------------------------- simple forecasts, pilot rule

def last_value(contexts, horizon=S.HORIZON):
    """Last-value forecasts [n, horizon]: every step repeats the last value of the context."""
    c = np.asarray(contexts, dtype=np.float64)
    require(c.ndim == 2 and c.shape[1] >= 1, 'Contexts must be [n, >= 1]')
    return np.repeat(c[:, -1:], horizon, axis=1)


def pilot_rule(worlds, draws=PILOT_DRAWS, key=PILOT_KEY):
    """The conditions of the pilot. `worlds`: one dict per pilot world with the pre-period unit losses C, Q, C2 [64], those
    of the seasonal-naive forecast (seasonal) and of the last-value forecast (last), the unit losses of the base forecasts
    of the public models (public: {family: [64]}) and the mask. The exposure effect, the placebo effect, their unit-bootstrap
    intervals and the conditions exposure, consistent and placebo are those of the registered pilot rule
    (D.pilot_choice). Competence here: (a) the control below both simple forecasts over the worlds together and, in each
    world, at most COMPETENCE_MARGIN above the smaller of the two; (b) the control over the worlds together at most
    PUBLIC_FACTOR times the mean, over the families, of the public models. The strength quantities of the registered
    rule are reported and are no condition."""
    base = D.pilot_choice([dict(mask=w['mask'], C=w['C'], Q=w['Q'], C2=w['C2'], naive=w['seasonal']) for w in worlds], draws=draws, key=key)
    control, seasonal = np.array(base['control_means']), np.array(base['naive_means'])
    last = np.array([float(np.mean(np.asarray(w['last'], dtype=np.float64))) for w in worlds])
    require(all(sorted(w['public']) == sorted(FAMILIES) and all(np.asarray(v).shape == (64,) and np.isfinite(v).all() for v in w['public'].values()) for w in worlds)
            and np.isfinite(last).all(), 'Losses of the simple forecasts or of the public models malformed')
    public = {f: [float(np.mean(np.asarray(w['public'][f], dtype=np.float64))) for w in worlds] for f in FAMILIES}
    public_mean = float(np.mean([np.mean(v) for v in public.values()]))
    simple = np.minimum(seasonal, last)
    within = [bool(c <= (1 + COMPETENCE_MARGIN) * s) for c, s in zip(control, simple)]
    cond = dict(competent_simple=bool(control.mean() < seasonal.mean() and control.mean() < last.mean() and all(within)),
                competent_public=bool(control.mean() <= PUBLIC_FACTOR * public_mean),
                exposure=bool(base['conditions']['exposure']), consistent=bool(base['conditions']['consistent']), placebo=bool(base['conditions']['placebo']))
    half = base['placebo_half_width']
    return dict(tau=base['tau'], tau_interval=base['tau_interval'], placebo=base['placebo'], placebo_interval=base['placebo_interval'], world_effects=base['world_effects'],
                control_means=[float(x) for x in control], seasonal_naive_means=[float(x) for x in seasonal], last_value_means=[float(x) for x in last],
                control_mean=float(control.mean()), seasonal_naive_mean=float(seasonal.mean()), last_value_mean=float(last.mean()),
                worlds_within_margin=within, public_means=public, public_mean=public_mean, control_over_public=float(control.mean() / public_mean),
                conditions=cond, passes=all(cond.values()),
                reported_not_conditions=dict(placebo_half_width=half, strength_factor=D.STRENGTH_FACTOR,
                                             strength_of_the_registered_rule=bool(base['conditions']['strength']),
                                             effect_over_half_width=None if half == 0 else float(abs(base['tau']) / half)))


# ---------------------------------------------------------------- readings

def sign_flip(values):
    """Exact sign-flip test for the mean of world-level values over all 2^n sign patterns: the mean, the two-sided p-value
    (share of patterns whose absolute mean is at least the observed one; equal to pretrain_scratch_v01.sign_flip_p) and the
    one-sided p-values (share of patterns whose mean is at most, p_lower, or at least, p_upper, the observed one)."""
    v = np.asarray(values, dtype=np.float64)
    require(v.ndim == 1 and 2 <= len(v) <= 20 and np.isfinite(v).all(), 'The sign-flip test needs 2 to 20 finite values')
    signs = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
    means, m = (signs * v).mean(axis=1), float(v.mean())
    tol = abs(m) * 1e-12
    out = dict(mean=m, p_two_sided=float((np.abs(means) >= abs(m) - tol).mean()), p_lower=float((means <= m + tol).mean()), p_upper=float((means >= m - tol).mean()),
               worlds=int(len(v)), worlds_below_0=int((v < 0).sum()), patterns=int(2 ** len(v)))
    require(out['p_two_sided'] == S.sign_flip_p(v), 'The two-sided p-value differs from the registered function')
    return out


def _direction(test, alpha):
    return 'established' if test['mean'] < 0 and test['p_two_sided'] < alpha else 'opposite' if test['mean'] > 0 and test['p_two_sided'] < alpha else 'not established'


def readings(q, placebo, alpha=ALPHA, margin=FAR_MARGIN, rows=None):
    """The readings over the confirmatory worlds. q and placebo: per-world records of Q against C and of C2 against C
    (scripts/score_tpami_wiki_v01.record with F = C; scaled MAE, pre period, overall scope), same world order; a benefit is
    negative. Every reading follows the exact sign-flip test over worlds (sign_flip) at the two-sided level alpha.
      R1 exposure: the mean of tau below 0 and the mean of tau - tau(placebo) below 0, each with p < alpha; the mean of tau
         above 0 with p < alpha reads as opposite.
      R2 siblings (the main reading): undetermined unless R1 is established; then the mean of sigma_sib - sigma_far below 0
         with p < alpha (above 0 with p < alpha: opposite).
      R3 far units: undetermined unless R1 is established; then two one-sided tests at alpha / 2: the mean of
         sigma_far - margin * tau above 0 (the far units did not gain more than the margin times the exposure effect) and the
         mean of sigma_far + margin * tau below 0 (they did not lose more than that); both: equivalent; one of them
         significant in the other direction at alpha / 2: not equivalent; otherwise undetermined.
    Reported with them: the test of sigma_sib (an improvement of the siblings themselves is stated only when R1 is
    established and its mean is below 0 with p < alpha) and of sigma_far, the sibling contrast against the placebo, and the
    pooled values with 95% percentile intervals over the world bootstrap (descriptive; rows as S.bootstrap_rows)."""
    n = len(q)
    require(n >= 2 and len(placebo) == n, 'Records of Q and of the placebo for the same worlds are required')
    get = lambda recs, k: np.array([np.nan if r.get(k) is None else r[k] for r in recs], dtype=np.float64)
    tq, sq, fq, xq = (get(q, k) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X'))
    tp, sp, fp = (get(placebo, k) for k in ('tau', 'sigma_sib', 'sigma_far'))
    require(np.isfinite(np.concatenate([tq, sq, fq, xq, tp, sp, fp])).all(), 'Every world needs tau, sigma_sib, sigma_far and sigma_X of Q and tau, sigma_sib and sigma_far of the placebo')
    tests = dict(tau=sign_flip(tq), tau_minus_placebo=sign_flip(tq - tp), sib_minus_far=sign_flip(sq - fq), sigma_sib=sign_flip(sq), sigma_far=sign_flip(fq),
                 sib_minus_far_minus_placebo=sign_flip((sq - fq) - (sp - fp)), far_gain_within_margin=sign_flip(fq - margin * tq),
                 far_loss_within_margin=sign_flip(fq + margin * tq))
    r1 = _direction(tests['tau'], alpha)
    if r1 == 'established' and _direction(tests['tau_minus_placebo'], alpha) != 'established':
        r1 = 'not established'
    r2 = _direction(tests['sib_minus_far'], alpha) if r1 == 'established' else 'undetermined'
    gain, loss, one = tests['far_gain_within_margin'], tests['far_loss_within_margin'], alpha / 2
    if r1 != 'established':
        r3, why = 'undetermined', 'R1 not established'
    elif gain['mean'] > 0 and gain['p_upper'] < one and loss['mean'] < 0 and loss['p_lower'] < one:
        r3, why = 'equivalent', None
    elif gain['mean'] < 0 and gain['p_lower'] < one:
        r3, why = 'not equivalent', 'the far units gained more than the margin times the exposure effect'
    elif loss['mean'] > 0 and loss['p_upper'] < one:
        r3, why = 'not equivalent', 'the far units lost more than the margin times the exposure effect'
    else:
        r3, why = 'undetermined', 'the one-sided tests reach the level neither for nor against equivalence'
    rows = S.bootstrap_rows(n, BOOTSTRAP_DRAWS, BOOTSTRAP_KEY) if rows is None else np.asarray(rows)
    ratio = lambda a, b: (lambda i: a[i].mean() / b[i].mean() if b[i].mean() != 0 else np.nan)
    pooled = dict(tau=S._stat(lambda i: tq[i].mean(), n, rows), tau_minus_placebo=S._stat(lambda i: tq[i].mean() - tp[i].mean(), n, rows),
                  sib_minus_far=S._stat(lambda i: (sq[i] - fq[i]).mean(), n, rows),
                  sib_minus_far_minus_placebo=S._stat(lambda i: (sq[i] - fq[i]).mean() - (sp[i] - fp[i]).mean(), n, rows),
                  sigma_sib=S._stat(lambda i: sq[i].mean(), n, rows), sigma_far=S._stat(lambda i: fq[i].mean(), n, rows),
                  lambda_sib=S._stat(ratio(sq, tq), n, rows), lambda_far=S._stat(ratio(fq, tq), n, rows),
                  sib_minus_far_over_tau=S._stat(ratio(sq - fq, tq), n, rows),
                  one_minus_lambda_X=S._stat(lambda i: 1 - xq[i].mean() / tq[i].mean() if tq[i].mean() != 0 else np.nan, n, rows),
                  placebo_tau=S._stat(lambda i: tp[i].mean(), n, rows), placebo_sib_minus_far=S._stat(lambda i: (sp[i] - fp[i]).mean(), n, rows))
    sib = tests['sigma_sib']
    return dict(readings=dict(R1_exposure=r1, R2_siblings=r2, R3_far_units=r3),
                R2=dict(reason=None if r1 == 'established' else 'R1 not established', direction_of_the_difference=_direction(tests['sib_minus_far'], alpha)),
                R3=dict(reason=why, margin=margin, one_sided_level=one),
                siblings_themselves_improved=bool(r1 == 'established' and sib['mean'] < 0 and sib['p_two_sided'] < alpha),
                tests=tests, level=dict(two_sided=alpha, smallest_two_sided_p=2 / 2 ** n), pooled=pooled,
                intervals='95% percentile intervals over the world bootstrap; descriptive, no reading rests on them')


def competence(control, seasonal, last, margin=COMPETENCE_MARGIN, share=COMPETENCE_SHARE):
    """Competence check of the control models over the worlds of the readings: per-world mean scaled MAE of C, of the
    seasonal-naive forecast and of the last-value forecast. Competent when the mean of C over the worlds is below that of both
    simple forecasts and C is at most `margin` (as a share) above the smaller of the two in at least `share` of the worlds,
    rounded up."""
    c, s, l = (np.asarray(a, dtype=np.float64) for a in (control, seasonal, last))
    require(c.shape == s.shape == l.shape and c.ndim == 1 and len(c) > 0 and all(np.isfinite(a).all() for a in (c, s, l)), 'Invalid MAE')
    within, need = int((c <= (1 + margin) * np.minimum(s, l)).sum()), int(np.ceil(share * len(c) - 1e-9))
    return dict(model_mean=float(c.mean()), seasonal_naive_mean=float(s.mean()), last_value_mean=float(l.mean()), worlds_below_both=int(((c < s) & (c < l)).sum()),
                worlds_within_margin=within, worlds_needed=need, margin=margin, worlds=int(len(c)),
                competent=bool(c.mean() < s.mean() and c.mean() < l.mean() and within >= need))


def distance_bin(km):
    """Bins < 100, 100-300, 300-1000, >= 1000 km, lower edges inclusive."""
    return int(sum(km >= e for e in DISTANCE_EDGES))
