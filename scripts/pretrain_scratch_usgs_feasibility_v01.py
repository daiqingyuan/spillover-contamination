"""Facts for the design draft of the control pretrained from scratch in the streamflow domain (E8). Nothing is trained and no
request is sent: the script reads the built worlds of the second attempt of the station domains, the inputs of the same-date
control (E2), run copies and analysis records that exist, and writes one record.

1. Second sham set. The control arm C of a world carries, at its 64 items, the same-date windows of the world's same-date
   reserves (the probe-slot block of C_sd). The placebo arm needs, at the 16 items of the exposed units of policy Q, windows
   of other stations. Rule examined here: the same-date reserves of the partner world in slot order, keeping a station when
   it is neither a main reserve nor a same-date reserve of the world and lies 100 km or more from every unit of the world
   (the frozen far_enough of the world builder); the first 16 kept stations fill the exposed items in ascending order.
   Partner: the two pilot worlds are each other's partner; a confirmatory world takes the next confirmatory world, the last
   takes the first. Reported per world: how many of the partner's 64 stations are kept, how many lie nearer than 100 km, how
   many are reserves of the world itself, and the distance from the 16 chosen stations to the nearest unit of the world.
2. Simple forecasts and the public models before any training (pre period, 64 units, scaled MAE with the frozen lag-7 scale):
   seasonal naive with period 7, the last value of the context, and the base forecasts F of the four model families of the
   station domains (run copies of the registered sessions).
3. Continued training under the same-date control on the confirmatory worlds (records of the E2 analysis, policy Q_sd against
   C_sd, overall scope, scaled MAE): per family the number of worlds with tau < 0 and with sigma_sib - sigma_far < 0, the
   means, and the exact sign-flip p-values over these worlds.
4. Spread between worlds in the registered control on Wikipedia (evidence/pretrain_scratch_v01/analysis/RESULT.json): the
   standard deviation over its 8 worlds of sigma_sib - sigma_far, of the exposure arm and of the placebo arm.

Usage: python3 scripts/pretrain_scratch_usgs_feasibility_v01.py --out FILE        (written once)
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, glob, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_station_same_date_v01 as SD
import pretrain_scratch_v01 as S

DOMAIN = 'usgs'
PILOT = ('world_01', 'world_02')
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
SECOND = 16
WORLDS = ROOT / 'data/domains_v02/usgs/worlds'
SAME_DATE = ROOT / 'data/domains_v02/usgs/same_date_v01'
RUN_COPIES = ROOT / 'evidence/tpami_domain_v01/run_copies'
E2 = ROOT / 'evidence/station_same_date_v01/analysis/usgs'
WIKI = ROOT / 'evidence/pretrain_scratch_v01/analysis/RESULT.json'
require = S.require
file_sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
key_of = lambda w: f'world_{w + 1:02d}'


def layout():
    """The rebuilt construction, the kept worlds and the same-date reserves of every kept world (equal to the built files)."""
    r = SD.rebuild(DOMAIN)
    built = r['built']
    new = SD.same_date_reserves(built, r['nonbridge'])
    sd = {}
    for w in r['kept']:
        if w in r['bridge']:
            sd[w] = list(built['main'][w])
            meta = json.loads((WORLDS / key_of(w) / 'world_metadata.json').read_text())
            require(meta['bridge_reserves'] == sd[w] and meta['bridge_reserves_are_main_reserves'], 'Bridge reserves differ: ' + key_of(w))
        else:
            sd[w] = [x['station'] for x in new[w]]
            meta = json.loads((SAME_DATE / key_of(w) / 'world_metadata.json').read_text())
            require([x['station'] for x in meta['same_date_reserves']] == sd[w], 'Same-date reserves differ: ' + key_of(w))
    return r, sd


def partners(kept):
    pilot = [w for w in kept if key_of(w) in PILOT]
    conf = [w for w in kept if key_of(w) not in PILOT]
    require(len(pilot) == 2, 'Two pilot worlds')
    out = {pilot[0]: pilot[1], pilot[1]: pilot[0]}
    out.update({w: conf[(i + 1) % len(conf)] for i, w in enumerate(conf)})
    return pilot, conf, out


def second_set(r, sd, w, p):
    built = r['built']
    res, units = built['reserves'], SD.units_of(built)[w]
    own = set(built['main'][w]) | set(sd[w])
    mask = np.load(WORLDS / key_of(w) / 'assignments.npz')['Q']
    exposed = [i for i in range(64) if mask[i] == 1]
    require(len(exposed) == SECOND, 'Policy Q exposes 16 units')
    kept, near, in_own = [], 0, 0
    for i, s in enumerate(sd[p]):
        if s in own:
            in_own += 1
        elif not SD.P.far_enough(res, s, units):
            near += 1
        else:
            kept.append((i, s))
    require(len(kept) >= SECOND, 'Fewer than 16 stations for the second sham set: ' + key_of(w))
    chosen = [dict(item=e, station=s, partner_slot=i, nearest_unit_km=round(SD.nearest_km(built, s, units), 3))
              for e, (i, s) in zip(exposed, kept[:SECOND])]
    km = [c['nearest_unit_km'] for c in chosen]
    return dict(partner=key_of(p), partner_stations=len(sd[p]), kept=len(kept), nearer_than_100_km=near, reserves_of_the_world=in_own,
                chosen=chosen, chosen_nearest_unit_km=dict(median=round(float(np.median(km)), 1), min=round(min(km), 1)))


def before_training(key):
    with np.load(WORLDS / key / 'evaluation.npz', allow_pickle=False) as z:
        ctx, tgt, scale = (z[k].astype(np.float64) for k in ('pre_context', 'pre_target', 'scale_lag7_fixed_pre_context'))
    naive = S.scaled_mae(S.seasonal_naive(ctx), tgt, scale)
    last = S.scaled_mae(np.repeat(ctx[:, -1:], S.HORIZON, axis=1), tgt, scale)
    out = dict(seasonal_naive_7=float(naive.mean()), last_value=float(last.mean()), seasonal_naive_7_median=float(np.median(naive)),
               last_value_median=float(np.median(last)), units_last_value_better=int((last < naive).sum()))
    for family in FAMILIES:
        found = sorted(glob.glob(str(RUN_COPIES / f'tpami_domain_{family}_usgs_*' / 'out/jobs' / f'F_{family}_usgs_{key}' / 'predictions.npz')))
        require(len(found) == 1, f'One base forecast expected: {family} {key}')
        with np.load(found[0], allow_pickle=False) as z:
            loss = S.scaled_mae(z['median'].astype(np.float64)[0], tgt, scale)
        out[family] = float(loss.mean())
        out[family + '_units_better_than_seasonal_naive'] = int((loss < naive).sum())
    return out


def same_date_records(conf_keys):
    out = {}
    for family in FAMILIES:
        path = E2 / family / 'RECORDS.csv'
        rows = {r['world']: r for r in csv.DictReader(open(path))
                if r['policy'] == 'Q_sd' and r['control'] == 'C_sd' and r['scope'] == 'overall' and r['metric'] == 'scaled_mae'}
        require(all(k in rows for k in conf_keys), 'Records of the same-date control are incomplete: ' + family)
        tau = np.array([float(rows[k]['tau']) for k in conf_keys])
        diff = np.array([float(rows[k]['sigma_sib']) - float(rows[k]['sigma_far']) for k in conf_keys])
        far = np.array([float(rows[k]['sigma_far']) for k in conf_keys])
        out[family] = dict(source=str(path.relative_to(ROOT)), sha256=file_sha(path), worlds=len(conf_keys), tau_mean=float(tau.mean()),
                           worlds_tau_below_0=int((tau < 0).sum()), sib_minus_far_mean=float(diff.mean()), worlds_sib_minus_far_below_0=int((diff < 0).sum()),
                           sib_minus_far_over_tau=float(diff.mean() / tau.mean()), sib_minus_far_sd=float(diff.std(ddof=1)), sigma_far_mean=float(far.mean()),
                           sign_flip_p=dict(tau=S.sign_flip_p(tau), sib_minus_far=S.sign_flip_p(diff), sigma_far=S.sign_flip_p(far)))
    return out


def wiki_spread():
    r = json.loads(WIKI.read_text())
    q = np.array([x['Q']['sigma_sib'] - x['Q']['sigma_far'] for x in r['per_world'].values()])
    p = np.array([x['placebo']['sigma_sib'] - x['placebo']['sigma_far'] for x in r['per_world'].values()])
    return dict(source=str(WIKI.relative_to(ROOT)), sha256=file_sha(WIKI), worlds=len(q), sib_minus_far_mean=float(q.mean()), sib_minus_far_sd=float(q.std(ddof=1)),
                placebo_sib_minus_far_mean=float(p.mean()), placebo_sib_minus_far_sd=float(p.std(ddof=1)),
                tau_mean=float(np.mean([x['Q']['tau'] for x in r['per_world'].values()])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'Output exists: ' + str(a.out))
    r, sd = layout()
    pilot, conf, partner = partners(r['kept'])
    uses = {}
    for w in r['kept']:
        for s in sd[w]:
            uses[s] = uses.get(s, 0) + 1
    second = {key_of(w): second_set(r, sd, w, partner[w]) for w in r['kept']}
    before = {key_of(w): before_training(key_of(w)) for w in r['kept']}
    cols = ('seasonal_naive_7', 'last_value') + FAMILIES
    record = dict(
        record_id='pretrain_scratch_usgs_feasibility_v01', created_utc=datetime.now(timezone.utc).isoformat(), domain=DOMAIN,
        script_sha256=file_sha(__file__), trained_models='none', requests='none',
        inputs={str(p.relative_to(ROOT)): file_sha(p) for p in (WORLDS / 'manifest.json', SAME_DATE / 'manifest.json')},
        worlds=dict(pilot=[key_of(w) for w in pilot], confirmatory=[key_of(w) for w in conf], partner={key_of(w): key_of(p) for w, p in partner.items()}),
        same_date_reserves=dict(stations=len(uses), used_in_two_worlds=sum(v == 2 for v in uses.values()), most_uses=max(uses.values())),
        second_sham_set=dict(rule='partner world, same-date reserves in slot order; kept when not a main or same-date reserve of the world and 100 km or more '
                                  'from every unit of the world; the first 16 kept fill the exposed items of policy Q in ascending order',
                             worlds=second, fewest_kept=min(x['kept'] for x in second.values())),
        before_training=dict(loss='scaled MAE, frozen lag-7 scale, pre period, mean over the 64 units of a world', worlds=before,
                             mean_over_worlds={c: float(np.mean([before[k][c] for k in before])) for c in cols},
                             mean_over_confirmatory_worlds={c: float(np.mean([before[key_of(w)][c] for w in conf])) for c in cols}),
        continued_training_same_date=same_date_records([key_of(w) for w in conf]),
        wikipedia_control=wiki_spread())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({k: record[k] for k in ('worlds', 'same_date_reserves')}, indent=1))
    print(json.dumps({k: {x: v[x] for x in ('partner', 'kept', 'nearer_than_100_km', 'reserves_of_the_world', 'chosen_nearest_unit_km')} for k, v in second.items()}, indent=1))


if __name__ == '__main__':
    main()
