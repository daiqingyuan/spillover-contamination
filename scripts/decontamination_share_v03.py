"""Decontamination share, supplementary checks to the second version. Post hoc and exploratory; reads finished records
and saved predictions, trains and evaluates nothing. Versions 1 and 2 (scripts, outputs) are kept as they are.

A. Wikipedia worlds: the second version used the confirmatory batch (batch2, 8 worlds). Here the same trend for the
   exploratory block (block1, 8 worlds) and for all 16: remaining gain -sigma_X and lambda_X at 1/16 and 1/2, the paired
   world-bootstrap change from 1/16 to 1/2, and lambda_far with intervals at 1/16, 1/8, 1/4.
B. Temperature (GHCN), units whose sibling is unexposed ("far" units): great-circle distance to the nearest exposed
   station of the same world at 1/16, 1/8, 1/4, and the change of raw MAE (degrees C, assignment minus sham control) of
   these units by distance band, averaged over the four families; intervals from resampling worlds; differences between
   saturations within a band use the same draws. Unit-level means within bands (descriptive), not the stratum-weighted
   sigma_far of the records.
C. Pretraining from scratch: shares at saturation 1/4 recomputed from the per-world values and compared with the first
   version (exposed units deleted; siblings deleted as well).
Intervals: 2.5% and 97.5% quantiles (numpy, linear) of 10,000 draws.
Outputs: evidence/decontamination_share_v03/ RESULT.json, WIKI_BATCHES.csv, GHCN_FAR_DISTANCE.csv, SCRATCH_CHECK.csv
"""
import datetime
import glob
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(globals().get('ROOT_DIR') or pathlib.Path(__file__).resolve().parents[1])
OUT = ROOT / 'evidence' / 'decontamination_share_v03'
SEED = 20261219
DRAWS = 10000
FAMILIES = ['chronos2', 'timesfm25', 'moirai2', 'tirex']
GROUPS = {'S': ['S'], 'L': ['L'], 'Q': ['Q'], 'half': ['Z', 'Z_complement', 'R']}
BANDS = [(0, 300), (300, 600), (600, 1200), (1200, 1e9)]
INPUTS = {}


def read(rel):
    p = ROOT / rel
    INPUTS[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def q95(a):
    lo, hi = np.quantile(a, [0.025, 0.975])
    return [float(lo), float(hi)]


def wiki(rng):
    v2 = pd.read_csv(read('evidence/decontamination_share_v02/TREND.csv'))
    rows = []
    for label, batches in [('batch2', ['batch2']), ('block1', ['block1']), ('all16', ['batch2', 'block1'])]:
        tabs = {}
        for m in FAMILIES:
            d = pd.read_csv(read(f'evidence/tpami_main_wiki_v01/{m}/RECORDS.csv'))
            d = d[(d.metric == 'scaled_mae') & (d.scope == 'overall') & (d.control == 'C') & d.batch.isin(batches)]
            tabs[m] = {g: d[d.policy.isin(p)].groupby('world')[['tau', 'sigma_X', 'sigma_far']].mean() for g, p in GROUPS.items()}
            assert all((d[d.policy.isin(p)].groupby('world').size() == len(p)).all() for p in GROUPS.values())
        worlds = sorted(tabs[FAMILIES[0]]['S'].index)
        idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
        for m in FAMILIES:
            t = {g: tabs[m][g].loc[worlds] for g in GROUPS}
            gain = {g: -t[g].sigma_X.to_numpy() for g in GROUPS}
            row = {'worlds': label, 'n_worlds': len(worlds), 'member': m}
            for g in GROUPS:
                row[f'remaining_gain_{g}'] = float(gain[g].mean())
                row[f'lambda_X_{g}'] = float(t[g].sigma_X.mean() / t[g].tau.mean())
            dd = gain['half'][idx].mean(1) - gain['S'][idx].mean(1)
            row['gain_change_S_to_half'] = float(gain['half'].mean() - gain['S'].mean())
            row['gain_change_interval'] = q95(dd)
            row['rose'] = bool(row['gain_change_interval'][0] > 0)
            for g in ['S', 'L', 'Q']:
                tau, far = t[g].tau.to_numpy(), t[g].sigma_far.to_numpy()
                row[f'lambda_far_{g}'] = float(far.mean() / tau.mean())
                row[f'lambda_far_{g}_interval'] = q95(far[idx].mean(1) / tau[idx].mean(1))
            if label == 'batch2':
                for g in GROUPS:
                    r2 = v2[(v2.experiment == 'wikipedia') & (v2.member == m) & (v2.group == g)].iloc[0]
                    assert abs(r2.remaining_gain - row[f'remaining_gain_{g}']) < 1e-12 and abs(r2.lambda_X - row[f'lambda_X_{g}']) < 1e-12
            rows.append(row)
    return rows


def hav(a, b):
    la1, lo1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    la2, lo2 = np.radians(b[:, 0])[None, :], np.radians(b[:, 1])[None, :]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(h))


def ghcn(rng):
    loc = {s['id']: (s['lat'], s['lon']) for s in json.loads(read('data/domains_v02/ghcn/acquisition/candidates.json').read_text())['stations']}
    rec = pd.read_csv(read('evidence/tpami_domain_v01/ghcn/chronos2/RECORDS.csv'))
    worlds = sorted(rec.world.unique())
    units = []
    for w in worlds:
        meta = json.loads(read(f'data/domains_v02/ghcn/worlds/{w}/world_metadata.json').read_text())
        assert [u['pair_id'] for u in meta['units']] == [i // 2 for i in range(64)]
        xy = np.array([loc[u['station']] for u in meta['units']])
        dist = hav(xy, xy)
        with np.load(read(f'data/domains_v02/ghcn/worlds/{w}/assignments.npz'), allow_pickle=False) as z:
            masks = {k: z[k].astype(bool) for k in ['S', 'L', 'Q']}
        with np.load(read(f'data/domains_v02/ghcn/worlds/{w}/evaluation.npz'), allow_pickle=False) as z:
            tgt = z['pre_target'].astype(np.float64)
        loss = {}
        for fam in FAMILIES:
            for pol in ['C', 'S', 'L', 'Q']:
                hits = glob.glob(str(ROOT / f'evidence/tpami_domain_v01/run_copies/tpami_domain_{fam}_ghcn_*/out/jobs/train_{fam}_ghcn_{w}_{pol}/predictions.npz'))
                assert len(hits) == 1
                with np.load(read(str(pathlib.Path(hits[0]).relative_to(ROOT))), allow_pickle=False) as z:
                    loss[fam, pol] = np.abs(z['median'].astype(np.float64)[0] - tgt).mean(axis=1)
        twin = np.arange(64) ^ 1
        for pol in ['S', 'L', 'Q']:
            m = masks[pol]
            far = np.flatnonzero(~m & ~m[twin])
            near = dist[np.ix_(far, np.flatnonzero(m))].min(axis=1)
            for u, dkm in zip(far, near):
                units.append({'world': w, 'policy': pol, 'unit': int(u), 'km_to_nearest_exposed': float(dkm),
                              **{f'change_{fam}': float(loss[fam, pol][u] - loss[fam, 'C'][u]) for fam in FAMILIES}})
    U = pd.DataFrame(units)
    U['change'] = U[[f'change_{f}' for f in FAMILIES]].mean(axis=1)
    U['band'] = pd.cut(U.km_to_nearest_exposed, [b[0] for b in BANDS] + [BANDS[-1][1]], right=False, labels=[f'{a:g}-{b:g}' for a, b in BANDS])
    widx = {w: i for i, w in enumerate(worlds)}
    U['wi'] = U.world.map(widx)
    idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
    counts = np.stack([np.bincount(r, minlength=len(worlds)) for r in idx])          # how often each world is drawn
    rows = []
    for pol in ['S', 'L', 'Q']:
        x = U[U.policy == pol]
        rows.append({'kind': 'distance', 'policy': pol, 'units': len(x), 'median_km': float(x.km_to_nearest_exposed.median()),
                     'share_within_300km': float((x.km_to_nearest_exposed < 300).mean()), 'mean_change_all_far_units': float(x.change.mean())})
    cell = {}
    for band in U.band.cat.categories:
        for pol in ['S', 'L', 'Q']:
            x = U[(U.policy == pol) & (U.band == band)]
            sums = np.bincount(x.wi, weights=x.change, minlength=len(worlds)); ns = np.bincount(x.wi, minlength=len(worlds))
            with np.errstate(invalid='ignore', divide='ignore'):
                draws = (counts @ sums) / (counts @ ns)
            cell[band, pol] = draws
            rows.append({'kind': 'band', 'band_km': band, 'policy': pol, 'units': int(ns.sum()), 'worlds_with_units': int((ns > 0).sum()),
                         'mean_change': float(sums.sum() / ns.sum()) if ns.sum() else None,
                         'interval': q95(draws[np.isfinite(draws)]) if ns.sum() else None})
        for a, b in [('S', 'L'), ('L', 'Q'), ('S', 'Q')]:
            dd = cell[band, b] - cell[band, a]
            ok = np.isfinite(dd)
            if ok.mean() > 0.95:
                pa, pb = [r for r in rows if r.get('kind') == 'band' and r.get('band_km') == band and r['policy'] in (a, b)]
                rows.append({'kind': 'band_difference', 'band_km': band, 'from': a, 'to': b,
                             'difference': pb['mean_change'] - pa['mean_change'], 'interval': q95(dd[ok]), 'draws_used': int(ok.sum())})
    return rows, U


def scratch():
    v1 = pd.read_csv(read('evidence/decontamination_share_v01/SHARES.csv'))
    rows = []
    for exp, rel in [('scratch_wikipedia', 'evidence/pretrain_scratch_v01/analysis/RESULT.json'),
                     ('scratch_streamflow', 'evidence/pretrain_scratch_usgs_v01/analysis/RESULT.json')]:
        r = json.loads(read(rel).read_text(encoding='utf-8'))
        pw = pd.DataFrame({w: v['Q'] for w, v in r['per_world'].items()}).T.astype(float)
        assert np.allclose(pw.sigma_X, (pw.sigma_sib + 2 * pw.sigma_far) / 3, atol=1e-12)
        tau, sx, far = pw.tau.mean(), pw.sigma_X.mean(), pw.sigma_far.mean()
        I = (tau + 3 * sx) / 4
        row = {'experiment': exp, 'n_worlds': len(pw), 'share_removed': float(1 - abs(sx) / abs(I)), 'share_removed_far': float(1 - abs(far) / abs(I))}
        old = v1[(v1.experiment == exp) & (v1.group == 'Q')].iloc[0]
        row['matches_first_version'] = bool(len(pw) == old.n_worlds and abs(row['share_removed'] - old.share_removed) < 1e-12
                                           and abs(row['share_removed_far'] - old.share_removed_far) < 1e-12)
        rows.append(row)
    return rows


def main():
    rng = np.random.default_rng(SEED)
    wiki_rows = wiki(rng)
    ghcn_rows, U = ghcn(rng)
    scratch_rows = scratch()
    W, G, S = pd.DataFrame(wiki_rows), pd.DataFrame(ghcn_rows), pd.DataFrame(scratch_rows)
    if globals().get('DRY_RUN'):
        return W, G, S, U
    OUT.mkdir(parents=False, exist_ok=False)
    W.to_csv(OUT / 'WIKI_BATCHES.csv', index=False)
    G.to_csv(OUT / 'GHCN_FAR_DISTANCE.csv', index=False)
    S.to_csv(OUT / 'SCRATCH_CHECK.csv', index=False)
    result = {'result_id': 'decontamination_share_v03', 'status': 'post hoc, exploratory',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'script': 'scripts/decontamination_share_v03.py', 'script_sha256': globals().get('SCRIPT_SOURCE_SHA256'),
              'earlier_versions': 'scripts/decontamination_share_v01.py, _v02.py and their outputs, unchanged',
              'seed': SEED, 'draws': DRAWS, 'inputs_sha256': INPUTS, 'wikipedia': wiki_rows, 'ghcn_far_units': ghcn_rows, 'scratch': scratch_rows}
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=float) + '\n', encoding='utf-8')
    return W, G, S, U


WIKI3, GHCN3, SCRATCH3, UNITS3 = main()
