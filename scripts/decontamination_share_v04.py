"""Decontamination share, fourth version: sources of the rise of the remaining gain in the two station domains, and the
WinoGrande format rows of the Hubble table. Post hoc and exploratory; reads finished records, saved predictions and the
public table, trains and evaluates nothing. Versions 1 to 3 are kept as they are.

A. Station domains (streamflow, temperature), saturations 1/16, 1/8, 1/4 (at 1/2 no unexposed unit lacks an exposed
   sibling). Unit change = assignment minus sham control in scaled MAE (the paper's main metric; temperature also in
   degrees C), averaged over the four families; gain = minus change. Unexposed units are siblings of exposed units
   (share w = 1/15, 1/7, 1/3) or far units. Remaining gain G = w g_sib + (1 - w) g_far, g_far = sum_b p_b g_b over bands b
   of far units. Between two saturations the change splits exactly (midpoint weights) into
     sibling share     dw (mean g_sib - mean g_far)
     sibling gain      mean w * d g_sib
     band composition  (1 - mean w) sum_b d p_b * mean g_b
     within bands      (1 - mean w) sum_b mean p_b * d g_b
   Bands: great-circle distance of a far unit to the nearest exposed unit of its world (0-300, 300-600, 600-1200, 1200+ km),
   or the highest correlation of its pre-context vector with an exposed unit (the paper's similarity measure,
   unit_vectors of scripts/analyze_tpami_domain_v01.py), cut at the quartiles of that correlation over the far units of the
   domain at the three saturations. Unit means pooled over worlds (every world has the same number of units of each kind).
   Intervals: worlds resampled, the same draws for every saturation and term (10,000 draws); a band empty at one level of
   a draw takes the gain of the other level (counted).
B. Hubble public table, WinoGrande rows: ordinary rows (format of insertion = format of test) and cross-format rows
   (winogrande_mcq_on_infill: items inserted as infill, tested as multiple choice; winogrande_infill_on_mcq the
   reverse), contrasts K1-K7: gain on inserted items, change on never-inserted items (sigma_X, points, positive = better),
   change on all items (I), D = |sigma_X| - |I| (positive: further from the control after deletion), standard errors from
   the table, and the run-to-run scale of the row from the registered re-analysis. Also, for the primary contrasts, the
   count of rows further from the control by task.
Outputs: evidence/decontamination_share_v04/ RESULT.json, STATION_DECOMPOSITION.csv, STATION_BANDS.csv, HUBBLE_FORMATS.csv
"""
import datetime
import glob
import hashlib
import json
import math
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(globals().get('ROOT_DIR') or pathlib.Path(__file__).resolve().parents[1])
OUT = ROOT / 'evidence' / 'decontamination_share_v04'
SEED = 20261220
DRAWS = 10000
FAMILIES = ['chronos2', 'timesfm25', 'moirai2', 'tirex']
LEVELS = ['S', 'L', 'Q']
W = {'S': 4 / 60, 'L': 8 / 56, 'Q': 16 / 48}
STEPS = [('S', 'L'), ('L', 'Q'), ('S', 'Q')]
DIST_EDGES = [0, 300, 600, 1200, np.inf]
DOMAINS = {'usgs': dict(name='streamflow', cand='data/domains_v01/usgs/acquisition/candidates.json', build='data/domains_v02/usgs/world_build_v02.json',
                        transform=lambda a: np.log1p(np.clip(a, 0.0, None)), metrics=['scaled_mae']),
           'ghcn': dict(name='temperature', cand='data/domains_v02/ghcn/acquisition/candidates.json', build='data/domains_v02/ghcn/world_build_v02.json',
                        transform=lambda a: a, metrics=['scaled_mae', 'mae'])}
HUBBLE = 'evidence/hubble_table_reanalysis_v01/RESULT.json'
HUBBLE_TABLE = ('data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/'
                'f9abf4b7cf75eef99053f9325a94ca1d20628d74/plotting_data/testset.csv')
COUNTS = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
FORMAT_ROWS = {'winogrande_infill': ('infill', 'infill'), 'winogrande_mcq_on_infill': ('infill', 'multiple choice'),
               'winogrande_mcq': ('multiple choice', 'multiple choice'), 'winogrande_infill_on_mcq': ('multiple choice', 'infill')}
TASKS = ['popqa', 'mmlu', 'hellaswag', 'piqa', 'winogrande_infill', 'winogrande_mcq']
INPUTS = {}


def read(rel):
    p = ROOT / rel
    INPUTS[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def q95(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    lo, hi = np.quantile(a, [0.025, 0.975])
    return [float(lo), float(hi)]


def unit_vectors(pre_context, transform):
    """Copy of unit_vectors in scripts/analyze_tpami_domain_v01.py (weekday removal, first differences, unit norm)."""
    a = transform(np.asarray(pre_context, dtype=np.float64)).copy()
    assert a.shape == (64, 128) and np.isfinite(a).all()
    for d in range(7):
        a[:, d::7] -= a[:, d::7].mean(axis=1, keepdims=True)
    u = np.diff(a, axis=1)
    u -= u.mean(axis=1, keepdims=True)
    norm = np.sqrt((u * u).sum(axis=1))
    return np.where(norm[:, None] > 0, u / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def haversine(xy):
    la, lo = np.radians(xy[:, 0]), np.radians(xy[:, 1])
    h = np.sin((la[None] - la[:, None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[None] - lo[:, None]) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(h))


def station_units(dom):
    cfg = DOMAINS[dom]
    build = json.loads(read(cfg['build']).read_text())
    cand_path = read(cfg['cand'])
    assert hashlib.sha256(cand_path.read_bytes()).hexdigest() == build['acquisition']['files']['candidates.json']
    loc = {s['id']: (float(s['lat']), float(s['lon'])) for s in json.loads(cand_path.read_text())['stations']}
    worlds = sorted(pd.read_csv(read(f'evidence/tpami_domain_v01/{dom}/chronos2/RECORDS.csv')).world.unique())
    rows = []
    for w in worlds:
        meta = json.loads(read(f'data/domains_v02/{dom}/worlds/{w}/world_metadata.json').read_text())
        assert [u['pair_id'] for u in meta['units']] == [i // 2 for i in range(64)]
        xy = np.array([loc[u['station']] for u in meta['units']])
        dist = haversine(xy)
        with np.load(read(f'data/domains_v02/{dom}/worlds/{w}/assignments.npz'), allow_pickle=False) as z:
            masks = {k: z[k].astype(bool) for k in LEVELS}
        with np.load(read(f'data/domains_v02/{dom}/worlds/{w}/evaluation.npz'), allow_pickle=False) as z:
            tgt = z['pre_target'].astype(np.float64)
            scale = z['scale_lag7_fixed_pre_context'].astype(np.float64)
            U = unit_vectors(z['pre_context'], cfg['transform'])
        corr = U @ U.T
        loss = {}
        for fam in FAMILIES:
            for pol in ['C'] + LEVELS:
                hits = glob.glob(str(ROOT / f'evidence/tpami_domain_v01/run_copies/tpami_domain_{fam}_{dom}_*/out/jobs/train_{fam}_{dom}_{w}_{pol}/predictions.npz'))
                assert len(hits) == 1, (dom, fam, w, pol)
                with np.load(read(str(pathlib.Path(hits[0]).relative_to(ROOT))), allow_pickle=False) as z:
                    mae = np.abs(z['median'].astype(np.float64)[0] - tgt).mean(axis=1)
                loss[fam, pol] = {'mae': mae, 'scaled_mae': mae / scale}
        twin = np.arange(64) ^ 1
        for pol in LEVELS:
            m = masks[pol]
            ex = np.flatnonzero(m)
            for u in np.flatnonzero(~m):
                kind = 'sib' if m[twin[u]] else 'far'
                row = {'domain': dom, 'world': w, 'level': pol, 'unit': int(u), 'kind': kind,
                       'km_nearest_exposed': float(dist[u, ex].min()), 'corr_best_exposed': float(corr[u, ex].max())}
                for met in cfg['metrics']:
                    row[f'gain_{met}'] = float(np.mean([-(loss[f, pol][met][u] - loss[f, 'C'][met][u]) for f in FAMILIES]))
                    for f in FAMILIES:
                        row[f'gain_{met}_{f}'] = float(-(loss[f, pol][met][u] - loss[f, 'C'][met][u]))
                rows.append(row)
    return pd.DataFrame(rows), worlds


def check_against_records(U, dom, worlds):
    """Unit means pooled over worlds must equal the record values (remaining gain, far gain) of every family."""
    worst = 0.0
    for f in FAMILIES:
        rec = pd.read_csv(read(f'evidence/tpami_domain_v01/{dom}/{f}/RECORDS.csv'))
        for met in DOMAINS[dom]['metrics']:
            r = rec[(rec.metric == met) & (rec.scope == 'overall') & (rec.control == 'C')]
            for pol in LEVELS:
                x = U[U.level == pol]
                rg = -r[r.policy == pol].set_index('world').loc[worlds, 'sigma_X'].mean()
                fg = -r[r.policy == pol].set_index('world').loc[worlds, 'sigma_far'].mean()
                worst = max(worst, abs(x[f'gain_{met}_{f}'].mean() - rg), abs(x[x.kind == 'far'][f'gain_{met}_{f}'].mean() - fg))
    assert worst < 1e-12, worst
    return worst


def decompose(U, worlds, col, band_col, rng_idx):
    """Exact midpoint decomposition of the change of the remaining gain between two saturations, with world-bootstrap
    intervals. Returns rows per step and the fallback count."""
    nW = len(worlds)
    wi = U.world.map({w: i for i, w in enumerate(worlds)}).to_numpy()
    counts = np.stack([np.bincount(r, minlength=nW) for r in rng_idx])          # draws x worlds
    one = np.ones((1, nW))
    bands = list(U[band_col].cat.categories)

    def sums(mask):
        s = np.bincount(wi[mask], weights=U[col].to_numpy()[mask], minlength=nW)
        n = np.bincount(wi[mask], minlength=nW).astype(float)
        return s, n

    stats = {}
    for lev in LEVELS:
        x = (U.level == lev).to_numpy()
        sib = sums(x & (U.kind == 'sib').to_numpy())
        far = {b: sums(x & (U.kind == 'far').to_numpy() & (U[band_col] == b).to_numpy()) for b in bands}
        stats[lev] = (sib, far)

    def values(cnt):
        out = {}
        for lev in LEVELS:
            (ss, ns), far = stats[lev]
            g_sib = (cnt @ ss) / (cnt @ ns)
            nb = {b: cnt @ far[b][1] for b in bands}
            tot = sum(nb.values())
            with np.errstate(invalid='ignore', divide='ignore'):
                gb = {b: (cnt @ far[b][0]) / nb[b] for b in bands}
            pb = {b: nb[b] / tot for b in bands}
            out[lev] = (g_sib, gb, pb)
        return out

    rows = []
    fallback = 0
    for cnt, tag in [(one, 'point'), (counts, 'draws')]:
        V = values(cnt)
        for a, b in STEPS:
            gs_a, gb_a, pb_a = V[a]
            gs_b, gb_b, pb_b = V[b]
            wa, wb = W[a], W[b]
            gfa = sum(pb_a[k] * np.nan_to_num(gb_a[k]) for k in bands)
            gfb = sum(pb_b[k] * np.nan_to_num(gb_b[k]) for k in bands)
            comp, within = 0.0, 0.0
            for k in bands:
                ga, gb_ = gb_a[k].copy(), gb_b[k].copy()
                miss_a, miss_b = ~np.isfinite(ga), ~np.isfinite(gb_)
                if tag == 'draws':
                    fallback += int((miss_a ^ miss_b).sum())
                ga = np.where(miss_a, gb_, ga)
                gb_ = np.where(miss_b, ga, gb_)
                ga, gb_ = np.nan_to_num(ga), np.nan_to_num(gb_)
                comp = comp + (pb_b[k] - pb_a[k]) * (ga + gb_) / 2
                within = within + (pb_a[k] + pb_b[k]) / 2 * (gb_ - ga)
            wbar = (wa + wb) / 2
            terms = {'sibling_share': (wb - wa) * ((gs_a + gs_b) / 2 - (gfa + gfb) / 2),
                     'sibling_gain': wbar * (gs_b - gs_a),
                     'band_composition': (1 - wbar) * comp,
                     'within_bands': (1 - wbar) * within}
            total = (wb * gs_b + (1 - wb) * gfb) - (wa * gs_a + (1 - wa) * gfa)
            terms['far_total'] = terms['band_composition'] + terms['within_bands']
            if tag == 'point':
                assert abs(sum(v for k, v in terms.items() if k != 'far_total') - total).max() < 1e-12
                rows.append({'step': f'{a}->{b}', 'total': float(np.squeeze(total)), 'far_gain_change': float(np.squeeze(gfb - gfa)),
                             **{k: float(np.squeeze(v)) for k, v in terms.items()},
                             **{f'share_{k}': float(np.squeeze(v / total)) for k, v in terms.items()}})
            else:
                r = next(x for x in rows if x['step'] == f'{a}->{b}')
                r['total_interval'] = q95(total)
                r['far_gain_change_interval'] = q95(gfb - gfa)
                for k, v in terms.items():
                    r[f'{k}_interval'] = q95(v)
                    r[f'share_{k}_interval'] = q95(v / total)
    return rows, fallback


def stations(rng):
    dec_rows, band_rows, checks = [], [], {}
    for dom in ['usgs', 'ghcn']:
        U, worlds = station_units(dom)
        checks[dom] = check_against_records(U, dom, worlds)
        far = U[U.kind == 'far']
        U['dist_band'] = pd.cut(U.km_nearest_exposed, DIST_EDGES, right=False, labels=['0-300', '300-600', '600-1200', '1200+'])
        cuts = np.quantile(far.corr_best_exposed, [0.25, 0.5, 0.75])
        U['corr_band'] = pd.cut(U.corr_best_exposed, [-np.inf, *cuts, np.inf], right=False, labels=['corr q1', 'corr q2', 'corr q3', 'corr q4'])
        idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
        for met in DOMAINS[dom]['metrics']:
            for band_col in ['dist_band', 'corr_band']:
                rows, fb = decompose(U, worlds, f'gain_{met}', band_col, idx)
                for r in rows:
                    r.update({'domain': DOMAINS[dom]['name'], 'metric': met, 'bands': band_col, 'fallback_draw_bands': fb, 'n_worlds': len(worlds)})
                dec_rows += rows
        for lev in LEVELS:
            f = U[(U.level == lev) & (U.kind == 'far')]
            band_rows.append({'domain': DOMAINS[dom]['name'], 'level': lev, 'summary': 'far units', 'units': len(f),
                              'median_km_nearest_exposed': float(f.km_nearest_exposed.median()),
                              'share_within_300km': float((f.km_nearest_exposed < 300).mean()),
                              'median_corr_best_exposed': float(f.corr_best_exposed.median()),
                              'corr_quartile_cuts': [float(c) for c in cuts]})
            for band_col in ['dist_band', 'corr_band']:
                for b in U[band_col].cat.categories:
                    x = f[f[band_col] == b]
                    for met in DOMAINS[dom]['metrics']:
                        band_rows.append({'domain': DOMAINS[dom]['name'], 'level': lev, 'summary': band_col, 'band': b, 'metric': met,
                                          'units': len(x), 'worlds_with_units': int(x.world.nunique()),
                                          'mean_gain': float(x[f'gain_{met}'].mean()) if len(x) else None})
    return dec_rows, band_rows, checks


def hubble():
    h = json.loads(read(HUBBLE).read_text(encoding='utf-8'))
    tab = pd.read_csv(read(HUBBLE_TABLE))
    N, n_ins = sum(COUNTS.values()), sum(v for k, v in COUNTS.items() if k)
    rows = []
    for k, c in h['contrasts'].items():
        ex = 'allegrolab__hubble-' + c['exposed'] + '-hf'
        ctl = ['allegrolab__hubble-' + x + '-hf' for x in c['control']]
        for row, (ins_fmt, test_fmt) in FORMAT_ROWS.items():
            a = tab[(tab.task == row) & (tab.metric == 'acc')]
            pe, se_e = a[a.model == ex].set_index('duplicates')['mean'] * 100, a[a.model == ex].set_index('duplicates')['sem'] * 100
            pc = sum(a[a.model == m].set_index('duplicates')['mean'] * 100 for m in ctl) / len(ctl)
            se_c = sum(a[a.model == m].set_index('duplicates')['sem'] * 100 for m in ctl) / len(ctl)
            assert sorted(pe.index) == sorted(COUNTS) and sorted(pc.index) == sorted(COUNTS)
            I = sum(COUNTS[l] * (pe.loc[l] - pc.loc[l]) for l in COUNTS) / N
            tau = sum(COUNTS[l] * (pe.loc[l] - pc.loc[l]) for l in COUNTS if l) / n_ins
            s = pe.loc[0] - pc.loc[0]
            if row in c['tasks']:
                d = c['tasks'][row]
                assert abs(I - d['inflation']) < 1e-9 and abs(s - d['s_far']['value']) < 1e-9 and abs(tau - d['levels']['all']['g']['value']) < 1e-9
            rows.append({'contrast': k, 'role': c['role'], 'row': row, 'inserted_as': ins_fmt, 'tested_as': test_fmt,
                         'tau': float(tau), 'sigma_X': float(s), 'sigma_X_se': float(math.sqrt(se_e.loc[0] ** 2 + se_c.loc[0] ** 2)),
                         'I': float(I), 'D': float(abs(s) - abs(I)), 'further_after_deletion': bool(abs(s) > abs(I)),
                         'run_scale_of_row': float(h['run_scale'][row]['delta_run'])})
    per_task = {}
    for k, c in h['contrasts'].items():
        if c['role'] != 'primary':
            continue
        for t in TASKS:
            d = c['tasks'][t]
            per_task.setdefault(t, 0)
            per_task[t] += int(abs(d['s_far']['value']) > abs(d['inflation']))
    return rows, per_task


def main():
    rng = np.random.default_rng(SEED)
    dec_rows, band_rows, checks = stations(rng)
    hub_rows, per_task = hubble()
    D, Bd, Hf = pd.DataFrame(dec_rows), pd.DataFrame(band_rows), pd.DataFrame(hub_rows)
    if globals().get('DRY_RUN'):
        return D, Bd, Hf, per_task, checks
    OUT.mkdir(parents=False, exist_ok=False)
    D.to_csv(OUT / 'STATION_DECOMPOSITION.csv', index=False)
    Bd.to_csv(OUT / 'STATION_BANDS.csv', index=False)
    Hf.to_csv(OUT / 'HUBBLE_FORMATS.csv', index=False)
    result = {'result_id': 'decontamination_share_v04', 'status': 'post hoc, exploratory',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'script': 'scripts/decontamination_share_v04.py', 'script_sha256': globals().get('SCRIPT_SOURCE_SHA256'),
              'earlier_versions': 'scripts/decontamination_share_v01.py to _v03.py and their outputs, unchanged',
              'seed': SEED, 'draws': DRAWS, 'record_checks_max_abs_difference': checks, 'inputs_sha256': INPUTS,
              'station_decomposition': dec_rows, 'station_bands': band_rows, 'hubble_formats': hub_rows,
              'hubble_primary_further_by_task': per_task}
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=float) + '\n', encoding='utf-8')
    return D, Bd, Hf, per_task, checks


DEC4, BANDS4, HUBF4, PERTASK4, CHECKS4 = main()
