"""Decontamination share, fifth version. Post hoc and exploratory; reads finished records, saved predictions and the
public Hubble table, trains and evaluates nothing. Versions 1 to 4 and their outputs are kept as they are.

A. Station domains (streamflow, temperature), comparison between domains; scaled MAE averaged over the four families,
   saturations 1/16, 1/8, 1/4. The functions of scripts/decontamination_share_v04.py are reused unchanged (the file is
   checked by its SHA-256 and run without its last line), and the world-bootstrap draws are those of version 4 (same
   seed, same order of draws), so each domain's intervals equal those of version 4 (checked). The two domains are
   resampled independently; a difference between domains is taken draw by draw.
   A1 Far share: far-unit term (band composition + within bands) / change of the remaining gain, every step;
      difference temperature minus streamflow.
   A2 Common correlation bands: cutpoints at the quartiles of the highest correlation of a far unit with an exposed unit,
      over the far units of both domains at the three saturations, each domain weighted equally; the two lowest bands
      merged, because at 1/4 the temperature domain has a far unit in the lowest band in one world of 12. Each domain's
      exact decomposition with these bands; per band the change of the far-unit gain; the within-band term with weights
      common to both domains (each band's share of far units, averaged over the two domains and the two saturations of
      the step); differences temperature minus streamflow.
B. Hubble public table, WinoGrande with both members of every minimal pair. The evaluation code scores every row and
   its paired example (hubble-lm-eval-tasks/winogrande_hubble/utils.py, process_docs, commit f9abf4b7); the table holds
   the paired examples in the rows named _paired, with the level of their partner (re-analysis design v01, section 4).
   Per item set 16,002 items: 4,001 inserted first members, 4,001 never-inserted second members of inserted pairs
   (siblings), 8,000 members of the pairs of which neither was inserted (far). Full-benchmark change I over the 16,002
   items. Deleting the inserted items leaves 12,001 items; deleting the inserted items and their pair partners leaves
   the 8,000 far items. D = |change on the items left| - |I| (points; positive: further from the control after
   deletion). Contrasts K1-K7; metric acc, and as a sensitivity the other metrics of the table (acc_norm for the rows
   tested as infill, acc_mutual_info). Also the first-member version of version 4 (8,001 items) and the run-to-run
   scale of every item set with the definition of the re-analysis (root mean square of the differences of the placebo
   pair and of the exposed pair of 1B/100B models).
C. Station domains, the same two deletion strategies at 1/16, 1/8, 1/4 (scaled MAE, family average; gain = minus the
   change against the sham control): gain on all units (I), after deleting the exposed units (sigma_X), after deleting
   the exposed units and their siblings (sigma_far); D and the share removed 1 - |remaining| / |I| for each strategy;
   world-bootstrap intervals with the draws of version 4.
Outputs: evidence/decontamination_share_v05/ RESULT.json, FAR_SHARE_DIFFERENCE.csv, COMMON_BANDS.csv,
COMMON_BANDS_BY_BAND.csv, STATION_STRATEGIES.csv, HUBBLE_FULL_PAIRS.csv
"""
import datetime
import hashlib
import json
import math
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(globals().get('ROOT_DIR') or pathlib.Path(__file__).resolve().parents[1])
OUT = ROOT / 'evidence' / 'decontamination_share_v05'
V04 = 'scripts/decontamination_share_v04.py'
V04_SHA256 = '8f3003a1313692ad92a6561416ff81a92c6b4581629a9904206d574c20020901'
V04_LAST = '\nDEC4, BANDS4, HUBF4, PERTASK4, CHECKS4 = main()'
V04_DECOMPOSITION = 'evidence/decontamination_share_v04/STATION_DECOMPOSITION.csv'
V04_HUBBLE = 'evidence/decontamination_share_v04/HUBBLE_FORMATS.csv'
REANALYSIS = 'evidence/hubble_table_reanalysis_v01/RESULT.json'
DOMS = ['usgs', 'ghcn']
MET = 'scaled_mae'
PLACEBO_PAIR = ('1b-100b_toks-interference_copyright', '1b-100b_toks-interference_privacy')
EXPOSED_PAIR = ('1b-100b_toks-perturbed', '1b-100b_toks-interference_testset')
INPUTS = {}


def read(rel):
    p = ROOT / rel
    INPUTS[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def load_v04():
    p = read(V04)
    assert INPUTS[V04] == V04_SHA256
    text = p.read_bytes().decode('utf-8')
    body, sep, rest = text.rpartition(V04_LAST)
    assert sep and rest.strip() == ''
    g = {'__name__': 'decontamination_share_v04_functions', 'ROOT_DIR': str(ROOT), '__file__': str(p)}
    exec(compile(body, str(p), 'exec'), g)
    return g


G4 = load_v04()
LEVELS, W, STEPS, DRAWS, SEED, FAMILIES = (G4[k] for k in ('LEVELS', 'W', 'STEPS', 'DRAWS', 'SEED', 'FAMILIES'))
COUNTS, FORMAT_ROWS, HUBBLE_TABLE = G4['COUNTS'], G4['FORMAT_ROWS'], G4['HUBBLE_TABLE']
NAMES = {'usgs': 'streamflow', 'ghcn': 'temperature'}
q95 = G4['q95']


# ----------------------------------------------------------------------------------------------- A and C: stations
def station_data():
    data = {}
    rng = np.random.default_rng(SEED)                    # same seed and order of draws as version 4
    for dom in DOMS:
        U, worlds = G4['station_units'](dom)
        G4['check_against_records'](U, dom, worlds)
        far = U[U.kind == 'far']
        U['dist_band'] = pd.cut(U.km_nearest_exposed, G4['DIST_EDGES'], right=False, labels=['0-300', '300-600', '600-1200', '1200+'])
        cuts = np.quantile(far.corr_best_exposed, [0.25, 0.5, 0.75])
        U['corr_band'] = pd.cut(U.corr_best_exposed, [-np.inf, *cuts, np.inf], right=False, labels=['corr q1', 'corr q2', 'corr q3', 'corr q4'])
        idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
        cnt = np.stack([np.bincount(r, minlength=len(worlds)) for r in idx]).astype(float)
        data[dom] = dict(U=U, worlds=worlds, cnt=cnt)
    return data


def level_stats(U, worlds, col, band_col):
    nW = len(worlds)
    wi = U.world.map({w: i for i, w in enumerate(worlds)}).to_numpy()
    v = U[col].to_numpy()
    bands = list(U[band_col].cat.categories)

    def sums(mask):
        return np.bincount(wi[mask], weights=v[mask], minlength=nW), np.bincount(wi[mask], minlength=nW).astype(float)

    st = {}
    for lev in LEVELS:
        x = (U.level == lev).to_numpy()
        st[lev] = (sums(x & (U.kind == 'sib').to_numpy()),
                   {b: sums(x & (U.kind == 'far').to_numpy() & (U[band_col] == b).to_numpy()) for b in bands})
    return st, bands


def step_terms(st, bands, cnt, a, b):
    """The arithmetic of version 4's decomposition for one step and a matrix of world weights (rows: point or draws),
    returning arrays, the change of the far-unit gain in every band and the mean band shares."""
    V = {}
    for lev in (a, b):
        (ss, ns), far = st[lev]
        g_sib = (cnt @ ss) / (cnt @ ns)
        nb = {k: cnt @ far[k][1] for k in bands}
        tot = sum(nb.values())
        with np.errstate(invalid='ignore', divide='ignore'):
            gb = {k: (cnt @ far[k][0]) / nb[k] for k in bands}
        V[lev] = (g_sib, gb, {k: nb[k] / tot for k in bands})
    gs_a, gb_a, pb_a = V[a]
    gs_b, gb_b, pb_b = V[b]
    wa, wb = W[a], W[b]
    gfa = sum(pb_a[k] * np.nan_to_num(gb_a[k]) for k in bands)
    gfb = sum(pb_b[k] * np.nan_to_num(gb_b[k]) for k in bands)
    comp, within, fallback, dg, pbar = 0.0, 0.0, 0, {}, {}
    for k in bands:
        ga, gk = gb_a[k].copy(), gb_b[k].copy()
        miss_a, miss_b = ~np.isfinite(ga), ~np.isfinite(gk)
        fallback += int((miss_a ^ miss_b).sum())
        ga = np.where(miss_a, gk, ga)
        gk = np.where(miss_b, ga, gk)
        ga, gk = np.nan_to_num(ga), np.nan_to_num(gk)
        comp = comp + (pb_b[k] - pb_a[k]) * (ga + gk) / 2
        within = within + (pb_a[k] + pb_b[k]) / 2 * (gk - ga)
        dg[k], pbar[k] = gk - ga, (pb_a[k] + pb_b[k]) / 2
    wbar = (wa + wb) / 2
    t = {'sibling_share': (wb - wa) * ((gs_a + gs_b) / 2 - (gfa + gfb) / 2),
         'sibling_gain': wbar * (gs_b - gs_a),
         'band_composition': (1 - wbar) * comp,
         'within_bands': (1 - wbar) * within}
    t['far_total'] = t['band_composition'] + t['within_bands']
    t['total'] = (wb * gs_b + (1 - wb) * gfb) - (wa * gs_a + (1 - wa) * gfa)
    t['far_gain_change'] = gfb - gfa
    return t, dg, pbar, wbar, fallback


def one(d):
    return np.ones((1, len(d['worlds'])))


def pt(x):
    return float(np.squeeze(x))


def check_v04(data):
    """Recompute version 4's decomposition (scaled MAE, both band kinds, every step) and compare with its output."""
    ref = pd.read_csv(read(V04_DECOMPOSITION))
    ref = ref[ref.metric == MET]
    worst = 0.0
    for dom in DOMS:
        d = data[dom]
        for band_col in ['dist_band', 'corr_band']:
            st, bands = level_stats(d['U'], d['worlds'], 'gain_' + MET, band_col)
            for a, b in STEPS:
                p, *_ = step_terms(st, bands, one(d), a, b)
                q, *_ = step_terms(st, bands, d['cnt'], a, b)
                r = ref[(ref.domain == NAMES[dom]) & (ref.bands == band_col) & (ref.step == f'{a}->{b}')].iloc[0]
                for k in ['total', 'far_gain_change', 'sibling_share', 'sibling_gain', 'band_composition', 'within_bands', 'far_total']:
                    worst = max(worst, abs(pt(p[k]) - r[k]), *np.abs(np.array(q95(q[k])) - json.loads(r[k + '_interval'])))
                    if k not in ('total', 'far_gain_change'):
                        worst = max(worst, abs(pt(p[k] / p['total']) - r['share_' + k]),
                                    *np.abs(np.array(q95(q[k] / q['total'])) - json.loads(r['share_' + k + '_interval'])))
    assert worst < 1e-12, worst
    return worst


def far_share_difference(data):
    rows = []
    for a, b in STEPS:
        res = {}
        for dom in DOMS:
            d = data[dom]
            st, bands = level_stats(d['U'], d['worlds'], 'gain_' + MET, 'dist_band')
            p, *_ = step_terms(st, bands, one(d), a, b)
            q, *_ = step_terms(st, bands, d['cnt'], a, b)
            res[dom] = (p, q)
        row = {'step': f'{a}->{b}', 'metric': MET}
        for key in ['total', 'far_total']:
            for dom in DOMS:
                row[f'{key}_{NAMES[dom]}'] = pt(res[dom][0][key])
                row[f'{key}_{NAMES[dom]}_interval'] = q95(res[dom][1][key])
        for dom in DOMS:
            row[f'far_share_{NAMES[dom]}'] = pt(res[dom][0]['far_total'] / res[dom][0]['total'])
            row[f'far_share_{NAMES[dom]}_interval'] = q95(res[dom][1]['far_total'] / res[dom][1]['total'])
        sh = {dom: res[dom][1]['far_total'] / res[dom][1]['total'] for dom in DOMS}
        row['far_share_difference_temperature_minus_streamflow'] = row['far_share_temperature'] - row['far_share_streamflow']
        row['far_share_difference_interval'] = q95(sh['ghcn'] - sh['usgs'])
        row['far_share_difference_draws_temperature_higher'] = float(np.mean(sh['ghcn'] > sh['usgs']))
        rows.append(row)
    return rows


def weighted_quartiles(data):
    vals, wts = [], []
    for dom in DOMS:
        f = data[dom]['U']
        f = f[f.kind == 'far'].corr_best_exposed.to_numpy()
        vals.append(f)
        wts.append(np.full(len(f), 0.5 / len(f)))
    x, w = np.concatenate(vals), np.concatenate(wts)
    o = np.argsort(x, kind='stable')
    x, cw = x[o], np.cumsum(w[o])
    return [float(x[np.searchsorted(cw, p)]) for p in (0.25, 0.5, 0.75)]


def common_bands(data):
    q = weighted_quartiles(data)
    labels4 = ['c1', 'c2', 'c3', 'c4']
    counts = {}
    for dom in DOMS:
        U = data[dom]['U']
        far = U[U.kind == 'far']
        b4 = pd.cut(far.corr_best_exposed, [-np.inf, *q, np.inf], right=False, labels=labels4)
        counts[NAMES[dom]] = {lev: {'units': {l: int(((far.level == lev) & (b4 == l)).sum()) for l in labels4},
                                    'worlds_with_units': {l: int(far[(far.level == lev) & (b4 == l)].world.nunique()) for l in labels4}}
                              for lev in LEVELS}
        U['common_band'] = pd.cut(U.corr_best_exposed, [-np.inf, q[1], q[2], np.inf], right=False,
                                  labels=[f'below {q[1]:.3f}', f'{q[1]:.3f}-{q[2]:.3f}', f'{q[2]:.3f} and above'])
    dec, by_band = [], []
    for a, b in STEPS:
        res = {}
        for dom in DOMS:
            d = data[dom]
            st, bands = level_stats(d['U'], d['worlds'], 'gain_' + MET, 'common_band')
            res[dom] = (step_terms(st, bands, one(d), a, b), step_terms(st, bands, d['cnt'], a, b), bands)
        bands = res['usgs'][2]
        common_w = {k: (pt(res['usgs'][0][2][k]) + pt(res['ghcn'][0][2][k])) / 2 for k in bands}
        std = {}
        for dom in DOMS:
            (p, dgp, pbp, wbar, _), (q_, dgq, pbq, _, fb), _ = res[dom]
            row = {'step': f'{a}->{b}', 'domain': NAMES[dom], 'metric': MET, 'bands': 'common correlation bands', 'fallback_draw_bands': fb}
            for k in ['total', 'far_gain_change', 'sibling_share', 'sibling_gain', 'band_composition', 'within_bands', 'far_total']:
                row[k], row[k + '_interval'] = pt(p[k]), q95(q_[k])
                if k not in ('total', 'far_gain_change'):
                    row['share_' + k], row['share_' + k + '_interval'] = pt(p[k] / p['total']), q95(q_[k] / q_['total'])
            sp = (1 - wbar) * sum(common_w[k] * dgp[k] for k in bands)
            sq = (1 - wbar) * sum(common_w[k] * dgq[k] for k in bands)
            std[dom] = (sp, sq)
            row['within_bands_common_weights'], row['within_bands_common_weights_interval'] = pt(sp), q95(sq)
            dec.append(row)
            for k in bands:
                by_band.append({'step': f'{a}->{b}', 'domain': NAMES[dom], 'band': k, 'mean_share_of_far_units': pt(pbp[k]),
                                'common_weight': common_w[k], 'far_gain_change_in_band': pt(dgp[k]), 'far_gain_change_in_band_interval': q95(dgq[k])})
        for k in bands:
            by_band.append({'step': f'{a}->{b}', 'domain': 'temperature minus streamflow', 'band': k, 'common_weight': common_w[k],
                            'far_gain_change_in_band': pt(res['ghcn'][0][1][k]) - pt(res['usgs'][0][1][k]),
                            'far_gain_change_in_band_interval': q95(res['ghcn'][1][1][k] - res['usgs'][1][1][k])})
        diff = {'step': f'{a}->{b}', 'domain': 'temperature minus streamflow', 'metric': MET, 'bands': 'common correlation bands'}
        for key, i in [('within_bands', None), ('band_composition', None), ('far_total', None)]:
            diff[key] = pt(res['ghcn'][0][0][key]) - pt(res['usgs'][0][0][key])
            diff[key + '_interval'] = q95(res['ghcn'][1][0][key] - res['usgs'][1][0][key])
        diff['within_bands_common_weights'] = pt(std['ghcn'][0]) - pt(std['usgs'][0])
        diff['within_bands_common_weights_interval'] = q95(std['ghcn'][1] - std['usgs'][1])
        dec.append(diff)
    return dec, by_band, q, counts


def station_strategies(data):
    rows, worst = [], 0.0
    for dom in DOMS:
        d = data[dom]
        recs = []
        for f in FAMILIES:
            r = pd.read_csv(read(f'evidence/tpami_domain_v01/{dom}/{f}/RECORDS.csv'))
            recs.append(r[(r.metric == MET) & (r.scope == 'overall') & (r.control == 'C') & r.policy.isin(LEVELS)].assign(family=f))
        R = pd.concat(recs)
        n = R.n_exposed + R.n_sib + R.n_far
        worst = max(worst, float(np.abs(R.I - (R.n_exposed * R.tau + (R.n_sib + R.n_far) * R.sigma_X) / n).max()),
                    float(np.abs(R.sigma_X - (R.n_sib * R.sigma_sib + R.n_far * R.sigma_far) / (R.n_sib + R.n_far)).max()))
        for lev in LEVELS:
            x = R[R.policy == lev]
            assert (x.groupby('world').size().loc[d['worlds']] == len(FAMILIES)).all()
            m = x.groupby('world')[['tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'I']].mean().loc[d['worlds']]
            g = {k: -m[k].to_numpy() for k in m.columns}          # gain = minus the change of the loss

            def stat(c):
                v = {k: (c @ g[k]) / c.sum(axis=1) for k in g}
                out = {'gain_all_units': v['I'], 'gain_exposed': v['tau'], 'gain_siblings': v['sigma_sib'],
                       'gain_after_deleting_exposed': v['sigma_X'], 'gain_after_deleting_exposed_and_siblings': v['sigma_far']}
                out['D_deleting_exposed'] = np.abs(v['sigma_X']) - np.abs(v['I'])
                out['D_deleting_exposed_and_siblings'] = np.abs(v['sigma_far']) - np.abs(v['I'])
                out['share_removed_deleting_exposed'] = 1 - np.abs(v['sigma_X']) / np.abs(v['I'])
                out['share_removed_deleting_exposed_and_siblings'] = 1 - np.abs(v['sigma_far']) / np.abs(v['I'])
                out['extra_share_removed_by_siblings'] = out['share_removed_deleting_exposed_and_siblings'] - out['share_removed_deleting_exposed']
                return out

            p, q = stat(one(d)), stat(d['cnt'])
            row = {'domain': NAMES[dom], 'level': lev, 'pi': {'S': 1 / 16, 'L': 1 / 8, 'Q': 1 / 4}[lev], 'metric': MET, 'n_worlds': len(d['worlds']),
                   'units_exposed_siblings_far': [int(x.n_exposed.iloc[0]), int(x.n_sib.iloc[0]), int(x.n_far.iloc[0])]}
            for k in p:
                row[k], row[k + '_interval'] = pt(p[k]), q95(q[k])
            rows.append(row)
    assert worst < 1e-12, worst
    return rows, worst


# ----------------------------------------------------------------------------------------------- B: Hubble full pairs
def hubble_full_pairs():
    h = json.loads(read(REANALYSIS).read_text(encoding='utf-8'))
    tab = pd.read_csv(read(HUBBLE_TABLE))
    ref4 = pd.read_csv(read(V04_HUBBLE))
    n_ins, n0 = sum(v for k, v in COUNTS.items() if k), COUNTS[0]

    def means(row, metric, model):
        a = tab[(tab.task == row) & (tab.metric == metric) & (tab.model == 'allegrolab__hubble-' + model + '-hf')].set_index('duplicates')['mean'] * 100
        assert sorted(a.index) == sorted(COUNTS) and a.index.is_unique, (row, metric, model)
        return a

    def sets(first, paired):
        ins = sum(COUNTS[l] * first.loc[l] for l in COUNTS if l) / n_ins
        sib = sum(COUNTS[l] * paired.loc[l] for l in COUNTS if l) / n_ins
        f1, f2 = first.loc[0], paired.loc[0]
        far = (f1 + f2) / 2
        return {'inserted': ins, 'siblings': sib, 'far_first_members': f1, 'far_second_members': f2, 'far': far,
                'all_16002': (n_ins * ins + n_ins * sib + 2 * n0 * far) / (2 * (n_ins + n0)),
                'after_deleting_inserted_12001': (n_ins * sib + 2 * n0 * far) / (n_ins + 2 * n0),
                'first_members_8001': (n_ins * ins + n0 * f1) / (n_ins + n0),
                'second_members_8001': (n_ins * sib + n0 * f2) / (n_ins + n0)}

    def diffs(row, metric, model_a, models_b):
        fa, pa = means(row, metric, model_a), means(row + '_paired', metric, model_a)
        fb = sum(means(row, metric, m) for m in models_b) / len(models_b)
        pb = sum(means(row + '_paired', metric, m) for m in models_b) / len(models_b)
        return sets(fa - fb, pa - pb)

    metrics = {r: [m for m in ['acc', 'acc_norm', 'acc_mutual_info']
                   if all(((tab.task == x) & (tab.metric == m)).any() for x in (r, r + '_paired'))] for r in FORMAT_ROWS}
    run = {}
    for row in FORMAT_ROWS:
        for m in metrics[row]:
            dc, de = diffs(row, m, PLACEBO_PAIR[0], [PLACEBO_PAIR[1]]), diffs(row, m, EXPOSED_PAIR[0], [EXPOSED_PAIR[1]])
            run[row, m] = {k: math.sqrt((dc[k] ** 2 + de[k] ** 2) / 2) for k in dc}
    checks = {'first_member_rows_vs_version_4': 0.0, 'siblings_vs_reanalysis': 0.0, 'run_scale_vs_reanalysis': 0.0}
    for row in FORMAT_ROWS:
        checks['run_scale_vs_reanalysis'] = max(checks['run_scale_vs_reanalysis'], abs(run[row, 'acc']['first_members_8001'] - h['run_scale'][row]['delta_run']))
        if row + '_paired' in h['run_scale']:
            checks['run_scale_vs_reanalysis'] = max(checks['run_scale_vs_reanalysis'],
                                                    abs(run[row, 'acc']['second_members_8001'] - h['run_scale'][row + '_paired']['delta_run']))
    rows = []
    for K, c in h['contrasts'].items():
        for row, (ins_fmt, test_fmt) in FORMAT_ROWS.items():
            for m in metrics[row]:
                s = diffs(row, m, c['exposed'], c['control'])
                D_first = abs(s['far_first_members']) - abs(s['first_members_8001'])
                D_exp = abs(s['after_deleting_inserted_12001']) - abs(s['all_16002'])
                D_sib = abs(s['far']) - abs(s['all_16002'])
                if m == 'acc':
                    r4 = ref4[(ref4.contrast == K) & (ref4.row == row)].iloc[0]
                    checks['first_member_rows_vs_version_4'] = max(checks['first_member_rows_vs_version_4'], abs(s['inserted'] - r4.tau),
                                                                   abs(s['far_first_members'] - r4.sigma_X), abs(s['first_members_8001'] - r4.I), abs(D_first - r4.D))
                    t = c['tasks'].get(row)
                    if t and 's_pair0' in t:
                        checks['siblings_vs_reanalysis'] = max(checks['siblings_vs_reanalysis'], abs(s['siblings'] - t['levels']['all']['s_pair']['value']),
                                                               abs(s['far_second_members'] - t['s_pair0']['value']))
                rows.append({'contrast': K, 'role': c['role'], 'row': row, 'inserted_as': ins_fmt, 'tested_as': test_fmt, 'metric': m,
                             'change_inserted': s['inserted'], 'change_siblings': s['siblings'], 'change_far_first_members': s['far_first_members'],
                             'change_far_second_members': s['far_second_members'], 'change_far': s['far'], 'I_all_16002': s['all_16002'],
                             'change_after_deleting_inserted': s['after_deleting_inserted_12001'], 'change_after_deleting_inserted_and_pairs': s['far'],
                             'I_first_members_8001': s['first_members_8001'], 'D_first_members_version_4': D_first,
                             'D_deleting_inserted': D_exp, 'D_deleting_inserted_and_pairs': D_sib,
                             'run_scale_all_16002': run[row, m]['all_16002'], 'run_scale_after_deleting_inserted': run[row, m]['after_deleting_inserted_12001'],
                             'run_scale_far_8000': run[row, m]['far'], 'run_scale_first_members_8001': run[row, m]['first_members_8001']})
    assert max(checks.values()) < 1e-9, checks
    df = pd.DataFrame(rows)
    tallies = {}
    for role in ['primary', 'secondary']:
        for (row, m), g in df[df.role == role].groupby(['row', 'metric']):
            tallies[f'{role}/{row}/{m}'] = {
                'contrasts': int(len(g)),
                'further_first_members_version_4': int((g.D_first_members_version_4 > 0).sum()),
                'further_deleting_inserted': int((g.D_deleting_inserted > 0).sum()),
                'further_deleting_inserted_and_pairs': int((g.D_deleting_inserted_and_pairs > 0).sum()),
                'further_than_run_scale_deleting_inserted': int((g.D_deleting_inserted > g.run_scale_after_deleting_inserted).sum()),
                'further_than_run_scale_deleting_inserted_and_pairs': int((g.D_deleting_inserted_and_pairs > g.run_scale_far_8000).sum())}
    return rows, checks, tallies, {r: metrics[r] for r in metrics}


def main():
    data = station_data()
    v04_worst = check_v04(data)
    a1 = far_share_difference(data)
    a2, a2_bands, cuts, band_counts = common_bands(data)
    c_rows, c_worst = station_strategies(data)
    b_rows, b_checks, tallies, b_metrics = hubble_full_pairs()
    frames = {'FAR_SHARE_DIFFERENCE.csv': pd.DataFrame(a1), 'COMMON_BANDS.csv': pd.DataFrame(a2), 'COMMON_BANDS_BY_BAND.csv': pd.DataFrame(a2_bands),
              'STATION_STRATEGIES.csv': pd.DataFrame(c_rows), 'HUBBLE_FULL_PAIRS.csv': pd.DataFrame(b_rows)}
    result = {'result_id': 'decontamination_share_v05', 'status': 'post hoc, exploratory',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'script': 'scripts/decontamination_share_v05.py', 'script_sha256': globals().get('SCRIPT_SOURCE_SHA256'),
              'reuses': {'file': V04, 'sha256': V04_SHA256, 'what': 'functions, constants and bootstrap draws of version 4'},
              'earlier_versions': 'scripts/decontamination_share_v01.py to _v04.py and their outputs, unchanged',
              'seed': SEED, 'draws': DRAWS,
              'checks': {'version_4_decomposition_max_abs_difference': v04_worst, 'record_identities_max_abs_residual': c_worst, 'hubble': b_checks},
              'common_correlation_quartiles_equal_domain_weight': cuts, 'common_bands_used': 'two lowest quartile bands merged',
              'common_quartile_band_counts': band_counts, 'hubble_metrics_by_row': b_metrics,
              'far_share_difference': a1, 'common_bands': a2, 'common_bands_by_band': a2_bands,
              'station_strategies': c_rows, 'hubble_full_pairs_tallies': tallies, 'hubble_full_pairs': b_rows,
              'inputs_sha256': {**G4['INPUTS'], **INPUTS}}
    if globals().get('DRY_RUN'):
        return frames, result
    OUT.mkdir(parents=False, exist_ok=False)
    for name, df in frames.items():
        df.to_csv(OUT / name, index=False)
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=float) + '\n', encoding='utf-8')
    return frames, result


FRAMES5, RESULT5 = main()
