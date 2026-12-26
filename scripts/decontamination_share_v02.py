"""Decontamination share, second version. Post hoc and exploratory; reads finished analyses and saved predictions,
trains and evaluates nothing. The first version (scripts/decontamination_share_v01.py and its outputs) is kept as it is.

Share removed by deleting every exposed unit, general form (the header of the first version gave the same-sign form only):
  R = 1 - |sigma_X| / |I| = 1 - |lambda_X| / |pi + (1 - pi) lambda_X|,   tau != 0 and I != 0,
  with I = pi tau + (1 - pi) sigma_X (equal saturation in every stratum, strata weighted equally) and lambda_X = sigma_X / tau.
  Where lambda_X >= 0 (sigma_X and I of one sign): R = pi (1 - lambda_X) / (pi + (1 - pi) lambda_X).
  R < 0, the cleaned benchmark further from the sham control than the full benchmark, if and only if
  lambda_X > 1 or lambda_X < -pi / (2 - pi); at lambda_X = -pi / (1 - pi), I = 0 and R is undefined.
Additions:
  A. Remaining gain -sigma_X, lambda_X and the residual share |sigma_X| / |I| at each saturation, and paired
     world-bootstrap differences between saturations (one resample of worlds per draw, shared by all saturations and
     members of an experiment). Where the records separate siblings of exposed units from the other unexposed units,
     also lambda_sib, lambda_far and the far remaining gain -sigma_far, to separate the share of unexposed units that
     are siblings of exposed units (1/15, 1/7, 1/3 and all of them at 1/16, 1/8, 1/4 and 1/2) from a change of
     spillover per unit.
  B. Station domains, full-benchmark target: E_full = sigma_X + c, with c the sham control's mean loss on the remaining
     units minus its mean loss on all units (strata weighted equally), recomputed from the saved predictions; per
     assignment, and for an assignment and its complement (Z, Z_complement), where c cancels exactly.
  C. Hubble public table: primary contrasts K1-K4 and secondary contrasts K5-K7 reported apart; full-benchmark target
     E_full = clean change + (control mean on never-inserted items - control mean on all items).
  D. Check of the general form and of the two conditions on every pooled row.
Pooling: ratios of means over worlds, each world weighted equally; intervals: 2.5% and 97.5% quantiles (numpy, linear)
of 10,000 world-bootstrap draws.
Outputs: evidence/decontamination_share_v02/ RESULT.json, TREND.csv, TREND_DIFFS.csv, FULL_TARGET.csv, HUBBLE.csv
"""
import datetime
import glob
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(globals().get('ROOT_DIR') or pathlib.Path(__file__).resolve().parents[1])
OUT = ROOT / 'evidence' / 'decontamination_share_v02'
SEED = 20261218
DRAWS = 10000
FAMILIES = ['chronos2', 'timesfm25', 'moirai2', 'tirex']
MODELS = ['qwen3_17b', 'eurollm_17b', 'granite4_1b']
GROUPS = {'S': ['S'], 'L': ['L'], 'Q': ['Q'], 'half': ['Z', 'Z_complement', 'R']}
GROUPS_SD = {'Q': ['Q_sd'], 'half': ['Z_sd']}
PI = {'S': 0.0625, 'L': 0.125, 'Q': 0.25, 'half': 0.5}
STEPS = [('S', 'L'), ('L', 'Q'), ('Q', 'half'), ('S', 'half')]
TREND_SETS = [
    ('wikipedia', 'scaled_mae', 'evidence/tpami_main_wiki_v01/{m}/RECORDS.csv', FAMILIES, 'batch2', 'C', GROUPS),
    ('streamflow', 'scaled_mae', 'evidence/tpami_domain_v01/usgs/{m}/RECORDS.csv', FAMILIES, None, 'C', GROUPS),
    ('temperature', 'scaled_mae', 'evidence/tpami_domain_v01/ghcn/{m}/RECORDS.csv', FAMILIES, None, 'C', GROUPS),
    ('temperature', 'mae', 'evidence/tpami_domain_v01/ghcn/{m}/RECORDS.csv', FAMILIES, None, 'C', GROUPS),
    ('streamflow_same_date', 'scaled_mae', 'evidence/station_same_date_v01/analysis/usgs/{m}/RECORDS.csv', FAMILIES, None, 'C_sd', GROUPS_SD),
    ('temperature_same_date', 'scaled_mae', 'evidence/station_same_date_v01/analysis/ghcn/{m}/RECORDS.csv', FAMILIES, None, 'C_sd', GROUPS_SD),
    ('temperature_same_date', 'mae', 'evidence/station_same_date_v01/analysis/ghcn/{m}/RECORDS.csv', FAMILIES, None, 'C_sd', GROUPS_SD),
    ('language_versions', 'loss_target', 'evidence/llm_module_v01/formal/analysis/train/{m}/RECORDS.csv', MODELS, None, 'C', GROUPS),
    ('language_versions_lr10', 'loss_target', 'evidence/llm_strength_v01/analysis/train/{m}/RECORDS.csv', MODELS, None, 'C', GROUPS),
]
TEMPLATED = 'evidence/llm_variants_v01/confirmatory/analysis/RESULT.json'
STATION_POLICIES = ['Z', 'Z_complement', 'R', 'Q', 'L', 'S']
HUBBLE = 'evidence/hubble_table_reanalysis_v01/RESULT.json'
HUBBLE_TABLE = ('data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/'
                'f9abf4b7cf75eef99053f9325a94ca1d20628d74/plotting_data/testset.csv')
HUBBLE_COUNTS = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}   # items per duplication level, as frozen in scripts/hubble_table_reanalysis_v01.py
TASKS = ['popqa', 'mmlu', 'hellaswag', 'piqa', 'winogrande_infill', 'winogrande_mcq']
MIN_GAIN, MIN_SE = 2.0, 2.0                                                # gain rule of the Hubble re-analysis

INPUTS = {}


def read(rel):
    p = ROOT / rel
    INPUTS[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def q95(a):
    lo, hi = np.quantile(a, [0.025, 0.975])
    return [float(lo), float(hi)]


def per_world(df, metric, batch, control, policies):
    d = df[(df.metric == metric) & (df.scope == 'overall') & (df.control == control) & df.policy.isin(policies)]
    if batch is not None:
        d = d[d.batch == batch]
    assert len(d) and d.defined.all() and (d.groupby('world').size() == len(policies)).all(), policies
    return d.groupby('world')[['tau', 'sigma_X', 'I', 'sigma_sib', 'sigma_far']].mean()


def trend_block(exp, metric, tables, groups, rng, rows, diffs):
    """tables[member][group]: per-world tau, sigma_X, I. One resample of worlds per draw for all members and groups."""
    members = list(tables)
    worlds = sorted(set.intersection(*[set(t.index) for m in members for t in tables[m].values()]))
    idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
    steps = [s for s in STEPS if s[0] in groups and s[1] in groups]
    for m in members:
        vals, draws, rg = {}, {}, {}
        for g in groups:
            t = tables[m][g].loc[worlds]
            a = {c: t[c].to_numpy(float) for c in ['tau', 'sigma_X', 'I', 'sigma_sib', 'sigma_far']}

            def stats(ix):
                tau, sx, i = (a[c][ix].mean(axis=-1) for c in ['tau', 'sigma_X', 'I'])
                out = {'remaining_gain': -sx, 'lambda_X': sx / tau, 'residual_share': np.abs(sx) / np.abs(i),
                       'tau_mean': tau, 'I_mean': i}
                if np.isfinite(a['sigma_sib']).all():
                    out['lambda_sib'] = a['sigma_sib'][ix].mean(axis=-1) / tau
                if np.isfinite(a['sigma_far']).all():
                    out['lambda_far'] = a['sigma_far'][ix].mean(axis=-1) / tau
                    out['far_gain'] = -a['sigma_far'][ix].mean(axis=-1)
                return out
            vals[g], draws[g], rg[g] = stats(np.arange(len(worlds))), stats(idx), -a['sigma_X']
            row = {'experiment': exp, 'metric': metric, 'member': m, 'group': g, 'pi': PI[g], 'n_worlds': len(worlds)}
            for k in vals[g]:
                row[k] = float(vals[g][k])
                row[k + '_interval'] = q95(draws[g][k])
            row['share_removed'] = 1 - row['residual_share']
            row['share_removed_interval'] = [1 - row['residual_share_interval'][1], 1 - row['residual_share_interval'][0]]
            rows.append(row)
        for g0, g1 in steps:
            for k in [k for k in ['remaining_gain', 'lambda_X', 'residual_share', 'tau_mean', 'lambda_sib', 'lambda_far', 'far_gain']
                      if k in vals[g0] and k in vals[g1]]:
                iv = q95(draws[g1][k] - draws[g0][k])
                out = {'experiment': exp, 'metric': metric, 'member': m, 'from': g0, 'to': g1, 'quantity': k,
                       'difference': float(vals[g1][k] - vals[g0][k]), 'interval': iv,
                       'interval_excludes_0': bool(iv[0] > 0 or iv[1] < 0), 'n_worlds': len(worlds)}
                if k == 'remaining_gain':
                    out['worlds_increasing'] = int((rg[g1] > rg[g0]).sum())
                diffs.append(out)


def trend(rng):
    rows, diffs = [], []
    for exp, metric, pattern, members, batch, control, groups in TREND_SETS:
        tabs = {m: pd.read_csv(read(pattern.format(m=m))) for m in members}
        tables = {m: {g: per_world(tabs[m], metric, batch, control, pols) for g, pols in groups.items()} for m in members}
        trend_block(exp, metric, tables, groups, rng, rows, diffs)
    v = json.loads(read(TEMPLATED).read_text(encoding='utf-8'))
    for cell in ['a', 'b']:
        for lr in ['r0', 'H']:
            tables = {}
            for m in MODELS:
                o = v['families'][m]['cells'][cell][lr]['primary']
                bw = pd.DataFrame({w: o['by_world'][w] for w in o['worlds']}).T
                half = pd.DataFrame({'tau': bw.tau_half, 'sigma_X': bw.sigma_X_half, 'I': (bw.tau_half + bw.sigma_X_half) / 2,
                                     'sigma_sib': np.nan, 'sigma_far': np.nan})
                q = pd.DataFrame({'tau': bw.tau_Q, 'sigma_X': bw.sigma_X_Q, 'I': (bw.tau_Q + 3 * bw.sigma_X_Q) / 4,
                                  'sigma_sib': bw.sigma_sib, 'sigma_far': bw.sigma_far})
                assert abs(half.sigma_X.mean() / half.tau.mean() - o['pooled']['lambda_X']) < 1e-12, (m, cell, lr)
                assert abs(q.sigma_X.mean() / q.tau.mean() - o['pooled']['lambda_X_Q']) < 1e-12, (m, cell, lr)
                tables[m] = {'Q': q.astype(float), 'half': half.astype(float)}
            trend_block(f'templated_{cell}_{lr}', 'loss_primary', tables, {'Q': None, 'half': None}, rng, rows, diffs)
    return rows, diffs


def station_losses(dom, fam, world, pol):
    hits = glob.glob(str(ROOT / f'evidence/tpami_domain_v01/run_copies/tpami_domain_{fam}_{dom}_*/out/jobs/'
                                f'train_{fam}_{dom}_{world}_{pol}/predictions.npz'))
    assert len(hits) == 1, (dom, fam, world, pol, hits)
    with np.load(read(str(pathlib.Path(hits[0]).relative_to(ROOT))), allow_pickle=False) as z:
        med = z['median'].astype(np.float64)[0]
    with np.load(read(f'data/domains_v02/{dom}/worlds/{world}/evaluation.npz'), allow_pickle=False) as z:
        tgt = z['pre_target'].astype(np.float64)
        scale = z['scale_lag7_fixed_pre_context'].astype(np.float64)
    mae = np.abs(med - tgt).mean(axis=1)
    return {'scaled_mae': mae / scale, 'mae': mae}


def smean(v, sel, strata):
    return float(np.mean([v[(strata == k) & sel].mean() for k in sorted(set(strata.tolist())) if ((strata == k) & sel).any()]))


def full_target(rng):
    rows = []
    for dom, exp, metrics in [('usgs', 'streamflow', ['scaled_mae']), ('ghcn', 'temperature', ['scaled_mae', 'mae'])]:
        for fam in FAMILIES:
            rec = pd.read_csv(read(f'evidence/tpami_domain_v01/{dom}/{fam}/RECORDS.csv'))
            rec = rec[(rec.scope == 'overall') & (rec.control == 'C')]
            worlds = sorted(rec.world.unique())
            per = {}
            for w in worlds:
                meta = json.loads(read(f'data/domains_v02/{dom}/worlds/{w}/world_metadata.json').read_text())
                strata = np.array([u['stratum'] for u in meta['units']])
                with np.load(read(f'data/domains_v02/{dom}/worlds/{w}/assignments.npz'), allow_pickle=False) as z:
                    masks = {k: z[k].astype(bool) for k in z.files}
                y0 = station_losses(dom, fam, w, 'C')
                for pol in STATION_POLICIES:
                    y = station_losses(dom, fam, w, pol)
                    for metric in metrics:
                        dl, m = y[metric] - y0[metric], masks[pol]
                        sx, i = smean(dl, ~m, strata), smean(dl, np.ones(64, bool), strata)
                        c = smean(y0[metric], ~m, strata) - smean(y0[metric], np.ones(64, bool), strata)
                        r = rec[(rec.world == w) & (rec.policy == pol) & (rec.metric == metric)].iloc[0]
                        assert abs(sx - r.sigma_X) < 1e-9 and abs(i - r.I) < 1e-9, (dom, fam, w, pol, metric)
                        per[(metric, pol, w)] = (sx, i, c)
            idx = rng.integers(0, len(worlds), size=(DRAWS, len(worlds)))
            for metric in metrics:
                for g, pols in [(p, [p]) for p in STATION_POLICIES] + [('pair', ['Z', 'Z_complement'])]:
                    arr = np.array([[np.mean([per[(metric, p, w)][j] for p in pols]) for j in range(3)] for w in worlds])
                    sx, i, c = arr[:, 0], arr[:, 1], arr[:, 2]
                    if g == 'pair':
                        assert np.abs(c).max() < 1e-12, 'composition term does not cancel in the pair'
                    e = sx + c

                    def st(ix):
                        S, I_, C_, E_ = (x[ix].mean(axis=-1) for x in (sx, i, c, e))
                        return {'sigma_X': S, 'I': I_, 'composition': C_, 'E_full': E_,
                                'share_removed_matched': 1 - np.abs(S) / np.abs(I_), 'share_removed_full': 1 - np.abs(E_) / np.abs(I_)}
                    pt, bd = st(np.arange(len(worlds))), st(idx)
                    row = {'experiment': exp, 'metric': metric, 'member': fam, 'group': g, 'n_worlds': len(worlds),
                           'composition_world_sd': float(c.std(ddof=1)), 'sigma_X_world_sd': float(sx.std(ddof=1))}
                    for k in pt:
                        row[k] = float(pt[k])
                        row[k + '_interval'] = q95(bd[k])
                    row['full_further_than_raw'] = bool(abs(row['E_full']) > abs(row['I']))
                    rows.append(row)
    return rows


def hubble():
    h = json.loads(read(HUBBLE).read_text(encoding='utf-8'))
    tab = pd.read_csv(read(HUBBLE_TABLE))
    N = sum(HUBBLE_COUNTS.values())
    n_ins = N - HUBBLE_COUNTS[0]
    rows = []
    for k, c in h['contrasts'].items():
        ex = 'allegrolab__hubble-' + c['exposed'] + '-hf'
        ctl = ['allegrolab__hubble-' + x + '-hf' for x in c['control']]
        for task in TASKS:
            d = c['tasks'][task]
            met = d['metric']
            for lv in [1, 4, 16, 64, 256]:
                assert d['levels'][str(lv)]['items'] == HUBBLE_COUNTS[lv], (k, task, lv)
            a = tab[(tab.task == task) & (tab.metric == met)]
            pe = a[a.model == ex].set_index('duplicates')['mean'] * 100
            pc = sum(a[a.model == m].set_index('duplicates')['mean'] * 100 for m in ctl) / len(ctl)
            infl = sum(HUBBLE_COUNTS[l] * (pe.loc[l] - pc.loc[l]) for l in HUBBLE_COUNTS) / N
            tau = sum(HUBBLE_COUNTS[l] * (pe.loc[l] - pc.loc[l]) for l in HUBBLE_COUNTS if l) / n_ins
            s = pe.loc[0] - pc.loc[0]
            g = d['levels']['all']['g']
            assert abs(infl - d['inflation']) < 1e-9 and abs(s - d['s_far']['value']) < 1e-9 and abs(tau - g['value']) < 1e-9, (k, task)
            ctl_all = sum(HUBBLE_COUNTS[l] * pc.loc[l] for l in HUBBLE_COUNTS) / N
            e_full = pe.loc[0] - ctl_all
            lam = s / tau
            pi = n_ins / N
            rows.append({'contrast': k, 'role': c['role'], 'exposed': c['exposed'], 'control': ' + '.join(c['control']),
                         'control_is_same_configuration_standard': len(c['control']) == 1, 'task': task, 'metric': met,
                         'pi': pi, 'tau': tau, 'tau_se': g['se'], 'gain_rule_met': bool(tau >= MIN_GAIN and tau >= MIN_SE * g['se']),
                         'I': infl, 'clean_change': s, 'clean_change_se': d['s_far']['se'],
                         'clean_change_exceeds_run_difference': d['s_far']['exceeds_run_difference'],
                         'E_full': float(e_full), 'composition': float(e_full - s), 'lambda_X': lam,
                         'worse_matched': bool(abs(s) > abs(infl)), 'worse_full': bool(abs(e_full) > abs(infl)),
                         'worse_condition': bool(lam > 1 or lam < -pi / (2 - pi)),
                         'share_removed_matched': float(1 - abs(s) / abs(infl)), 'share_removed_full': float(1 - abs(e_full) / abs(infl))})
    return rows


def checks(trend_rows, hub_rows):
    """General form and the two conditions against the direct ratio, on every pooled row."""
    worst, mismatch = 0.0, []
    for r in trend_rows:
        lam, pi = r['lambda_X'], r['pi']
        general = 1 - abs(lam) / abs(pi + (1 - pi) * lam)
        worst = max(worst, abs(general - r['share_removed']))
        if (r['share_removed'] < 0) != (lam > 1 or lam < -pi / (2 - pi)):
            mismatch.append((r['experiment'], r['member'], r['group']))
    for r in hub_rows:
        if r['worse_matched'] != r['worse_condition']:
            mismatch.append((r['contrast'], r['task']))
    return {'max_abs_difference_general_form': worst, 'condition_mismatches': mismatch}


def main():
    rng = np.random.default_rng(SEED)
    trend_rows, diff_rows = trend(rng)
    full_rows = full_target(rng)
    hub_rows = hubble()
    chk = checks(trend_rows, hub_rows)
    tr, di, fu, hb = (pd.DataFrame(x) for x in (trend_rows, diff_rows, full_rows, hub_rows))
    sel = lambda ks: hb[hb.contrast.isin(ks)]
    counts = {'primary_K1_K4': {'rows': 24, 'worse_matched': int(sel(['K1', 'K2', 'K3', 'K4']).worse_matched.sum()),
                                'worse_full': int(sel(['K1', 'K2', 'K3', 'K4']).worse_full.sum())},
              'primary_K1_K3_same_configuration_control': {'rows': 18, 'worse_matched': int(sel(['K1', 'K2', 'K3']).worse_matched.sum()),
                                                            'worse_full': int(sel(['K1', 'K2', 'K3']).worse_full.sum())},
              'secondary_K5_K7': {'rows': 18, 'worse_matched': int(sel(['K5', 'K6', 'K7']).worse_matched.sum()),
                                  'worse_full': int(sel(['K5', 'K6', 'K7']).worse_full.sum())}}
    if globals().get('DRY_RUN'):
        return tr, di, fu, hb, counts, chk
    OUT.mkdir(parents=False, exist_ok=False)
    tr.to_csv(OUT / 'TREND.csv', index=False)
    di.to_csv(OUT / 'TREND_DIFFS.csv', index=False)
    fu.to_csv(OUT / 'FULL_TARGET.csv', index=False)
    hb.to_csv(OUT / 'HUBBLE.csv', index=False)
    result = {'result_id': 'decontamination_share_v02', 'status': 'post hoc, exploratory',
              'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'script': 'scripts/decontamination_share_v02.py', 'script_sha256': globals().get('SCRIPT_SOURCE_SHA256'),
              'first_version': 'scripts/decontamination_share_v01.py and evidence/decontamination_share_v01, unchanged',
              'seed': SEED, 'draws': DRAWS, 'checks': chk, 'hubble_counts': counts, 'inputs_sha256': INPUTS,
              'trend': trend_rows, 'trend_differences': diff_rows, 'full_target': full_rows, 'hubble': hub_rows}
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=float) + '\n', encoding='utf-8')
    return tr, di, fu, hb, counts, chk


TREND, DIFFS, FULL, HUB2, COUNTS, CHECKS = main()
