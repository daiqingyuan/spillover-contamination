"""Share of the benchmark-wide inflation that removing the exposed units takes away.

Post hoc and descriptive. Reads finished analyses only; trains and evaluates nothing.

For an exposure policy z with saturation pi, every quantity is a mean change in loss
relative to the budget-matched sham control (negative = lower loss):
  tau       over exposed units (total effect on the exposed targets)
  sigma_X   over unexposed units: the inflation left in a benchmark from which every
            exposed unit has been removed, compared with the sham control on the same units
  I         over all units: the inflation of the full benchmark
  share removed      1 - |sigma_X| / |I|; below 0 when the cleaned benchmark is further
                     from the sham control than the full benchmark
  share removed far  1 - |sigma_far| / |I|: the exposed units and their siblings removed
With equal saturation in every stratum, I = pi * tau + (1 - pi) * sigma_X, so that
  share removed = pi (1 - lambda_X) / (pi + (1 - pi) lambda_X),  lambda_X = sigma_X / tau.
Pooling: ratios of means over worlds, each world weighted equally; intervals: 2.5% and
97.5% quantiles of 10,000 world-bootstrap draws (numpy, linear).
Outputs: evidence/decontamination_share_v01/ RESULT.json, SHARES.csv, HUBBLE.csv
"""
import datetime
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(globals().get('ROOT_DIR') or pathlib.Path(__file__).resolve().parents[1])
OUT = ROOT / 'evidence' / 'decontamination_share_v01'
SEED = 20261217
DRAWS = 10000
FAMILIES = ['chronos2', 'timesfm25', 'moirai2', 'tirex']
MODELS = ['qwen3_17b', 'eurollm_17b', 'granite4_1b']
GROUPS = {'half': ['Z', 'Z_complement', 'R'], 'Q': ['Q'], 'L': ['L'], 'S': ['S'], 'T': ['T']}
GROUPS_SD = {'half': ['Z_sd'], 'Q': ['Q_sd']}
PI = {'half': 0.5, 'Q': 0.25, 'L': 0.125, 'S': 0.0625, 'T': 0.0625}
COLS = ['tau', 'sigma_X', 'I', 'sigma_sib', 'sigma_far', 'n_sib', 'n_far']

# experiment, path pattern, members, metric, control, batch, policy groups
RECORD_SETS = [
    ('wikipedia', 'evidence/tpami_main_wiki_v01/{m}/RECORDS.csv', FAMILIES, 'scaled_mae', 'C', 'batch2', GROUPS),
    ('streamflow', 'evidence/tpami_domain_v01/usgs/{m}/RECORDS.csv', FAMILIES, 'scaled_mae', 'C', None, GROUPS),
    ('temperature', 'evidence/tpami_domain_v01/ghcn/{m}/RECORDS.csv', FAMILIES, 'scaled_mae', 'C', None, GROUPS),
    ('streamflow_same_date', 'evidence/station_same_date_v01/analysis/usgs/{m}/RECORDS.csv', FAMILIES,
     'scaled_mae', 'C_sd', None, GROUPS_SD),
    ('temperature_same_date', 'evidence/station_same_date_v01/analysis/ghcn/{m}/RECORDS.csv', FAMILIES,
     'scaled_mae', 'C_sd', None, GROUPS_SD),
    ('language_versions', 'evidence/llm_module_v01/formal/analysis/train/{m}/RECORDS.csv', MODELS,
     'loss_target', 'C', None, GROUPS),
    ('language_versions_lr10', 'evidence/llm_strength_v01/analysis/train/{m}/RECORDS.csv', MODELS,
     'loss_target', 'C', None, GROUPS),
]
TEMPLATED = 'evidence/llm_variants_v01/confirmatory/analysis/RESULT.json'
SCRATCH = [('scratch_wikipedia', 'evidence/pretrain_scratch_v01/analysis/RESULT.json'),
           ('scratch_streamflow', 'evidence/pretrain_scratch_usgs_v01/analysis/RESULT.json')]
HUBBLE = 'evidence/hubble_table_reanalysis_v01/RESULT.json'

INPUTS = {}


def read(rel):
    p = ROOT / rel
    INPUTS[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def world_table(df, metric, control, batch, policies):
    d = df[(df.metric == metric) & (df.scope == 'overall') & (df.control == control)
           & (df.policy.isin(policies))]
    if batch is not None:
        d = d[d.batch == batch]
    assert len(d) and d.defined.all(), (metric, control, policies)
    assert (d.groupby('world').size() == len(policies)).all(), policies
    return d.groupby('world')[COLS].mean()


def summarise(g, rng_idx):
    """Pooled values and bootstrap intervals for a table of per-world means."""
    a = {c: g[c].to_numpy(dtype=float) for c in COLS}
    far = bool(np.isfinite(a['sigma_far']).all() and (a['n_far'] > 0).all())

    def stats(idx):
        m = {c: a[c][idx].mean(axis=-1) for c in ['tau', 'sigma_X', 'I']}
        s = {'share_removed': 1 - np.abs(m['sigma_X']) / np.abs(m['I']),
             'lambda_X': m['sigma_X'] / m['tau'], 'tau_mean': m['tau']}
        if far:
            sf = a['sigma_far'][idx].mean(axis=-1)
            ss = a['sigma_sib'][idx].mean(axis=-1)
            nf = (a['n_far'] * a['sigma_far'])[idx].mean(axis=-1)
            ns = (a['n_sib'] * a['sigma_sib'])[idx].mean(axis=-1)
            s.update({'share_removed_far': 1 - np.abs(sf) / np.abs(m['I']),
                      'lambda_sib': ss / m['tau'], 'lambda_far': sf / m['tau'],
                      'residual_from_far': nf / (nf + ns)})
        return m, s

    m, s = stats(np.arange(len(g)))
    _, sb = stats(rng_idx)
    out = {'n_worlds': int(len(g)), **{k: float(v) for k, v in m.items()}}
    for k, v in s.items():
        q = np.quantile(sb[k], [0.025, 0.975])
        out[k] = float(v)
        out[k + '_interval'] = [float(q[0]), float(q[1])]
    return out


def boot_idx(rng, w):
    return rng.integers(0, w, size=(DRAWS, w))


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for exp, pattern, members, metric, control, batch, groups in RECORD_SETS:
        tables = {m: pd.read_csv(read(pattern.format(m=m))) for m in members}
        for grp, policies in groups.items():
            gts = {m: world_table(tables[m], metric, control, batch, policies) for m in members}
            worlds = sorted(set.intersection(*[set(t.index) for t in gts.values()]))
            idx = boot_idx(rng, len(worlds))
            for m in members:
                g = gts[m].loc[worlds]
                rows.append({'experiment': exp, 'member': m, 'group': grp, 'pi': PI[grp],
                             **summarise(g, idx)})

    v = json.loads(read(TEMPLATED).read_text(encoding='utf-8'))
    for m in MODELS:
        for cell, lr_cells in v['families'][m]['cells'].items():
            for lr, outcomes in lr_cells.items():
                for oc in ['primary', 'results', 'answer']:
                    if oc not in outcomes:
                        continue
                    bw = outcomes[oc]['by_world']
                    worlds = sorted(bw)
                    idx = boot_idx(rng, len(worlds))
                    half = pd.DataFrame({w: {'tau': bw[w]['tau_half'], 'sigma_X': bw[w]['sigma_X_half'],
                                             'I': 0.5 * (bw[w]['tau_half'] + bw[w]['sigma_X_half']),
                                             'sigma_sib': np.nan, 'sigma_far': np.nan,
                                             'n_sib': 1.0, 'n_far': 0.0} for w in worlds}).T
                    q = pd.DataFrame({w: {'tau': bw[w]['tau_Q'], 'sigma_X': bw[w]['sigma_X_Q'],
                                          'I': 0.25 * bw[w]['tau_Q'] + 0.75 * bw[w]['sigma_X_Q'],
                                          'sigma_sib': bw[w]['sigma_sib'], 'sigma_far': bw[w]['sigma_far'],
                                          'n_sib': 1.0, 'n_far': 2.0} for w in worlds}).T
                    for w in worlds:   # sigma_X at 1/4 is the 1:2 mean of sibling and far units
                        assert abs(q.loc[w, 'sigma_X'] - (q.loc[w, 'sigma_sib'] + 2 * q.loc[w, 'sigma_far']) / 3) < 1e-9
                    rd = outcomes[oc].get('readings', {})
                    for grp, g, key in [('half', half, 'E_half'), ('Q', q, 'E_quarter')]:
                        rows.append({'experiment': f'templated_{cell}_{oc}_{lr}', 'member': m, 'group': grp,
                                     'pi': PI[grp], 'effect_reading': rd.get(key),
                                     **summarise(g.astype(float), idx)})

    for exp, rel in SCRATCH:
        s = json.loads(read(rel).read_text(encoding='utf-8'))
        worlds = sorted(s['per_world'])
        idx = boot_idx(rng, len(worlds))
        for arm in ['Q', 'placebo']:
            g = pd.DataFrame({w: {'tau': s['per_world'][w][arm]['tau'], 'sigma_X': s['per_world'][w][arm]['sigma_X'],
                                  'I': 0.25 * s['per_world'][w][arm]['tau'] + 0.75 * s['per_world'][w][arm]['sigma_X'],
                                  'sigma_sib': s['per_world'][w][arm]['sigma_sib'],
                                  'sigma_far': s['per_world'][w][arm]['sigma_far'],
                                  'n_sib': 1.0, 'n_far': 2.0} for w in worlds}).T.astype(float)
            for w in worlds:
                assert abs(g.loc[w, 'sigma_X'] - (g.loc[w, 'sigma_sib'] + 2 * g.loc[w, 'sigma_far']) / 3) < 1e-9
            rows.append({'experiment': exp if arm == 'Q' else exp + '_placebo', 'member': 'scratch_8m',
                         'group': 'Q', 'pi': 0.25, **summarise(g, idx)})

    shares = pd.DataFrame(rows)

    h = json.loads(read(HUBBLE).read_text(encoding='utf-8'))
    hrows = []
    for k, c in h['contrasts'].items():
        for task, d in c['tasks'].items():
            if not isinstance(d, dict) or 's_far' not in d or d.get('inflation') is None:
                continue
            tau = d['levels']['all']['g']['value']
            tau_se = d['levels']['all']['g'].get('se')
            rule = h['rules']
            gain_ok = bool(abs(tau) >= rule['ratio_min_gain_points'] and tau_se is not None
                           and abs(tau) >= rule['ratio_min_gain_in_se'] * tau_se)
            sf = d['s_far']['value']
            infl = d['inflation']
            hrows.append({'contrast': k, 'role': c['role'], 'exposed': c['exposed'],
                          'control': ' + '.join(c['control']), 'task': task, 'metric': d.get('metric'),
                          'tau': tau, 'tau_se': tau_se, 'gain_rule_met': gain_ok, 'clean_change': sf, 'clean_change_se': d['s_far'].get('se'),
                          'clean_change_exceeds_run_difference': d['s_far'].get('exceeds_run_difference'),
                          'I': infl, 'residual_ratio': abs(sf) / abs(infl) if infl else np.inf,
                          'share_removed': 1 - abs(sf) / abs(infl) if infl else -np.inf,
                          'pi_implied': (infl - sf) / (tau - sf) if tau != sf else np.nan})
    hub = pd.DataFrame(hrows)

    if globals().get('DRY_RUN'):
        return shares, hub
    OUT.mkdir(parents=False, exist_ok=False)
    shares.to_csv(OUT / 'SHARES.csv', index=False)
    hub.to_csv(OUT / 'HUBBLE.csv', index=False)
    src = globals().get('SCRIPT_SOURCE_SHA256')
    result = {
        'result_id': 'decontamination_share_v01',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'post hoc, descriptive',
        'script': 'scripts/decontamination_share_v01.py', 'script_sha256': src,
        'inputs_sha256': INPUTS, 'seed': SEED, 'draws': DRAWS,
        'definitions': {
            'share_removed': '1 - |sigma_X| / |I|, ratio of world means',
            'share_removed_far': '1 - |sigma_far| / |I|, exposed units and their siblings removed',
            'residual_from_far': 'share of the inflation left on unexposed units that falls on units whose sibling is unexposed',
            'identity': 'I = pi * tau + (1 - pi) * sigma_X under equal saturation in every stratum',
            'hubble': 'clean_change: never-inserted items, perturbed minus standard; I: all items; residual_ratio |clean_change| / |I|'},
        'shares': rows, 'hubble': hrows}
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=float) + '\n', encoding='utf-8')
    return shares, hub


SHARES, HUB = main()
