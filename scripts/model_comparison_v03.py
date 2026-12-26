#!/usr/bin/env python3
"""Model comparisons under deletion of exposed items: exploratory analysis of frozen records, version 3 (2026-12-18).

Version 3 of scripts/model_comparison_v02.py, with the same computations. The T design is labelled by its share in
scope (2 of the 32 scored units, 1/16); the records check reports distinct world-level values beside matched rows.

Version 2 of scripts/model_comparison_v01.py. The Hubble part is unchanged. Stations: the T design (1/32) is included,
scored as in the frozen records on the two strata that hold its exposed units;
every interval of a gap is given both as the 95% percentile interval of 10,000 world bootstrap draws and as the 95% t
interval over worlds (n - 1 degrees of freedom), and each comparison is classified under both; the per-world values
are also checked against the frozen records of the same-date analysis (evidence/station_same_date_v01/analysis).

Reads frozen records only: the public Hubble evaluation table at the pinned commit; the item scores of the registered
evaluation of the 1B/100B perturbed model and its standard twin (evidence/hubble_eval_v02_evaluation); and the saved
station predictions under the previous-year sham control (C) and the same-date sham control (C_sd). Nothing is
trained or evaluated.

For models A and B scored on the same retained items or units, with s the spillover there (exposed minus clean):
  clean gap            D0   = clean(A) - clean(B)
  gap after deletion   Ddel = exposed(A) - exposed(B) = D0 + (s_A - s_B)
  one model exposed    exposed(A) - clean(B) = D0 + s_A;   clean(A) - exposed(B) = D0 - s_B
Hubble: accuracy points, higher is better. The retained items are the never-inserted items (duplicates level 0), the
same 4,000 items in every configuration. Stations: scaled MAE and MAE, lower is better, stratum-weighted as in the
frozen records. The retained units are the units a policy leaves unexposed, the same for every family; far units are
retained units whose paired station is unexposed too. Z+Zc takes each unit from the half of the complementary pair
Z, Z_complement that leaves it unexposed, so every unit is retained and the clean gap is the full-set gap.

Writes RESULT.json, HUBBLE_MODELS.csv, HUBBLE_PAIRS.csv, STATION_MODELS.csv and STATION_PAIRS.csv into a new folder
(default evidence/model_comparison_v03).   Standard library and numpy.
    python3 -I -B scripts/model_comparison_v03.py [--out DIR]
"""
import argparse, csv, glob, gzip, hashlib, itertools, json, math, platform
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / ('data/hubble_table_reanalysis_v01/raw/github/allegro-lab__hubble/'
                'f9abf4b7cf75eef99053f9325a94ca1d20628d74/plotting_data/testset.csv')
TABLE_SHA = '48a9b1727b7cfe3eac1f88a7443641e9534c1c2565f60eb66585b9f72fb8b679'
SCORES = ROOT / 'evidence/hubble_eval_v02_evaluation/archive/evaluation/analysis/SCORES.csv.gz'
MAPPING = ROOT / 'data/hubble_eval_v01/mapping'
BIG = {0: 4000, 1: 1429, 4: 1429, 16: 714, 64: 286, 256: 143}
TASKS = {'popqa': ('popqa_hubble', 'exact_match'), 'mmlu': ('mmlu_hubble', 'acc'),
         'hellaswag': ('hellaswag_hubble', 'acc'), 'piqa': ('piqa_hubble', 'acc'),
         'winogrande_infill': ('winogrande_hubble_infill', 'acc'), 'winogrande_mcq': ('winogrande_hubble_mcq', 'acc')}
TABLE_CONFIGS = {'1B/500B': '1b-500b_toks', '8B/100B': '8b-100b_toks', '8B/500B': '8b-500b_toks',
                 '1B/100B half depth': '1b-100b_toks-half_depth', '1B/100B double depth': '1b-100b_toks-double_depth'}
ITEM_CONFIG, ITEM_PREFIX = '1B/100B', '1b-100b_toks'        # standard twin scored item by item (osf.io/c9y82)
CONFIGS = [ITEM_CONFIG] + list(TABLE_CONFIGS)
DOMAINS = ['usgs', 'ghcn']
FAMILIES = ['chronos2', 'moirai2', 'timesfm25', 'tirex']
METRICS = ['scaled_mae', 'mae']
POLICIES = {'C': ['Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T'], 'C_sd': ['Z_sd', 'Q_sd']}
NON_REDUNDANT = ['Z+Zc', 'R', 'Q', 'L', 'S', 'T', 'Z_sd', 'Q_sd']   # Z and Z_complement are the two halves of Z+Zc
PAIRED = 'Z+Zc'
SATURATION = {'Z': '1/2', 'Z_complement': '1/2', PAIRED: '1/2', 'R': '1/2', 'Q': '1/4', 'L': '1/8', 'S': '1/16', 'T': '1/16 in scope',
              'Z_sd': '1/2', 'Q_sd': '1/4'}
QUANT = ['clean_all', 'exposed_all', 'clean_retained', 'exposed_retained', 'clean_far', 'exposed_far',
         'clean_exposed_units', 'exposed_exposed_units']
DRAWS, SEED = 10000, 20261218
Z975 = NormalDist().inv_cdf(0.975)
USED = set()


_T975 = {}


def t975(df):
    """0.975 quantile of Student's t with df degrees of freedom: bisection on a Simpson integral of the density."""
    if df not in _T975:
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
        x = np.linspace(0.0, 1.0, 20001)

        def cdf(b):
            y = c * (1 + (x * b) ** 2 / df) ** (-(df + 1) / 2)
            return 0.5 + b * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()) / (3 * 20000)
        lo, hi = 0.0, 20.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if cdf(mid) < 0.975 else (lo, mid)
        _T975[df] = (lo + hi) / 2
    return _T975[df]


def t_interval(x):
    x = np.asarray(x, dtype=np.float64)
    h = t975(len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sign_change(a, b):
    return bool(a * b < 0)


def category(d0, dd, clear0, cleard):
    """How the order after deletion relates to the clean order on the same items or units."""
    if clear0 and cleard:
        return 'clear_reversal' if d0 * dd < 0 else 'clear_agreement'
    if clear0:
        return 'clean_lead_lost'
    return 'unsupported_clear_lead' if cleard else 'both_unclear'


def mean_se(v):
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


# ------------------------------------------------------------------------------------------------------------ Hubble
def table_levels():
    assert sha(TABLE) == TABLE_SHA, 'the Hubble table is not the pinned one'
    tab = {}
    with open(TABLE, newline='') as f:
        for r in csv.DictReader(f):
            tab[(r['task'], r['model'], int(r['duplicates']), r['metric'])] = (100 * float(r['mean']), 100 * float(r['sem']))
    return tab


def from_levels(lev):
    """{level: (mean, se)} -> means and standard errors over retained, inserted and all items, weighted by item count."""
    def wm(ds):
        n = sum(BIG[d] for d in ds)
        return sum(BIG[d] * lev[d][0] for d in ds) / n, math.sqrt(sum((BIG[d] * lev[d][1]) ** 2 for d in ds)) / n
    (i, i_se), (a, a_se) = wm([d for d in BIG if d]), wm(list(BIG))
    return dict(retained=lev[0][0], retained_se=lev[0][1], inserted=i, inserted_se=i_se, all_items=a, all_items_se=a_se)


def item_scores():
    """Item scores of the registered evaluation, {(task, role): {doc_id: points}}, and item levels {task: {doc_id: level}}."""
    level, scores = {}, {}
    for task, (name, _) in TASKS.items():
        with open(MAPPING / f'MAPPING_{name}.csv', newline='') as f:
            level[task] = {int(r['doc_id']): int(r['own_level']) for r in csv.DictReader(f) if r['member'] in ('item', 'first')}
    names = {name: (task, metric) for task, (name, metric) in TASKS.items()}
    with gzip.open(SCORES, 'rt', newline='') as f:
        for r in csv.DictReader(f):
            if r['task'] in names and r['role'] in ('P', 'S'):
                task, metric = names[r['task']]
                d = int(r['doc_id'])
                if d in level[task]:
                    scores.setdefault((task, r['role']), {})[d] = 100 * float(r[metric])
    return level, scores


def hubble_models():
    tab = table_levels()
    level, scores = item_scores()
    rows = []
    for task, (_, metric) in TASKS.items():
        for conf in CONFIGS:
            row = dict(config=conf, task=task, metric=metric)
            if conf == ITEM_CONFIG:
                docs = sorted(level[task])
                lv = np.array([level[task][d] for d in docs])
                assert {k: int((lv == k).sum()) for k in BIG} == BIG, task
                arr = {role: np.array([scores[(task, role)][d] for d in docs]) for role in ('P', 'S')}
                ret, ins = lv == 0, lv > 0
                for role, key in (('clean', 'S'), ('exposed', 'P')):
                    for part, sel in (('retained', ret), ('inserted', ins), ('all_items', np.ones_like(ret))):
                        row[f'{role}_{part}'], row[f'{role}_{part}_se'] = mean_se(arr[key][sel])
                row['spillover'], row['spillover_se'] = mean_se(arr['P'][ret] - arr['S'][ret])
                row['tau'], row['tau_se'] = mean_se(arr['P'][ins] - arr['S'][ins])
                row['se_kind'] = 'paired over items'
                row['source'] = 'item scores of the registered evaluation (osf.io/c9y82)'
                tp = from_levels({d: tab[(task, f'allegrolab__hubble-{ITEM_PREFIX}-perturbed-hf', d, metric)] for d in BIG})
                row['exposed_retained_minus_public_table'] = row['exposed_retained'] - tp['retained']
                row['exposed_all_items_minus_public_table'] = row['exposed_all_items'] - tp['all_items']
            else:
                for role, suffix in (('clean', 'standard'), ('exposed', 'perturbed')):
                    s = from_levels({d: tab[(task, f'allegrolab__hubble-{TABLE_CONFIGS[conf]}-{suffix}-hf', d, metric)]
                                     for d in BIG})
                    row.update({f'{role}_{k}': v for k, v in s.items()})
                row['spillover'] = row['exposed_retained'] - row['clean_retained']
                row['spillover_se'] = math.hypot(row['exposed_retained_se'], row['clean_retained_se'])
                row['tau'] = row['exposed_inserted'] - row['clean_inserted']
                row['tau_se'] = math.hypot(row['exposed_inserted_se'], row['clean_inserted_se'])
                row['se_kind'] = 'unpaired (public table)'
                row['source'] = 'public Hubble table'
            row['observed_gap'] = row['exposed_inserted'] - row['exposed_retained']        # needs no clean twin
            row['lambda'] = row['spillover'] / row['tau'] if row['tau'] else float('nan')
            row['I_all_items'] = row['exposed_all_items'] - row['clean_all_items']
            rows.append(row)
    for task in TASKS:                                                           # 1 = highest accuracy
        sub = [r for r in rows if r['task'] == task]
        for key in ('clean_retained', 'exposed_retained', 'clean_all_items', 'exposed_all_items'):
            for k, r in enumerate(sorted(sub, key=lambda r: -r[key]), 1):
                r['rank_' + key] = k
    return rows


def hubble_pairs(models):
    M = {(r['config'], r['task']): r for r in models}
    h, out = math.hypot, []
    for task in TASKS:
        for a, b in itertools.combinations(CONFIGS, 2):
            A, B = M[(a, task)], M[(b, task)]
            d0, d0_se = A['clean_retained'] - B['clean_retained'], h(A['clean_retained_se'], B['clean_retained_se'])
            dd, dd_se = A['exposed_retained'] - B['exposed_retained'], h(A['exposed_retained_se'], B['exposed_retained_se'])
            row = dict(task=task, A=a, B=b, clean_gap=d0, clean_gap_se=d0_se, gap_after_deletion=dd, gap_after_deletion_se=dd_se,
                       spillover_A=A['spillover'], spillover_B=B['spillover'],
                       differential_spillover=A['spillover'] - B['spillover'],
                       differential_spillover_se=h(A['spillover_se'], B['spillover_se']),
                       clean_gap_all_items=A['clean_all_items'] - B['clean_all_items'],
                       exposed_gap_all_items=A['exposed_all_items'] - B['exposed_all_items'],
                       exposed_gap_all_items_se=h(A['exposed_all_items_se'], B['exposed_all_items_se']),
                       A_exposed_B_clean=A['exposed_retained'] - B['clean_retained'],
                       A_exposed_B_clean_se=h(A['exposed_retained_se'], B['clean_retained_se']),
                       A_clean_B_exposed=A['clean_retained'] - B['exposed_retained'],
                       A_clean_B_exposed_se=h(A['clean_retained_se'], B['exposed_retained_se']))
            row['identity_residual'] = dd - (d0 + row['differential_spillover'])
            row['reversal_after_deletion'] = sign_change(d0, dd)
            row['clear_reversal_after_deletion'] = row['reversal_after_deletion'] and abs(d0) >= Z975 * d0_se \
                and abs(dd) >= Z975 * dd_se
            row['clean_gap_clear'], row['gap_after_deletion_clear'] = abs(d0) >= Z975 * d0_se, abs(dd) >= Z975 * dd_se
            row['category'] = category(d0, dd, row['clean_gap_clear'], row['gap_after_deletion_clear'])
            row['deletion_changes_order'] = sign_change(row['exposed_gap_all_items'], dd)
            row['contaminated_full_order_reversed'] = sign_change(row['clean_gap_all_items'], row['exposed_gap_all_items'])
            for name in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                row[name + '_reversal'] = sign_change(d0, row[name])
                row[name + '_clear_reversal'] = row[name + '_reversal'] and abs(d0) >= Z975 * d0_se \
                    and abs(row[name]) >= Z975 * row[name + '_se']
            row['share_of_gap_after_deletion_from_spillover'] = row['differential_spillover'] / dd if dd else float('nan')
            out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------- stations
def predictions(fam, dom, world, pol):
    pats = (f'evidence/tpami_domain_v01/run_copies/tpami_domain_{fam}_{dom}_*/out/jobs/train_{fam}_{dom}_{world}_{pol}/'
            'predictions.npz',
            f'evidence/station_same_date_v01/run_copies/station_same_date_{fam}_{dom}_sd_*/out/jobs/'
            f'train_{fam}_{dom}_{world}_{pol}/predictions.npz')
    hits = sorted({h for p in pats for h in glob.glob(str(ROOT / p))})
    if not hits:
        return None
    assert len(hits) == 1, (fam, dom, world, pol, hits)
    USED.add(hits[0])
    with np.load(hits[0], allow_pickle=False) as z:
        return z['median'].astype(np.float64)[0]


def smean(v, sel, strata):
    """Mean over strata of the within-stratum means of v on the selected units (nan when no unit is selected)."""
    ks = [k for k in sorted(set(strata.tolist())) if (sel & (strata == k)).any()]
    return float(np.mean([v[sel & (strata == k)].mean() for k in ks])) if ks else float('nan')


def station_values():
    vals, checks = [], []
    for dom in DOMAINS:
        wroot = ROOT / f'data/domains_v02/{dom}/worlds'
        records = {}
        for fam in FAMILIES:
            records[fam] = {}
            for src in (f'evidence/tpami_domain_v01/{dom}/{fam}/RECORDS.csv',
                        f'evidence/station_same_date_v01/analysis/{dom}/{fam}/RECORDS.csv'):
                with open(ROOT / src, newline='') as f:
                    for r in csv.DictReader(f):
                        if r['scope'] == 'overall':
                            records[fam].setdefault((r['world'], r['metric'], r['policy'], r['control']), []).append(r)
        for w in sorted(p.name for p in wroot.iterdir() if p.is_dir()):
            units = json.loads((wroot / w / 'world_metadata.json').read_text())['units']
            strata, pair = np.array([u['stratum'] for u in units]), np.array([u['pair_id'] for u in units])
            with np.load(wroot / w / 'evaluation.npz', allow_pickle=False) as z:
                tgt, scale = z['pre_target'].astype(np.float64), z['scale_lag7_fixed_pre_context'].astype(np.float64)
            with np.load(wroot / w / 'assignments.npz', allow_pickle=False) as z:
                masks = {k: z[k].astype(bool) for k in z.files}
            sd = ROOT / f'data/domains_v02/{dom}/same_date_v01/{w}'      # same-date masks of the later worlds
            if sd.exists():
                assert sha(sd / 'evaluation.npz') == sha(wroot / w / 'evaluation.npz'), (dom, w)
                sd_units = json.loads((sd / 'world_metadata.json').read_text())['units']
                assert [(u['station'], u['pair_id'], u['stratum']) for u in sd_units] == \
                    [(u['station'], u['pair_id'], u['stratum']) for u in units], (dom, w)
                with np.load(sd / 'assignments.npz', allow_pickle=False) as z:
                    for k in z.files:
                        assert k not in masks or (masks[k] == z[k].astype(bool)).all(), (dom, w, k)
                        masks.setdefault(k, z[k].astype(bool))
            n, idx, ones = len(units), np.arange(len(units)), np.ones(len(units), bool)
            assert tgt.shape[0] == n == scale.shape[0] and all(m.shape == (n,) for m in masks.values()), (dom, w)
            for fam in FAMILIES:
                loss = {}
                for pol in sorted({p for c, ps in POLICIES.items() for p in [c] + ps}):
                    med = predictions(fam, dom, w, pol)
                    if med is not None:
                        assert med.shape == tgt.shape, (fam, dom, w, pol)
                        mae = np.abs(med - tgt).mean(axis=1)
                        loss[pol] = {'scaled_mae': mae / scale, 'mae': mae}
                for ctrl, pols in POLICIES.items():
                    if ctrl not in loss:
                        continue
                    todo = [p for p in pols if p in loss]
                    if ctrl == 'C' and 'Z' in loss and 'Z_complement' in loss:
                        todo.append(PAIRED)
                    for pol in todo:
                        scope_sel = np.isin(strata, np.unique(strata[masks['T']])) if pol == 'T' else ones
                        if pol == PAIRED:
                            mz = masks['Z']
                            assert (mz ^ masks['Z_complement']).all(), (dom, w)
                            src = [masks['Z_complement'] if mz[i] else mz for i in range(n)]   # the half each unit comes from
                            ret_sel, ins_sel = ones, ones
                        else:
                            src = [masks[pol]] * n
                            ret_sel, ins_sel = ~masks[pol] & scope_sel, masks[pol]
                        far_sel = ret_sel & np.array([not src[i][(pair == pair[i]) & (idx != i)].any() for i in range(n)])
                        for metric in METRICS:
                            c = loss[ctrl][metric]
                            if pol == PAIRED:
                                lz, lc = loss['Z'][metric], loss['Z_complement'][metric]
                                e_ret, e_ins, e_all = np.where(mz, lc, lz), np.where(mz, lz, lc), 0.5 * (lz + lc)
                            else:
                                e_ret = e_ins = e_all = loss[pol][metric]
                            v = dict(domain=dom, world=w, family=fam, control=ctrl, policy=pol, metric=metric,
                                     clean_all=smean(c, scope_sel, strata), exposed_all=smean(e_all, scope_sel, strata),
                                     clean_retained=smean(c, ret_sel, strata), exposed_retained=smean(e_ret, ret_sel, strata),
                                     clean_far=smean(c, far_sel, strata), exposed_far=smean(e_ret, far_sel, strata),
                                     clean_exposed_units=smean(c, ins_sel, strata),
                                     exposed_exposed_units=smean(e_ins, ins_sel, strata),
                                     n_retained=int(ret_sel.sum()), n_far=int(far_sel.sum()))
                            vals.append(v)
                            for rec in records[fam].get((w, metric, pol, ctrl), []):
                                if rec['defined'] == 'True':
                                    checks.append(dict(
                                        key=(fam, dom, w, metric, pol, ctrl),
                                        sigma_X=abs(v['exposed_retained'] - v['clean_retained'] - float(rec['sigma_X'])),
                                        tau=abs(v['exposed_exposed_units'] - v['clean_exposed_units'] - float(rec['tau'])),
                                        I=abs(v['exposed_all'] - v['clean_all'] - float(rec['I']))))
    check = dict(rows_matched=len(checks), distinct_values=len({c['key'] for c in checks}),
                 **{k: max(c[k] for c in checks) for k in ('sigma_X', 'tau', 'I')})
    return vals, check


def boot_idx(n):
    return np.random.default_rng([SEED, n]).integers(0, n, size=(DRAWS, n))


def interval(x, idx):
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def excludes_zero(iv):
    return iv[0] > 0 or iv[1] < 0


def station_tables(vals):
    models, pairs = [], []
    for key in sorted({(v['domain'], v['control'], v['policy'], v['metric']) for v in vals}):
        dom, ctrl, pol, metric = key
        sub = [v for v in vals if (v['domain'], v['control'], v['policy'], v['metric']) == key]
        W = {f: {v['world']: v for v in sub if v['family'] == f} for f in FAMILIES}
        worlds = sorted(W[FAMILIES[0]])
        assert all(sorted(W[f]) == worlds for f in FAMILIES), key                    # every family on the same worlds
        idx = boot_idx(len(worlds))

        def arr(f, k):
            return np.array([W[f][w][k] for w in worlds])
        base = dict(domain=dom, control=ctrl, policy=pol, saturation=SATURATION[pol], metric=metric, worlds=len(worlds),
                    world_range=f'{worlds[0]}..{worlds[-1]}', n_retained=W[FAMILIES[0]][worlds[0]]['n_retained'],
                    n_far=W[FAMILIES[0]][worlds[0]]['n_far'])
        fam_rows = []
        for f in FAMILIES:
            row = dict(base, family=f, **{k: float(arr(f, k).mean()) for k in QUANT})
            s = arr(f, 'exposed_retained') - arr(f, 'clean_retained')
            t = arr(f, 'exposed_exposed_units') - arr(f, 'clean_exposed_units')
            row.update(spillover=float(s.mean()), spillover_interval=interval(s, idx), spillover_t_interval=t_interval(s),
                       tau=float(t.mean()), tau_interval=interval(t, idx), tau_t_interval=t_interval(t))
            row['lambda'] = row['spillover'] / row['tau'] if row['tau'] else float('nan')
            fam_rows.append(row)
        for k in ('clean_retained', 'exposed_retained', 'clean_all', 'exposed_all'):           # 1 = lowest loss
            for r_, row in enumerate(sorted(fam_rows, key=lambda r: r[k]), 1):
                row['rank_' + k] = r_
        models += fam_rows
        for a, b in itertools.combinations(FAMILIES, 2):
            d0 = arr(a, 'clean_retained') - arr(b, 'clean_retained')
            dd = arr(a, 'exposed_retained') - arr(b, 'exposed_retained')
            fa, ca = arr(a, 'exposed_all') - arr(b, 'exposed_all'), arr(a, 'clean_all') - arr(b, 'clean_all')
            ax, xb = arr(a, 'exposed_retained') - arr(b, 'clean_retained'), arr(a, 'clean_retained') - arr(b, 'exposed_retained')
            row = dict(base, A=a, B=b, clean_gap=float(d0.mean()), clean_gap_interval=interval(d0, idx),
                       gap_after_deletion=float(dd.mean()), gap_after_deletion_interval=interval(dd, idx),
                       differential_spillover=float((dd - d0).mean()), differential_spillover_interval=interval(dd - d0, idx),
                       clean_gap_all=float(ca.mean()), exposed_gap_all=float(fa.mean()), exposed_gap_all_interval=interval(fa, idx),
                       A_exposed_B_clean=float(ax.mean()), A_exposed_B_clean_interval=interval(ax, idx),
                       A_clean_B_exposed=float(xb.mean()), A_clean_B_exposed_interval=interval(xb, idx))
            row['reversal_after_deletion'] = sign_change(row['clean_gap'], row['gap_after_deletion'])
            row['clear_reversal_after_deletion'] = row['reversal_after_deletion'] and excludes_zero(row['clean_gap_interval']) \
                and excludes_zero(row['gap_after_deletion_interval'])
            row['clean_gap_clear'] = excludes_zero(row['clean_gap_interval'])
            row['gap_after_deletion_clear'] = excludes_zero(row['gap_after_deletion_interval'])
            row['category'] = category(row['clean_gap'], row['gap_after_deletion'], row['clean_gap_clear'],
                                       row['gap_after_deletion_clear'])
            row['deletion_changes_order'] = sign_change(row['exposed_gap_all'], row['gap_after_deletion'])
            row['contaminated_full_order_reversed'] = sign_change(row['clean_gap_all'], row['exposed_gap_all'])
            for name in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                row[name + '_reversal'] = sign_change(row['clean_gap'], row[name])
                row[name + '_clear_reversal'] = row[name + '_reversal'] and excludes_zero(row['clean_gap_interval']) \
                    and excludes_zero(row[name + '_interval'])
            for name, x in (('clean_gap', d0), ('gap_after_deletion', dd), ('differential_spillover', dd - d0),
                            ('exposed_gap_all', fa), ('A_exposed_B_clean', ax), ('A_clean_B_exposed', xb)):
                row[name + '_t_interval'] = t_interval(x)
            row['clean_gap_clear_t'] = excludes_zero(row['clean_gap_t_interval'])
            row['gap_after_deletion_clear_t'] = excludes_zero(row['gap_after_deletion_t_interval'])
            row['category_t'] = category(row['clean_gap'], row['gap_after_deletion'], row['clean_gap_clear_t'],
                                         row['gap_after_deletion_clear_t'])
            row['category_differs_by_interval'] = row['category'] != row['category_t']
            for name in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                row[name + '_clear_reversal_t'] = row[name + '_reversal'] and excludes_zero(row['clean_gap_t_interval']) \
                    and excludes_zero(row[name + '_t_interval'])
            if not np.isnan(arr(a, 'clean_far')).any():
                d0f, ddf = arr(a, 'clean_far') - arr(b, 'clean_far'), arr(a, 'exposed_far') - arr(b, 'exposed_far')
                row.update(clean_gap_far=float(d0f.mean()), clean_gap_far_interval=interval(d0f, idx),
                           gap_after_deleting_relatives=float(ddf.mean()),
                           gap_after_deleting_relatives_interval=interval(ddf, idx),
                           gap_after_deleting_relatives_t_interval=t_interval(ddf),
                           differential_spillover_far=float((ddf - d0f).mean()))
                row['reversal_after_deleting_relatives'] = sign_change(row['clean_gap_far'], row['gap_after_deleting_relatives'])
            dd_mean = row['gap_after_deletion']
            row['share_of_gap_after_deletion_from_spillover'] = row['differential_spillover'] / dd_mean if dd_mean else float('nan')
            pairs.append(row)
    return models, pairs


# ----------------------------------------------------------------------------------------------------------- summary
CATEGORIES = ['clear_agreement', 'clear_reversal', 'clean_lead_lost', 'unsupported_clear_lead', 'both_unclear']


def tally(rows, keys):
    out = {k: int(sum(bool(r.get(k)) for r in rows)) for k in keys}
    out['categories'] = {c: int(sum(r['category'] == c for r in rows)) for c in CATEGORIES}
    return out


def summary(hp, sp):
    hk = ['reversal_after_deletion', 'clear_reversal_after_deletion', 'deletion_changes_order',
          'contaminated_full_order_reversed', 'A_exposed_B_clean_reversal', 'A_exposed_B_clean_clear_reversal',
          'A_clean_B_exposed_reversal', 'A_clean_B_exposed_clear_reversal']
    scale = [c for c in CONFIGS if 'depth' not in c]
    out = {}
    for name, rows in (('hubble_all_configs', hp), ('hubble_scale_configs', [r for r in hp if r['A'] in scale and r['B'] in scale])):
        out[name] = dict(pairs=len(rows), **tally(rows, hk),
                         abs_differential_spillover_at_least={str(t): int(sum(abs(r['differential_spillover']) >= t for r in rows))
                                                              for t in (1, 2, 3, 5)},
                         median_abs_differential_spillover=float(np.median([abs(r['differential_spillover']) for r in rows])),
                         median_abs_clean_gap=float(np.median([abs(r['clean_gap']) for r in rows])),
                         by_task={t: dict(pairs=sum(r['task'] == t for r in rows), **tally([r for r in rows if r['task'] == t], hk))
                                  for t in TASKS})
    sk = ['reversal_after_deletion', 'clear_reversal_after_deletion', 'deletion_changes_order',
          'contaminated_full_order_reversed', 'reversal_after_deleting_relatives', 'A_exposed_B_clean_reversal',
          'A_clean_B_exposed_reversal']
    for metric in METRICS:
        for nm, keep in (('all_designs', lambda r: True), ('non_redundant_designs', lambda r: r['policy'] in NON_REDUNDANT)):
            rows = [r for r in sp if r['metric'] == metric and keep(r)]
            out[f'stations_{metric}_{nm}'] = {
                ctrl: dict(pairs=sum(r['control'] == ctrl for r in rows),
                           bootstrap={c: sum(r['control'] == ctrl and r['category'] == c for r in rows) for c in CATEGORIES},
                           t={c: sum(r['control'] == ctrl and r['category_t'] == c for r in rows) for c in CATEGORIES})
                for ctrl in POLICIES}
    out['stations_category_differs_by_interval'] = [
        dict(metric=r['metric'], domain=r['domain'], control=r['control'], policy=r['policy'], A=r['A'], B=r['B'],
             bootstrap=r['category'], t=r['category_t']) for r in sp if r['category_differs_by_interval']]
    out['t975'] = {str(k): v for k, v in sorted(_T975.items())}
    groups = sorted({(r['domain'], r['control'], r['policy']) for r in sp if r['metric'] == 'scaled_mae'})
    out['stations_scaled_mae'] = {'/'.join(g): dict(pairs=sum((r['domain'], r['control'], r['policy']) == g for r in sp
                                                              if r['metric'] == 'scaled_mae'),
                                                    **tally([r for r in sp if r['metric'] == 'scaled_mae'
                                                             and (r['domain'], r['control'], r['policy']) == g], sk))
                                  for g in groups}
    return out


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(ROOT / 'evidence/model_comparison_v03'))
    out = Path(ap.parse_args().out)
    assert not out.exists(), f'{out.name} exists already'
    hm = hubble_models()
    hp = hubble_pairs(hm)
    vals, check = station_values()
    sm, sp = station_tables(vals)
    used = hashlib.sha256(''.join(f'{rel(p)}\t{sha(p)}\n' for p in sorted(USED)).encode()).hexdigest()
    out.mkdir(parents=True)
    files = {'HUBBLE_MODELS.csv': hm, 'HUBBLE_PAIRS.csv': hp, 'STATION_MODELS.csv': sm, 'STATION_PAIRS.csv': sp}
    for name, rows in files.items():
        write_csv(out / name, rows)
    res = dict(id='model_comparison_v03', status='exploratory analysis of frozen records',
               written_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), numpy=np.__version__,
               draws=DRAWS, seed=SEED, z975=Z975, script=rel(__file__), script_sha256=sha(__file__),
               inputs={rel(TABLE): sha(TABLE), rel(SCORES): sha(SCORES),
                       **{rel(MAPPING / f'MAPPING_{n}.csv'): sha(MAPPING / f'MAPPING_{n}.csv') for n, _ in TASKS.values()}},
               station_predictions=dict(files=len(USED), digest_of_sorted_path_and_sha256_lines=used),
               station_records_check=check, summary=summary(hp, sp), files={n: sha(out / n) for n in files})
    (out / 'RESULT.json').write_text(json.dumps(res, indent=1, allow_nan=False) + '\n')
    print('written', out.name, {k: len(v) for k, v in files.items()}, 'station records check', check)


if __name__ == '__main__':
    main()
