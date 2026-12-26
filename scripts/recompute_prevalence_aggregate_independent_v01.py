#!/usr/bin/env python3
"""Independent recomputation of the aggregation of the prevalence study (rules, Order: 'the results are recomputed
independently'). Written apart from scripts/prevalence_aggregate_v01.py, from the texts: the design
(protocol/prevalence_design_v01.json: categories, statistics, projection), the rules (section 1: label table, comparison
rules, reported quantities, labels reported only or not compared), amendment A (similarity of every evaluation series with
siblings) and the choices the aggregation script states in its docstring (datasets of the equal weights, units, similarity
computable, S outside the label's definition). It calls none of the frozen functions and none of the aggregation script:
the records are read line by line with the standard library, the inputs are parsed here (table A of the round-1
consensus, the GIFT-Eval configurations of D20, the fev-bench tasks of D21, the four fev-bench result files, the
GiftEval-ZS configurations), the strata come from r itself, and every quantity is computed from additive counts per source.
The result is compared with the output of the aggregation script, value by value (numbers within 1e-9, relative).

Usage (project root): python3 scripts/recompute_prevalence_aggregate_independent_v01.py RUNDIR AGGREGATE.json OUT.json [SCENARIOS.json]
Counts every finished source once (cached in WORK by the SHA-256 of its records), stops before the time budget (run again to
continue), then writes OUT.json, created exclusively, with the recomputed quantities and every difference from AGGREGATE.json.
"""
import ast
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex')
GIFT, CB2, FEVB = 'GIFT-Eval', 'Chronos Benchmark II', 'fev-bench'
BENCHMARKS = (GIFT, CB2, FEVB)
CATEGORIES = ('X', 'E', 'F', 'T', 'I', 'S', 'D', 'N', 'U')        # design, categories.order
PRESENT = ('X', 'E', 'F', 'T')                                      # confirmed members
TIME = ('X', 'E', 'F')
TRAINED = ('X', 'E', 'F', 'T', 'I', 'none')
GROUPS = ('contradicted', 'outside', 'unexposed')                   # rules 1.3
UNIT_CLASSES = ('determined_contradiction', 'possible_contradiction', 'outside_only', 'undetermined', 'unexposed')  # 1.4.2
NO_SERIES = 'no evaluation series'
STRATA = (0.3, 0.6)                                                 # r < 0.3, 0.3 <= r < 0.6, r >= 0.6
SCENARIO_KEYS = ('domain', 'family', 'policy', 'batch')
EVIDENCE_FIELDS = ('evidence', 'identity', 'source_basis', 'sibling_evidence')
LABELS = (                                                          # rules 1.2 and 1.5
    ('L1', 'Moirai-2', GIFT, 'A', 'all', 'compared'), ('L2', 'TimesFM 2.5', GIFT, 'A', 'all', 'compared'),
    ('L3', 'Chronos-2', GIFT, 'A', 'all', 'report only'), ('L4', 'TiRex', GIFT, 'A', 'all', 'not compared'),
    ('L5', 'TiRex', GIFT, 'B', 'GiftEval-ZS', 'compared'), ('L6', 'Chronos-2', CB2, 'B', 'all', 'compared'),
    ('L7', 'TiRex', CB2, 'B', 'all', 'compared'), ('L8', 'Chronos-2', FEVB, 'B', 'not trained', 'compared'),
    ('L9', 'TimesFM 2.5', FEVB, 'B', 'not trained', 'compared'), ('L10', 'Moirai-2', FEVB, 'B', 'not trained', 'compared'),
    ('L11', 'TiRex', FEVB, 'B', 'not trained', 'compared'))
CONSENSUS = 'evidence/prevalence_v01/coding_v01/consensus_round1_v01/编码表_共识_round1_v01.xlsx'
CONSENSUS_SHA256 = '92d08fe21761b16cc2f0236b5a6ff5b032306737f751502fc0b7e89c11822067'
DOCS = 'evidence/prevalence_v01/coding_v01/material_v1.0/文档'
D20 = f'{DOCS}/D20/dataset_configurations.csv'
D21 = f'{DOCS}/D21/tasks.yaml'
ZS = 'evidence/prevalence_v01/labels_v01/GIFTEVAL_ZS_D08_TABLE7_v01.json'
FEV = 'data/prevalence_v01/raw/github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a/benchmarks/fev_bench/results'
FEV_FILES = {'Chronos-2': 'chronos-2.csv', 'TimesFM 2.5': 'timesfm-2_5.csv', 'Moirai-2': 'moirai-2_0.csv', 'TiRex': 'tirex.csv'}
WORK = 'data/cache/prevalence_v01/independent'
COUNT_SHARE = 0.8              # share of the time budget after which no source is counted and nothing compared
RELATIVE = 1e-9


class IndependentError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise IndependentError(msg)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- inputs

def task_key(dataset_config, horizon, target):
    targets = [target] if isinstance(target, str) else list(target)
    return dataset_config, int(horizon), tuple(sorted(str(t) for t in targets))


def gift_configs(names, configs):
    """D20 configurations of every GIFT-Eval entry of table A (names: code -> 'dataset/frequency'): a configuration
    dataset/frequency/term belongs to the entry named dataset/frequency, or dataset, compared in lower case without
    '_with_missing' and with 'saugeenday' read as 'saugeen'."""
    norm = lambda s: s.lower().replace('_with_missing', '').replace('saugeenday', 'saugeen')
    index = {}
    for code, name in names.items():
        require(norm(name) not in index, f'Two GIFT-Eval entries share the name {name}')
        index[norm(name)] = code
    out = {code: [] for code in names}
    for c in configs:
        dataset, freq, _term = c.rsplit('/', 2)
        code = index.get(norm(f'{dataset}/{freq}')) or index.get(norm(dataset))
        require(code is not None, f'No table-A entry for the configuration {c}')
        out[code].append(c)
    require(all(out.values()), 'A GIFT-Eval entry without configuration')
    return {code: sorted(v) for code, v in out.items()}


def read_inputs(root=ROOT):
    import openpyxl
    import yaml
    root = Path(root)
    files = {}

    def sha_of(rel):
        files[rel] = file_sha(root / rel)
        return files[rel]
    require(sha_of(CONSENSUS) == CONSENSUS_SHA256, 'The round-1 consensus workbook is not the decided one')
    wb = openpyxl.load_workbook(root / CONSENSUS, read_only=True)
    rows = wb['表A_基准数据集'].iter_rows(values_only=True)
    head = list(next(rows))
    ic, ib, iname = head.index('行号'), head.index('基准'), head.index('条目名（基准中的写法）')
    entries = {}
    for r in rows:
        if r and r[0]:
            require(r[ic] not in entries, f'Table A code {r[ic]} twice')
            entries[r[ic]] = dict(benchmark=r[ib], name=r[iname])
    sha_of(D20)
    with open(root / D20, encoding='utf-8', newline='') as f:
        configs = [r['dataset'] for r in csv.DictReader(f)]
    require(len(configs) == 97 == len(set(configs)), 'D20 does not list 97 configurations')
    gift = gift_configs({c: e['name'] for c, e in entries.items() if e['benchmark'] == GIFT}, configs)
    require(len(gift) == 55, 'Table A does not list 55 GIFT-Eval entries')
    sha_of(ZS)
    zs = sorted(json.loads((root / ZS).read_text(encoding='utf-8'))['giftevalzs_configurations'])
    require(len(zs) == 81 and set(zs) <= set(configs), 'The GiftEval-ZS configurations are not 81 configurations of D20')
    sha_of(D21)
    tasks = yaml.safe_load((root / D21).read_text(encoding='utf-8'))['tasks']
    require(len(tasks) == 100, 'D21 does not hold 100 tasks')
    keys = [task_key(t['dataset_config'], t['horizon'], t.get('target', 'target')) for t in tasks]
    require(len(set(keys)) == len(keys), 'Two fev-bench tasks with one key')
    trained, names = {}, [None] * len(keys)
    for model, name in FEV_FILES.items():
        rel = f'{FEV}/{name}'
        sha_of(rel)
        with open(root / rel, encoding='utf-8', newline='') as f:
            found = {}
            for r in csv.DictReader(f):
                require(not r['generate_univariate_targets_from'], f'{name}: generated targets')
                target = ast.literal_eval(r['target']) if r['target'].startswith('[') else r['target']
                k = task_key(r['dataset_config'], r['horizon'], target)
                require(k in keys and k not in found, f'{name}: a row without task of D21 or twice ({k[0]})')
                require(r['trained_on_this_dataset'] in ('True', 'False'), f'{name}: trained_on_this_dataset')
                found[k] = r
        trained[model] = [None if k not in found else found[k]['trained_on_this_dataset'] == 'True' for k in keys]
        for i, k in enumerate(keys):
            if k in found:
                require(names[i] in (None, found[k]['task_name']), 'Task names differ between the result files')
                names[i] = found[k]['task_name']
    return dict(entries=entries, gift_configs=gift, zs=zs, fev_tasks=names, fev_trained=trained, files=files)


# ---------------------------------------------------------------- counting

def stratum(r):
    return 0 if r < STRATA[0] else 1 if r < STRATA[1] else 2


def label_group(category, possible, kind):
    """Rules 1.3: (the group the series certainly belongs to or None, the groups it may belong to)."""
    poss = set(TIME) if possible is None else set(possible)
    if kind == 'A':
        if category == 'X':
            return 'contradicted', ()
        if category in ('E', 'F', 'S'):
            return 'outside', ()
        if category == 'N':
            return 'unexposed', ()
        if category == 'T':
            return (None, ('contradicted', 'outside')) if 'X' in poss else ('outside', ())
        if category == 'I':
            return None, (('contradicted',) if 'X' in poss else ()) + ('outside', 'unexposed')
        return None, GROUPS                                         # D, U
    if category in PRESENT:
        return 'contradicted', ()
    if category == 'S':
        return 'outside', ()
    if category == 'N':
        return 'unexposed', ()
    return None, GROUPS                                             # I, D, U


def _zero_share():
    return dict(n=0, cat=dict.fromkeys(CATEGORIES, 0), up=dict.fromkeys(TIME, 0), members=0, mem_yes=0, mem_unknown=0,
                sib_yes=0, sib_unknown=0, conflicts=0, computable=0, observed_T=dict.fromkeys(PRESENT, 0),
                trained=dict.fromkeys(TRAINED, 0))


def _zero_group():
    out = dict(n=0, S=0, S_daily=0, S_daily_computable=0, S_daily_top=0, daily=dict.fromkeys(CATEGORIES, 0), not_daily=0,
               S_bins={})
    for kind in ('A', 'B'):
        out[kind] = dict(lower=dict.fromkeys(GROUPS, 0), possible=dict.fromkeys(GROUPS, 0), undetermined=0)
    return out


def _zero_strata():
    return {'0': 0, '1': 0, '2': 0}


def _zero_similarity():
    return dict(series=0, without_siblings=0, bins_differing=0,
                daily=dict(series=0, not_computed=0, strata=_zero_strata(), partial=0, r=[], by_category={}),
                descriptive={}, not_computable={})


def _add_share(sh, c, computable):
    cat = c['category']
    require(cat in CATEGORIES, f'Unknown category {cat}')
    sh['n'] += 1
    sh['cat'][cat] += 1
    poss = set(TIME) if c.get('possible') is None else set(c['possible'])
    for t in TIME:
        if cat == t or (cat in ('T', 'I') and t in poss) or cat in ('D', 'U'):
            sh['up'][t] += 1
    sibling = c.get('sibling')
    require(sibling in ('yes', 'no', 'unknown'), f'Sibling flag {sibling}')
    if sibling == 'yes':
        sh['sib_yes'] += 1
    elif sibling == 'unknown':
        sh['sib_unknown'] += 1
    if cat in PRESENT:
        sh['members'] += 1
        if sibling == 'yes':
            sh['mem_yes'] += 1
        elif sibling == 'unknown':
            sh['mem_unknown'] += 1
    if c.get('conflicts'):
        sh['conflicts'] += 1
    if computable:
        sh['computable'] += 1
    if cat == 'T' and c.get('observed') in PRESENT:
        sh['observed_T'][c['observed']] += 1
    tt = c.get('trained_time') or 'none'
    require(tt in TRAINED, f'Training-record time {tt}')
    sh['trained'][tt] += 1


def _add(acc, r):
    m, b, e = r['model'], r['benchmark'], r['entry']
    require(m in MODELS and b in BENCHMARKS, f'Model or benchmark {m}, {b}')
    require(r['key'] == f"{m}|{e}|{r['row']}|{r['variable']}", f"Record key {r['key']}")
    sim = r.get('similarity')
    rv = sim.get('r') if sim else None
    kind = sim.get('kind') if sim else None
    partial = bool(sim.get('siblings_partial')) if sim else False
    for which in ('main', 'sensitivity'):
        _add_share(acc['shares'].setdefault(f'{which}|{b}|{m}|{e}', _zero_share()), r[which], rv is not None)
    c = r['main']
    cat = c['category']
    daily = r['freq'] == 'D'
    ts = ','.join(str(t) for t in sorted(r.get('tasks') or []))
    g = acc['groups'].setdefault(f'{b}|{m}|{e}|{ts}', _zero_group())
    g['n'] += 1
    for k in ('A', 'B'):
        certain, poss = label_group(cat, c.get('possible'), k)
        if certain is not None:
            g[k]['lower'][certain] += 1
        for h in poss:
            g[k]['possible'][h] += 1
        if poss:
            g[k]['undetermined'] += 1
    dbin = stratum(rv) if (kind == 'daily' and rv is not None) else None
    if cat == 'S':
        g['S'] += 1
        if daily:
            g['S_daily'] += 1
            if dbin is not None:
                g['S_daily_computable'] += 1
                g['S_daily_top'] += dbin == 2
    if daily:
        g['daily'][cat] += 1
        if cat == 'S':
            k = f"{'none' if dbin is None else dbin}|{int(partial)}"
            g['S_bins'][k] = g['S_bins'].get(k, 0) + 1
    else:
        g['not_daily'] += 1
    s = acc['similarity'].setdefault(f'{b}|{m}', _zero_similarity())
    s['series'] += 1
    if sim is None:
        s['without_siblings'] += 1
    elif kind == 'daily':
        d = s['daily']
        d['series'] += 1
        bc = d['by_category'].setdefault(cat, dict(_zero_strata(), not_computed=0))
        if rv is None:
            d['not_computed'] += 1
            bc['not_computed'] += 1
        else:
            st = str(stratum(rv))
            d['strata'][st] += 1
            bc[st] += 1
            d['r'].append(rv)
            d['partial'] += partial
            s['bins_differing'] += sim.get('bin') != stratum(rv)
    elif kind == 'descriptive':
        d = s['descriptive'].setdefault(sim.get('freq') or 'unknown', dict(series=0, not_computed=0, strata=_zero_strata(),
                                                                             partial=0, r=[]))
        d['series'] += 1
        if rv is None:
            d['not_computed'] += 1
        else:
            d['strata'][str(stratum(rv))] += 1
            d['r'].append(rv)
            d['partial'] += partial
    else:
        require(kind == 'not computable', f'Similarity kind {kind}')
        reason = sim.get('reason')
        s['not_computable'][reason] = s['not_computable'].get(reason, 0) + 1
    for field in EVIDENCE_FIELDS:
        k = f'{b}|{m}|{field}|{cat}|{c.get(field) or "none"}'
        acc['evidence'][k] = acc['evidence'].get(k, 0) + 1
    k = f"{b}|{m}|{r.get('verified') or 'not sampled'}"
    acc['verification'][k] = acc['verification'].get(k, 0) + 1


def count_source(path):
    """Additive counts of one source's records; every evaluation series has one record for each of the four models."""
    acc = dict(shares={}, groups={}, similarity={}, evidence={}, verification={})
    seen = {}
    with open(path, 'rb') as f:
        for line in f:
            require(line.endswith(b'\n'), f'{Path(path).name}: an incomplete last line')
            if not line.strip():
                continue
            r = json.loads(line)
            key = f"{r['entry']}|{r['row']}|{r['variable']}"
            models = seen.setdefault(key, [])
            require(r['model'] not in models, f'{key}: the record of {r["model"]} appears twice')
            models.append(r['model'])
            _add(acc, r)
    lacking = [k for k, v in seen.items() if len(v) != len(MODELS)]
    require(not lacking, f'{Path(path).name}: series without the record of every model, e.g. {lacking[:3]}')
    acc['series_keys'] = sorted(seen)
    acc['records'] = sum(len(v) for v in seen.values())
    return acc


def merge(a, b):
    """Sum of two count structures: numbers add, lists of r concatenate, dictionaries merge by key."""
    if isinstance(a, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if k in out else v
        return out
    if isinstance(a, list):
        return a + b
    return a + b


# ---------------------------------------------------------------- statistics

def _share_block(sh):
    n, c = sh['n'], sh['cat']
    f = lambda x: x / n
    m = sh['members']
    return dict(n=n, counts=dict(c), confirmed_members=m, undetermined_at_series_level=c['I'],
                X=[f(c['X']), f(sh['up']['X'])], E=[f(c['E']), f(sh['up']['E'])], F=[f(c['F']), f(sh['up']['F'])],
                S=[f(c['S']), f(c['S'] + c['I'] + c['D'] + c['U'])],
                source_overlap=[f(sum(c[k] for k in 'XEFTISD')), f(sum(c[k] for k in 'XEFTISDU'))],
                observed_among_T=dict(sh['observed_T']), series_with_identity_conflicts=sh['conflicts'],
                similarity_computable=sh['computable'], trained_time_counts=dict(sh['trained']),
                sibling_any=[f(sh['sib_yes']), f(sh['sib_yes'] + sh['sib_unknown'])],
                sibling_among_present=[sh['mem_yes'] / m, (sh['mem_yes'] + sh['mem_unknown']) / m] if m else None)


def shares(blocks):
    """blocks: dataset -> share counts. By series (the sum), by dataset (equal weights over the datasets where each share is
    defined) and per dataset."""
    total = None
    for v in blocks.values():
        total = v if total is None else merge(total, v)
    per = {d: _share_block(v) for d, v in sorted(blocks.items())}
    by_dataset = {}
    for q in ('X', 'E', 'F', 'S', 'source_overlap', 'sibling_any', 'sibling_among_present'):
        vals = [p[q] for p in per.values() if p[q] is not None]
        by_dataset[q] = dict(bounds=[sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals)] if vals else None,
                             datasets=len(vals))
    return dict(by_series=_share_block(total), by_dataset=by_dataset, datasets=len(per), per_dataset=per)


def bounds(group, kind):
    n = group['n']
    lo, po = group[kind]['lower'], group[kind]['possible']
    f = lambda x: x / n if n else None
    return dict(n=n, **{g: dict(lower=lo[g], upper=lo[g] + po[g], lower_share=f(lo[g]), upper_share=f(lo[g] + po[g]))
                        for g in GROUPS})


def unit_class(group, kind):
    if not group['n']:
        return NO_SERIES
    k = group[kind]
    if k['lower']['contradicted']:
        return 'determined_contradiction'
    if k['possible']['contradicted']:
        return 'possible_contradiction'
    if k['lower']['outside']:
        return 'outside_only'
    if k['undetermined']:
        return 'undetermined'
    return 'unexposed'


def _mean(pairs):
    """pairs: [(count, (lower, upper))]."""
    n = sum(k for k, _ in pairs)
    if not n:
        return None
    return [sum(k * v[0] for k, v in pairs) / n, sum(k * v[1] for k, v in pairs) / n]


def project(group, scenario):
    """Design, projection, from the counts of one set of series under one scenario (None: no scenario)."""
    sc = scenario or {}
    coef = {int(k): (float(v[0]), float(v[1])) for k, v in (sc.get('lambda_sib') or {}).items() if v is not None}
    daily = group['daily']
    out = dict(scenario={k: sc.get(k) for k in SCENARIO_KEYS},
               counts=dict(series=group['n'], not_daily=group['not_daily'], daily=dict(daily)))
    if not coef:
        return dict(out, main=None, sensitivity=None, reason='no coefficient for this scenario')
    bins = {}
    for k, v in group['S_bins'].items():
        b, p = k.split('|')
        bins[(None if b == 'none' else int(b), p == '1')] = v
    projected = {k: v for k, v in bins.items() if k[0] is not None and k[0] in coef}
    n_proj = sum(projected.values())
    s_out = daily['S'] - n_proj
    partial = sum(v for (b, p), v in projected.items() if p)
    rows = [(daily['N'], (0.0, 0.0))] + [(v, coef[b]) for (b, p), v in projected.items()]
    out['main'] = dict(unseen_confirmed=daily['N'] + daily['S'], projected=daily['N'] + n_proj, S_not_projectable=s_out,
                       S_bin_from_part_of_siblings=partial, interval=_mean(rows))
    extra = daily['I'] + daily['D'] + daily['U']
    if any(b not in coef for b in range(len(STRATA) + 1)):
        out['sensitivity'] = dict(added_S_not_projectable=s_out, added_I_D_U=extra, widened_partial_S=partial, interval=None,
                                  reason='a similarity bin without coefficient')
        return out
    lo, hi = min(v[0] for v in coef.values()), max(v[1] for v in coef.values())
    hull = lambda b: (min(coef[k][0] for k in coef if k >= b), max(coef[k][1] for k in coef if k >= b))
    wide = ([(daily['N'], (0.0, 0.0))] + [(v, hull(b) if p else coef[b]) for (b, p), v in projected.items()]
            + [(s_out, (lo, hi)), (extra, (min(0.0, lo), max(0.0, hi)))])
    out['sensitivity'] = dict(added_S_not_projectable=s_out, added_I_D_U=extra, widened_partial_S=partial,
                              n=sum(k for k, _ in wide), interval=_mean(wide))
    return out


def quartiles(values):
    """Minimum, quartiles and maximum, linear interpolation between order statistics."""
    if not values:
        return None
    v = sorted(values)
    out = []
    for p in (0, 0.25, 0.5, 0.75, 1):
        h = (len(v) - 1) * p
        i = math.floor(h)
        out.append(v[i] if i + 1 >= len(v) else v[i] + (h - i) * (v[i + 1] - v[i]))
    return out


def similarity(s):
    d = s['daily']
    strata = lambda x: [x['0'], x['1'], x['2']]
    out = dict(series=s['series'], without_siblings=s['without_siblings'],
               daily=dict(series=d['series'], computed=d['series'] - d['not_computed'], not_computed=d['not_computed'],
                          strata=strata(d['strata']), siblings_partial=d['partial'], quartiles=quartiles(d['r']),
                          strata_by_category={c: strata(v) + [v['not_computed']] for c, v in d['by_category'].items()}),
               descriptive={f: dict(series=v['series'], computed=v['series'] - v['not_computed'], not_computed=v['not_computed'],
                                    strata=strata(v['strata']), siblings_partial=v['partial'], quartiles=quartiles(v['r']))
                            for f, v in sorted(s['descriptive'].items())},
               not_computable=dict(sorted(s['not_computable'].items())))
    return out


def recompute(acc, inp, scenarios=None):
    res = dict(series={}, shares={}, evidence={}, similarity={}, projection={}, verification={})
    groups = {}
    for k, v in acc['groups'].items():
        b, m, e, ts = k.split('|')
        groups.setdefault((b, m), []).append((e, tuple(int(t) for t in ts.split(',')) if ts else (), v))
    sc_list = scenarios or [None]
    total = lambda items: _sum_groups([v for _, _, v in items])
    for b in BENCHMARKS:
        for key in res:
            res[key][b] = {}
        for m in MODELS:
            items = groups.get((b, m), [])
            n = sum(v['n'] for _, _, v in items)
            res['series'][b][m] = n
            if not n:
                res['shares'][b][m] = None
                continue
            res['shares'][b][m] = {which: shares({k.split('|')[3]: v for k, v in acc['shares'].items()
                                                  if k.startswith(f'{which}|{b}|{m}|')})
                                   for which in ('main', 'sensitivity')}
            ev = {}
            for k, v in acc['evidence'].items():
                bb, mm, field, cat, val = k.split('|')
                if (bb, mm) == (b, m):
                    ev.setdefault(field, {}).setdefault(cat, {})[val] = v
            res['evidence'][b][m] = ev
            res['similarity'][b][m] = similarity(acc['similarity'][f'{b}|{m}'])
            res['projection'][b][m] = [project(total(items), sc) for sc in sc_list]
            res['verification'][b][m] = {k.split('|')[2]: v for k, v in sorted(acc['verification'].items())
                                         if k.startswith(f'{b}|{m}|')}
    res['labels'] = [label_result(L, groups, inp, sc_list) for L in LABELS]
    res['fev_consistency'] = fev_consistency(groups, inp)
    res['bins_differing_from_r'] = sum(v['bins_differing'] for v in acc['similarity'].values())
    return res


def _sum_groups(vs):
    out = _zero_group()
    for v in vs:
        out = merge(out, v)
    return out


def _units(items, benchmark, inp, scope=None):
    if benchmark == GIFT:
        by_entry = {}
        for e, _, v in items:
            by_entry.setdefault(e, []).append(v)
        out = []
        for code, cs in sorted(inp['gift_configs'].items()):
            for c in cs:
                if scope is None or c in scope:
                    out.append((c, _sum_groups(by_entry.get(code, []))))
        return sorted(out, key=lambda x: x[0])
    if benchmark == CB2:
        return [(a['name'], _sum_groups([v for e, _, v in items if e == code]))
                for code, a in sorted(inp['entries'].items()) if a['benchmark'] == CB2]
    return [(t, _sum_groups([v for _, ts, v in items if t in ts])) for t in range(len(inp['fev_tasks']))
            if scope is None or t in scope]


def _unit_classes(units, kind):
    per = {str(u): unit_class(v, kind) for u, v in units}
    return dict(counts={c: sum(x == c for x in per.values()) for c in UNIT_CLASSES + (NO_SERIES,)}, per_unit=per)


def label_result(L, groups, inp, sc_list):
    lid, model, benchmark, kind, applies, role = L
    items = groups.get((benchmark, model), [])
    scope = None
    if applies == 'GiftEval-ZS':
        scope = set(inp['zs'])
        codes = {code for code, cs in inp['gift_configs'].items() if scope & set(cs)}
        chosen = [x for x in items if x[0] in codes]
    elif applies == 'not trained':
        scope = {t for t, v in enumerate(inp['fev_trained'][model]) if v is False}
        chosen = [x for x in items if scope & set(x[1])]
    else:
        chosen = items
    g = _sum_groups([v for _, _, v in chosen])
    out = dict(id=lid, model=model, benchmark=benchmark, kind=kind, applies=applies, role=role, series=g['n'])
    if role == 'not compared':
        return out
    bd = bounds(g, kind)
    s_stats = dict(S=g['S'], S_daily=g['S_daily'], S_daily_similarity_computable=g['S_daily_computable'],
                   S_daily_highest_stratum=g['S_daily_top'])
    if role == 'report only':
        return dict(out, contradicted_upper=dict(count=bd['contradicted']['upper'], share=bd['contradicted']['upper_share']),
                    outside=bd['outside'], unexposed=bd['unexposed'], outside_S=s_stats)
    c = bd['contradicted']
    code = 'inconsistent' if c['lower'] >= 1 else 'not_excluded' if c['upper'] > 0 else 'none_found'
    return dict(out, bounds=bd, outside_S=s_stats, units=_unit_classes(_units(items, benchmark, inp, scope), kind),
                verdict=dict(code=code), projection=[project(g, sc) for sc in sc_list])


def fev_consistency(groups, inp):
    out = {}
    for model in MODELS:
        classes = _unit_classes(_units(groups.get((FEVB, model), []), FEVB, inp), 'B')['per_unit']
        table = {k: dict.fromkeys(UNIT_CLASSES + (NO_SERIES,), 0) for k in ('False', 'True', 'absent')}
        tasks = []
        for t, v in enumerate(inp['fev_trained'][model]):
            table['absent' if v is None else str(v)][classes[str(t)]] += 1
            tasks.append(dict(task=t, name=inp['fev_tasks'][t], trained_on_this_dataset=v, unit_class=classes[str(t)]))
        out[model] = dict(table=table, tasks=tasks)
    return out


# ---------------------------------------------------------------- comparison

def compare(mine, theirs, path='', out=None):
    """Every difference between the recomputed value and the aggregation's: missing keys, other values, numbers outside
    the relative tolerance. Keys only the aggregation has (texts, notes) are compared where this script computes them."""
    out = [] if out is None else out
    if isinstance(mine, dict) and isinstance(theirs, dict):
        for k, v in mine.items():
            if k not in theirs:
                out.append(dict(path=f'{path}/{k}', independent=v, aggregate='(missing)'))
            else:
                compare(v, theirs[k], f'{path}/{k}', out)
    elif isinstance(mine, list) and isinstance(theirs, list):
        if len(mine) != len(theirs):
            out.append(dict(path=path, independent=f'{len(mine)} items', aggregate=f'{len(theirs)} items'))
        else:
            for i, (a, b) in enumerate(zip(mine, theirs)):
                compare(a, b, f'{path}[{i}]', out)
    elif isinstance(mine, bool) or isinstance(theirs, bool) or mine is None or theirs is None:
        if mine is not theirs and mine != theirs:
            out.append(dict(path=path, independent=mine, aggregate=theirs))
    elif isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
        if isinstance(mine, int) and isinstance(theirs, int):
            if mine != theirs:
                out.append(dict(path=path, independent=mine, aggregate=theirs))
        elif abs(mine - theirs) > RELATIVE * max(1.0, abs(mine), abs(theirs)):
            out.append(dict(path=path, independent=mine, aggregate=theirs))
    elif mine != theirs:
        out.append(dict(path=path, independent=mine, aggregate=theirs))
    return out


def comparable(res, agg):
    """The parts of the aggregation's output that this script recomputes, in the same layout."""
    labels = {L['id']: L for L in agg['labels']}
    mine_labels = {L['id']: L for L in res['labels']}
    out_a, out_m = {}, {}
    for k in ('series', 'shares', 'evidence', 'similarity', 'projection', 'verification', 'fev_consistency'):
        out_a[k], out_m[k] = agg[k], res[k]
    out_a['labels'] = {i: dict(L, verdict=dict(code=L['verdict']['code'])) if 'verdict' in L else L for i, L in labels.items()}
    out_m['labels'] = mine_labels
    return out_m, out_a


# ---------------------------------------------------------------- run

def run(rundir, aggregate_path, out, scenarios_path=None, budget=170.0, work=WORK, root=ROOT, inp=None):
    """Counts every finished source (cached), recomputes, compares with the aggregation and writes out (exclusively).
    Returns True when written, False when stopped by the budget (run again)."""
    t0 = time.time()
    root, rundir = Path(root), Path(rundir)
    require(not Path(out).exists(), f'{out} exists')
    src = rundir / 'sources'
    sources = sorted(p.stem for p in src.glob('*.jsonl'))
    require(sources, 'No records')
    unfinished = [s for s in sources if not (src / f'{s}.done').exists()]
    require(not unfinished, 'Sources not finished: ' + ', '.join(unfinished[:8]))
    inp = inp or read_inputs(root)
    cache = Path(root) / work
    cache.mkdir(parents=True, exist_ok=True)
    acc, meta, keys = None, [], set()
    for s in sources:
        digest = file_sha(src / f'{s}.jsonl')
        path = cache / f'{s}_{digest[:16]}.json'
        if path.exists():
            part = json.loads(path.read_text(encoding='utf-8'))
        else:
            if time.time() - t0 > budget * COUNT_SHARE:
                return False
            part = count_source(src / f'{s}.jsonl')
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(part), encoding='utf-8')
            tmp.replace(path)
        done = json.loads((src / f'{s}.done').read_text(encoding='utf-8'))
        require(done['records'] == part['records'], f'{s}: the records do not match its .done')
        dup = keys & set(part['series_keys'])
        require(not dup, f'{s}: series also in another source, e.g. {sorted(dup)[:3]}')
        keys |= set(part['series_keys'])
        meta.append(dict(source=s, records=part['records'], sha256=digest, dropped=(done.get('info') or {}).get('dropped')))
        body = {k: v for k, v in part.items() if k not in ('series_keys', 'records')}
        acc = body if acc is None else merge(acc, body)
    if time.time() - t0 > budget * COUNT_SHARE:
        return False
    scenarios = json.loads(Path(scenarios_path).read_text(encoding='utf-8')) if scenarios_path else None
    res = recompute(acc, inp, scenarios)
    agg = json.loads(Path(aggregate_path).read_text(encoding='utf-8'))
    mine, theirs = comparable(res, agg)
    diffs = compare(mine, theirs)
    run_agg = agg['run']
    run_diffs = compare(dict(records=sum(x['records'] for x in meta), evaluation_series=len(keys),
                             sources={x['source']: dict(records=x['records'], sha256=x['sha256']) for x in meta}),
                        dict(records=run_agg['records'], evaluation_series=run_agg['evaluation_series'],
                             sources={x['source']: dict(records=x['records'], sha256=x['sha256']) for x in run_agg['sources']}),
                        '/run')
    files_agg = agg.get('inputs') or {}
    input_diffs = [dict(path=f'/inputs/{p}', independent=h, aggregate=files_agg.get(p, '(missing)'))
                   for p, h in inp['files'].items() if files_agg and p in files_agg and files_agg[p] != h]
    diffs = run_diffs + input_diffs + diffs
    record = dict(record_id='prevalence_aggregate_independent_v01', created_utc=datetime.now(timezone.utc).isoformat(),
                  script=dict(path='scripts/recompute_prevalence_aggregate_independent_v01.py', sha256=file_sha(Path(__file__))),
                  aggregate=dict(path=str(aggregate_path), sha256=file_sha(aggregate_path)),
                  run=dict(dir=str(rundir), sources=meta, records=sum(x['records'] for x in meta), evaluation_series=len(keys)),
                  inputs=inp['files'], scenarios=None if not scenarios_path else dict(path=str(scenarios_path),
                                                                                       sha256=file_sha(scenarios_path)),
                  agree=not diffs and res['bins_differing_from_r'] == 0, differences=len(diffs),
                  first_differences=diffs[:200], bins_differing_from_r=res['bins_differing_from_r'],
                  recomputed={k: v for k, v in res.items() if k != 'bins_differing_from_r'})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    return True


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) in (3, 4):
        ok = run(a[0], a[1], a[2], a[3] if len(a) == 4 else None)
        if ok:
            r = json.loads(Path(a[2]).read_text(encoding='utf-8'))
            print('written;', 'agrees with the aggregation' if r['agree'] else f"{r['differences']} differences")
        else:
            print('stopped before the time budget; run again to continue')
    else:
        print(__doc__)
