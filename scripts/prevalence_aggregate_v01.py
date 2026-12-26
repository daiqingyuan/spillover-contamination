#!/usr/bin/env python3
"""Aggregation of the series-level classification of the prevalence study: the statistics of the design
(protocol/prevalence_design_v01.json: counts and bounds by series and by dataset, the identity sensitivity analysis, the
similarity distribution, the projection), the comparison with the documented leakage labels (rules, section 1) and the
similarity of every evaluation series with siblings (amendment A). Written and tested on fictitious records before any run
on real data; its SHA-256 is recorded before the run. Every statistic comes from the frozen functions: shares() and
projection() of scripts/prevalence_classify_v01.py, label_bounds() and unit_class() of scripts/prevalence_rules_v01.py,
similarity_bin() for the strata.

Inputs
- The records of scripts/prevalence_run_v01.py in RUNDIR/sources/<source>.jsonl, every source finished (<source>.done):
  one record per model and evaluation series, every evaluation series present once for each of the four models.
- Table A of the round-1 consensus (benchmark entries), read by prevalence_inputs_v01.consensus_models().
- The GIFT-Eval configurations (D20), the fev-bench and Chronos Benchmark II task lists (D21, D22), with the SHA-256 of
  section 8 of the rules; the four fev-bench result files with the size and git blob SHA of section 8; the GiftEval-ZS
  configurations of D08 table 7 (ZS, SHA-256 pinned below).
- Optional: projection scenarios, a JSON list of dict(domain, family, policy, batch, lambda_sib={stratum: [lower, upper] or
  null}) from this study's measurements. Without it projection() is called with no coefficient and gives its counts only.

Choices fixed here, where the design and the rules leave them to the implementation
- Datasets of the equal weights (design statistics.weights): the benchmark's datasets as table A lists them (GIFT-Eval
  dataset and frequency, Chronos Benchmark II dataset, fev-bench dataset configuration).
- Units of rules 1.4 item 2: GIFT-Eval configurations of D20 (dataset/frequency/term; every series of a table-A entry is in
  each configuration of the entry, matched as the round-1 material matched them), Chronos Benchmark II datasets (table-A
  entries), fev-bench tasks (indices of D21; the result files are matched by dataset configuration, horizon and targets).
  A unit without evaluation series is reported apart and not classified.
- Similarity computable (design statistics.counts): the record of amendment A holds a value r, daily or descriptive.
- S of the group outside the label's definition (rules 1.4 item 1): the series of category S under the label, the daily
  ones among them, those with a computable daily similarity and those in the highest stratum (r >= 0.6).
- Descriptive similarity, reported apart: by frequency, the strata of similarity_bin() and the quartiles.
- Also reported, descriptive: by category, the evidence level, how the same series was identified, how the source status
  was found and the evidence of the siblings (classify() outputs, design definitions.evidence_level).

Usage (project root): python3 scripts/prevalence_aggregate_v01.py RUNDIR OUT.json [SCENARIOS.json]
Compacts the records of every finished source into WORK (once per file content), stops before the time budget (run again
to continue), then writes OUT.json, created exclusively.
"""
import ast
import csv
import hashlib
import io
import json
import re
import sys
import time
from array import array
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402

MODELS = ('Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex')
BENCHMARKS = ('GIFT-Eval', 'Chronos Benchmark II', 'fev-bench')
GIFT, CB2, FEVB = BENCHMARKS
DOCS = 'evidence/prevalence_v01/coding_v01/material_v1.0/文档'
D20 = f'{DOCS}/D20/dataset_configurations.csv'
TASKS = {FEVB: f'{DOCS}/D21/tasks.yaml', CB2: f'{DOCS}/D22/tasks.yaml'}
FEV = 'data/prevalence_v01/raw/github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a'
FEV_RESULTS = {'Chronos-2': 'benchmarks/fev_bench/results/chronos-2.csv', 'TimesFM 2.5': 'benchmarks/fev_bench/results/timesfm-2_5.csv',
               'Moirai-2': 'benchmarks/fev_bench/results/moirai-2_0.csv', 'TiRex': 'benchmarks/fev_bench/results/tirex.csv'}
PINNED_RESULT = re.compile(r'^\| `(benchmarks/fev_bench/results/[^`]+)` \| (\d+) \| `([0-9a-f]{40})` \|$')
ZS = 'evidence/prevalence_v01/labels_v01/GIFTEVAL_ZS_D08_TABLE7_v01.json'
ZS_SHA256 = 'bfb7bff8ba722e7fdc2ce03199a6b1867a4d15659c90171a3f8d243eca76765e'
WORK = 'data/cache/prevalence_v01/aggregate'
COMPACT_SHARE = 0.3                # share of the time budget after which no source is compacted and nothing aggregated
N_CONFIGS, N_ZS, N_FEV_TASKS, N_CB2 = 97, 81, 100, 27
LABELS = (
    dict(id='L1', model='Moirai-2', benchmark=GIFT, kind='A', applies='all', role='compared'),
    dict(id='L2', model='TimesFM 2.5', benchmark=GIFT, kind='A', applies='all', role='compared'),
    dict(id='L3', model='Chronos-2', benchmark=GIFT, kind='A', applies='all', role='report only'),
    dict(id='L4', model='TiRex', benchmark=GIFT, kind='A', applies='all', role='not compared'),
    dict(id='L5', model='TiRex', benchmark=GIFT, kind='B', applies='GiftEval-ZS', role='compared'),
    dict(id='L6', model='Chronos-2', benchmark=CB2, kind='B', applies='all', role='compared'),
    dict(id='L7', model='TiRex', benchmark=CB2, kind='B', applies='all', role='compared'),
    dict(id='L8', model='Chronos-2', benchmark=FEVB, kind='B', applies='not trained', role='compared'),
    dict(id='L9', model='TimesFM 2.5', benchmark=FEVB, kind='B', applies='not trained', role='compared'),
    dict(id='L10', model='Moirai-2', benchmark=FEVB, kind='B', applies='not trained', role='compared'),
    dict(id='L11', model='TiRex', benchmark=FEVB, kind='B', applies='not trained', role='compared'))
VERDICT = {'inconsistent': '这条标注在序列级与语料不符', 'not_excluded': '不能排除矛盾', 'none_found': '未发现矛盾'}
OUTSIDE_TEXT = '标注定义之外的曝光'
NOT_COMPARED = 'L4 belongs to the checkpoint TiRex-1.1-gifteval, not to the corpus of TiRex in the design (rules 1.5)'
NO_SERIES = 'no evaluation series'
CAT = {c: i for i, c in enumerate(F.CATEGORIES)}
SIB = {s: i for i, s in enumerate(F.SIBLING)}
TT = {t: i for i, t in enumerate(F.TRAINED_TIMES)}
OBS = {c: i for i, c in enumerate(F.PRESENT)}
BIT = {'X': 1, 'E': 2, 'F': 4}
KIND = {'daily': 0, 'descriptive': 1, 'not computable': 2}
STRINGS = ('entry', 'series', 'freq', 'tasks', 'verified', 'sim_freq', 'sim_reason')
IDENTITY = ('identifier', 'values')
SIBLING_EVIDENCE = ('series', 'trained')
BYTES = ('model', 'bench', 'm_cat', 'm_poss', 'm_obs', 'm_tt', 'm_sib', 's_cat', 's_poss', 's_obs', 's_tt', 's_sib',
         'sim_kind', 'sim_bin', 'sim_partial', 'm_evid', 'm_ident', 'm_basis', 'm_sibev')
INTS = STRINGS + ('m_conf', 's_conf', 'sim_computed', 'sim_siblings')


class AggregateError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise AggregateError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blob_sha(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


# ---------------------------------------------------------------- inputs

def gift_configurations(entries, configs):
    """D20 configurations of every GIFT-Eval entry of table A (entries: code -> dict(name, details)), matched as the
    round-1 material matched them; the terms and the frequency must be those of table A."""
    key = lambda s: s.lower().replace('_with_missing', '').replace('saugeenday', 'saugeen')
    by_key = {key(a['name']): code for code, a in entries.items()}
    require(len(by_key) == len(entries), 'Two GIFT-Eval entries share a name')
    out = {code: [] for code in entries}
    for c in configs:
        parts = c.split('/')
        code = by_key.get(key('/'.join(parts[:-1]))) or by_key.get(key(parts[0]))
        require(code is not None, f'GIFT-Eval configuration without a table-A entry: {c}')
        out[code].append(c)
    for code, a in entries.items():
        terms = re.search(r'预测长度档 ([a-z, ]+)', a['details'])
        freq = re.search(r'频率 ([^；]+)；', a['details'])
        require(terms is not None and freq is not None, f'Table A gives no terms or frequency for {code}')
        require(sorted(c.split('/')[-1] for c in out[code]) == sorted(t.strip() for t in terms.group(1).split(',')),
                f'The configurations of {code} do not have the terms of table A')
        require(all(c.split('/')[-2] == freq.group(1) for c in out[code]), f'The configurations of {code} have another frequency')
    return {code: sorted(v) for code, v in out.items()}


def _task_key(dataset_config, horizon, generate, target):
    if generate:
        return dataset_config, int(horizon), generate, ()
    target = [target] if isinstance(target, str) else list(target)
    return dataset_config, int(horizon), '', tuple(sorted(target))


def fev_trained(tasks, results):
    """trained_on_this_dataset of every task (index of D21) in each result file (model -> csv text): True, False, or None
    when the file has no row for the task. Rows are matched by dataset configuration, horizon and targets."""
    keys = [_task_key(t['dataset_config'], t['horizon'], t.get('generate_univariate_targets_from'), t.get('target', 'target'))
            for t in tasks]
    require(len(set(keys)) == len(keys), 'Two fev-bench tasks share dataset configuration, horizon and targets')
    trained, names = {}, {}
    for model, text in results.items():
        rows = list(csv.DictReader(io.StringIO(text)))
        found = {}
        for r in rows:
            target = ast.literal_eval(r['target']) if r['target'].startswith('[') else r['target']
            k = _task_key(r['dataset_config'], r['horizon'], r['generate_univariate_targets_from'], target)
            require(k not in found, f'{model}: two result rows for one task ({k[0]})')
            require(r['trained_on_this_dataset'] in ('True', 'False'), f'{model}: trained_on_this_dataset is not True or False')
            found[k] = r
        require(set(found) <= set(keys), f'{model}: result rows without a task of D21')
        trained[model] = [None if k not in found else found[k]['trained_on_this_dataset'] == 'True' for k in keys]
        for i, k in enumerate(keys):
            if k in found:
                require(names.setdefault(i, found[k]['task_name']) == found[k]['task_name'], 'Task names differ between files')
    return trained, [names.get(i) for i in range(len(tasks))]


def inputs(root=ROOT):
    """Table A entries, GIFT-Eval configurations, GiftEval-ZS configurations, the fev-bench tasks with the
    trained_on_this_dataset of each model, and the SHA-256 of every input."""
    import prevalence_inputs_v01 as I
    root = Path(root)
    fr = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))
    require(sha(root / FZ.TEXT) == fr['text']['sha256'], 'The rule text is not the frozen one')
    pinned = fr['inputs']
    for p in (D20,) + tuple(TASKS.values()):
        require(sha(root / p) == pinned[p], f'{p} does not have the SHA-256 pinned in section 8 of the rules')
    require(sha(root / ZS) == ZS_SHA256, f'{ZS} is not the extracted file')
    blobs = {m.group(1): (int(m.group(2)), m.group(3)) for m in map(PINNED_RESULT.match, (root / FZ.TEXT).read_text(encoding='utf-8').splitlines()) if m}
    results, used = {}, {}
    for model, rel in FEV_RESULTS.items():
        data = (root / FEV / rel).read_bytes()
        require((len(data), blob_sha(data)) == blobs.get(rel), f'{rel} does not have the size and git blob SHA of section 8')
        results[model] = data.decode('utf-8')
        used[f'{FEV}/{rel}'] = sha(root / FEV / rel)
    table_a, _ = I.consensus_models()
    entries = {a['行号']: dict(benchmark=a['基准'], name=a['条目名（基准中的写法）'], details=a['基准中的信息'] or '') for a in table_a}
    require(len(entries) == len(table_a), 'Table A codes are not unique')
    with open(root / D20, encoding='utf-8') as f:
        configs = [r['dataset'] for r in csv.DictReader(f)]
    require(len(configs) == N_CONFIGS == len(set(configs)), 'D20 does not list 97 configurations')
    gift = gift_configurations({c: a for c, a in entries.items() if a['benchmark'] == GIFT}, configs)
    zs = json.loads((root / ZS).read_text(encoding='utf-8'))['giftevalzs_configurations']
    require(len(zs) == N_ZS and set(zs) <= set(configs), 'The GiftEval-ZS configurations are not 81 configurations of D20')
    tasks = {b: yaml.safe_load((root / p).read_text(encoding='utf-8'))['tasks'] for b, p in TASKS.items()}
    require(len(tasks[FEVB]) == N_FEV_TASKS, 'D21 does not hold 100 tasks')
    cb2 = {c: a for c, a in entries.items() if a['benchmark'] == CB2}
    require(len(cb2) == N_CB2 and sorted(a['name'] for a in cb2.values()) == sorted(t['dataset_config'] for t in tasks[CB2]),
            'The Chronos Benchmark II entries are not the 27 datasets of D22')
    trained, names = fev_trained(tasks[FEVB], results)
    files = {p: pinned[p] for p in (D20,) + tuple(TASKS.values())}
    files.update(used)
    files[ZS] = ZS_SHA256
    files['round-1 consensus workbook'] = I.B.CONSENSUS_SHA256
    return dict(entries=entries, gift_configs=gift, zs=sorted(zs), fev_tasks=names, fev_trained=trained, files=files)


# ---------------------------------------------------------------- records

class Strings:
    def __init__(self, items=()):
        self.items = list(items)
        self.index = {s: i for i, s in enumerate(self.items)}

    def __call__(self, s):
        if s is None:
            return -1
        i = self.index.get(s)
        if i is None:
            i = self.index[s] = len(self.items)
            self.items.append(s)
        return i


def compact_lines(lines):
    """Compact arrays and string tables of the records of one source (iterable of JSON lines)."""
    strings = {k: Strings() for k in STRINGS}
    col = {k: array('b') for k in BYTES}
    col.update({k: array('i') for k in INTS})
    col['sim_r'] = array('d')
    keys = set()
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        key = rec['key']
        require(key not in keys, f'Record {key} appears twice')
        keys.add(key)
        model, series = key.split('|', 1)
        require(model == rec['model'] and model in MODELS, f'Unknown model in {key}')
        require(rec['benchmark'] in BENCHMARKS, f"Unknown benchmark {rec['benchmark']}")
        col['model'].append(MODELS.index(model))
        col['bench'].append(BENCHMARKS.index(rec['benchmark']))
        col['entry'].append(strings['entry'](rec['entry']))
        col['series'].append(strings['series'](series))
        col['freq'].append(strings['freq'](rec['freq']))
        t = rec.get('tasks')
        col['tasks'].append(strings['tasks'](None if t is None else ','.join(str(int(x)) for x in t)))
        col['verified'].append(strings['verified'](rec.get('verified')))
        for p, a in (('m', rec['main']), ('s', rec['sensitivity'])):
            col[f'{p}_cat'].append(CAT[a['category']])
            col[f'{p}_poss'].append(sum(BIT[c] for c in (a.get('possible') or ())))
            col[f'{p}_obs'].append(-1 if a.get('observed') is None else OBS[a['observed']])
            col[f'{p}_tt'].append(-1 if a.get('trained_time') is None else TT[a['trained_time']])
            col[f'{p}_sib'].append(SIB[a['sibling']])
            col[f'{p}_conf'].append(len(a.get('conflicts') or ()))
        a = rec['main']
        col['m_evid'].append(-1 if a.get('evidence') is None else F.LEVELS.index(a['evidence']))
        col['m_ident'].append(-1 if a.get('identity') is None else IDENTITY.index(a['identity']))
        col['m_basis'].append(-1 if a.get('source_basis') is None else F.BASIS.index(a['source_basis']))
        col['m_sibev'].append(-1 if a.get('sibling_evidence') is None else SIBLING_EVIDENCE.index(a['sibling_evidence']))
        s = rec.get('similarity')
        s = s if s is not None else {}
        col['sim_kind'].append(KIND[s['kind']] if s else -1)
        col['sim_r'].append(np.nan if s.get('r') is None else float(s['r']))
        col['sim_bin'].append(-1 if s.get('kind') != 'daily' or s.get('bin') is None else int(s['bin']))
        col['sim_partial'].append(int(bool(s.get('siblings_partial'))))
        col['sim_computed'].append(int(s.get('computed') or 0))
        col['sim_siblings'].append(int(s.get('siblings') or 0))
        col['sim_freq'].append(strings['sim_freq'](s.get('freq') if s.get('kind') == 'descriptive' else None))
        col['sim_reason'].append(strings['sim_reason'](s.get('reason')))
    arrays = {k: np.frombuffer(v, dtype=np.int8 if k in BYTES else np.int32 if k in INTS else np.float64).copy()
              for k, v in col.items()}
    return arrays, {k: v.items for k, v in strings.items()}


def compact_source(path, work, compute=True):
    """Compact records of one finished source, cached in work by the SHA-256 of the file; None when not cached and
    compute is False."""
    raw = Path(path).read_bytes()
    require(not raw or raw.endswith(b'\n'), f'{path} ends in a cut line')
    digest = hashlib.sha256(raw).hexdigest()
    work = Path(work)
    npz, js = work / f'{Path(path).stem}_{digest[:16]}.npz', work / f'{Path(path).stem}_{digest[:16]}.json'
    if npz.exists() and js.exists():
        meta = json.loads(js.read_text(encoding='utf-8'))
        if meta['sha256'] == digest:
            with np.load(npz) as z:
                return digest, {k: z[k] for k in z.files}, meta['strings']
    if not compute:
        return None
    arrays, strings = compact_lines(raw.split(b'\n'))
    work.mkdir(parents=True, exist_ok=True)
    np.savez(npz, **arrays)
    js.write_text(json.dumps(dict(sha256=digest, strings=strings), ensure_ascii=False), encoding='utf-8')
    return digest, arrays, strings


def combine(parts):
    """Global arrays from the compact sources (list of (arrays, strings)); every evaluation series once for each model,
    with the same benchmark and entry."""
    require(parts, 'No records')
    tables = {k: Strings() for k in STRINGS}
    out = {k: [] for k in BYTES + INTS + ('sim_r',)}
    for arrays, strings in parts:
        for k in out:
            a = arrays[k]
            if k in STRINGS:
                remap = np.array([tables[k](s) for s in strings[k]] + [-1], dtype=np.int32)
                a = remap[a]                                      # -1 stays -1 (last element)
            out[k].append(a)
    d = {k: np.concatenate(v) for k, v in out.items()}
    n = len(d['model'])
    pair = d['series'].astype(np.int64) * len(MODELS) + d['model']
    require(np.unique(pair).size == n, 'An evaluation series has two records for one model')
    count = np.bincount(d['series'], minlength=len(tables['series'].items))
    require(bool((count == len(MODELS)).all()), 'An evaluation series lacks the record of a model')
    order = np.lexsort((d['model'], d['series']))
    for k in ('bench', 'entry'):
        v = d[k][order].reshape(-1, len(MODELS))
        require(bool((v == v[:, :1]).all()), f'An evaluation series has different {k} values across models')
    d['strings'] = {k: v.items for k, v in tables.items()}
    return d


# ---------------------------------------------------------------- statistics

def _possible(bits):
    return None if bits == 0 else [c for c in F.TIME if bits & BIT[c]]


def _rows(d, ix, p='m'):
    return [(F.CATEGORIES[c], _possible(b)) for c, b in zip(d[f'{p}_cat'][ix].tolist(), d[f'{p}_poss'][ix].tolist())]


def shares_of(d, ix, p):
    ent = d['strings']['entry']
    return F.shares([F.CATEGORIES[c] for c in d[f'{p}_cat'][ix].tolist()],
                    datasets=[ent[e] for e in d['entry'][ix].tolist()],
                    siblings=[F.SIBLING[s] for s in d[f'{p}_sib'][ix].tolist()],
                    similarity_computable=(~np.isnan(d['sim_r'][ix])).tolist(),
                    trained_times=[None if t < 0 else F.TRAINED_TIMES[t] for t in d[f'{p}_tt'][ix].tolist()],
                    possible=[_possible(b) for b in d[f'{p}_poss'][ix].tolist()],
                    observed=[None if o < 0 else F.PRESENT[o] for o in d[f'{p}_obs'][ix].tolist()],
                    conflicts=d[f'{p}_conf'][ix].tolist())


def evidence_of(d, ix):
    """Descriptive counts by category (main analysis): evidence level, how the same series was identified, how the source
    status was found, and the evidence of the siblings."""
    out = {}
    for name, field, values in (('evidence', 'm_evid', F.LEVELS), ('identity', 'm_ident', IDENTITY),
                                ('source_basis', 'm_basis', F.BASIS), ('sibling_evidence', 'm_sibev', SIBLING_EVIDENCE)):
        table = {}
        for c, v in Counter(zip(d['m_cat'][ix].tolist(), d[field][ix].tolist())).items():
            table.setdefault(F.CATEGORIES[c[0]], {})['none' if c[1] < 0 else values[c[1]]] = v
        out[name] = {k: dict(sorted(v.items())) for k, v in sorted(table.items(), key=lambda kv: F.CATEGORIES.index(kv[0]))}
    return out


def _quartiles(v):
    return [float(x) for x in np.quantile(v, (0, 0.25, 0.5, 0.75, 1))] if v.size else None


def similarity_of(d, ix):
    """Daily strata (frozen measure) and descriptive similarity apart, by frequency; series without siblings and series
    not computable counted apart."""
    kind = d['sim_kind'][ix]
    out = dict(series=int(ix.size), without_siblings=int((kind == -1).sum()))
    dd = ix[kind == 0]
    rd = d['sim_r'][dd]
    ok = ~np.isnan(rd)
    bins = d['sim_bin'][dd]
    out['daily'] = dict(series=int(dd.size), computed=int(ok.sum()), not_computed=int((~ok).sum()),
                        strata=[int((bins == b).sum()) for b in range(F.N_BINS)],
                        siblings_partial=int(d['sim_partial'][dd][ok].sum()), quartiles=_quartiles(rd[ok]),
                        strata_by_category={F.CATEGORIES[c]: [int(((bins == b) & (d['m_cat'][dd] == c)).sum()) for b in range(F.N_BINS)]
                                            + [int((~ok & (d['m_cat'][dd] == c)).sum())]
                                            for c in sorted(set(d['m_cat'][dd].tolist()))})
    desc = ix[kind == 1]
    freqs = d['strings']['sim_freq']
    by = {}
    for f in sorted(set(d['sim_freq'][desc].tolist())):
        sel = desc[d['sim_freq'][desc] == f]
        v = d['sim_r'][sel]
        okv = v[~np.isnan(v)]
        strata = Counter(F.similarity_bin(float(x)) for x in okv)
        by[freqs[f] if f >= 0 else 'unknown'] = dict(series=int(sel.size), computed=int(okv.size), not_computed=int(sel.size - okv.size),
                                                     strata=[strata.get(b, 0) for b in range(F.N_BINS)],
                                                     siblings_partial=int(d['sim_partial'][sel][~np.isnan(v)].sum()),
                                                     quartiles=_quartiles(okv))
    out['descriptive'] = by
    nc = ix[kind == 2]
    reasons = d['strings']['sim_reason']
    out['not_computable'] = {reasons[k]: int((d['sim_reason'][nc] == k).sum()) for k in sorted(set(d['sim_reason'][nc].tolist()))}
    return out


def projection_series(d, ix):
    freqs = d['strings']['freq']
    return [dict(category=F.CATEGORIES[c], freq=freqs[f], bin=None if b < 0 else int(b), siblings_partial=bool(p))
            for c, f, b, p in zip(d['m_cat'][ix].tolist(), d['freq'][ix].tolist(), d['sim_bin'][ix].tolist(),
                                  d['sim_partial'][ix].tolist())]


def projections(d, ix, scenarios):
    series = projection_series(d, ix)
    if not scenarios:
        return [F.projection(series, {}, dict.fromkeys(F.SCENARIO_KEYS))]
    return [F.projection(series, {int(k): v for k, v in sc['lambda_sib'].items()}, {k: sc[k] for k in F.SCENARIO_KEYS})
            for sc in scenarios]


def _task_lists(d):
    return [[int(x) for x in s.split(',')] if s else [] for s in d['strings']['tasks']]


def units_of(d, base, benchmark, inp, scope=None):
    """(unit, indices) of the units of one benchmark (rules 1.4 item 2) among the indices base."""
    ent = d['strings']['entry']
    if benchmark == GIFT:
        configs = [(c, code) for code, cs in sorted(inp['gift_configs'].items()) for c in cs]
        configs = [x for x in configs if scope is None or x[0] in scope]
        codes = {code: ent.index(code) if code in ent else -2 for _, code in configs}
        return [(c, base[d['entry'][base] == codes[code]]) for c, code in sorted(configs)]
    if benchmark == CB2:
        out = []
        for code, a in sorted(inp['entries'].items()):
            if a['benchmark'] == CB2:
                k = ent.index(code) if code in ent else -2
                out.append((a['name'], base[d['entry'][base] == k]))
        return out
    lists = _task_lists(d)
    holds = {t: np.array([k for k, ts in enumerate(lists) if t in ts], dtype=np.int32) for t in range(len(inp['fev_tasks']))}
    return [(t, base[np.isin(d['tasks'][base], holds[t])]) for t in range(len(inp['fev_tasks'])) if scope is None or t in scope]


def unit_classes(d, units, kind):
    per, counts = {}, Counter()
    for u, ix in units:
        c = R.unit_class(_rows(d, ix), kind) if ix.size else NO_SERIES
        per[str(u)] = c
        counts[c] += 1
    return dict(counts={c: counts.get(c, 0) for c in R.UNIT_CLASSES + (NO_SERIES,)}, per_unit=per)


def verdict(bounds):
    c = bounds['contradicted']
    code = 'inconsistent' if c['lower'] >= 1 else 'not_excluded' if c['upper'] > 0 else 'none_found'
    return dict(code=code, text=VERDICT[code], outside=OUTSIDE_TEXT)


def label_result(L, d, inp, scenarios):
    m, b = MODELS.index(L['model']), BENCHMARKS.index(L['benchmark'])
    base = np.flatnonzero((d['model'] == m) & (d['bench'] == b))
    scope = None
    if L['applies'] == 'GiftEval-ZS':
        scope = set(inp['zs'])
        codes = {d['strings']['entry'].index(code) for code, cs in inp['gift_configs'].items() if scope & set(cs)
                 and code in d['strings']['entry']}
        ix = base[np.isin(d['entry'][base], sorted(codes))]
    elif L['applies'] == 'not trained':
        scope = {t for t, v in enumerate(inp['fev_trained'][L['model']]) if v is False}
        lists = _task_lists(d)
        held = [k for k, ts in enumerate(lists) if scope & set(ts)]
        ix = base[np.isin(d['tasks'][base], held)]
    else:
        ix = base
    out = dict(id=L['id'], model=L['model'], benchmark=L['benchmark'], kind=L['kind'], applies=L['applies'], role=L['role'],
               series=int(ix.size))
    if L['role'] == 'not compared':
        return dict(out, reason=NOT_COMPARED)
    bounds = R.label_bounds(_rows(d, ix), L['kind'])
    s = ix[d['m_cat'][ix] == CAT['S']]
    daily = s[np.array([d['strings']['freq'][f] == 'D' for f in d['freq'][s].tolist()], dtype=bool)] if s.size else s
    comp = daily[(d['sim_kind'][daily] == 0) & ~np.isnan(d['sim_r'][daily])]
    s_stats = dict(S=int(s.size), S_daily=int(daily.size), S_daily_similarity_computable=int(comp.size),
                   S_daily_highest_stratum=int((d['sim_bin'][comp] == F.N_BINS - 1).sum()))
    if L['role'] == 'report only':
        return dict(out, contradicted_upper=dict(count=bounds['contradicted']['upper'], share=bounds['contradicted']['upper_share']),
                    outside=bounds['outside'], unexposed=bounds['unexposed'], outside_S=s_stats,
                    note='report only (rules 1.5): the copies of this corpus have the GIFT-Eval test parts removed by construction')
    units = units_of(d, base, L['benchmark'], inp, scope)
    return dict(out, bounds=bounds, outside_S=s_stats, units=unit_classes(d, units, L['kind']), verdict=verdict(bounds),
                projection=projections(d, ix, scenarios))


def fev_consistency(d, inp):
    """Per model: the tasks by trained_on_this_dataset (False, True, absent) and unit class (kind B)."""
    b = BENCHMARKS.index(FEVB)
    out = {}
    for m, model in enumerate(MODELS):
        base = np.flatnonzero((d['model'] == m) & (d['bench'] == b))
        units = units_of(d, base, FEVB, inp)
        classes = unit_classes(d, units, 'B')['per_unit']
        table = {k: dict.fromkeys(R.UNIT_CLASSES + (NO_SERIES,), 0) for k in ('False', 'True', 'absent')}
        tasks = []
        for t, v in enumerate(inp['fev_trained'][model]):
            k = 'absent' if v is None else str(v)
            table[k][classes[str(t)]] += 1
            tasks.append(dict(task=t, name=inp['fev_tasks'][t], trained_on_this_dataset=v, unit_class=classes[str(t)]))
        out[model] = dict(table=table, tasks=tasks)
    return out


def aggregate(d, inp, scenarios=None):
    """Every statistic of the module text from the combined records d and the inputs inp."""
    res = dict(series={}, shares={}, evidence={}, similarity={}, projection={}, verification={})
    for b, bench in enumerate(BENCHMARKS):
        for key in res:
            res[key][bench] = {}
        for m, model in enumerate(MODELS):
            ix = np.flatnonzero((d['model'] == m) & (d['bench'] == b))
            res['series'][bench][model] = int(ix.size)
            if not ix.size:
                res['shares'][bench][model] = None
                continue
            res['shares'][bench][model] = dict(main=shares_of(d, ix, 'm'), sensitivity=shares_of(d, ix, 's'))
            res['evidence'][bench][model] = evidence_of(d, ix)
            res['similarity'][bench][model] = similarity_of(d, ix)
            res['projection'][bench][model] = projections(d, ix, scenarios)
            ver = Counter(d['verified'][ix].tolist())
            names = d['strings']['verified']
            res['verification'][bench][model] = {('not sampled' if k < 0 else names[k]): int(v) for k, v in sorted(ver.items())}
    res['labels'] = [label_result(L, d, inp, scenarios) for L in LABELS]
    res['fev_consistency'] = fev_consistency(d, inp)
    return res


# ---------------------------------------------------------------- run

def run(rundir, out, scenarios_path=None, budget=170.0, work=WORK, root=ROOT, sources=None, inp=None):
    """Compacts every finished source, then aggregates and writes out (exclusively). Returns True when written, False when
    stopped by the budget (run again)."""
    t0 = time.time()
    root, rundir = Path(root), Path(rundir)
    require(not Path(out).exists(), f'{out} exists')
    inp = inp or inputs(root)
    if sources is None:
        import prevalence_run_v01 as RUN
        import prevalence_inputs_v01 as I
        table_a, _ = I.consensus_models()
        sources = RUN.sources_in_order(dict(table_a=table_a))
    missing = [s for s in sources if not (rundir / 'sources' / f'{s}.done').exists()]
    require(not missing, 'Sources not finished: ' + ', '.join(missing[:8]))
    extra = sorted({p.stem for p in (rundir / 'sources').glob('*.jsonl')} - set(sources))
    require(not extra, 'Records of sources outside the run: ' + ', '.join(extra[:8]))
    parts, meta = [], []
    for s in sources:
        path = rundir / 'sources' / f'{s}.jsonl'
        got = compact_source(path, Path(root) / work, compute=time.time() - t0 < budget * COMPACT_SHARE)
        if got is None:
            return False
        digest, arrays, strings = got
        done = json.loads((rundir / 'sources' / f'{s}.done').read_text(encoding='utf-8'))
        require(done['records'] == len(arrays['model']), f'{s}: the records do not match its .done')
        parts.append((arrays, strings))
        meta.append(dict(source=s, records=int(len(arrays['model'])), sha256=digest, dropped=done.get('info', {}).get('dropped')))
    if time.time() - t0 > budget * COMPACT_SHARE:
        return False                                              # aggregate in a fresh call, from the compact records
    scenarios = None
    if scenarios_path:
        scenarios = json.loads(Path(scenarios_path).read_text(encoding='utf-8'))
        require(isinstance(scenarios, list) and all(set(F.SCENARIO_KEYS) | {'lambda_sib'} <= set(sc) for sc in scenarios),
                'Scenarios: a list of dict(domain, family, policy, batch, lambda_sib)')
    d = combine(parts)
    res = aggregate(d, inp, scenarios)
    record = dict(record_id='prevalence_aggregate_v01', created_utc=datetime.now(timezone.utc).isoformat(),
                  script=dict(path='scripts/prevalence_aggregate_v01.py', sha256=sha(Path(__file__))),
                  run=dict(dir=str(rundir), sources=meta, records=int(len(d['model'])), evaluation_series=len(d['strings']['series'])),
                  inputs=inp['files'], scenarios=None if not scenarios_path else dict(path=str(scenarios_path), sha256=sha(scenarios_path)),
                  **res)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
    return True


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) in (2, 3):
        ok = run(a[0], a[1], a[2] if len(a) == 3 else None)
        print('written' if ok else 'stopped before the time budget; run again to continue')
    else:
        print(__doc__)
