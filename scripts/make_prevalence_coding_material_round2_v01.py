"""Coding material of the prevalence study, round 2 (series level), for process step 5 of the registered design
(protocol/prevalence_design_v01.json; https://osf.io/suy6g).

Scope: the sources that the round-1 consensus coding (evidence/prevalence_v01/coding_v01/consensus_round1_v01/
编码表_共识_round1_v01.xlsx) codes as present in at least one corpus with a series-level list. For their evaluation entries
and corpus entries the two coders code, independently: which series of an entry belong to the source; how the canonical
series identifier is written from the data (site or page, variable, and whether the values are the source's own values at
their time interval or were aggregated to it from finer data; the time interval of the identifier is taken from the data); for every corpus copy (model x corpus entry), which part of the entry the copy of the model holds, whether that
record is the complete content of the copy, and any metadata coverage record; and the pairs of identifiers that the sources
confirm to be distinct entities.

The workbook is filled mechanically from the collected files (data/prevalence_v01/MANIFEST.jsonl, every file checked against
its SHA-256; the two Kaggle files of K071 against evidence/prevalence_v01/corpus_v01/K071_KAGGLE_RECORD_v01.json) and from
the benchmark definitions: rows, evaluation target variables (GIFT-Eval: every variable of the target; fev-bench: the target
columns of the tasks of the configuration, 'target' when a task names none; Chronos Benchmark II: the column 'target', or
every series column where the task generates univariate targets from all of them), identifier fields and samples, other
fields, time interval, time span, lengths and value samples. Corpus entries whose data are the files of an evaluation entry
in scope (the GIFT-Eval data directories) are coded once, in the row of that evaluation entry. The workbook holds no code of
any coder. Every run first passes record_prevalence_registration_v01.verify_registered().

Usage: python3 scripts/make_prevalence_coding_material_round2_v01.py inventory CACHE [ENTRY ...]
           inventory of the data of the entries in scope, one JSON file per data location in the folder CACHE: the entries
           named (A and K codes), or else every data location not yet in CACHE
       python3 scripts/make_prevalence_coding_material_round2_v01.py build CACHE
           workbook and build record from a complete inventory
Output: evidence/prevalence_v01/coding_v01/material_v2.0/ (编码表_v2.0.xlsx, BUILD_v2.0.json).
"""
from __future__ import annotations

import collections
import datetime
import gc
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

warnings.simplefilter('ignore', FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW = 'data/prevalence_v01/raw'
MATERIAL = ROOT / 'evidence/prevalence_v01/coding_v01/material_v2.0'
WORKBOOK = '编码表_v2.0.xlsx'
CONSENSUS = 'evidence/prevalence_v01/coding_v01/consensus_round1_v01/编码表_共识_round1_v01.xlsx'
CONSENSUS_SHA256 = '92d08fe21761b16cc2f0236b5a6ff5b032306737f751502fc0b7e89c11822067'
K071_RECORD = 'evidence/prevalence_v01/corpus_v01/K071_KAGGLE_RECORD_v01.json'
MODELS = ('Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex')
REVISION = {'Salesforce/GiftEval': '30841734ac5cfddbd0c3bad6d09d2b6b32becbb0',
            'Salesforce/GiftEvalPretrain': '6830b624de7ed2b3d3e5b85bb6959d81dcc5d874',
            'autogluon/chronos_datasets': 'eeecad0b82a8c237e212ce6f8d1abecb513e2cec',
            'autogluon/fev_datasets': 'd3e7e720f4158eab03ebcb021f1cce779cd92acc',
            'autogluon/chronos_datasets_extra': '84737b7a6f7e8eeb9d3be3c744c08be3a968f4ed'}
ETT = 'github/zhouhaoyi__ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small'
FEV = 'github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a/benchmarks'
TASKS = {'fev-bench': FEV + '/fev_bench/tasks.yaml', 'Chronos Benchmark II': FEV + '/chronos_zeroshot/tasks.yaml'}
WEATHER_FEATURES = ('temp', 'temp_min', 'temp_max', 'pressure', 'humidity', 'wind_speed', 'wind_deg', 'rain_1h', 'snow_3h',
                    'clouds_all')
ANONYMOUS = re.compile(r'^(t|item_?|series_?|ts_?|id_?)?\d+$', re.I)
INVENTORY_VERSION = 1
N_IDS, N_VALUES = 30, 6
SCOPE_OPTIONS = ('全部', '测试窗口之前', '去掉测试部分', '部分（未说明哪部分）')
BENCHMARKS = ('GIFT-Eval', 'fev-bench', 'Chronos Benchmark II')
RECORD_KINDS = ('时间点', '确认连续', '只有起止')
STATISTIC_OPTIONS = ('原值', '汇总')


# ---------------------------------------------------------------- inputs

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def manifest():
    rows = [json.loads(line) for line in (ROOT / 'data/prevalence_v01/MANIFEST.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()]
    return {r['path'][len(RAW) + 1:]: r for r in rows}


def checked(entries, rel):
    """(path below RAW, SHA-256) of a collected file after its SHA-256 equals the manifest."""
    require(rel in entries, 'Not in the manifest: ' + rel)
    digest = sha(ROOT / RAW / rel)
    require(digest == entries[rel]['sha256'], 'Changed since collection: ' + rel)
    return rel, digest


def split(text):
    return [x.strip() for x in re.split(r'[;；]', str(text or '')) if x.strip()]


def flag(value):
    return str(value).strip().upper() == 'TRUE'


def consensus():
    path = ROOT / CONSENSUS
    require(sha(path) == CONSENSUS_SHA256, 'The consensus workbook is not the decided one')
    wb = openpyxl.load_workbook(path, read_only=True)

    def rows(name):
        it = wb[name].iter_rows(values_only=True)
        head = next(it)
        return [dict(zip(head, r)) for r in it if r and r[0]]

    table_a = rows('表A_基准数据集')
    table_b = {}
    for r in rows('表B_来源×模型'):
        table_b[r['来源键']] = dict(desc=r['来源说明（提供方、测量变量、采集网络）'], models={
            m: dict(status=r[f'{m}｜状态'], listed=flag(r[f'{m}｜有序列级清单']), complete=flag(r[f'{m}｜清单完整']),
                    entries=split(r[f'{m}｜语料条目'])) for m in MODELS})
    corpus = {r['条目编号']: r for r in rows('参考_语料条目')}
    docs = rows('参考_文档')
    return table_a, table_b, corpus, docs


def scope(table_a, table_b, corpus):
    """Sources present with a series-level list in at least one model; their evaluation rows (entry, source); the corpus
    copies (model, corpus entry) with the sources they are listed under."""
    listed = sorted(s for s, r in table_b.items() if any(p['status'] == 'present' and p['listed'] for p in r['models'].values()))
    eval_rows = [(a, s) for a in table_a for s in split(a['来源键']) if s in listed]
    copies = collections.defaultdict(set)
    for s in listed:
        for m, p in table_b[s]['models'].items():
            if p['status'] == 'present' and p['listed']:
                for k in p['entries']:
                    require(k in corpus, 'Unknown corpus entry ' + k)
                    copies[(m, k)].add(s)
    return listed, eval_rows, {mk: sorted(ss) for mk, ss in copies.items()}


def data_key(location, name):
    if str(location).startswith('autogluon/chronos_datasets_extra'):
        return 'autogluon/chronos_datasets_extra@84737b7a/' + name
    return str(location)


def keys_of(table_a, corpus, eval_rows, copies):
    """Data location of every entry in scope (A and K codes)."""
    out = {a['行号']: data_key(a['数据位置'], a['条目名（基准中的写法）']) for a, _ in eval_rows}
    for _, k in copies:
        out[k] = data_key(corpus[k]['数据位置'], corpus[k]['条目名'])
    return out


def files_of(key, entries):
    repo, rest = key.split('@', 1)
    rev8, sub = rest.split('/', 1)
    require(repo in REVISION and REVISION[repo].startswith(rev8), 'Unknown repository or revision: ' + key)
    if repo == 'autogluon/chronos_datasets_extra':
        if sub in ('ETTh', 'ETTm'):
            return 'ett', [checked(entries, f'{ETT}/{sub}{i}.csv') for i in (1, 2)]
        require(sub == 'spanish_energy_and_weather', 'Unknown entry: ' + key)
        record = json.loads((ROOT / K071_RECORD).read_text(encoding='utf-8'))
        out = []
        for f in record['files']:
            require(sha(ROOT / f['path']) == f['sha256'], 'Changed since collection: ' + f['path'])
            out.append((f['path'][len(RAW) + 1:], f['sha256']))
        return 'spanish', out
    base = f"huggingface/datasets/{repo.replace('/', '__')}/{REVISION[repo]}/{sub}/"
    if base + 'state.json' in entries:
        rel, _ = checked(entries, base + 'state.json')
        state = json.loads((ROOT / RAW / rel).read_text(encoding='utf-8'))
        return 'arrow', [checked(entries, base + d['filename']) for d in state['_data_files']]
    files = sorted(k for k in entries if k.startswith(base) and '/' not in k[len(base):] and k.endswith('.parquet'))
    require(files, 'No data files: ' + key)
    return 'parquet', [checked(entries, k) for k in files]


# ---------------------------------------------------------------- inventory

UNITS = {'S': 's', 'T': 'min', 'MIN': 'min', 'H': 'h', 'D': 'D', 'W': 'W', 'M': 'M', 'MS': 'M', 'ME': 'M', 'Q': 'Q', 'QS': 'Q',
         'QE': 'Q', 'A': 'Y', 'AS': 'Y', 'Y': 'Y', 'YS': 'Y', 'YE': 'Y'}
PANDAS_UNIT = {'s': 's', 'min': 'min', 'h': 'h', 'D': 'D', 'W': 'W', 'M': 'M', 'Q': 'Q', 'Y': 'Y'}


def interval_of_freq(freq):
    """Time interval of a frequency string: count and unit (s, min, h, D, W, M, Q, Y); week, quarter and year anchors and
    month-start or month-end labels do not change the interval."""
    m = re.fullmatch(r'(\d*)([A-Za-z]+?)(?:-[A-Za-z]{3})?', str(freq))
    require(m is not None and m.group(2).upper() in UNITS, f'Unknown frequency: {freq}')
    return f"{int(m.group(1) or 1)}{UNITS[m.group(2).upper()]}"


def interval_of_seconds(seconds):
    fixed = {1: '1s', 10: '10s', 60: '1min', 300: '5min', 600: '10min', 900: '15min', 1800: '30min', 3600: '1h', 86400: '1D',
             604800: '1W'}
    if seconds in fixed:
        return fixed[seconds]
    days = seconds / 86400
    if 28 <= days <= 31:
        return '1M'
    if 89 <= days <= 92:
        return '1Q'
    if 365 <= days <= 366:
        return '1Y'
    return f'{int(seconds)}s'


def at_steps(starts, steps, interval):
    """Timestamps start + steps x interval (calendar intervals as periods, shown as the period)."""
    m = re.fullmatch(r'(\d+)([A-Za-z]+)', interval)
    n, unit = int(m.group(1)), m.group(2)
    st = pd.DatetimeIndex(starts)
    steps = np.asarray(steps, dtype='int64')
    if unit in ('s', 'min', 'h', 'D', 'W'):
        one = pd.Timedelta(n * (7 if unit == 'W' else 1), unit='D' if unit == 'W' else unit)
        return [str(t) for t in st + pd.to_timedelta(steps * one.value, unit='ns')]
    periods = pd.PeriodIndex(st, freq=unit)
    return [str(p) for p in pd.PeriodIndex.from_ordinals(periods.asi8 + steps * n, freq=unit)]


def clean(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return None
    return int(f) if f.is_integer() and abs(f) < 1e15 else float(f'{f:.10g}')


def variable_sample(position, name, values):
    vals = list(values)
    mid = len(vals) // 2
    return dict(position=position, name=name, length=len(vals), first=[clean(v) for v in vals[:N_VALUES]],
                middle_position=mid + 1, middle=[clean(v) for v in vals[mid:mid + N_VALUES]])


def first_valid(values):
    for i, v in enumerate(values):
        if v is not None and not isinstance(v, (bool, np.bool_)) and np.isfinite(float(v)):
            return i, clean(v)
    return None, None


def id_summary(ids):
    ids = ['' if i is None else str(i) for i in ids]
    sample, patterns = ids[:20], set()
    for i in ids[20:]:
        if len(sample) >= N_IDS:
            break
        p = re.sub(r'\d+', '0', i)
        if not ANONYMOUS.match(i) and p not in patterns:
            patterns.add(p)
            sample.append(i)
    return dict(n=len(ids), distinct=len(set(ids)), anonymous=sum(1 for i in ids if ANONYMOUS.match(i)), sample=sample)


def static_summary(name, values):
    vals = ['' if v is None else str(clean(v)) for v in values]
    out = dict(name=name, distinct=len(set(vals)), first=vals[:3], runs=None)
    runs = []
    for i, v in enumerate(vals, 1):
        if runs and runs[-1][0] == v:
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
            if len(runs) > 12:
                break
    if len(runs) <= 12:
        out['runs'] = runs
    return out


def spread(values):
    a = np.asarray(values)
    return [clean(a.min()), clean(np.median(a)), clean(a.max())] if a.size else None


def inspect_arrow(files, with_first):
    ids, freqs, dims, lengths, starts, firsts = [], collections.Counter(), [], [], [], []
    others, dtype, sample, columns = set(), None, None, None
    for rel, _ in files:
        with pa.memory_map(str(ROOT / RAW / rel), 'r') as src:
            for b in ipc.open_stream(src):
                names = b.schema.names
                columns = columns or names
                tgt = b.column(names.index('target'))
                batch_ids = [str(x) for x in b.column(names.index('item_id')).to_pylist()]
                fr = b.column(names.index('freq')).to_pylist()
                st = pd.DatetimeIndex(b.column(names.index('start')).to_pandas())
                multi = pa.types.is_list(tgt.type.value_type) or pa.types.is_large_list(tgt.type.value_type)
                if multi:
                    d = pc.list_value_length(tgt).to_numpy(zero_copy_only=False).astype(int)
                    inner = tgt.flatten()
                    il = pc.list_value_length(inner).to_numpy(zero_copy_only=False)
                    L = il[np.concatenate([[0], np.cumsum(d)[:-1]]).astype(int)]
                    dtype = dtype or str(inner.type.value_type)
                else:
                    d = np.ones(len(tgt), dtype=int)
                    L = pc.list_value_length(tgt).to_numpy(zero_copy_only=False)
                    dtype = dtype or str(tgt.type.value_type)
                if sample is None and len(tgt):
                    x = tgt[0].as_py()
                    rows = x if multi else [x]
                    sample = dict(item=batch_ids[0], start=str(st[0]), variables=[variable_sample(i, None, r) for i, r in enumerate(rows, 1)])
                if with_first:
                    for j in range(len(tgt)):
                        x = tgt[j].as_py()
                        k, v = first_valid(x[0] if multi else x)
                        firsts.append(dict(item=batch_ids[j], variable=None, start=str(st[j]), freq=fr[j], index=k, value=v))
                ids.extend(batch_ids)
                freqs.update(fr)
                dims.extend(d.tolist())
                lengths.extend(np.asarray(L).tolist())
                starts.append(st)
                others.update(n for n in names if n not in ('item_id', 'start', 'freq', 'target'))
                del tgt, b
        gc.collect()
    st = starts[0].append(starts[1:]) if len(starts) > 1 else starts[0]
    require(len(set(dims)) == 1, 'Series of one entry with different numbers of variables')
    freq = freqs.most_common(1)[0][0]
    interval = interval_of_freq(freq)
    for f in freqs:
        require(interval_of_freq(f) == interval, 'Series of one entry with different time intervals')
    last = at_steps(st, np.asarray(lengths) - 1, interval)
    for row in firsts:
        row['timestamp'] = at_steps([row['start']], [row['index']], interval)[0] if row['index'] is not None else None
    return dict(format='arrow', columns=columns, ids=id_summary(ids), id_field='item_id', static=[], other_series_fields=sorted(others),
                n_variables=dims[0], variables=None, freq=dict(freqs), interval=interval, dtype=dtype,
                start=[str(st.min()), str(st.max())], end=[min(last), max(last)], length=spread(lengths), sample=sample,
                first_values=firsts or None)


def inspect_parquet(files, with_first):
    ids, statics, lengths, s_first, s_last, firsts = [], collections.defaultdict(list), [], [], [], []
    names, series_cols, dtype, sample, step = None, None, None, None, None
    for rel, _ in files:
        pf = pq.ParquetFile(ROOT / RAW / rel)
        schema = pf.schema_arrow
        names = names or schema.names
        listcols = [c for c in schema.names if pa.types.is_list(schema.field(c).type) or pa.types.is_large_list(schema.field(c).type)]
        idc = 'id' if 'id' in schema.names else schema.names[0]
        scols = [c for c in listcols if c != 'timestamp']
        series_cols = series_cols or scols
        require(scols == series_cols, 'Files of one entry with different series columns')
        dtype = dtype or str(schema.field(scols[0]).type.value_type)
        stat = [c for c in schema.names if c not in listcols and c != idc]
        t = pf.read(columns=[idc] + stat)
        ids.extend(str(x) for x in t.column(idc).to_pylist())
        for c in stat:
            statics[c].extend(t.column(c).to_pylist())
        del t
        col = pf.read(columns=['timestamp']).column('timestamp').combine_chunks()
        L = pc.list_value_length(col).to_numpy(zero_copy_only=False)
        flat = col.flatten()
        ends = np.cumsum(L)
        keep = L > 0
        s_first.append(pd.DatetimeIndex(flat.take(pa.array((ends - L)[keep])).to_pandas()))
        s_last.append(pd.DatetimeIndex(flat.take(pa.array((ends - 1)[keep])).to_pandas()))
        lengths.extend(L.tolist())
        if step is None and L[0] > 1:
            t0 = pd.DatetimeIndex(flat.slice(0, min(int(L[0]), 51)).to_pandas()).as_unit('s')
            step = int(np.median(np.diff(t0.asi8)))
        del col, flat
        if sample is None:
            row = next(pf.iter_batches(batch_size=1, columns=[idc, 'timestamp'] + scols)).to_pylist()[0]
            sample = dict(item=str(row[idc]), start=str(row['timestamp'][0]),
                          variables=[variable_sample(i, c, row[c]) for i, c in enumerate(scols, 1)])
        if with_first:
            tt = pf.read(columns=[idc, 'timestamp'] + scols)
            for j in range(tt.num_rows):
                ts = tt.column('timestamp')[j].as_py()
                for c in scols:
                    k, v = first_valid(tt.column(c)[j].as_py())
                    firsts.append(dict(item=str(tt.column(idc)[j].as_py()), variable=c, index=k,
                                       timestamp=str(ts[k]) if k is not None else None, value=v))
            del tt
        gc.collect()
    first = s_first[0].append(s_first[1:]) if len(s_first) > 1 else s_first[0]
    last = s_last[0].append(s_last[1:]) if len(s_last) > 1 else s_last[0]
    return dict(format='parquet', columns=names, ids=id_summary(ids), id_field='id' if 'id' in names else names[0],
                static=[static_summary(c, v) for c, v in statics.items()], other_series_fields=[], n_variables=len(series_cols),
                variables=series_cols, freq=None, interval=interval_of_seconds(step) if step else None, dtype=dtype,
                start=[str(first.min()), str(first.max())], end=[str(last.min()), str(last.max())], length=spread(lengths),
                sample=sample, first_values=firsts or None)


def frame_inventory(items, with_first, columns_note):
    """items: [(id, timestamps (DatetimeIndex), {variable: values})] of one entry built from raw files."""
    names = list(items[0][2])
    lengths = [len(ts) for _, ts, _ in items]
    step = int(np.median(np.diff(items[0][1].as_unit('s').asi8[:51])))
    firsts = []
    if with_first:
        for item, ts, cols in items:
            for c, v in cols.items():
                k, x = first_valid(v)
                firsts.append(dict(item=item, variable=c, index=k, timestamp=str(ts[k]) if k is not None else None, value=x))
    return dict(format=columns_note, columns=['id', 'timestamp'] + names, ids=id_summary([i for i, _, _ in items]), id_field='id',
                static=[], other_series_fields=[], n_variables=len(names), variables=names, freq=None,
                interval=interval_of_seconds(step), dtype='float64',
                start=[str(min(ts[0] for _, ts, _ in items)), str(max(ts[0] for _, ts, _ in items))],
                end=[str(min(ts[-1] for _, ts, _ in items)), str(max(ts[-1] for _, ts, _ in items))], length=spread(lengths),
                sample=dict(item=items[0][0], start=str(items[0][1][0]),
                            variables=[variable_sample(i, c, v) for i, (c, v) in enumerate(items[0][2].items(), 1)]),
                first_values=firsts or None)


def inspect_ett(files, with_first):
    """The ETT configurations of the loading script (D12): one series per file, the columns of the csv file."""
    items = []
    for rel, _ in files:
        df = pd.read_csv(ROOT / RAW / rel, parse_dates=['date']).rename(columns={'date': 'timestamp'})
        items.append((Path(rel).stem, pd.DatetimeIndex(df['timestamp']), {c: df[c].to_numpy() for c in df.columns if c != 'timestamp'}))
    return frame_inventory(items, with_first, 'csv (loading script)')


def inspect_spanish(files, with_first):
    """spanish_energy_and_weather as the loading script (D12) builds it from the two Kaggle files."""
    energy = pd.read_csv(ROOT / RAW / files[0][0])
    energy['time'] = pd.to_datetime(energy['time'], utc=True)
    energy = energy.set_index('time')
    constant = energy.columns[energy.nunique() <= 1].to_list()
    forecast = [c for c in energy.columns if 'forecast' in c or 'day ahead' in c]
    energy = energy.drop(columns=constant + forecast)
    cols = {c.replace(' ', '_'): energy[c].to_numpy(dtype='float64') for c in energy.columns}
    weather = pd.read_csv(ROOT / RAW / files[1][0])
    weather['dt_iso'] = pd.to_datetime(weather['dt_iso'], utc=True)
    weather = weather.rename(columns={'dt_iso': 'time'}).drop_duplicates(subset=['time', 'city_name'], keep='first').set_index('time')
    for feature in WEATHER_FEATURES:
        for city, df in weather.groupby('city_name'):
            require(df.index.equals(energy.index), 'Weather and energy timestamps differ')
            cols[f'{city.lstrip()}_{feature}'] = df[feature].to_numpy(dtype='float64')
    ts = pd.DatetimeIndex(energy.index.tz_convert('UTC').tz_localize(None))
    return frame_inventory([('0', ts, cols)], with_first, 'csv (loading script)')


def inventory_of(key, entries, with_first):
    kind, files = files_of(key, entries)
    inspect = dict(arrow=inspect_arrow, parquet=inspect_parquet, ett=inspect_ett, spanish=inspect_spanish)[kind]
    out = inspect(files, with_first)
    out.update(key=key, kind=kind, files=[dict(path=RAW + '/' + p, sha256=s) for p, s in files], version=INVENTORY_VERSION)
    return out


def cache_file(cache, key):
    return Path(cache) / (hashlib.sha1(key.encode('utf-8')).hexdigest()[:16] + '.json')


def multi_source_keys(eval_rows, copies, keys):
    """Data locations of entries listed under more than one source: the first valid value of every series is listed."""
    out = set()
    for a, _ in eval_rows:
        if len(split(a['来源键'])) > 1:
            out.add(keys[a['行号']])
    per_k = collections.defaultdict(set)
    for (m, k), ss in copies.items():
        per_k[k].update(ss)
    out.update(keys[k] for k, ss in per_k.items() if len(ss) > 1)
    return out


# ---------------------------------------------------------------- workbook

HEAD = Font(bold=True)
GIVEN = PatternFill('solid', fgColor='EFEFEF')
CODE = PatternFill('solid', fgColor='FFF7D6')
WRAP = Alignment(wrap_text=True, vertical='top')


def add_sheet(wb, title, header, rows, widths, coder_from=None, freeze='A2'):
    ws = wb.create_sheet(title)
    ws.append(header)
    for r in rows:
        ws.append(r)
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
            if c.row == 1:
                c.font = HEAD
            c.fill = CODE if coder_from is not None and c.column >= coder_from else GIVEN
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws.freeze_panes = freeze
    return ws


def validate(ws, column, options, first, last):
    dv = DataValidation(type='list', formula1='"' + ','.join(options) + '"', allow_blank=True, showErrorMessage=True,
                        errorTitle='取值', error='请从下拉选项中选择')
    ws.add_data_validation(dv)
    letter = openpyxl.utils.get_column_letter(column)
    dv.add(f'{letter}{first}:{letter}{last}')


def fmt_variables(inv):
    if inv['variables'] is None:
        k = inv['n_variables']
        return '1 个（未命名）' if k == 1 else f'{k} 个（未命名，按位置 1–{k}）'
    return '; '.join(inv['variables'])


def fmt_targets(positions, names, inv):
    if names is None:
        return fmt_variables(inv)
    return '; '.join(names)


def fmt_ids(inv):
    s = inv['ids']
    head = ', '.join(s['sample'][:8])
    return f"{head} …（{inv['id_field']}；共 {s['n']} 个，不同的 {s['distinct']} 个，纯数字或带序号前缀的 {s['anonymous']} 个）"


def fmt_static(inv):
    parts = [f"{x['name']}（{x['distinct']} 个不同值，如 {', '.join(x['first'])}）" for x in inv['static']]
    if inv['other_series_fields']:
        parts.append('其他序列字段：' + ', '.join(inv['other_series_fields']))
    return '; '.join(parts) or '无'


def fmt_span(inv):
    return f"起点 {inv['start'][0]} 至 {inv['start'][1]}；终点 {inv['end'][0]} 至 {inv['end'][1]}"


def fmt_length(inv):
    a, b, c = inv['length']
    return f'{a} / {b} / {c}'


def targets_of(a, inv, tasks):
    """Evaluation target variables of an evaluation entry: (positions, names or None)."""
    bench, name = a['基准'], a['条目名（基准中的写法）']
    if bench == 'GIFT-Eval':
        return list(range(1, inv['n_variables'] + 1)), None
    names = inv['variables']
    chosen = [t for t in tasks[bench] if t['dataset_config'] == name]
    require(chosen, f'No task for {bench} {name}')
    out = []
    for t in chosen:
        if t.get('generate_univariate_targets_from') == '__ALL__':
            tg = list(names)
        else:
            tg = t.get('target', 'target')
            tg = [tg] if isinstance(tg, str) else list(tg)
        for x in tg:
            require(x in names, f'Target {x} not in the data of {name}')
            if x not in out:
                out.append(x)
    return [names.index(x) + 1 for x in out], out


def notes_lines(n_c, n_d, n_e, n_k, n_sources):
    return [
        '依据：《编码手册 v1.0》和《第二轮补充说明 v2.0》。冻结的设计：protocol/prevalence_design_v01.json；OSF 登记 https://osf.io/suy6g 。第一轮共识编码：evidence/prevalence_v01/coding_v01/consensus_round1_v01/编码表_共识_round1_v01.xlsx。',
        f'范围：第一轮共识中，至少在一个模型的语料里 present 且有序列级清单的 {n_sources} 个来源；它们的评测条目和语料条目。',
        f'表C_评测条目：{n_c} 行，每行一个评测条目 × 来源。表D_语料条目：{n_d} 行，每行一个语料条目 × 来源；数据就是某个评测条目文件的语料条目（GIFT-Eval 的数据目录），不另占一行，在表C的“同一份数据”一列注明，表C那一行的编码对它同样适用。',
        f'表E_副本覆盖：{n_e} 行，每行一个模型 × 语料条目（共 {n_k} 个语料条目）。表F_不同实体：编码者自己添加。',
        '灰色列是从数据文件和基准定义里机械取出的，不要改动；黄色列由编码者填写。',
        '下拉选项：统计方式 ' + ' / '.join(STATISTIC_OPTIONS) + '；自身数据范围 ' + ' / '.join(SCOPE_OPTIONS) + '；范围所指的基准 ' + ' / '.join(BENCHMARKS) + '；TRUE / FALSE；元数据覆盖类型 ' + ' / '.join(RECORD_KINDS) + '。',
        '参考_编号样例、参考_数值样例、参考_序列首值：从数据文件机械取出，供编码者对照。参考_第一轮来源：第一轮共识表B中范围内的来源。参考_语料条目、参考_文档：与第一轮相同。',
        '多个值用英文分号“;”隔开。无法确定的格子留空，在备注里写原因。',
        '本表不含任何编码结果。']


def workbook(path, eval_rows, k_rows, copy_rows, inv, keys, tasks, table_b, listed, corpus, docs, twins):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ws = add_sheet(wb, '说明', ['编码表 v2.0（第二轮：序列级）'],
                   [[x] for x in notes_lines(len(eval_rows), len(k_rows), len(copy_rows), len({r[1] for r in copy_rows}), len(listed))], [130])
    coder_head = ['属于该来源的序列', '站点编号写法', '编号处理', '变量（按顺序）', '统计方式', '证据', '备注']
    head_c = ['行号', '来源键', '基准', '条目名', '数据位置', '同一份数据（语料条目）', '条目（行）数', '评测目标变量（顺序）', '评测序列数',
              '编号与样例', '其他字段', '时间间隔', '时间范围', '长度（最短/中位/最长）'] + coder_head
    rows_c = []
    for a, s in eval_rows:
        x = inv[keys[a['行号']]]
        pos, names = targets_of(a, x, tasks)
        rows_c.append([a['行号'], s, a['基准'], a['条目名（基准中的写法）'], a['数据位置'], '; '.join(twins.get(a['行号'], [])) or '无',
                       x['ids']['n'], fmt_targets(pos, names, x), x['ids']['n'] * len(pos), fmt_ids(x), fmt_static(x), x['interval'],
                       fmt_span(x), fmt_length(x)] + [None] * len(coder_head))
    widths = [7, 16, 14, 24, 36, 16, 8, 30, 9, 40, 34, 8, 34, 16, 26, 22, 22, 30, 10, 32, 28]
    ws = add_sheet(wb, '表C_评测条目', head_c, rows_c, widths, coder_from=15, freeze='E2')
    validate(ws, 19, STATISTIC_OPTIONS, 2, len(rows_c) + 1)
    head_d = ['条目编号', '来源键', '语料仓库', '条目名', '数据位置', '列入的模型（第一轮共识）', '条目（行）数', '变量（全部，顺序）', '序列数',
              '编号与样例', '其他字段', '时间间隔', '时间范围', '长度（最短/中位/最长）'] + coder_head
    rows_d = []
    for k, s, models in k_rows:
        x = inv[keys[k]]
        rows_d.append([k, s, corpus[k]['语料仓库'], corpus[k]['条目名'], corpus[k]['数据位置'], '、'.join(models), x['ids']['n'],
                       fmt_variables(x), x['ids']['n'] * x['n_variables'], fmt_ids(x), fmt_static(x), x['interval'], fmt_span(x),
                       fmt_length(x)] + [None] * len(coder_head))
    ws = add_sheet(wb, '表D_语料条目', head_d, rows_d, widths, coder_from=15, freeze='E2')
    validate(ws, 19, STATISTIC_OPTIONS, 2, len(rows_d) + 1)
    head_e = ['模型', '条目编号', '条目名', '语料仓库', '来源键（第一轮共识）', '第一轮：清单完整', '同一份数据（评测条目）',
              '自身数据范围', '范围所指的基准', '也去掉同一实体其他频率的测试部分', '自身数据完整', '元数据覆盖：类型', '元数据覆盖：内容',
              '元数据覆盖：完整', '证据', '备注']
    rows_e = []
    for m, k, ss in copy_rows:
        rows_e.append([m, k, corpus[k]['条目名'], corpus[k]['语料仓库'], '; '.join(ss),
                       '; '.join(f"{s} {'TRUE' if table_b[s]['models'][m]['complete'] else 'FALSE'}" for s in ss),
                       '; '.join(twins.get(k, [])) or '无'] + [None] * 9)
    ws = add_sheet(wb, '表E_副本覆盖', head_e, rows_e, [11, 8, 26, 28, 24, 26, 12, 16, 16, 14, 10, 12, 28, 10, 34, 26],
                   coder_from=8, freeze='D2')
    last = len(rows_e) + 1
    validate(ws, 8, SCOPE_OPTIONS, 2, last)
    validate(ws, 9, BENCHMARKS, 2, last)
    validate(ws, 10, ('TRUE', 'FALSE'), 2, last)
    validate(ws, 11, ('TRUE', 'FALSE'), 2, last)
    validate(ws, 12, RECORD_KINDS, 2, last)
    validate(ws, 14, ('TRUE', 'FALSE'), 2, last)
    add_sheet(wb, '表F_不同实体', ['来源键', '编号甲', '编号乙', '证据', '备注'], [[None] * 5 for _ in range(30)], [18, 30, 30, 40, 30],
              coder_from=1)
    # reference sheets
    order = []
    for code in [a['行号'] for a, _ in eval_rows] + [k for k, _, _ in k_rows]:
        if keys[code] not in order:
            order.append(keys[code])
    codes_by_key = collections.defaultdict(list)
    for code, key in keys.items():
        codes_by_key[key].append(code)
    label = {key: '、'.join(sorted(codes_by_key[key])) for key in order}
    rows_ids, rows_val, rows_first = [], [], []
    for key in order:
        x = inv[key]
        statics = []
        for s in x['static']:
            runs = '' if not s['runs'] else '；按行：' + '，'.join(f'{v}（第 {i}–{j} 行）' for v, i, j in s['runs'])
            statics.append(f"{s['name']}：{s['distinct']} 个不同值，前 3 行 {', '.join(s['first'])}{runs}")
        rows_ids.append([label[key], x['id_field'], ', '.join(x['ids']['sample']), x['ids']['n'], x['ids']['distinct'], x['ids']['anonymous'],
                         '\n'.join(statics) or '无'])
        for v in x['sample']['variables']:
            rows_val.append([label[key], x['sample']['item'], x['sample']['start'], v['position'], v['name'] or '（未命名）', v['length'],
                             ', '.join('空' if y is None else str(y) for y in v['first']), v['middle_position'],
                             ', '.join('空' if y is None else str(y) for y in v['middle'])])
        for i, f in enumerate(x['first_values'] or [], 1):
            rows_first.append([label[key], i, f['item'], f['variable'] or '', f['timestamp'] or '无', '空' if f['value'] is None else f['value']])
    add_sheet(wb, '参考_编号样例', ['条目', '编号字段', '编号（前 20 个，另加不同写法）', '编号总数', '不同编号数', '纯数字或带序号前缀的编号数', '其他字段'],
              rows_ids, [16, 10, 70, 9, 9, 12, 70])
    add_sheet(wb, '参考_数值样例', ['条目', '第一条序列的编号', '起点', '变量位置', '变量名', '长度', '前 6 个数值', '中段起始位置', '中段 6 个数值'],
              rows_val, [16, 22, 20, 8, 22, 9, 46, 10, 46])
    add_sheet(wb, '参考_序列首值', ['条目', '第几条', '编号', '变量', '第一个有效数值的时间点', '第一个有效数值'], rows_first, [16, 7, 24, 14, 22, 14])
    head_b = ['来源键', '来源说明（提供方、测量变量、采集网络）'] + [f'{m}｜{f}' for m in MODELS for f in ('状态', '有序列级清单', '清单完整', '语料条目')]
    rows_b = [[s, table_b[s]['desc']] + [v for m in MODELS for v in (table_b[s]['models'][m]['status'],
                                                                    'TRUE' if table_b[s]['models'][m]['listed'] else 'FALSE',
                                                                    'TRUE' if table_b[s]['models'][m]['complete'] else 'FALSE',
                                                                    ';'.join(table_b[s]['models'][m]['entries']))] for s in listed]
    add_sheet(wb, '参考_第一轮来源', head_b, rows_b, [20, 44] + [11, 9, 9, 22] * 4, freeze='C2')
    rows_k = [[r['条目编号'], r['语料仓库'], r['条目名'], r['数据位置'], r['文件数'], r['大小（GB）'], r['说明']] for r in corpus.values()]
    add_sheet(wb, '参考_语料条目', ['条目编号', '语料仓库', '条目名', '数据位置', '文件数', '大小（GB）', '说明'], rows_k, [9, 34, 40, 52, 8, 11, 50])
    rows_doc = [[d['文档编号'], d['文档'], d['属于'], d['文件（在“文档”文件夹的同号子文件夹里）']] for d in docs]
    add_sheet(wb, '参考_文档', ['文档编号', '文档', '属于', '文件（在“文档”文件夹的同号子文件夹里）'], rows_doc, [9, 60, 18, 80])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return dict(表C=len(rows_c), 表D=len(rows_d), 表E=len(rows_e), 参考_编号样例=len(rows_ids), 参考_数值样例=len(rows_val),
                参考_序列首值=len(rows_first), 参考_第一轮来源=len(rows_b))


# ---------------------------------------------------------------- commands

def prepared():
    reg = REG.verify_registered(ROOT)
    table_a, table_b, corpus, docs = consensus()
    listed, eval_rows, copies = scope(table_a, table_b, corpus)
    keys = keys_of(table_a, corpus, eval_rows, copies)
    return reg, table_a, table_b, corpus, docs, listed, eval_rows, copies, keys


def inventory(cache, named):
    reg, table_a, table_b, corpus, docs, listed, eval_rows, copies, keys = prepared()
    entries = manifest()
    Path(cache).mkdir(parents=True, exist_ok=True)
    first = multi_source_keys(eval_rows, copies, keys)
    if named:
        require(all(c in keys for c in named), 'Not in scope: ' + ', '.join(c for c in named if c not in keys))
        todo = sorted({keys[c] for c in named})
    else:
        todo = sorted({k for k in keys.values() if not cache_file(cache, k).exists()})
    for key in todo:
        out = inventory_of(key, entries, key in first)
        cache_file(cache, key).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + '\n', encoding='utf-8')
        print(key, out['ids']['n'], out['n_variables'], out['interval'], out['start'][0], out['length'])
    missing = sorted({k for k in keys.values() if not cache_file(cache, k).exists()})
    print(json.dumps(dict(done=len(todo), missing=len(missing)), ensure_ascii=False))


def build(cache):
    reg, table_a, table_b, corpus, docs, listed, eval_rows, copies, keys = prepared()
    entries = manifest()
    require(not MATERIAL.exists(), 'Exists already: ' + str(MATERIAL.relative_to(ROOT)))
    inv = {}
    for key in sorted(set(keys.values())):
        f = cache_file(cache, key)
        require(f.exists(), 'Inventory missing: ' + key)
        x = json.loads(f.read_text(encoding='utf-8'))
        require(x['version'] == INVENTORY_VERSION and x['key'] == key, 'Inventory of another version: ' + key)
        kind, files = files_of(key, entries)
        require([dict(path=RAW + '/' + p, sha256=s) for p, s in files] == x['files'], 'Inventory of other files: ' + key)
        inv[key] = x
    tasks = {b: yaml.safe_load((ROOT / RAW / checked(entries, rel)[0]).read_text(encoding='utf-8'))['tasks'] for b, rel in TASKS.items()}
    eval_codes = {a['行号'] for a, _ in eval_rows}
    sources_of_a = {a['行号']: set(split(a['来源键'])) for a, _ in eval_rows}
    a_by_key = collections.defaultdict(list)
    for code in eval_codes:
        a_by_key[keys[code]].append(code)
    k_sources = collections.defaultdict(lambda: collections.defaultdict(list))
    for (m, k), ss in copies.items():
        for s in ss:
            k_sources[k][s].append(m)
    twins, k_rows = collections.defaultdict(list), []
    for k in sorted(k_sources):
        same = [c for c in a_by_key.get(keys[k], []) if set(k_sources[k]) <= sources_of_a[c]]
        if same:
            for c in same:
                twins[c].append(k)
            twins[k].extend(sorted(same))
        else:
            for s in sorted(k_sources[k]):
                k_rows.append((k, s, [m for m in MODELS if m in k_sources[k][s]]))
    copy_rows = sorted(((m, k, ss) for (m, k), ss in copies.items()), key=lambda r: (MODELS.index(r[0]), r[1]))
    counts = workbook(MATERIAL / WORKBOOK, eval_rows, k_rows, copy_rows, inv, keys, tasks, table_b, listed, corpus, docs, twins)
    record = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), registration=reg,
        script_sha256=sha(__file__), consensus=dict(file=CONSENSUS, sha256=CONSENSUS_SHA256),
        benchmark_definitions={b: dict(file=RAW + '/' + rel, sha256=entries[rel]['sha256']) for b, rel in TASKS.items()},
        scope=dict(sources=listed, evaluation_rows=[[a['行号'], s] for a, s in eval_rows], corpus_rows=[[k, s, ms] for k, s, ms in k_rows],
                   copies=[[m, k, ss] for m, k, ss in copy_rows], coded_with_evaluation_entry={c: v for c, v in sorted(twins.items())}),
        counts=counts, inventory={key: {k: v for k, v in x.items() if k not in ('first_values',)} for key, x in sorted(inv.items())},
        workbook=dict(file=WORKBOOK, sha256=sha(MATERIAL / WORKBOOK)))
    (MATERIAL / 'BUILD_v2.0.json').write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(counts=counts, sources=len(listed), workbook=record['workbook']), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    args = sys.argv[1:]
    require(len(args) >= 2 and args[0] in ('inventory', 'build'), 'Usage: inventory CACHE [ENTRY ...] | build CACHE')
    inventory(args[1], args[2:]) if args[0] == 'inventory' else build(args[1])
