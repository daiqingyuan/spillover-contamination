"""Inputs of the series-level classification of the prevalence study (addendum to the design, sections 2 to 5): the coding
(round-1 consensus for sources and models; a round-2 coding workbook through the check script), the benchmark and corpus
data read in full, evaluation series with their target windows, and corpus copies with their coded scope."""

import collections
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C  # noqa: E402
import make_prevalence_coding_material_round2_v01 as B  # noqa: E402
import prevalence_classify_v01 as F  # noqa: E402
import prevalence_engine_v01 as E  # noqa: E402
import prevalence_rules_v01 as R  # noqa: E402

ROOT = B.ROOT
MODELS = B.MODELS
UNASSIGNED = 'UNASSIGNED_SOURCE'                     # evaluation series whose membership was left blank: category U
KIND = {'float': 'float32', 'float32': 'float32', 'halffloat': 'float32', 'double': 'float64', 'float64': 'float64'}
STORE_LIMIT = 2_000_000           # values of an arrow or parquet entry from which it is kept in the work directory
STORE_VERSION = 1
SEGMENT_SECONDS = 40.0            # a file is read into the work directory only while this much time is left
BATCH_VALUES = 4_000_000          # values decoded per parquet batch
SUFFIX = {'f8': np.float64, 'i4': np.int32, 'i8': np.int64, 'us': np.int64, 'raw': np.int64}
SCOPED = ('部分（未说明哪部分）', '测试窗口之前', '去掉测试部分')
Pending = E.Pending


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


# ---------------------------------------------------------------- coding

def consensus_models():
    """Table A of the round-1 consensus and, per model, the source-level coding the frozen classify() reads, with the
    corpus entries of each source."""
    path = ROOT / B.CONSENSUS
    require(B.sha(path) == B.CONSENSUS_SHA256, 'The consensus workbook is not the decided one')
    wb = openpyxl.load_workbook(path, read_only=True)

    def rows(name):
        it = wb[name].iter_rows(values_only=True)
        head = next(it)
        return [dict(zip(head, r)) for r in it if r and r[0]]
    table_a = rows('表A_基准数据集')
    models = {m: dict(sources={}, source_basis={}, releases={}, series_listed={}, series_list_complete={},
                      distinct_entities={}, entries={}) for m in MODELS}
    for r in rows('表B_来源×模型'):
        s = r['来源键']
        for m in MODELS:
            md = models[m]
            md['sources'][s] = r[f'{m}｜状态']
            if r[f'{m}｜依据']:
                md['source_basis'][s] = r[f'{m}｜依据']
            rel = B.split(r[f'{m}｜文档列出的版本'])
            if rel:
                md['releases'][s] = rel
            md['series_listed'][s] = B.flag(r[f'{m}｜有序列级清单'])
            md['series_list_complete'][s] = B.flag(r[f'{m}｜清单完整'])
            md['entries'][s] = B.split(r[f'{m}｜语料条目'])
    return table_a, models


def coding_records(workbook):
    """Series-level records of a round-2 coding workbook, from the check script; the coding must pass its checks."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'records.json'
        report = C.check(workbook, records_out=out)
        require(report['summary']['problems'] == 0, f"The coding has {report['summary']['problems']} problems")
        return json.loads(out.read_text(encoding='utf-8'))


def gift_terms(table_a):
    """Terms of every GIFT-Eval entry (round-1 table A, from the benchmark's configuration list)."""
    out = {}
    for a in table_a:
        if a['基准'] == 'GIFT-Eval':
            m = re.search(r'预测长度档 ([a-z, ]+)', a['基准中的信息'])
            out[a['行号']] = [t.strip() for t in m.group(1).split(',')]
    require(sum(len(v) for v in out.values()) == 97, 'GIFT-Eval has 97 settings')
    return out


def benchmark_tasks(entries):
    return {b: yaml.safe_load((ROOT / B.RAW / B.checked(entries, rel)[0]).read_text(encoding='utf-8'))['tasks']
            for b, rel in B.TASKS.items()}


# ---------------------------------------------------------------- data

def _us_of(ts):
    """int64 microseconds of a pyarrow timestamp array or pandas index (time zones converted to UTC)."""
    idx = pd.DatetimeIndex(ts)
    if idx.tz is not None:
        idx = idx.tz_convert('UTC').tz_localize(None)
    return idx.as_unit('us').asi8.astype(np.int64)


def _is_list(t):
    return pa.types.is_list(t) or pa.types.is_large_list(t)


def _listed_paths(key, entries):
    """Kind and paths of an entry's files as B.files_of() lists them, without hashing the data files (column names and
    sizes only; read_entry() checks every file it reads)."""
    repo, rest = key.split('@', 1)
    _, sub = rest.split('/', 1)
    if repo == 'autogluon/chronos_datasets_extra':
        kind, files = B.files_of(key, entries)
        return kind, [ROOT / B.RAW / rel for rel, _ in files]
    base = f"huggingface/datasets/{repo.replace('/', '__')}/{B.REVISION[repo]}/{sub}/"
    if base + 'state.json' in entries:
        state = json.loads((ROOT / B.RAW / (base + 'state.json')).read_text(encoding='utf-8'))
        return 'arrow', [ROOT / B.RAW / (base + d['filename']) for d in state['_data_files']]
    files = sorted(k for k in entries if k.startswith(base) and '/' not in k[len(base):] and k.endswith('.parquet'))
    require(files, 'No data files: ' + key)
    return 'parquet', [ROOT / B.RAW / k for k in files]


def entry_names(key, entries):
    """Series columns of a data entry in order, without reading its values: the list columns other than the timestamps
    (parquet), the target dimensions of the first row (arrow), the columns other than the date (ETT), the built columns
    (spanish_energy_and_weather)."""
    kind, paths = _listed_paths(key, entries)
    if kind == 'parquet':
        schema = pq.ParquetFile(paths[0]).schema_arrow
        return [c for c in schema.names if _is_list(schema.field(c).type) and c != 'timestamp']
    if kind == 'arrow':
        with pa.memory_map(str(paths[0]), 'r') as src:
            for b in ipc.open_stream(src):
                if b.num_rows:
                    tgt = b.column(b.schema.names.index('target'))
                    k = len(tgt[0].values) if _is_list(tgt.type.value_type) else 1
                    return [str(p) for p in range(1, k + 1)]
        return ['1']
    if kind == 'ett':
        return [c for c in pd.read_csv(paths[0], nrows=0).columns if c != 'date']
    return list(_spanish(B.files_of(key, entries)[1])[1])


def _leaf_values(md, columns):
    """Values of the given list columns in a parquet file (metadata)."""
    total = 0
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        for j in range(rg.num_columns):
            path = rg.column(j).path_in_schema
            if '.' in path and path.split('.')[0] in columns:
                total += rg.column(j).num_values
    return total


def planned_values(key, entries, columns=None):
    """Values of the requested columns of an entry (parquet: from the file metadata; arrow: an upper bound from the file
    sizes); decides whether the entry is kept in the work directory."""
    kind, paths = _listed_paths(key, entries)
    if kind == 'parquet':
        names = entry_names(key, entries)
        take = [c for c in names if columns is None or c in columns]
        return sum(_leaf_values(pq.ParquetFile(p).metadata, take) for p in paths)
    if kind == 'arrow':
        return sum(p.stat().st_size for p in paths) // 4
    return 0


def read_entry(key, entries, interval, columns=None, work=None, deadline=None):
    """Every row of a data entry: dict(id, idx (period indices of the entry's interval) or None, us (comparison
    timestamps: period starts, or as read when two timestamps of the row fall in one period), raw (timestamps as read
    when they differ from the period starts), names (series columns in order), cols {name: float64 array} for the
    requested columns (all when None), kinds {name: column kind}, meta). Files are checked against the manifest. With a
    work directory, an arrow or parquet entry of more than STORE_LIMIT values is kept there once read, file by file
    (values with non-finite readings as NaN, period indices, timestamps; memory-mapped when used): meta then holds per
    column the published precision, the valid and distinct counts and the first and last valid positions, and a file is
    read only while SEGMENT_SECONDS remain before the deadline (else Pending)."""
    kind, files = B.files_of(key, entries)
    paths = [ROOT / B.RAW / rel for rel, _ in files]
    if kind in ('arrow', 'parquet'):
        gen = _arrow_file if kind == 'arrow' else _parquet_file
        if work is not None and planned_values(key, entries, columns) > STORE_LIMIT:
            return _stored(key, files, paths, gen, interval, columns, Path(work), deadline)
        return [r for p in paths for r in gen(p, interval, columns)]
    if kind == 'ett':
        return read_csv(paths, interval, columns)
    us, cols = _spanish(files)
    names = list(cols)
    row = _mapped('0', us, {c: cols[c] for c in names if columns is None or c in columns}, {c: 'text' for c in names},
                  interval)
    row['names'] = names
    return [row]


def read_arrow(paths, interval, columns=None):
    """GIFT-Eval arrow files: item_id, start, freq, target (one list, or a list per dimension); rows are regular from
    their start at the entry's interval."""
    return [r for p in paths for r in _arrow_file(p, interval, columns)]


def _arrow_file(path, interval, columns=None):
    with pa.memory_map(str(path), 'r') as src:
        for b in ipc.open_stream(src):
            names_ = b.schema.names
            tgt = b.column(names_.index('target'))
            multi = _is_list(tgt.type.value_type)
            vt = str(tgt.type.value_type.value_type if multi else tgt.type.value_type)
            starts = _us_of(b.column(names_.index('start')).to_pandas())
            ids = [str(x) for x in b.column(names_.index('item_id')).to_pylist()]
            for j in range(b.num_rows):
                dims = list(tgt[j].values) if multi else [tgt[j]]
                names = [str(p) for p in range(1, len(dims) + 1)]
                cols = {n: np.array(dims[int(n) - 1].values.to_numpy(zero_copy_only=False), dtype=np.float64)
                        for n in names if columns is None or n in columns}
                k0 = int(E.period_index_us(np.array([starts[j]]), interval)[0])
                idx = E.compact_index(k0 + np.arange(len(dims[0].values), dtype=np.int64))
                yield dict(id=ids[j], idx=idx, us=None, raw=None, interval=interval, names=names, cols=cols,
                           kinds={n: KIND.get(vt, 'float64') for n in names})


def read_parquet(paths, interval, columns=None):
    """Parquet files of chronos_datasets and fev_datasets: an id column, a timestamp list and series list columns."""
    return [r for p in paths for r in _parquet_file(p, interval, columns)]


def _parquet_file(path, interval, columns=None):
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    idc = 'id' if 'id' in schema.names else schema.names[0]
    names = [c for c in schema.names if _is_list(schema.field(c).type) and c != 'timestamp']
    take = [c for c in names if columns is None or c in columns]
    kinds = {}
    for c in names:
        vt = schema.field(c).type.value_type
        kinds[c] = 'int' if pa.types.is_integer(vt) else KIND.get(str(vt), 'float64')
    md = pf.metadata
    per_row = max(1, _leaf_values(md, ['timestamp'] + take) // max(md.num_rows, 1))
    size = int(max(1, min(512, BATCH_VALUES // per_row)))
    for batch in pf.iter_batches(batch_size=size, columns=[idc, 'timestamp'] + take):
        for j in range(batch.num_rows):
            us = _us_of(batch.column('timestamp')[j].values.to_pandas())
            cols = {c: np.array(batch.column(c)[j].values.to_numpy(zero_copy_only=False), dtype=np.float64) for c in take}
            row = _mapped(str(batch.column(idc)[j].as_py()), us, cols, dict(kinds), interval)
            row['names'] = names
            yield row


def read_csv(paths, interval, columns=None):
    """The ETT csv files of the loading script: one row per file, a column per variable."""
    rows = []
    for path in paths:
        df = pd.read_csv(path, parse_dates=['date'])
        names = [c for c in df.columns if c != 'date']
        cols = {c: df[c].to_numpy(dtype=np.float64) for c in names if columns is None or c in columns}
        row = _mapped(Path(path).stem, _us_of(df['date']), cols, {c: 'text' for c in names}, interval)
        row['names'] = names
        rows.append(row)
    return rows


# ---------------------------------------------------------------- entries kept in the work directory

def _store_dir(work, key, columns, interval):
    tag = json.dumps([key, interval, sorted(columns) if columns is not None else None, STORE_VERSION], ensure_ascii=False)
    return Path(work) / 'store' / hashlib.sha256(tag.encode('utf-8')).hexdigest()[:24]


def _stored(key, files, paths, gen, interval, columns, work, deadline):
    d = _store_dir(work, key, columns, interval)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ((_, digest), path) in enumerate(zip(files, paths)):
        if not _segment_ready(d, i, digest):
            if deadline is not None and time.time() > deadline - SEGMENT_SECONDS:
                raise Pending(f'reading {key}')
            _write_segment(d, i, gen(path, interval, columns), digest)
        rows += _load_segment(d, i)
    return rows


def _segment_ready(d, i, digest):
    done, index = d / f'seg{i:04d}.done', d / f'seg{i:04d}.json'
    if not (done.exists() and index.exists() and done.stat().st_size):
        return False
    rec = json.loads(done.read_text(encoding='utf-8'))
    return (rec.get('sha256') == digest and rec.get('version') == STORE_VERSION
            and rec.get('index') == hashlib.sha256(index.read_bytes()).hexdigest())


def _write_segment(d, i, rows, digest):
    """One file of an entry in the work directory: raw arrays (values, period indices, timestamps) and a JSON index with
    the offsets and the per-column metadata; the marker written last names the file's SHA-256."""
    out = {k: open(d / f'seg{i:04d}.{k}', 'wb') for k in SUFFIX}
    off = dict.fromkeys(SUFFIX, 0)

    def put(k, a):
        a = np.ascontiguousarray(a, dtype=SUFFIX[k])
        a.tofile(out[k])
        o = off[k]
        off[k] += a.size
        return [o, int(a.size)]
    index = []
    try:
        for row in rows:
            rec = dict(id=row['id'], interval=row['interval'], names=row['names'], kinds=row['kinds'], cols={}, meta={})
            if row['idx'] is not None:
                k = 'i4' if row['idx'].dtype == np.int32 else 'i8'
                rec['idx'] = [k] + put(k, row['idx'])
            if row['us'] is not None:
                rec['us'] = put('us', row['us'])
            if row['raw'] is not None:
                rec['raw'] = 'us' if row['raw'] is row['us'] else put('raw', row['raw'])
            for c, v in row['cols'].items():
                pr = R.published_precision(v, row['kinds'][c])
                clean = np.where(np.isfinite(v), v, np.nan)
                pos = np.flatnonzero(np.isfinite(clean))
                rec['cols'][c] = put('f8', clean)
                rec['meta'][c] = dict(precision=pr, nvalid=int(pos.size), distinct=int(np.unique(clean[pos]).size),
                                      first=int(pos[0]) if pos.size else None, last=int(pos[-1]) if pos.size else None)
            index.append(rec)
    finally:
        for f in out.values():
            f.close()
    text = json.dumps(index, ensure_ascii=False).encode('utf-8')
    (d / f'seg{i:04d}.json').write_bytes(text)
    (d / f'seg{i:04d}.done').write_text(json.dumps(dict(sha256=digest, index=hashlib.sha256(text).hexdigest(),
                                                        version=STORE_VERSION)), encoding='utf-8')


def _load_segment(d, i):
    index = json.loads((d / f'seg{i:04d}.json').read_text(encoding='utf-8'))
    maps = {}

    def view(k, o, n):
        if k not in maps:
            p = d / f'seg{i:04d}.{k}'
            maps[k] = np.memmap(p, dtype=SUFFIX[k], mode='r') if p.stat().st_size else np.zeros(0, SUFFIX[k])
        return maps[k][o:o + n]
    rows = []
    for rec in index:
        idx = view(*rec['idx']) if 'idx' in rec else None
        us = view('us', *rec['us']) if 'us' in rec else None
        raw = None if 'raw' not in rec else us if rec['raw'] == 'us' else view('raw', *rec['raw'])
        rows.append(dict(id=rec['id'], idx=idx, us=us, raw=raw, interval=rec['interval'], names=rec['names'],
                         kinds=rec['kinds'], cols={c: view('f8', *v) for c, v in rec['cols'].items()}, meta=rec['meta']))
    return rows


def _mapped(rid, us, cols, kinds, interval):
    """Period mapping of 2.3. raw keeps the timestamps as read (for the date cutoffs of fev) when they differ from the
    period starts; us is None when the row lies on its period grid (computed from idx when needed)."""
    idx = E.period_index_us(us, interval)
    if np.all(np.diff(idx) > 0):
        starts = E.period_start_us(idx, interval)
        return dict(id=rid, idx=E.compact_index(idx), us=None, raw=None if np.array_equal(starts, us) else us,
                    interval=interval, cols=cols, kinds=kinds)
    return dict(id=rid, idx=None, us=us, raw=us, interval=interval, cols=cols, kinds=kinds)


def _spanish(files):
    """spanish_energy_and_weather as the loading script builds it (as the material's builder)."""
    energy = pd.read_csv(ROOT / B.RAW / files[0][0])
    energy['time'] = pd.to_datetime(energy['time'], utc=True)
    energy = energy.set_index('time')
    constant = energy.columns[energy.nunique() <= 1].to_list()
    forecast = [c for c in energy.columns if 'forecast' in c or 'day ahead' in c]
    energy = energy.drop(columns=constant + forecast)
    cols = {c.replace(' ', '_'): energy[c].to_numpy(dtype='float64') for c in energy.columns}
    weather = pd.read_csv(ROOT / B.RAW / files[1][0])
    weather['dt_iso'] = pd.to_datetime(weather['dt_iso'], utc=True)
    weather = weather.rename(columns={'dt_iso': 'time'}).drop_duplicates(subset=['time', 'city_name'], keep='first').set_index('time')
    for feature in B.WEATHER_FEATURES:
        for city, df in weather.groupby('city_name'):
            require(df.index.equals(energy.index), 'Weather and energy timestamps differ')
            cols[f'{city.lstrip()}_{feature}'] = df[feature].to_numpy(dtype='float64')
    return _us_of(energy.index), cols


def _length(row):
    return len(row['idx']) if row['idx'] is not None else len(row['us'])


def _names(row):
    return row['names'] if row.get('names') is not None else list(row['cols'])


def entry_interval(key, build):
    inv = build['inventory'].get(key)
    return inv['interval'] if inv else None


# ---------------------------------------------------------------- evaluation series

def targets(a, row0_cols, tasks):
    """Target variables of an evaluation entry (as the material's targets_of): GIFT-Eval every target dimension; fev-bench
    and Chronos Benchmark II the task targets (every series column for '__ALL__'). Returns [(name, [task indices])]."""
    bench = a['基准']
    if bench == 'GIFT-Eval':
        return [(n, None) for n in row0_cols]
    names = list(row0_cols)
    chosen = [i for i, t in enumerate(tasks[bench]) if t['dataset_config'] == a['条目名（基准中的写法）']]
    require(chosen, f"No task for {bench} {a['条目名（基准中的写法）']}")
    out = collections.OrderedDict()
    for i in chosen:
        t = tasks[bench][i]
        if t.get('generate_univariate_targets_from') == '__ALL__':
            tg = names
        else:
            tg = t.get('target', 'target')
            tg = [tg] if isinstance(tg, str) else list(tg)
        for x in tg:
            require(x in names, f'Target {x} not in the data of {a["条目名（基准中的写法）"]}')
            out.setdefault(x, []).append(i)
    return list(out.items())


def fev_freq(rows):
    """pandas' inferred frequency of the alphabetically first series (as fev's Task)."""
    first = min(rows, key=lambda r: r['id'])
    raw = first['raw'] if first['raw'] is not None else E.us(first)
    return pd.infer_freq(pd.DatetimeIndex(raw.astype('datetime64[us]')))


def series_windows(a, rows, row, task_ids, tasks, terms, interval, lmin=None):
    """Index windows of one evaluation series (section 4); lmin: the shortest series of the GIFT-Eval entry."""
    bench = a['基准']
    n = _length(row)
    if bench == 'GIFT-Eval':
        lmin = lmin if lmin is not None else min(_length(r) for r in rows)
        return R.gift_eval_windows(n, lmin, interval, a['条目名（基准中的写法）'], terms)
    out = []
    freq = None
    for i in task_ids:
        t = tasks[bench][i]
        if isinstance(t.get('initial_cutoff'), str) and (t.get('num_windows') or 1) > 1 and not isinstance(t.get('window_step_size'), str):
            freq = freq or fev_freq(rows)
        raw = row['raw'] if row['raw'] is not None else E.us(row)
        ts = raw.astype('datetime64[us]') if isinstance(t.get('initial_cutoff'), str) else range(n)
        out += R.fev_windows(ts, t['horizon'], t.get('num_windows'), t.get('initial_cutoff'), t.get('window_step_size'),
                             t.get('min_context_length'), freq)
    return sorted(set(out))


def evaluation_series(a, rows, rec, tasks, terms, interval, placeholder, data_key=None):
    """Evaluation series of one benchmark entry: list of dict(series (engine), windows [(start, end) datetimes], entry,
    row, variable, tasks, source, release, variable_class). Series that the benchmark evaluates in no window are counted
    apart (section 4.3)."""
    tg = targets(a, _names(rows[0]), tasks)
    assigned = {}
    if rec is not None:
        positions = rec['positions']
        for ri, p, s, ident in rec['series']:
            assigned[(ri, p)] = (s, ident)
    out, dropped = [], 0
    lmin = min(_length(r) for r in rows)
    for ri, row in enumerate(rows):
        for p, (name, task_ids) in enumerate(tg, 1):
            vals = row['cols'][name]
            if rec is not None:
                src, ident = assigned.get((ri, p), (UNASSIGNED, None))
            else:
                src, ident = B.split(a['来源键'])[0], None
            win = series_windows(a, rows, row, task_ids, tasks, terms, interval, lmin)
            if not win:
                dropped += 1
                continue
            meta = (row.get('meta') or {}).get(name)
            pr = meta['precision'] if meta else R.published_precision(vals, row['kinds'][name])
            s = _engine_series((a['行号'], ri, p), src, ident, interval, placeholder, row, vals, pr, meta)
            if data_key is not None:
                s['data'] = (data_key, ri, name)
            ts = E.from_us(E.us_at(row, [i for w in win for i in w]))
            windows = [(ts[2 * k], ts[2 * k + 1]) for k in range(len(win))]
            out.append(dict(series=s, windows=windows, entry=a['行号'], benchmark=a['基准'], row=ri, variable=p, name=name,
                            tasks=task_ids, source=src, release=a['版本规范编号'], variable_class=a['变量类别']))
    return out, dropped


def _engine_series(key, source, item, interval, placeholder, row, vals, pr, meta=None):
    """Engine series of one column of a row; meta (stored rows): valid and distinct counts and the first and last valid
    positions, read once with the row (the stored values carry no infinite reading)."""
    if meta is None and np.isinf(vals).any():
        vals = np.where(np.isfinite(vals), vals, np.nan)
    s = dict(key=key, source=source, item=item, interval=interval, placeholder=bool(placeholder), us=row['us'],
             vals=vals, p=pr['p'] if pr else None)
    s['idx'] = row['idx'] if row['idx'] is not None else E.period_index_us(row['us'], interval)
    s['on_grid'] = row['idx'] is not None
    if meta is None:
        valid = np.isfinite(vals)
        pos = np.flatnonzero(valid)
        meta = dict(nvalid=int(pos.size), distinct=int(np.unique(vals[valid]).size),
                    first=int(pos[0]) if pos.size else None, last=int(pos[-1]) if pos.size else None)
    s['nvalid'], s['distinct'] = int(meta['nvalid']), int(meta['distinct'])
    s['first_idx'] = int(s['idx'][0]) if len(s['idx']) else None
    s['first_valid'] = int(s['idx'][meta['first']]) if meta['nvalid'] else None
    s['last_valid'] = int(s['idx'][meta['last']]) if meta['nvalid'] else None
    return s


def placeholder_entry(rows, interval):
    starts = [E.from_us(E.us_at(r, [0]))[0] for r in rows if _length(r)]
    return R.is_placeholder_axis(starts, interval)


# ---------------------------------------------------------------- corpus copies

def identifier_parts(ident):
    """(site, variable, interval, statistic) of a canonical identifier of the check script (each part normalised and
    preceded by its length and the letter n)."""
    parts, i = [], 0
    while i < len(ident):
        j = ident.index('n', i)
        k = int(ident[i:j])
        parts.append(ident[j + 1:j + 1 + k])
        i = j + 1 + k
    require(len(parts) == 4, f'Not a four-part identifier: {ident}')
    return tuple(parts)


def corpus_rows_of(k, source, records):
    """[(row, position, identifier, evaluation entry or None)] of the corpus entry k under the source; entries that are the
    same data as an evaluation entry take that entry's coding (row correspondence, section 5)."""
    rec = records['corpus'][k]
    if 'same_as' in rec:
        out = []
        for a in rec['same_as']:
            for ri, p, s, ident in records['evaluation'][a]['series']:
                if s == source:
                    out.append((ri, p, ident, a))
        return out
    return [(ri, p, ident, None) for ri, p, ident in rec.get(source, [])]


def copy_series(model, k, source, scope_row, rows, interval, placeholder, coded, column_names, data_key=None):
    """Corpus series of one copy before its scope: list of engine series with the coded flags."""
    out = []
    for ri, p, ident, twin in coded:
        row = rows[ri]
        name = column_names[p - 1]
        vals = row['cols'][name]
        meta = (row.get('meta') or {}).get(name)
        pr = meta['precision'] if meta else R.published_precision(vals, row['kinds'][name])
        s = _engine_series((model, k, ri, p), source, ident, interval, placeholder, row, vals, pr, meta)
        s.update(complete=scope_row['complete'] == 'TRUE', coverage=None, training=None, twin=(twin, ri, p) if twin else None,
                 scope=scope_row['scope'], benchmark=scope_row['benchmark'], other=scope_row['other_frequencies'] == 'TRUE')
        if data_key is not None:
            s['data'] = (data_key, ri, name)
        out.append(s)
    return out


def apply_scope(cs, same_windows, other_spans):
    """Section 5 on one corpus series (in place): the values outside the scope become non-readings; the complete flag
    becomes FALSE when the own data establish no timestamp by the scope. same_windows: [(start_us, end_us)] on the copy's
    axis or None; other_spans: [(start_us, end_exclusive_us)] (only with 'also other frequencies'). Values that do not
    change are kept as they are; a series left without a valid reading gets read-only NaN values. Returns 'same', 'nan' or
    'new' (new values in memory); 'scoped' names the change (the content of a layout)."""
    scope = cs['scope']
    if scope not in SCOPED:
        return 'same'
    vals = cs['vals']
    finite = np.isfinite(vals)
    keep = finite.copy()
    if scope == '部分（未说明哪部分）':
        keep[:] = False
        cs['complete'] = False
    elif scope == '测试窗口之前':
        if not same_windows:
            keep[:] = False
            cs['complete'] = False
        else:
            keep &= E.us(cs) < min(a for a, _ in same_windows)
    elif same_windows or (cs['other'] and other_spans):
        us = E.us(cs)
        for a, b in same_windows or ():
            keep &= ~((us >= a) & (us <= b))
        if cs['other'] and other_spans:
            ends = E.period_start_us(np.asarray(cs['idx'], dtype=np.int64) + 1, cs['interval']) if cs['on_grid'] else us
            for a, b in other_spans:
                keep &= ~((us < b) & (ends > a))
    if np.array_equal(keep, finite):
        return 'same'
    pos = np.flatnonzero(keep)
    if not pos.size:
        cs.update(vals=E.all_nan(len(vals)), nvalid=0, distinct=0, first_valid=None, last_valid=None, scoped='nan')
        return 'nan'
    new = np.where(keep, vals, np.nan)
    token = hashlib.sha256(json.dumps([scope, same_windows, other_spans if cs['other'] else None],
                                      default=int).encode('utf-8')).hexdigest()[:16]
    cs.update(vals=new, nvalid=int(pos.size), distinct=int(np.unique(new[pos]).size), first_valid=int(cs['idx'][pos[0]]),
              last_valid=int(cs['idx'][pos[-1]]), scoped=token)
    return 'new'
