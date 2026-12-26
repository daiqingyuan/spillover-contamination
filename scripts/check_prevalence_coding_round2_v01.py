"""Check of a round-2 (series-level) coding of the prevalence study and the series-level records it gives (process step 5
of the registered design, protocol/prevalence_design_v01.json; rules: evidence/prevalence_v01/coding_v01/material_v2.x/
第二轮补充说明, sections 3 to 7).

check WORKBOOK [--records OUT.json] [--report OUT.json]
    The grey cells must equal those of the blank workbook (material_v2.0/编码表_v2.0.xlsx). The checks of section 7: the
    written forms of membership, site, operations and variables; fields, variable names and positions that exist in the
    entry; the number of variables; no overlap between the two rows of one evaluation entry; the combinations in 表E; the
    pairs of 表F. Notes (not problems): the variable names used per source, entries whose series share one identifier, prefixes
    or suffixes that were absent, rows that overlap within a corpus entry.
    The records: for every evaluation series in scope its source (None when no row of its entry takes it) and its canonical
    identifier (None when not usable); for every corpus series its identifier under each source that takes it (corpus
    entries coded in the row of an evaluation entry refer to that entry); for every corpus copy its coverage records; the
    distinct entities. An identifier joins its four parts (site, variable, time interval, statistic), each normalised as in
    the classification script (prevalence_classify_v01.normalise) and preceded by its length and the letter n.
compare A.json B.json OUT.json
    Disagreements between the records of two codings: source of an evaluation series, identifier (a usable against an unusable
    one included), corpus membership and identifier, coverage records, distinct entities; counts and examples per row.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import openpyxl
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_prevalence_coding_material_round2_v01 as B
import prevalence_classify_v01 as CL

ROOT = B.ROOT
BLANK = ROOT / 'evidence/prevalence_v01/coding_v01/material_v2.0/编码表_v2.0.xlsx'
BUILD = ROOT / 'evidence/prevalence_v01/coding_v01/material_v2.0/BUILD_v2.0.json'
CODER_FROM = {'表C_评测条目': 15, '表D_语料条目': 15, '表E_副本覆盖': 8, '表F_不同实体': 1}
SEP = re.compile(r'[;；]')


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def text(v):
    return '' if v is None else str(v).strip()


def bare(v):
    return v.strip().strip('`\'"“”‘’').strip()


# ---------------------------------------------------------------- written forms (pure)

def parse_ranges(t):
    out = []
    for item in [x.strip() for x in re.split(r'[,，;；、]', t) if x.strip()]:
        m = re.fullmatch(r'(\d+)\s*[-–—~]\s*(\d+)', item) or re.fullmatch(r'(\d+)', item)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(m.lastindex))
        if a < 1 or b < a:
            return None
        out.append((a, b))
    return out or None


def parse_membership(t):
    """None (blank), or dict(rows=None|('eq', field, values)|('prefix', field, x)|('rows', ranges), vars=None|[items]);
    and the problems."""
    t = text(t)
    if not t:
        return None, []
    if t == '全部':
        return dict(rows=None, vars=None), []
    out, errs = dict(rows=None, vars=None), []
    for part in [p.strip() for p in re.split(r'\s*且\s*', t) if p.strip()]:
        m = re.fullmatch(r'变量\s*[:：]\s*(.+)', part)
        if m:
            if out['vars'] is not None:
                errs.append('变量条件写了两次')
            out['vars'] = [bare(x) for x in SEP.split(m.group(1)) if bare(x)]
            continue
        m = re.fullmatch(r'条目\s*[:：]\s*(.+)', part)
        if not m:
            errs.append(f'无法识别：{part}')
            continue
        if out['rows'] is not None:
            errs.append('条目条件写了两次')
        cond = m.group(1).strip()
        eq = re.fullmatch(r'\{([^{}]+)\}\s*=\s*(.+)', cond)
        pre = re.fullmatch(r'\{([^{}]+)\}\s*以\s*(.+?)\s*开头', cond)
        pos = re.fullmatch(r'第\s*(.+?)\s*行', cond)
        if eq:
            out['rows'] = ('eq', eq.group(1).strip(), [bare(x) for x in SEP.split(eq.group(2)) if bare(x)])
        elif pre:
            out['rows'] = ('prefix', pre.group(1).strip(), bare(pre.group(2)))
        elif pos and parse_ranges(pos.group(1)):
            out['rows'] = ('rows', parse_ranges(pos.group(1)))
        else:
            errs.append(f'条目条件写法不对：{cond}')
    return out, errs


def parse_site(t):
    """None (blank), or a list of parts ('text', s), ('field', name), ('row', width)."""
    t = text(t)
    if not t:
        return None, []
    parts, errs, at = [], [], 0
    for m in re.finditer(r'\{([^{}]*)\}', t):
        if m.start() > at:
            parts.append(('text', t[at:m.start()]))
        name = m.group(1).strip()
        row = re.fullmatch(r'行号(?:\s*[:：]\s*0?(\d+))?', name)
        if row:
            parts.append(('row', int(row.group(1)) if row.group(1) else 0))
        elif name:
            parts.append(('field', name))
        else:
            errs.append('空的花括号')
        at = m.end()
    if at < len(t):
        parts.append(('text', t[at:]))
    if any(c in s for kind, s in parts if kind == 'text' for c in '{}'):
        errs.append('花括号不成对')
    return parts, errs


def parse_ops(t):
    t = text(t)
    ops, errs = [], []
    for item in [x.strip() for x in SEP.split(t) if x.strip()]:
        m = re.fullmatch(r'去掉前缀\s*(.+)', item)
        n = re.fullmatch(r'去掉后缀\s*(.+)', item)
        r = re.fullmatch(r'替换\s*(.+?)\s*为\s*(.*)', item)
        if m:
            ops.append(('prefix', bare(m.group(1))))
        elif n:
            ops.append(('suffix', bare(n.group(1))))
        elif item == '去掉前导零':
            ops.append(('zeros',))
        elif r:
            ops.append(('replace', bare(r.group(1)), bare(r.group(2))))
        else:
            errs.append(f'编号处理写法不对：{item}')
    return ops, errs


def parse_variables(t, n, names):
    """(codes per position or None, field name or None, problems); '' = unknown, '-' = not of this source."""
    t = text(t)
    if not t:
        return [''] * n, None, []
    if t == '列名':
        if names is None:
            return None, None, ['“列名”只用于已命名的变量']
        return list(names), None, []
    m = re.fullmatch(r'\{([^{}]+)\}', t)
    if m:
        return None, m.group(1).strip(), []
    items = [bare(x) for x in SEP.split(t)]
    if len(items) != n:
        return None, None, [f'写了 {len(items)} 个变量，应为 {n} 个']
    return items, None, []


def apply_site(parts, record, row_number):
    out = []
    for kind, v in parts:
        if kind == 'text':
            out.append(v)
        elif kind == 'field':
            out.append(text(record.get(v)))
        else:
            out.append(f'{row_number:0{v}d}' if v else str(row_number))
    return ''.join(out)


def apply_ops(s, ops, missed):
    for op in ops:
        if op[0] == 'prefix':
            if s.startswith(op[1]):
                s = s[len(op[1]):]
            else:
                missed[op] += 1
        elif op[0] == 'suffix':
            if op[1] and s.endswith(op[1]):
                s = s[:-len(op[1])]
            else:
                missed[op] += 1
        elif op[0] == 'zeros':
            s = str(int(s)) if s.isdigit() else s
        else:
            s = s.replace(op[1], op[2])
    return s


def identifier(site, variable, interval, statistic):
    parts = [CL.normalise(text(x)) for x in (site, variable, interval, statistic)]
    if not all(parts) or text(variable) == '-':
        return None
    return ''.join(f'{len(x)}n{x}' for x in parts)


def select_rows(cond, rows):
    if cond is None:
        return list(range(len(rows))), []
    kind = cond[0]
    if kind == 'rows':
        idx = sorted({i - 1 for a, b in cond[1] for i in range(a, b + 1)})
        bad = [i + 1 for i in idx if i >= len(rows)]
        return [i for i in idx if i < len(rows)], ([f'行号超出范围（共 {len(rows)} 行）：{bad[:3]}'] if bad else [])
    field = cond[1]
    if rows and field not in rows[0]:
        return [], [f'条目中没有字段 {field}']
    if kind == 'eq':
        idx = [i for i, r in enumerate(rows) if text(r.get(field)) in cond[2]]
        absent = [v for v in cond[2] if not any(text(r.get(field)) == v for r in rows)]
        return idx, ([f'字段 {field} 没有取值 {absent[:3]}'] if absent else [])
    idx = [i for i, r in enumerate(rows) if text(r.get(field)).startswith(cond[2])]
    return idx, ([] if idx else [f'字段 {field} 没有以 {cond[2]} 开头的值'])


def select_vars(items, n, names):
    if items is None:
        return list(range(1, n + 1)), []
    out, errs = set(), []
    for x in items:
        rg = parse_ranges(x)
        if rg:
            for a, b in rg:
                out.update(range(a, b + 1))
        elif names and x in names:
            out.add(names.index(x) + 1)
        else:
            errs.append(f'变量 {x} 不在这个条目中')
    bad = sorted(p for p in out if p > n)
    if bad:
        errs.append(f'变量位置超出范围（共 {n} 个）：{bad[:3]}')
    return sorted(p for p in out if p <= n), errs


# ---------------------------------------------------------------- data and workbook

def entry_rows(key, entries):
    """Per row of an entry: its identifier field and other fields, as strings."""
    kind, files = B.files_of(key, entries)
    rows = []
    if kind == 'arrow':
        for rel, _ in files:
            with pa.memory_map(str(ROOT / B.RAW / rel), 'r') as src:
                for batch in ipc.open_stream(src):
                    rows.extend({'item_id': str(x)} for x in batch.column(batch.schema.names.index('item_id')).to_pylist())
    elif kind == 'parquet':
        for rel, _ in files:
            pf = pq.ParquetFile(ROOT / B.RAW / rel)
            schema = pf.schema_arrow
            listcols = [c for c in schema.names if pa.types.is_list(schema.field(c).type) or pa.types.is_large_list(schema.field(c).type)]
            idc = 'id' if 'id' in schema.names else schema.names[0]
            cols = [idc] + [c for c in schema.names if c not in listcols and c != idc]
            t = pf.read(columns=cols)
            values = {c: t.column(c).to_pylist() for c in cols}
            rows.extend({c: ('' if values[c][i] is None else str(B.clean(values[c][i]))) for c in cols} for i in range(t.num_rows))
    elif kind == 'ett':
        rows = [{'id': Path(rel).stem} for rel, _ in files]
    else:
        rows = [{'id': '0'}]
    return rows


def sheet_rows(wb, name):
    rows = [list(r) for r in wb[name].iter_rows(values_only=True)]
    return rows[0], rows[1:]


def context():
    reg = REG_CHECK()
    table_a, table_b, corpus, docs = B.consensus()
    listed, eval_rows, copies = B.scope(table_a, table_b, corpus)
    keys = B.keys_of(table_a, corpus, eval_rows, copies)
    build = json.loads(BUILD.read_text(encoding='utf-8'))
    entries = B.manifest()
    tasks = {b: yaml.safe_load((ROOT / B.RAW / B.checked(entries, rel)[0]).read_text(encoding='utf-8'))['tasks'] for b, rel in B.TASKS.items()}
    a_rec = {a['行号']: a for a, _ in eval_rows}
    return dict(reg=reg, listed=listed, keys=keys, build=build, entries=entries, tasks=tasks, a=a_rec, corpus=corpus)


def REG_CHECK():
    return B.REG.verify_registered(ROOT)


def check(path, records_out=None, report_out=None):
    ctx = context()
    inv, scope = ctx['build']['inventory'], ctx['build']['scope']
    wb = openpyxl.load_workbook(path, read_only=True)
    blank = openpyxl.load_workbook(BLANK, read_only=True)
    problems, notes = [], []

    def problem(sheet, i, who, col, msg):
        problems.append(dict(sheet=sheet, row=i + 2, entry=who, column=col, problem=msg))

    for name, first in CODER_FROM.items():
        h1, r1 = sheet_rows(wb, name)
        h0, r0 = sheet_rows(blank, name)
        require(h1 == h0, f'{name}: header changed')
        if name != '表F_不同实体':
            require(len(r1) == len(r0), f'{name}: rows added or removed')
            for i, (x, y) in enumerate(zip(r1, r0)):
                if x[:first - 1] != y[:first - 1]:
                    problem(name, i, x[0], '灰色列', '灰色列被改动')
    rows_cache = {}

    def rows_of(key):
        if key not in rows_cache:
            rows_cache[key] = entry_rows(key, ctx['entries'])
        return rows_cache[key]

    variables_by_source = collections.defaultdict(set)
    ev_records, cs_records = {}, {}
    taken = collections.defaultdict(dict)
    for name in ('表C_评测条目', '表D_语料条目'):
        head, body = sheet_rows(wb, name)
        col = {h: j for j, h in enumerate(head)}
        for i, r in enumerate(body):
            code, source = r[0], r[1]
            key = ctx['keys'][code]
            x = inv[key]
            rows = rows_of(key)
            if name == '表C_评测条目':
                positions, names = B.targets_of(ctx['a'][code], x, ctx['tasks'])
            else:
                positions, names = list(range(1, x['n_variables'] + 1)), x['variables']
            n = len(positions)
            fields = set(rows[0]) if rows else set()
            mem, e1 = parse_membership(r[col['属于该来源的序列']])
            site, e2 = parse_site(r[col['站点编号写法']])
            ops, e3 = parse_ops(r[col['编号处理']])
            codes, vfield, e4 = parse_variables(r[col['变量（按顺序）']], n, names)
            stat = text(r[col['统计方式']])
            for e, c in ((e1, '属于该来源的序列'), (e2, '站点编号写法'), (e3, '编号处理'), (e4, '变量（按顺序）')):
                for m in e:
                    problem(name, i, f'{code} {source}', c, m)
            if stat not in ('', '原值', '汇总'):
                problem(name, i, f'{code} {source}', '统计方式', f'取值 {stat} 不在下拉选项中')
            if site:
                for kind, v in site:
                    if kind == 'field' and v not in fields:
                        problem(name, i, f'{code} {source}', '站点编号写法', f'条目中没有字段 {v}')
                    if kind == 'row' and not text(r[col['备注']]):
                        problem(name, i, f'{code} {source}', '备注', '用了“行号”，备注要写明文档位置')
            if vfield and vfield not in fields:
                problem(name, i, f'{code} {source}', '变量（按顺序）', f'条目中没有字段 {vfield}')
                vfield = None
            if mem is None:
                sel_rows, sel_vars = [], []
                notes.append(dict(sheet=name, row=i + 2, entry=f'{code} {source}', note='属于该来源的序列为空：这一行的序列不归入该来源'))
            else:
                sel_rows, e5 = select_rows(mem['rows'], rows)
                sel_vars, e6 = select_vars(mem['vars'], n, names)
                for m in e5 + e6:
                    problem(name, i, f'{code} {source}', '属于该来源的序列', m)
            missed = collections.Counter()
            ids = []
            for ri in sel_rows:
                s = apply_ops(apply_site(site, rows[ri], ri + 1), ops, missed) if site else ''
                for p in sel_vars:
                    v = text(rows[ri].get(vfield)) if vfield else (codes[p - 1] if codes else '')
                    if v and v != '-':
                        variables_by_source[source].add(CL.normalise(v))
                    ids.append((ri, p, identifier(s, v, x['interval'], stat)))
            for op, k in missed.items():
                notes.append(dict(sheet=name, row=i + 2, entry=f'{code} {source}', note=f'{k} 行没有可去掉的{"前缀" if op[0] == "prefix" else "后缀"} {op[1]}'))
            usable = [t for t in ids if t[2]]
            dup = len(usable) - len({t[2] for t in usable})
            if dup:
                notes.append(dict(sheet=name, row=i + 2, entry=f'{code} {source}', note=f'{dup} 条序列与同条目其他序列编号相同'))
            if name == '表C_评测条目':
                rec = ev_records.setdefault(code, dict(rows=len(rows), positions=positions, series={}))
                for ri, p, ident in ids:
                    if (ri, p) in rec['series']:
                        problem(name, i, f'{code} {source}', '属于该来源的序列', f'与本条目另一行重叠（第 {ri + 1} 行，变量 {p}）')
                    else:
                        rec['series'][(ri, p)] = (source, ident)
            else:
                cs_records.setdefault(code, {})[source] = [[ri, p, ident] for ri, p, ident in ids]
                for ri, p, _ in ids:
                    taken[code].setdefault((ri, p), []).append(source)
    for code, per in taken.items():
        both = sum(1 for v in per.values() if len(v) > 1)
        if both:
            notes.append(dict(sheet='表D_语料条目', row=None, entry=code, note=f'{both} 条序列同时属于两个以上来源'))
    # corpus entries coded in the row of an evaluation entry
    for code, twins in scope['coded_with_evaluation_entry'].items():
        if code.startswith('K'):
            cs_records[code] = dict(same_as=twins)
    # coverage of the copies
    head, body = sheet_rows(wb, '表E_副本覆盖')
    col = {h: j for j, h in enumerate(head)}
    copies = {}
    for i, r in enumerate(body):
        m, k = r[0], r[1]
        sc, bm, of, cp = (text(r[col[c]]) for c in ('自身数据范围', '范围所指的基准', '也去掉同一实体其他频率的测试部分', '自身数据完整'))
        mk, mc, mf = (text(r[col[c]]) for c in ('元数据覆盖：类型', '元数据覆盖：内容', '元数据覆盖：完整'))
        who = f'{m} {k}'
        if sc not in B.SCOPE_OPTIONS:
            problem('表E_副本覆盖', i, who, '自身数据范围', '为空' if not sc else f'取值 {sc} 不在下拉选项中')
        if sc in ('测试窗口之前', '去掉测试部分') and bm not in B.BENCHMARKS:
            problem('表E_副本覆盖', i, who, '范围所指的基准', '要选基准')
        if sc not in ('测试窗口之前', '去掉测试部分') and bm:
            problem('表E_副本覆盖', i, who, '范围所指的基准', '只在“测试窗口之前”“去掉测试部分”时填')
        if sc == '去掉测试部分' and of not in ('TRUE', 'FALSE'):
            problem('表E_副本覆盖', i, who, '也去掉同一实体其他频率的测试部分', '要填 TRUE 或 FALSE')
        if sc != '去掉测试部分' and of:
            problem('表E_副本覆盖', i, who, '也去掉同一实体其他频率的测试部分', '只在“去掉测试部分”时填')
        if cp not in ('TRUE', 'FALSE'):
            problem('表E_副本覆盖', i, who, '自身数据完整', '要填 TRUE 或 FALSE')
        if sc == '部分（未说明哪部分）' and cp == 'TRUE':
            problem('表E_副本覆盖', i, who, '自身数据完整', '范围为“部分（未说明哪部分）”时填 FALSE')
        if any((mk, mc, mf)) and not all((mk, mc, mf)):
            problem('表E_副本覆盖', i, who, '元数据覆盖', '类型、内容、完整要么都填，要么都空')
        if mk and mk not in B.RECORD_KINDS:
            problem('表E_副本覆盖', i, who, '元数据覆盖：类型', f'取值 {mk} 不在下拉选项中')
        if mf and mf not in ('TRUE', 'FALSE'):
            problem('表E_副本覆盖', i, who, '元数据覆盖：完整', '要填 TRUE 或 FALSE')
        copies[f'{m}|{k}'] = dict(scope=sc, benchmark=bm, other_frequencies=of, complete=cp,
                                 metadata=dict(kind=mk, content=mc, complete=mf) if mk else None)
    # distinct entities
    head, body = sheet_rows(wb, '表F_不同实体')
    distinct = []
    for i, r in enumerate(body):
        s, a, b = text(r[0]), text(r[1]), text(r[2])
        if not (s or a or b):
            continue
        if s not in ctx['listed']:
            problem('表F_不同实体', i, s, '来源键', '来源键不在范围内')
        if not CL.normalise(a) or not CL.normalise(b) or CL.normalise(a) == CL.normalise(b):
            problem('表F_不同实体', i, s, '编号甲、编号乙', '两个编号规范化后要不同且不为空')
        distinct.append([s, CL.normalise(a), CL.normalise(b)])
    summary = dict(problems=len(problems), notes=len(notes), evaluation_series=sum(len(v['series']) for v in ev_records.values()),
                   evaluation_series_in_scope=sum(v['rows'] * len(v['positions']) for v in ev_records.values()),
                   evaluation_with_identifier=sum(1 for v in ev_records.values() for s in v['series'].values() if s[1]),
                   variables_by_source={s: sorted(v) for s, v in sorted(variables_by_source.items())})
    report = dict(workbook=str(Path(path).resolve().relative_to(ROOT)) if str(Path(path).resolve()).startswith(str(ROOT)) else Path(path).name,
                  summary=summary, problems=problems, notes=notes)
    if report_out:
        Path(report_out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    if records_out:
        rec = dict(evaluation={c: dict(rows=v['rows'], positions=v['positions'],
                                       series=[[ri, p, s, ident] for (ri, p), (s, ident) in sorted(v['series'].items())])
                               for c, v in sorted(ev_records.items())},
                   corpus=cs_records, copies=copies, distinct=distinct)
        Path(records_out).write_text(json.dumps(rec, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def compare(a_path, b_path, out_path):
    a, b = (json.loads(Path(p).read_text(encoding='utf-8')) for p in (a_path, b_path))
    out = dict(evaluation=[], corpus=[], copies=[], distinct=None)
    for code in sorted(set(a['evaluation']) | set(b['evaluation'])):
        sa = {(r[0], r[1]): (r[2], r[3]) for r in a['evaluation'].get(code, dict(series=[]))['series']}
        sb = {(r[0], r[1]): (r[2], r[3]) for r in b['evaluation'].get(code, dict(series=[]))['series']}
        diff_src = [k for k in set(sa) | set(sb) if sa.get(k, (None, None))[0] != sb.get(k, (None, None))[0]]
        diff_id = [k for k in set(sa) | set(sb) if sa.get(k, (None, None))[0] == sb.get(k, (None, None))[0]
                   and sa.get(k, (None, None))[1] != sb.get(k, (None, None))[1]]
        if diff_src or diff_id:
            out['evaluation'].append(dict(entry=code, source_differs=len(diff_src), identifier_differs=len(diff_id),
                                          examples=[[k[0] + 1, k[1], sa.get(k), sb.get(k)] for k in sorted(diff_src + diff_id)[:5]]))
    for code in sorted(set(a['corpus']) | set(b['corpus'])):
        ca, cb = a['corpus'].get(code, {}), b['corpus'].get(code, {})
        if 'same_as' in ca or 'same_as' in cb:
            if ca != cb:
                out['corpus'].append(dict(entry=code, differs='same_as'))
            continue
        for s in sorted(set(ca) | set(cb)):
            ma = {(r[0], r[1]): r[2] for r in ca.get(s, [])}
            mb = {(r[0], r[1]): r[2] for r in cb.get(s, [])}
            only = len(set(ma) ^ set(mb))
            idd = sum(1 for k in set(ma) & set(mb) if ma[k] != mb[k])
            if only or idd:
                out['corpus'].append(dict(entry=code, source=s, membership_differs=only, identifier_differs=idd,
                                          examples=[[k[0] + 1, k[1], ma.get(k), mb.get(k)] for k in sorted(set(ma) | set(mb))
                                                    if ma.get(k, 'x') != mb.get(k, 'y')][:5]))
    for k in sorted(set(a['copies']) | set(b['copies'])):
        if a['copies'].get(k) != b['copies'].get(k):
            out['copies'].append(dict(copy=k, first=a['copies'].get(k), second=b['copies'].get(k)))
    da, db = {tuple(x) for x in a['distinct']}, {tuple(x) for x in b['distinct']}
    out['distinct'] = dict(only_first=sorted(da - db), only_second=sorted(db - da))
    out['counts'] = dict(evaluation_rows=len(out['evaluation']), corpus_rows=len(out['corpus']), copies=len(out['copies']),
                         distinct=len(da ^ db))
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['check'] and len(args) >= 2:
        opts = dict(zip(args[2::2], args[3::2]))
        rep = check(args[1], opts.get('--records'), opts.get('--report'))
        print(json.dumps(dict(summary={k: v for k, v in rep['summary'].items() if k != 'variables_by_source'},
                              problems=rep['problems'][:40], notes=rep['notes'][:40]), ensure_ascii=False, indent=1))
    elif args[:1] == ['compare'] and len(args) == 4:
        print(json.dumps(compare(*args[1:])['counts'], ensure_ascii=False))
    else:
        require(False, 'Usage: check WORKBOOK [--records OUT] [--report OUT] | compare A.json B.json OUT.json')
