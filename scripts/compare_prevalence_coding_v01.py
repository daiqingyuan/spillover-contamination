"""Comparison of the two independent codings of the prevalence study, round 1 (dataset level), for process step 5 of the
registered design (protocol/prevalence_design_v01.json; https://osf.io/suy6g): every disagreement is listed for the author's
resolution, which is recorded with its basis (codebook v1.0, section 8).

Written before the second coding was opened. Neither workbook is edited.

check    one coding against the codebook (section 4.3 and the formats of sections 3 and 4) and against the blank workbook
         (headers, the given columns of table A, the reference sheets): problems are 'violation' (the table goes back to
         its coder before any comparison) or 'note'.
compare  two codings that pass the check. Key names are each coder's own; sources are matched by the set of entries they
         cover. Compared: the partition of the 178 entries into sources (entries sharing a source, number of sources per
         entry); in table A the variable class and the source and release identifiers (normalised as in codebook 3.2:
         NFKC, casefold, letters and digits only; several values as a set); in table B, for every pair of sources that
         cover the same entries, each model's status, basis, documented releases, series-level list, list completeness
         and corpus entries (sets); for entries whose sources do not pair up, the same fields per entry and model (values
         of all sources of the entry, as a set). Free-text columns (provider, measured variable, network, evidence,
         notes) are shown side by side and are not scored. Agreement statistics (percent agreement, Cohen's kappa) are
         descriptive.

Usage: python3 scripts/compare_prevalence_coding_v01.py check WORKBOOK --master BLANK --out OUT.json
       python3 scripts/compare_prevalence_coding_v01.py compare FIRST SECOND --master BLANK --outdir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

SHEET_A, SHEET_B, SHEET_K, SHEET_D, SHEET_N = '表A_基准数据集', '表B_来源×模型', '参考_语料条目', '参考_文档', '说明'
MODELS = ['Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex']
A_FIELDS = ['来源键', '提供方', '测量变量', '采集网络', '来源规范编号', '版本规范编号', '变量类别', '证据', '备注']
B_FIELDS = ['状态', '依据', '文档列出的版本', '有序列级清单', '清单完整', '语料条目', '证据']
STATUS, BASIS, CLASSES = ('present', 'absent', 'undetermined'), ('documented', 'metadata'), ('extensive', 'other')
MULTI = re.compile(r'[;；]')
KSEP = re.compile(r'[;；,，\s]+')
KEYFMT = re.compile(r'[A-Za-z0-9_]+')


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_id(value) -> str:
    return ''.join(ch for ch in unicodedata.normalize('NFKC', str(value)).casefold() if ch.isalnum())


def text(value) -> str:
    if value is None:
        return ''
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def split_multi(value) -> list:
    return [p.strip() for p in MULTI.split(text(value)) if p.strip()]


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().upper() in ('TRUE', 'FALSE'):
        return value.strip().upper() == 'TRUE'
    return None


def sheet_values(ws) -> dict:
    return {(c.row, c.column): c.value for row in ws.iter_rows() for c in row if c.value is not None}


# ----------------------------------------------------------------------------------------------------------- reading

def read_coding(path) -> dict:
    wb = openpyxl.load_workbook(path, data_only=True)
    missing = [s for s in (SHEET_A, SHEET_B, SHEET_K, SHEET_D) if s not in wb.sheetnames]
    if missing:
        raise SystemExit(f'{Path(path).name}: missing sheets {missing}')
    wa, wbb = wb[SHEET_A], wb[SHEET_B]
    a_rows, order = {}, []
    for r in range(2, wa.max_row + 1):
        rid = text(wa.cell(r, 1).value)
        if not rid:
            continue
        vals = [wa.cell(r, c).value for c in range(1, 16)]
        rec = {f: vals[6 + i] for i, f in enumerate(A_FIELDS)}
        rec['row'], rec['keys'] = r, split_multi(rec['来源键'])
        a_rows[rid] = rec
        order.append(rid)
    b_rows, b_dups = {}, []
    for r in range(2, wbb.max_row + 1):
        vals = [wbb.cell(r, c).value for c in range(1, 32)]
        if all(v is None for v in vals):
            continue
        key = text(vals[0])
        rec = {'row': r, 'key': key, '来源说明': vals[1], '备注': vals[30], 'models': {}}
        for mi, m in enumerate(MODELS):
            rec['models'][m] = {f: vals[2 + 7 * mi + t] for t, f in enumerate(B_FIELDS)}
        if key in b_rows:
            b_dups.append(key)
        else:
            b_rows[key] = rec
    k_ids = {text(r[0]) for r in wb[SHEET_K].iter_rows(min_row=2, values_only=True) if r and r[0]}
    return {'path': str(path), 'sha256': sha256(path), 'A': a_rows, 'order': order, 'B': b_rows, 'B_dups': b_dups,
            'K': k_ids, 'wb': wb}


def corpus_entries(value):
    raw = text(value)
    ids = [p for p in KSEP.split(raw) if p]
    odd_sep = bool(raw) and bool(re.search(r'[；,，\s]', raw))
    return ids, odd_sep


# ------------------------------------------------------------------------------------------------------------- check

def check(coding: dict, master_path) -> list:
    problems = []

    def add(level, code, where, detail):
        problems.append({'level': level, 'code': code, 'where': where, 'detail': detail})

    master = openpyxl.load_workbook(master_path, data_only=True)
    wb = coding['wb']
    for s in (SHEET_K, SHEET_D):
        if sheet_values(master[s]) != sheet_values(wb[s]):
            add('violation', 'reference_changed', s, 'reference sheet differs from the blank workbook')
    for s in (SHEET_A, SHEET_B):
        hm = [c.value for c in master[s][1]]
        hc = [c.value for c in wb[s][1]][:len(hm)]
        if hm != hc:
            add('violation', 'header_changed', s, 'header row differs from the blank workbook')
    ma = master[SHEET_A]
    master_ids = []
    for r in range(2, ma.max_row + 1):
        rid = text(ma.cell(r, 1).value)
        if not rid:
            continue
        master_ids.append(rid)
        grey = [ma.cell(r, c).value for c in range(1, 7)]
        rec = coding['A'].get(rid)
        if rec is None:
            add('violation', 'entry_missing', rid, 'entry of the blank workbook is missing')
        elif [wb[SHEET_A].cell(rec['row'], c).value for c in range(1, 7)] != grey:
            add('violation', 'given_columns_changed', rid, 'given columns A–F differ from the blank workbook')
    extra = [rid for rid in coding['order'] if rid not in set(master_ids)]
    if extra:
        add('violation', 'entry_extra', ','.join(extra), 'rows not in the blank workbook')
    # table A
    a_keys = set()
    for rid in coding['order']:
        rec = coding['A'][rid]
        for k in rec['keys']:
            a_keys.add(k)
            if not KEYFMT.fullmatch(k):
                add('violation', 'key_format', rid, f'key {k!r}: letters, digits and underscore only')
        if not rec['keys']:
            add('note', 'key_blank', rid, 'no source key (coded as U)' + ('' if text(rec['备注']) else '; no reason in the note'))
        cls = rec['变量类别']
        if cls is not None and text(cls) not in CLASSES:
            add('violation', 'class_value', rid, f'variable class {cls!r} is not a dropdown value')
        if rec['keys'] and not text(rec['证据']):
            add('note', 'evidence_blank', rid, 'table A evidence is empty')
    # table B
    for k in coding['B_dups']:
        add('violation', 'key_duplicate_row', k, 'the key has more than one row in table B')
    b_keys = set(coding['B'])
    norm_seen = defaultdict(list)
    for k in b_keys:
        norm_seen[norm_id(k)].append(k)
        if not KEYFMT.fullmatch(k):
            add('violation', 'key_format', f'表B:{k}', 'letters, digits and underscore only')
    for nk, ks in norm_seen.items():
        if len(ks) > 1:
            add('violation', 'R4_keys_equal_after_normalisation', ','.join(sorted(ks)), 'keys equal after normalisation')
    for k in sorted(a_keys - b_keys):
        add('violation', 'key_not_in_B', k, 'key of table A has no row in table B')
    for k in sorted(b_keys - a_keys):
        add('violation', 'key_not_in_A', k, 'row of table B whose key no entry of table A uses')
    for k, rec in coding['B'].items():
        for m in MODELS:
            v = rec['models'][m]
            where = f'{k}/{m}'
            st, basis = text(v['状态']), text(v['依据'])
            listed, comp = as_bool(v['有序列级清单']), as_bool(v['清单完整'])
            kids, odd = corpus_entries(v['语料条目'])
            if st not in STATUS:
                add('violation', 'R5_status_value', where, f'status {v["状态"]!r}')
            if basis and basis not in BASIS:
                add('violation', 'R5_basis_value', where, f'basis {v["依据"]!r}')
            if listed is None or comp is None:
                add('violation', 'R5_bool_value', where, f'list {v["有序列级清单"]!r}, complete {v["清单完整"]!r}: TRUE or FALSE')
            if listed and st != 'present':
                add('violation', 'R1_list_requires_present', where, f'list TRUE with status {st!r}')
            if comp and (not listed or not kids):
                add('violation', 'R2_complete_requires_list_and_entries', where, 'complete TRUE without list TRUE or entries')
            if st in ('absent', 'undetermined') and kids:
                add('violation', 'R3_no_entries_when_absent_or_undetermined', where, f'entries {kids}')
            if st == 'present' and listed and not kids:
                add('violation', 'entries_required', where, 'present with list TRUE needs corpus entries (codebook 4.2)')
            if st == 'undetermined' and basis:
                add('note', 'basis_when_undetermined', where, 'codebook 4.2: basis is left empty when undetermined')
            if st in ('present', 'absent') and not basis:
                add('note', 'basis_blank', where, 'basis is empty')
            for x in kids:
                if x not in coding['K']:
                    add('violation', 'entry_unknown', where, f'corpus entry {x!r} is not in the reference sheet')
            if odd:
                add('note', 'entry_separator', where, 'corpus entries not separated by ";" (read as a list)')
            if st and not text(v['证据']):
                add('note', 'evidence_blank', where, 'evidence is empty')
    return problems


# ----------------------------------------------------------------------------------------------------------- compare

def kappa(pairs) -> dict:
    n = len(pairs)
    if n == 0:
        return {'n': 0, 'agreement': None, 'kappa': None}
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return {'n': n, 'agreement': round(po, 4), 'kappa': None if k is None else round(k, 4)}


def model_view(coding, keys, m):
    """Values of the sources of one entry for one model, as sets (missing table-B rows marked)."""
    st, basis, listed, comp, vers, kids = set(), set(), set(), set(), set(), set()
    for k in keys:
        rec = coding['B'].get(k)
        if rec is None:
            st.add('<no row>')
            continue
        v = rec['models'][m]
        st.add(text(v['状态']) or '<blank>')
        basis.add(text(v['依据']) or '<blank>')
        listed.add(str(as_bool(v['有序列级清单'])))
        comp.add(str(as_bool(v['清单完整'])))
        vers |= {norm_id(x) for x in split_multi(v['文档列出的版本']) if norm_id(x)}
        kids |= set(corpus_entries(v['语料条目'])[0])
    return {'状态': tuple(sorted(st)), '依据': tuple(sorted(basis)), '有序列级清单': tuple(sorted(listed)),
            '清单完整': tuple(sorted(comp)), '文档列出的版本': tuple(sorted(vers)), '语料条目': tuple(sorted(kids))}


def fmt(v) -> str:
    if isinstance(v, (tuple, list, set, frozenset)):
        return ';'.join(str(x) for x in sorted(v))
    return text(v)


def compare(c1: dict, c2: dict) -> dict:
    entries = c1['order']
    assert entries == c2['order'], 'the two codings list different entries'
    keys1 = {e: c1['A'][e]['keys'] for e in entries}
    keys2 = {e: c2['A'][e]['keys'] for e in entries}
    E1, E2 = defaultdict(set), defaultdict(set)
    for e in entries:
        for k in keys1[e]:
            E1[k].add(e)
        for k in keys2[e]:
            E2[k].add(e)
    sig1 = defaultdict(list)
    sig2 = defaultdict(list)
    for k, es in E1.items():
        sig1[frozenset(es)].append(k)
    for k, es in E2.items():
        sig2[frozenset(es)].append(k)
    pairs, groups_same_entries, unpaired_groups, unmatched1, unmatched2 = [], [], [], [], []
    for s, ks1 in sig1.items():
        ks2 = sig2.get(s, [])
        if len(ks1) == 1 and len(ks2) == 1:
            pairs.append((ks1[0], ks2[0]))
        elif ks2 and len(ks1) == len(ks2):
            unpaired_groups.append({'entries': sorted(s), 'first': sorted(ks1), 'second': sorted(ks2)})
        elif ks2:
            groups_same_entries.append({'entries': sorted(s), 'first': sorted(ks1), 'second': sorted(ks2)})
        else:
            unmatched1.extend(ks1)
    for s, ks2 in sig2.items():
        if s not in sig1:
            unmatched2.extend(ks2)
    paired_entries = set()
    for k1, _ in pairs:
        paired_entries |= E1[k1]
    clean = {e for e in entries if keys1[e] and keys2[e]
             and all(len(sig1[frozenset(E1[k])]) == 1 and frozenset(E1[k]) in sig2 and len(sig2[frozenset(E1[k])]) == 1
                     for k in keys1[e])
             and len(keys1[e]) == len(keys2[e])}

    out = {'partition': [], 'table_a': [], 'table_b': [], 'entry_model': [], 'free_text': [],
           'unpaired_groups_same_entries_same_number': unpaired_groups}
    # partition
    S1 = {e: set().union(*[E1[k] for k in keys1[e]]) if keys1[e] else set() for e in entries}
    S2 = {e: set().union(*[E2[k] for k in keys2[e]]) if keys2[e] else set() for e in entries}
    for k1 in sorted(unmatched1, key=lambda k: sorted(E1[k])[0]):
        over = Counter(k2 for e in E1[k1] for k2 in keys2[e])
        out['partition'].append({'kind': 'source_of_first_without_counterpart', 'first_key': k1,
                                 'entries': sorted(E1[k1]), 'second_keys_on_these_entries': dict(over),
                                 'entries_without_key_in_second': sorted(e for e in E1[k1] if not keys2[e])})
    for k2 in sorted(unmatched2, key=lambda k: sorted(E2[k])[0]):
        over = Counter(k1 for e in E2[k2] for k1 in keys1[e])
        out['partition'].append({'kind': 'source_of_second_without_counterpart', 'second_key': k2,
                                 'entries': sorted(E2[k2]), 'first_keys_on_these_entries': dict(over),
                                 'entries_without_key_in_first': sorted(e for e in E2[k2] if not keys1[e])})
    for g in groups_same_entries:
        out['partition'].append({'kind': 'same_entries_different_number_of_sources', **g})
    for e in entries:
        if bool(keys1[e]) != bool(keys2[e]):
            out['partition'].append({'kind': 'key_blank_in_one_coding', 'entry': e,
                                     'first': fmt(keys1[e]), 'second': fmt(keys2[e])})
    pair_labels = []
    for i, j in itertools.combinations([e for e in entries if keys1[e] and keys2[e]], 2):
        pair_labels.append((j in S1[i], j in S2[i]))
    entry_partition_agree = sum(1 for e in entries if keys1[e] and keys2[e] and S1[e] == S2[e]
                                and len(keys1[e]) == len(keys2[e]))
    # table A fields
    for e in entries:
        a1, a2 = c1['A'][e], c2['A'][e]
        if text(a1['变量类别']) != text(a2['变量类别']):
            out['table_a'].append({'entry': e, 'field': '变量类别', 'first': text(a1['变量类别']),
                                   'second': text(a2['变量类别']), 'first_note': text(a1['备注']), 'second_note': text(a2['备注'])})
        for f in ('来源规范编号', '版本规范编号'):
            n1 = {norm_id(x) for x in split_multi(a1[f]) if norm_id(x)}
            n2 = {norm_id(x) for x in split_multi(a2[f]) if norm_id(x)}
            if n1 != n2:
                out['table_a'].append({'entry': e, 'field': f, 'first': text(a1[f]), 'second': text(a2[f]),
                                       'first_note': text(a1['证据']), 'second_note': text(a2['证据'])})
    # free text, per paired source (first entry of the source) and per entry outside pairs
    for k1, k2 in sorted(pairs, key=lambda p: sorted(E1[p[0]])[0]):
        e0 = sorted(E1[k1])[0]
        row = {'object': f'{k1} ↔ {k2}', 'entries': sorted(E1[k1])}
        for f in ('提供方', '测量变量', '采集网络'):
            v1 = sorted({text(c1['A'][e][f]) for e in E1[k1]})
            v2 = sorted({text(c2['A'][e][f]) for e in E2[k2]})
            row[f] = {'first': ' | '.join(v1), 'second': ' | '.join(v2)}
        row['first_desc'] = text(c1['B'][k1]['来源说明']) if k1 in c1['B'] else ''
        row['second_desc'] = text(c2['B'][k2]['来源说明']) if k2 in c2['B'] else ''
        out['free_text'].append(row)
    for e in entries:
        if e in paired_entries and len(keys1[e]) == 1:
            continue
        row = {'object': e, 'entries': [e], 'first_keys': fmt(keys1[e]), 'second_keys': fmt(keys2[e])}
        for f in ('提供方', '测量变量', '采集网络'):
            row[f] = {'first': text(c1['A'][e][f]), 'second': text(c2['A'][e][f])}
        out['free_text'].append(row)
    # table B per paired source
    field_counts = defaultdict(lambda: [0, 0])
    status_pairs_source = []
    for k1, k2 in sorted(pairs, key=lambda p: sorted(E1[p[0]])[0]):
        r1, r2 = c1['B'].get(k1), c2['B'].get(k2)
        if r1 is None or r2 is None:
            continue
        for m in MODELS:
            v1 = model_view(c1, [k1], m)
            v2 = model_view(c2, [k2], m)
            status_pairs_source.append((v1['状态'], v2['状态']))
            for f in ('状态', '依据', '文档列出的版本', '有序列级清单', '清单完整', '语料条目'):
                field_counts[f][1] += 1
                if v1[f] == v2[f]:
                    field_counts[f][0] += 1
                    continue
                out['table_b'].append({'first_key': k1, 'second_key': k2, 'entries': sorted(E1[k1]), 'model': m,
                                       'field': f, 'first': fmt(v1[f]), 'second': fmt(v2[f]),
                                       'first_evidence': text(r1['models'][m]['证据']),
                                       'second_evidence': text(r2['models'][m]['证据'])})
    # entry x model for entries outside clean pairs
    status_pairs_entry = []
    for e in entries:
        for m in MODELS:
            v1, v2 = model_view(c1, keys1[e], m), model_view(c2, keys2[e], m)
            status_pairs_entry.append((v1['状态'], v2['状态']))
            if e in clean:
                continue
            for f in ('状态', '依据', '有序列级清单', '清单完整', '语料条目'):
                if v1[f] != v2[f]:
                    out['entry_model'].append({'entry': e, 'model': m, 'field': f, 'first_keys': fmt(keys1[e]),
                                               'second_keys': fmt(keys2[e]), 'first': fmt(v1[f]), 'second': fmt(v2[f])})
    cls_pairs = [(text(c1['A'][e]['变量类别']) or '<blank>', text(c2['A'][e]['变量类别']) or '<blank>') for e in entries]
    stats = {
        'entries': len(entries),
        'sources_first': len(E1), 'sources_second': len(E2),
        'source_pairs_same_entries': len(pairs),
        'entries_covered_by_paired_sources_only': len(clean),
        'entries_same_partition_and_number_of_sources': entry_partition_agree,
        'partition_pairs_of_entries': kappa(pair_labels),
        'variable_class_per_entry': kappa(cls_pairs),
        'status_per_entry_and_model': kappa(status_pairs_entry),
        'status_per_paired_source_and_model': kappa(status_pairs_source),
        'paired_source_fields_agreement': {f: {'agree': a, 'n': n} for f, (a, n) in field_counts.items()},
        'disagreements': {k: len(out[k]) for k in ('partition', 'table_a', 'table_b', 'entry_model')},
        'unpaired_groups_same_entries_same_number': len(unpaired_groups),
    }
    return {'stats': stats, **out}


# ------------------------------------------------------------------------------------------------------------ output

HEAD = Font(bold=True)
FILL = PatternFill('solid', fgColor='FFF7D6')


def write_sheet(wb, title, header, rows, widths):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = HEAD
    for r in rows:
        ws.append([fmt(x) if isinstance(x, (list, tuple, set)) else x for x in r])
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical='top')
        for c in row[-2:]:
            c.fill = FILL
    ws.freeze_panes = 'B2'
    return ws


def write_outputs(res, c1, c2, outdir: Path, master_path):
    outdir.mkdir(parents=True, exist_ok=True)
    rows_p, rows_a, rows_b, rows_e, rows_t = [], [], [], [], []
    n = 0

    def nid(prefix):
        nonlocal n
        n += 1
        return f'{prefix}{n:03d}'

    for d in res['partition']:
        if d['kind'] == 'source_of_first_without_counterpart':
            rows_p.append([nid('P'), '第一位编码的来源在第二位编码中没有覆盖相同条目的来源', d['first_key'], ';'.join(d['entries']),
                           ';'.join(f'{k}×{v}' for k, v in d['second_keys_on_these_entries'].items()), '', ''])
        elif d['kind'] == 'source_of_second_without_counterpart':
            rows_p.append([nid('P'), '第二位编码的来源在第一位编码中没有覆盖相同条目的来源', d['second_key'], ';'.join(d['entries']),
                           ';'.join(f'{k}×{v}' for k, v in d['first_keys_on_these_entries'].items()), '', ''])
        elif d['kind'] == 'same_entries_different_number_of_sources':
            rows_p.append([nid('P'), '覆盖相同条目，但来源个数不同（或同为多个来源，无法一一配对）', ';'.join(d['first']),
                           ';'.join(d['entries']), ';'.join(d['second']), '', ''])
        else:
            rows_p.append([nid('P'), '一方留空来源键', d['entry'], d['entry'], f"第一位：{d['first'] or '空'}；第二位：{d['second'] or '空'}", '', ''])
    n = 0
    for d in res['table_a']:
        rows_a.append([nid('A'), d['entry'], d['field'], d['first'], d['second'], d['first_note'], d['second_note'], '', ''])
    n = 0
    for d in res['table_b']:
        rows_b.append([nid('B'), f"{d['first_key']} ↔ {d['second_key']}", ';'.join(d['entries']), d['model'], d['field'],
                       d['first'], d['second'], d['first_evidence'], d['second_evidence'], '', ''])
    n = 0
    for d in res['entry_model']:
        rows_e.append([nid('E'), d['entry'], d['model'], d['field'], d['first_keys'], d['second_keys'], d['first'], d['second'], '', ''])
    n = 0
    for d in res['free_text']:
        rows_t.append([nid('T'), d['object'], ';'.join(d['entries'])]
                      + [x for f in ('提供方', '测量变量', '采集网络') for x in (d[f]['first'], d[f]['second'])] + ['', ''])
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '说明'
    s = res['stats']
    lines = [
        '普遍性研究第一轮（数据集级）：两位编码的比对结果',
        f"第一位编码：{Path(c1['path']).name}（SHA-256 {c1['sha256']}）",
        f"第二位编码：{Path(c2['path']).name}（SHA-256 {c2['sha256']}）",
        f"空白编码表：{Path(master_path).name}（SHA-256 {sha256(master_path)}）",
        '比对脚本：scripts/compare_prevalence_coding_v01.py；两份原表原样保留，未作任何改动。',
        '每一行是一处分歧。黄色的两列“处理结果”“依据”由作者填写（编码手册第 8 节：每一处分歧都逐条记录处理结果和依据）。',
        '来源划分：两位编码者的来源键名称不同，按“覆盖哪些条目”配对；覆盖条目完全相同的一对来源才在“表B来源×模型”中逐格比较。',
        '“条目×模型”只列来源没有一一配对的条目：按该条目全部来源的取值（集合）比较。',
        '“文字列对照”不算分歧，供作者判断提供方、测量变量、采集网络的写法是否有实质差别；实质不同的在“处理结果”里注明。',
        f"条目 {s['entries']}；来源：第一位 {s['sources_first']} 个，第二位 {s['sources_second']} 个；覆盖条目完全相同的来源对 {s['source_pairs_same_entries']} 个。",
        f"分歧：来源划分 {s['disagreements']['partition']}，表A字段 {s['disagreements']['table_a']}，表B来源×模型 {s['disagreements']['table_b']}，条目×模型 {s['disagreements']['entry_model']}。",
    ]
    for line in lines:
        ws.append([line])
    ws.column_dimensions['A'].width = 140
    write_sheet(wb, '来源划分', ['编号', '情形', '来源键', '覆盖的条目', '另一方在这些条目上的来源键（×条目数）', '处理结果', '依据'],
                rows_p, [8, 30, 26, 40, 40, 30, 30])
    write_sheet(wb, '表A字段', ['编号', '条目', '字段', '第一位编码', '第二位编码', '第一位的证据或备注', '第二位的证据或备注', '处理结果', '依据'],
                rows_a, [8, 8, 12, 22, 22, 40, 40, 30, 30])
    write_sheet(wb, '表B来源×模型', ['编号', '来源对（第一位 ↔ 第二位）', '条目', '模型', '字段', '第一位编码', '第二位编码',
                                   '第一位的证据', '第二位的证据', '处理结果', '依据'],
                rows_b, [8, 30, 26, 12, 12, 18, 18, 50, 50, 30, 30])
    write_sheet(wb, '条目×模型', ['编号', '条目', '模型', '字段', '第一位的来源键', '第二位的来源键', '第一位编码', '第二位编码', '处理结果', '依据'],
                rows_e, [8, 8, 12, 12, 26, 26, 18, 18, 30, 30])
    write_sheet(wb, '文字列对照', ['编号', '对象', '条目', '提供方（第一位）', '提供方（第二位）', '测量变量（第一位）', '测量变量（第二位）',
                                '采集网络（第一位）', '采集网络（第二位）', '实质不同？', '说明'],
                rows_t, [8, 30, 26, 30, 30, 24, 24, 30, 30, 12, 30])
    st = wb.create_sheet('统计')
    st.append(['量', '取值'])
    for k, v in s.items():
        st.append([k, json.dumps(v, ensure_ascii=False)])
    st.column_dimensions['A'].width = 48
    st.column_dimensions['B'].width = 100
    xlsx = outdir / '分歧清单_round1_v01.xlsx'
    wb.save(xlsx)
    record = {'first': {'file': Path(c1['path']).name, 'sha256': c1['sha256']},
              'second': {'file': Path(c2['path']).name, 'sha256': c2['sha256']},
              'blank': {'file': Path(master_path).name, 'sha256': sha256(master_path)},
              'script_sha256': sha256(__file__), **res}
    (outdir / 'COMPARE_round1_v01.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    return xlsx


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('check')
    a.add_argument('workbook')
    a.add_argument('--master', required=True)
    a.add_argument('--out', required=True)
    b = sub.add_parser('compare')
    b.add_argument('first')
    b.add_argument('second')
    b.add_argument('--master', required=True)
    b.add_argument('--outdir', required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'check':
        c = read_coding(args.workbook)
        probs = check(c, args.master)
        rec = {'file': Path(args.workbook).name, 'sha256': c['sha256'], 'blank_sha256': sha256(args.master),
               'script_sha256': sha256(__file__),
               'violations': sum(p['level'] == 'violation' for p in probs), 'notes': sum(p['level'] == 'note' for p in probs),
               'by_code': dict(Counter(p['code'] for p in probs)), 'problems': probs}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
        print(json.dumps({k: rec[k] for k in ('file', 'violations', 'notes', 'by_code')}, ensure_ascii=False))
        return 1 if rec['violations'] else 0
    c1, c2 = read_coding(args.first), read_coding(args.second)
    for c in (c1, c2):
        v = [p for p in check(c, args.master) if p['level'] == 'violation']
        if v:
            raise SystemExit(f"{Path(c['path']).name}: {len(v)} violations; run check and return the table to its coder first")
    res = compare(c1, c2)
    xlsx = write_outputs(res, c1, c2, Path(args.outdir), args.master)
    print(json.dumps(res['stats'], ensure_ascii=False, indent=1))
    print('written', xlsx.name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
