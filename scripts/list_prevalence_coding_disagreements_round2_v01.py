"""Disagreement list of the round-2 (series-level) coding of the prevalence study (第二轮补充说明 v2.1, section 11, item 2):
the comparison of the records of the two codings by scripts/check_prevalence_coding_round2_v01.py (compare), each row of
表C and 表D in which the records differ with the coding cells of both coders, and, per source, how the identifier evidence
between evaluation series and corpus series differs (an identifier written differently but consistently on both sides
changes no pair; an identifier usable on one side only, or written differently on the two sides, does).

list A.xlsx A_RECORDS B.xlsx B_RECORDS OUTDIR
    A: the first coding, B: the second coding (records as written by the check script, .json or .json.gz). Writes OUTDIR/
    COMPARE_round2_v01.json, RELATIONS_round2_v01.json and 分歧清单_round2_v01.xlsx (each created exclusively).
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C  # noqa: E402

SHEETS = {'表C_评测条目': 'evaluation', '表D_语料条目': 'corpus'}
FIELDS = ('属于该来源的序列', '站点编号写法', '编号处理', '变量（按顺序）', '统计方式')
NOTES = ('证据', '备注')
FIRST_CODER_COLUMN = 15
WRAP = Alignment(wrap_text=True, vertical='top')


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_records(p):
    raw = Path(p).read_bytes()
    return json.loads(gzip.decompress(raw) if str(p).endswith('.gz') else raw)


def readable(ident):
    """'5nmt00111nconsumption5n15min2n原值' -> 'mt001 | consumption | 15min | 原值'; None -> '无可用编号'."""
    if ident is None:
        return '无可用编号'
    parts, i = [], 0
    while i < len(ident):
        j = ident.index('n', i)
        k = int(ident[i:j])
        parts.append(ident[j + 1:j + 1 + k])
        i = j + 1 + k
    return ' | '.join(parts)


# ---------------------------------------------------------------- records

def sides(rec):
    """Per source: evaluation series {(entry, row, var): identifier} and corpus series likewise (a corpus entry holding the
    files of an evaluation entry carries that entry's series)."""
    ev, co = collections.defaultdict(dict), collections.defaultdict(dict)
    for code, e in rec['evaluation'].items():
        for row, var, src, ident in e['series']:
            if src:
                ev[src][(code, row, var)] = ident
    for code, c in rec['corpus'].items():
        if 'same_as' in c:
            target = c['same_as'] if isinstance(c['same_as'], str) else c['same_as'][0]
            for row, var, src, ident in rec['evaluation'][target]['series']:
                if src:
                    co[src][(code, row, var)] = ident
            continue
        for src, lst in c.items():
            for row, var, ident in lst:
                co[src][(code, row, var)] = ident
    return ev, co


def relations(a, b):
    """Per source, how the identifier evidence toward the corpus differs between codings a and b. An evaluation series
    counts in evidence_differs when, in at least one coding, it and some corpus series both have usable identifiers, and the
    two codings differ in its usability, in the set of corpus series with its identifier, or in the set of corpus series
    with a usable identifier."""
    eva, coa = sides(a)
    evb, cob = sides(b)
    out = {}
    for s in sorted(set(eva) | set(evb) | set(coa) | set(cob)):
        ea, eb, ca, cb = eva.get(s, {}), evb.get(s, {}), coa.get(s, {}), cob.get(s, {})
        inv = []
        for c in (ca, cb):
            d = collections.defaultdict(set)
            for k, i in c.items():
                if i:
                    d[i].add(k)
            inv.append(d)
        usa, usb = {k for k, i in ca.items() if i}, {k for k, i in cb.items() if i}
        r = dict(evaluation=[len(ea), len(eb)], evaluation_usable=[sum(map(bool, ea.values())), sum(map(bool, eb.values()))],
                 corpus=[len(ca), len(cb)], corpus_usable=[len(usa), len(usb)],
                 evaluation_membership_differs=len(set(ea) ^ set(eb)), corpus_membership_differs=len(set(ca) ^ set(cb)),
                 corpus_usable_differs=len(usa ^ usb), with_same_corpus=[0, 0], same_set_differs=0, evidence_differs=0)
        for k in set(ea) & set(eb):
            ia, ib = ea[k], eb[k]
            sa = inv[0].get(ia, set()) if ia else set()
            sb = inv[1].get(ib, set()) if ib else set()
            r['with_same_corpus'][0] += bool(sa)
            r['with_same_corpus'][1] += bool(sb)
            r['same_set_differs'] += sa != sb
            if (ia and usa) or (ib and usb):
                if (bool(ia), sa, usa if ia else None) != (bool(ib), sb, usb if ib else None):
                    r['evidence_differs'] += 1
        out[s] = r
    return out


def evaluation_rows(a, b):
    """Per (evaluation entry, source): series whose source differs, series whose identifier differs (same source), and the
    first such series (row and variable as in the records, both codings' values). A series whose source differs is counted
    under the source of the first coding, or of the second when the first has none."""
    out = {}
    for code in sorted(set(a['evaluation']) | set(b['evaluation'])):
        sa = {(r[0], r[1]): (r[2], r[3]) for r in a['evaluation'].get(code, dict(series=[]))['series']}
        sb = {(r[0], r[1]): (r[2], r[3]) for r in b['evaluation'].get(code, dict(series=[]))['series']}
        for k in sorted(set(sa) | set(sb)):
            va, vb = sa.get(k, (None, None)), sb.get(k, (None, None))
            if va == vb:
                continue
            src = va[0] or vb[0]
            d = out.setdefault((code, src), dict(source_differs=0, identifier_differs=0, example=None))
            d['source_differs' if va[0] != vb[0] else 'identifier_differs'] += 1
            if d['example'] is None:
                d['example'] = [k[0] + 1, k[1], list(va), list(vb)]
    return out


# ---------------------------------------------------------------- workbooks

def coding_rows(path):
    """{(sheet, entry code, source key): dict(row, grey, cells)} of 表C and 表D."""
    wb = openpyxl.load_workbook(path, read_only=True)
    out = {}
    for sheet in SHEETS:
        ws = wb[sheet]
        rows = list(ws.iter_rows(values_only=True))
        head = [str(h).strip() if h is not None else '' for h in rows[0]]
        for n, r in enumerate(rows[1:], start=2):
            if not r or r[0] in (None, ''):
                continue
            cells = {h: (None if v in (None, '') else str(v).strip()) for h, v in zip(head, r)}
            out[(sheet, str(r[0]).strip(), str(r[1]).strip())] = dict(row=n, grey=[r[2], r[3]], cells=cells)
    return out


def _fields(ca, cb):
    diff = [f for f in FIELDS if ca.get(f) != cb.get(f)]
    show = lambda c: '\n'.join(f'{f}：{c.get(f) or "留空"}' for f in diff)
    return diff, show(ca), show(cb)


def build(a_xlsx, a_records, b_xlsx, b_records, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    targets = [outdir / n for n in ('COMPARE_round2_v01.json', 'RELATIONS_round2_v01.json', '分歧清单_round2_v01.xlsx')]
    require(not any(t.exists() for t in targets), 'Outputs exist: ' + ', '.join(str(t) for t in targets if t.exists()))
    a, b = load_records(a_records), load_records(b_records)
    with tempfile.TemporaryDirectory() as tmp:
        pa, pb, po = Path(tmp) / 'a.json', Path(tmp) / 'b.json', Path(tmp) / 'out.json'
        pa.write_text(json.dumps(a, ensure_ascii=False), encoding='utf-8')
        pb.write_text(json.dumps(b, ensure_ascii=False), encoding='utf-8')
        cmp_ = C.compare(pa, pb, po)
        compare_text = po.read_text(encoding='utf-8')
    rel = relations(a, b)
    ev_rows = evaluation_rows(a, b)
    wa, wb_ = coding_rows(a_xlsx), coding_rows(b_xlsx)
    require(set(wa) == set(wb_), 'The two workbooks do not have the same rows')

    lines = {'evaluation': [], 'corpus': []}
    for (code, src), d in sorted(ev_rows.items()):
        key = ('表C_评测条目', code, src)
        require(key in wa, f'No row of 表C for {code} {src}')
        lines['evaluation'].append((key, d['source_differs'], d['identifier_differs'], d['example']))
    for r in cmp_['corpus']:
        key = ('表D_语料条目', r['entry'], r.get('source'))
        require(key in wa, f'No row of 表D for {r["entry"]} {r.get("source")}')
        ex = r['examples'][0] if r.get('examples') else None
        lines['corpus'].append((key, r.get('membership_differs', 0), r.get('identifier_differs', 0),
                                None if ex is None else [ex[0], ex[1], ex[2], ex[3]]))

    book = openpyxl.Workbook()
    ws = book.active
    ws.title = '说明'
    info = [
        '普遍性研究第二轮（序列级）：两位编码的分歧清单',
        f'第一位编码：{Path(a_xlsx).name}（SHA-256 {sha(a_xlsx)}）；记录 {Path(a_records).name}（SHA-256 {sha(a_records)}）',
        f'第二位编码：{Path(b_xlsx).name}（SHA-256 {sha(b_xlsx)}）；记录 {Path(b_records).name}（SHA-256 {sha(b_records)}）',
        '比较：scripts/check_prevalence_coding_round2_v01.py compare（第二轮补充说明 v2.1 第 11 节第 2 条：编号不同、归属不同、覆盖记录不同都是分歧），结果 COMPARE_round2_v01.json。',
        '“评测条目”“语料条目”：记录有分歧的每一行（表C、表D 的一行），只列两位写法不同的编码列；证据、备注两列原样照录。例子是这一行第一条有分歧的序列（行、变量从 1 数起）。',
        '“按来源”：每个来源中评测序列与语料序列之间按编号得到的证据（RELATIONS_round2_v01.json）。编号写法不同、但评测和语料两边写法一致时，任何一对序列的结论都不变；一边有可用编号、另一边没有，或两边写法不一致时，按编号认定的结论会变。',
        '“处理结果”“依据”两列留空，由分歧处理填写；两份原始编码表不改动。',
    ]
    for i, t in enumerate(info, start=1):
        ws.cell(i, 1, t).alignment = WRAP
    ws.column_dimensions['A'].width = 160

    head = ['编号', '条目', '来源键', '基准或语料仓库', '条目名', '分歧', '不同的序列数', '第一位编码', '第二位编码',
            '例子（行，变量：第一位 → 第二位）', '第一位的证据', '第一位的备注', '第二位的证据', '第二位的备注', '处理结果', '依据']
    widths = [7, 8, 18, 22, 26, 10, 10, 34, 34, 46, 46, 30, 46, 30, 30, 50]
    listed = []
    for kind, title, prefix in (('evaluation', '评测条目', 'E'), ('corpus', '语料条目', 'K')):
        sh = book.create_sheet(title)
        sh.append(head)
        for c in sh[1]:
            c.font = Font(bold=True)
        for n, (key, n_src, n_id, ex) in enumerate(lines[kind], start=1):
            ra, rb = wa[key], wb_[key]
            diff, ta, tb = _fields(ra['cells'], rb['cells'])
            kinds = '；'.join(k for k, v in (('归属', n_src), ('编号', n_id)) if v)
            if ex is None:
                exs = ''
            elif kind == 'evaluation':
                exs = (f'第 {ex[0]} 行，变量 {ex[1]}：{ex[2][0] or "不属于任何来源"}，{readable(ex[2][1])} → '
                       f'{ex[3][0] or "不属于任何来源"}，{readable(ex[3][1])}')
            else:
                exs = f'第 {ex[0]} 行，变量 {ex[1]}：{readable(ex[2])} → {readable(ex[3])}'
            row = [f'{prefix}{n:02d}', key[1], key[2], ra['grey'][0], ra['grey'][1], kinds, n_src + n_id, ta, tb, exs,
                   ra['cells'].get('证据'), ra['cells'].get('备注'), rb['cells'].get('证据'), rb['cells'].get('备注'), None, None]
            sh.append(row)
            listed.append(dict(id=row[0], sheet=key[0], entry=key[1], source=key[2], table_row=ra['row'], kind=kinds,
                               series=n_src + n_id, fields=diff))
        for i, w in enumerate(widths, start=1):
            sh.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
        for r in sh.iter_rows(min_row=2):
            for c in r:
                c.alignment = WRAP
        sh.freeze_panes = 'B2'

    sh = book.create_sheet('按来源')
    sh.append(['来源键', '评测序列（第一位 / 第二位）', '有可用编号的评测序列', '语料序列', '有可用编号的语料序列',
               '按编号找到相同语料序列的评测序列', '归属不同的评测序列', '归属不同的语料序列', '可用编号不同的语料序列',
               '按编号对语料的证据不同的评测序列'])
    for c in sh[1]:
        c.font = Font(bold=True)
    pair = lambda x: f'{x[0]:,} / {x[1]:,}'
    for s, r in rel.items():
        if not any(r[k] for k in ('evaluation_membership_differs', 'corpus_membership_differs', 'corpus_usable_differs',
                                  'same_set_differs', 'evidence_differs')) and r['evaluation_usable'][0] == r['evaluation_usable'][1]:
            continue
        sh.append([s, pair(r['evaluation']), pair(r['evaluation_usable']), pair(r['corpus']), pair(r['corpus_usable']),
                   pair(r['with_same_corpus']), r['evaluation_membership_differs'], r['corpus_membership_differs'],
                   r['corpus_usable_differs'], r['evidence_differs']])
    for i, w in enumerate([22, 20, 20, 16, 18, 22, 14, 14, 16, 20], start=1):
        sh.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w

    n_eval = sum(len(e['series']) for e in a['evaluation'].values())
    n_src = sum(r['source_differs'] for r in cmp_['evaluation'])
    n_id = sum(r['identifier_differs'] for r in cmp_['evaluation'])
    stats = dict(evaluation_series=n_eval, source_differs=n_src, identifier_differs=n_id,
                 identical=n_eval - n_src - n_id, evaluation_rows=len(lines['evaluation']), corpus_rows=len(lines['corpus']),
                 corpus_identifier_differs=sum(r.get('identifier_differs', 0) for r in cmp_['corpus']),
                 corpus_membership_differs=sum(r.get('membership_differs', 0) for r in cmp_['corpus']),
                 copies_differ=len(cmp_['copies']), distinct_differ=cmp_['counts']['distinct'],
                 evidence_differs=sum(r['evidence_differs'] for r in rel.values()),
                 evaluation_membership_differs=sum(r['evaluation_membership_differs'] for r in rel.values()))
    sh = book.create_sheet('统计')
    sh.append(['量', '取值'])
    for k, v in stats.items():
        sh.append([k, v])
    sh.column_dimensions['A'].width = 34

    with open(targets[0], 'x', encoding='utf-8') as f:
        f.write(compare_text)
    with open(targets[1], 'x', encoding='utf-8') as f:
        f.write(json.dumps(dict(by_source=rel, rows=listed, stats=stats), ensure_ascii=False, indent=1) + '\n')
    book.save(targets[2])
    return stats, listed, rel


if __name__ == '__main__':
    args = sys.argv[1:]
    require(len(args) == 6 and args[0] == 'list', 'Usage: list A.xlsx A_RECORDS B.xlsx B_RECORDS OUTDIR')
    stats, listed, rel = build(*args[1:])
    print(json.dumps(stats, ensure_ascii=False, indent=1))
