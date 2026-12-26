"""Tests of scripts/list_prevalence_coding_disagreements_round2_v01.py on fictitious records and workbooks."""
import gzip
import json
import sys
from pathlib import Path

import openpyxl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import list_prevalence_coding_disagreements_round2_v01 as L  # noqa: E402


def ident(site, var, iv='1h', stat='原值'):
    return ''.join(f'{len(x)}n{x}' for x in (site, var, iv, stat))


def records(ev, co):
    return dict(evaluation={c: dict(rows=len(s), positions=[1], series=s) for c, s in ev.items()},
                corpus=co, copies={}, distinct=[])


def pair():
    a = records(
        {'A1': [[0, 1, 'S1', ident('mt1', 'load')], [1, 1, 'S1', ident('mt2', 'load')]],
         'A2': [[0, 1, 'S2', ident('x', 'speed')]],
         'A3': [[0, 1, 'S3', ident('item1', 'sales')]],
         'A4': [[0, 1, 'S4', None], [1, 1, 'S5', None]]},
        {'K1': {'S1': [[0, 1, ident('mt1', 'load')], [1, 1, ident('mt2', 'load')]]},
         'K2': {'same_as': 'A2'},
         'K3': {'S3': [[0, 1, ident('item1', 'sales')]]},
         'K4': {'S4': [[0, 1, None]]}})
    b = records(
        {'A1': [[0, 1, 'S1', ident('mt1', 'loadkw')], [1, 1, 'S1', ident('mt2', 'loadkw')]],   # renamed on both sides
         'A2': [[0, 1, 'S2', None]],                                                         # unusable in b
         'A3': [[0, 1, 'S3', ident('item1', 'sales')]],
         'A4': [[0, 1, None, None], [1, 1, 'S5', None]]},                                     # membership differs
        {'K1': {'S1': [[0, 1, ident('mt1', 'loadkw')], [1, 1, ident('mt2', 'loadkw')]]},
         'K2': {'same_as': 'A2'},
         'K3': {'S3': [[0, 1, ident('item1validation', 'sales')]]},                          # suffix kept in b
         'K4': {'S4': [[0, 1, None]]}})
    return a, b


def test_readable():
    assert L.readable(ident('mt001', 'consumption', '15min')) == 'mt001 | consumption | 15min | 原值'
    assert L.readable(None) == '无可用编号'


def test_relations():
    a, b = pair()
    rel = L.relations(a, b)
    assert rel['S1']['evidence_differs'] == 0 and rel['S1']['with_same_corpus'] == [2, 2]       # renaming changes nothing
    assert rel['S2']['evidence_differs'] == 1 and rel['S2']['corpus_usable'] == [1, 0]          # same files, unusable in b
    assert rel['S3']['evidence_differs'] == 1 and rel['S3']['same_set_differs'] == 1            # corpus written differently
    assert rel['S4']['evaluation_membership_differs'] == 1 and rel['S4']['evidence_differs'] == 0
    assert rel['S5']['evidence_differs'] == 0


def test_evaluation_rows():
    a, b = pair()
    rows = L.evaluation_rows(a, b)
    assert rows[('A1', 'S1')]['identifier_differs'] == 2 and rows[('A1', 'S1')]['source_differs'] == 0
    assert rows[('A4', 'S4')]['source_differs'] == 1 and ('A4', 'S5') not in rows
    assert rows[('A2', 'S2')]['example'] == [1, 1, ['S2', ident('x', 'speed')], ['S2', None]]


def workbook(path, coder):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    head = ['行号', '来源键', '基准', '条目名'] + [f'灰{i}' for i in range(5, 15)] + list(L.FIELDS) + list(L.NOTES)
    rows = {'表C_评测条目': [('A1', 'S1'), ('A2', 'S2'), ('A3', 'S3'), ('A4', 'S4'), ('A4', 'S5')],
            '表D_语料条目': [('K1', 'S1'), ('K3', 'S3'), ('K4', 'S4')]}
    for sheet, keys in rows.items():
        ws = wb.create_sheet(sheet)
        ws.append(head)
        for code, src in keys:
            cells = dict(coder.get((code, src), {}))
            ws.append([code, src, 'GIFT-Eval', f'entry_{code}'] + [None] * 10 + [cells.get(f) for f in L.FIELDS + L.NOTES])
    wb.save(path)


def test_build(tmp_path):
    a, b = pair()
    pa, pb = tmp_path / 'a.json.gz', tmp_path / 'b.json'
    pa.write_bytes(gzip.compress(json.dumps(a).encode('utf-8')))
    pb.write_text(json.dumps(b), encoding='utf-8')
    workbook(tmp_path / 'a.xlsx', {('A1', 'S1'): {'变量（按顺序）': 'load'}, ('K1', 'S1'): {'变量（按顺序）': 'load'},
                                    ('A2', 'S2'): {'变量（按顺序）': 'speed'}, ('K3', 'S3'): {'编号处理': '去掉后缀 _validation'},
                                    ('A4', 'S4'): {'属于该来源的序列': '条目：第 1 行', '证据': 'e'}})
    workbook(tmp_path / 'b.xlsx', {('A1', 'S1'): {'变量（按顺序）': 'load_kW'}, ('K1', 'S1'): {'变量（按顺序）': 'load_kW'},
                                    ('A4', 'S4'): {'备注': 'n'}})
    stats, listed, rel = L.build(tmp_path / 'a.xlsx', pa, tmp_path / 'b.xlsx', pb, tmp_path / 'out')
    assert stats['evaluation_series'] == 6 and stats['source_differs'] == 1 and stats['identifier_differs'] == 3
    assert stats['evaluation_rows'] == 3 and stats['corpus_rows'] == 2 and stats['evidence_differs'] == 2
    got = {(r['entry'], r['source']): r for r in listed}
    assert got[('A1', 'S1')]['fields'] == ['变量（按顺序）'] and got[('A4', 'S4')]['kind'] == '归属'
    assert got[('K3', 'S3')]['fields'] == ['编号处理'] and ('A3', 'S3') not in got
    wb = openpyxl.load_workbook(tmp_path / 'out' / '分歧清单_round2_v01.xlsx')
    assert wb.sheetnames == ['说明', '评测条目', '语料条目', '按来源', '统计']
    ws = wb['评测条目']
    assert ws.cell(2, 1).value == 'E01' and ws.cell(2, 8).value == '变量（按顺序）：load' and ws.cell(2, 9).value == '变量（按顺序）：load_kW'
    with pytest.raises(SystemExit, match='Outputs exist'):
        L.build(tmp_path / 'a.xlsx', pa, tmp_path / 'b.xlsx', pb, tmp_path / 'out')
