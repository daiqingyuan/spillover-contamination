"""Tests of scripts/check_prevalence_coding_round2_v01.py on fictitious entries (no project data).
Run: python3 -m pytest -q -p no:cacheprovider scripts/test_check_prevalence_coding_round2_v01.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C

ROWS = [dict(item_id='bikes_HC-0101', city='Harbor', station='hc_01_aq'), dict(item_id='bikes_HC-0102', city='Harbor', station='hc_02_aq'),
        dict(item_id='bikes_HC-0007', city='Bay', station='by_07_aq')]


def test_membership_forms():
    assert C.parse_membership('') == (None, [])
    assert C.parse_membership('全部') == (dict(rows=None, vars=None), [])
    m, e = C.parse_membership('条目：{city} = Harbor 且 变量：1-2; temp')
    assert not e and m['rows'] == ('eq', 'city', ['Harbor']) and m['vars'] == ['1-2', 'temp']
    m, e = C.parse_membership('条目:第 1-2, 5 行')
    assert not e and m['rows'] == ('rows', [(1, 2), (5, 5)])
    m, e = C.parse_membership('条目：{item_id} 以 `bikes_` 开头')
    assert not e and m['rows'] == ('prefix', 'item_id', 'bikes_')
    assert C.parse_membership('条目：city Harbor')[1] and C.parse_membership('别的')[1]
    assert C.parse_membership('条目：第 3-1 行')[1]


def test_rows_and_variables():
    assert C.select_rows(('eq', 'city', ['Harbor']), ROWS) == ([0, 1], [])
    assert C.select_rows(('eq', 'city', ['Nowhere']), ROWS)[1]
    assert C.select_rows(('rows', [(2, 3)]), ROWS) == ([1, 2], [])
    assert C.select_rows(('rows', [(3, 4)]), ROWS)[1]
    assert C.select_rows(('eq', 'missing', ['x']), ROWS)[1]
    assert C.select_vars(['1-2', 'temp'], 3, ['load', 'price', 'temp']) == ([1, 2, 3], [])
    assert C.select_vars(['4'], 3, None)[1] and C.select_vars(['wind'], 3, ['load', 'price', 'temp'])[1]


def test_site_operations_identifier():
    parts, e = C.parse_site('{item_id}')
    ops, e2 = C.parse_ops('去掉前缀 bikes_；去掉前导零')
    assert not e and not e2
    missed = C.collections.Counter()
    assert C.apply_ops(C.apply_site(parts, ROWS[0], 1), ops, missed) == 'HC-0101'
    assert C.apply_ops('0042', [('zeros',)], missed) == '42' and C.apply_ops('A0042', [('zeros',)], missed) == 'A0042'
    assert C.apply_ops('x_1', [('prefix', 'bikes_')], missed) == 'x_1' and missed[('prefix', 'bikes_')] == 1
    assert C.apply_ops('hc_01_aq', [('suffix', '_aq'), ('replace', 'hc_', 'HC-')], missed) == 'HC-01'
    row, _ = C.parse_site('MT_{行号:03}')
    assert C.apply_site(row, {}, 7) == 'MT_007' and C.apply_site(C.parse_site('{行号}')[0], {}, 7) == '7'
    assert C.parse_site('{item_id')[1] and C.parse_ops('去掉 bikes_')[1]
    a = C.identifier('HC-0101', 'rentals', '1h', '原值')
    assert a == C.identifier('hc 0101', 'Rentals', '1h', '原值') and a != C.identifier('HC-0101', 'rentals', '1h', '汇总')
    assert C.identifier('', 'rentals', '1h', '原值') is None and C.identifier('HC', '-', '1h', '原值') is None
    assert C.identifier('HC', 'rentals', '1h', '') is None
    # the length prefix keeps different parts apart even when their concatenation agrees
    assert C.identifier('A1', 'B', '1h', '原值') != C.identifier('A', '1B', '1h', '原值')
    assert C.CL.normalise(a) == a


def test_variables():
    assert C.parse_variables('', 2, None) == (['', ''], None, [])
    assert C.parse_variables('列名', 2, ['a', 'b']) == (['a', 'b'], None, [])
    assert C.parse_variables('列名', 2, None)[2]
    assert C.parse_variables('{measurement}', 1, ['target']) == (None, 'measurement', [])
    assert C.parse_variables('rentals; -', 2, None) == (['rentals', '-'], None, [])
    assert C.parse_variables('rentals', 2, None)[2]


def test_compare(tmp_path):
    a = dict(evaluation={'A001': dict(rows=2, positions=[1], series=[[0, 1, 'S', 'x'], [1, 1, 'S', None]])},
             corpus={'K001': {'S': [[0, 1, 'x']]}, 'K002': dict(same_as=['A001'])},
             copies={'M|K001': dict(scope='全部', benchmark='', other_frequencies='', complete='TRUE', metadata=None)}, distinct=[])
    b = json.loads(json.dumps(a))
    b['evaluation']['A001']['series'][1][3] = 'y'
    b['corpus']['K001']['S'] = []
    b['copies']['M|K001']['complete'] = 'FALSE'
    b['distinct'] = [['S', 'p', 'q']]
    pa, pb, out = tmp_path / 'a.json', tmp_path / 'b.json', tmp_path / 'c.json'
    pa.write_text(json.dumps(a)), pb.write_text(json.dumps(b))
    res = C.compare(pa, pb, out)
    assert res['counts'] == dict(evaluation_rows=1, corpus_rows=1, copies=1, distinct=1)
    assert res['evaluation'][0]['identifier_differs'] == 1 and res['evaluation'][0]['source_differs'] == 0
    assert res['corpus'][0]['membership_differs'] == 1
