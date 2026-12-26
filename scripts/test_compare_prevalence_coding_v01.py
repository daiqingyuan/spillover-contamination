"""Tests of scripts/compare_prevalence_coding_v01.py on fictitious codings built from the blank workbook v1.1.

Run: PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider scripts/test_compare_prevalence_coding_v01.py
"""
import hashlib
import importlib.util
import re
import shutil
from pathlib import Path

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / 'evidence/prevalence_v01/coding_v01/material_v1.1/编码表_v1.1.xlsx'
spec = importlib.util.spec_from_file_location('cmp', ROOT / 'scripts/compare_prevalence_coding_v01.py')
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)


def fictitious(path, rename=lambda k: k, tweak=None):
    """A fictitious coding: one source per first word of the entry name; statuses from a fixed rule."""
    wb = openpyxl.load_workbook(MASTER)
    wa, wbb = wb[cmp.SHEET_A], wb[cmp.SHEET_B]
    keys = []
    for r in range(2, wa.max_row + 1):
        name = str(wa.cell(r, 3).value)
        base = re.sub(r'[^A-Za-z0-9]', '', re.split(r'[/_]', name)[0]).upper() or 'X'
        k = rename('K_' + base)
        wa.cell(r, 7).value = k
        wa.cell(r, 8).value = f'provider of {base}'
        wa.cell(r, 9).value = 'quantity'
        wa.cell(r, 10).value = 'network'
        wa.cell(r, 11).value = '10.1234/ABC' if base == 'SOLAR' else None
        wa.cell(r, 13).value = 'extensive' if int(hashlib.md5(base.encode()).hexdigest(), 16) % 2 else 'other'
        wa.cell(r, 14).value = 'D17 table'
        if k not in keys:
            keys.append(k)
    for i, k in enumerate(keys):
        r = 2 + i
        wbb.cell(r, 1).value = k
        wbb.cell(r, 2).value = 'desc'
        for mi, m in enumerate(cmp.MODELS):
            c0 = 3 + 7 * mi
            h = int(hashlib.md5((k.replace('_X', '') + m).encode()).hexdigest(), 16) % 3
            st = cmp.STATUS[h]
            vals = {'present': [st, 'documented', None, True, False, 'K001;K002', 'ev'],
                    'absent': [st, 'documented', None, False, False, None, 'ev'],
                    'undetermined': [st, None, None, False, False, None, 'ev']}[st]
            for t, v in enumerate(vals):
                wbb.cell(r, c0 + t).value = v
    if tweak:
        tweak(wb)
    wb.save(path)
    return path


def run_compare(tmp_path, second_tweak=None, rename=lambda k: k, first_tweak=None):
    f = fictitious(tmp_path / 'first.xlsx', tweak=first_tweak)
    s = fictitious(tmp_path / 'second.xlsx', rename=rename, tweak=second_tweak)
    c1, c2 = cmp.read_coding(f), cmp.read_coding(s)
    assert not [p for p in cmp.check(c1, MASTER) if p['level'] == 'violation']
    return cmp.compare(c1, c2), c1, c2


def find_row(wb, sheet, col, value):
    ws = wb[sheet]
    for r in range(2, ws.max_row + 1):
        if ws.cell(r, col).value == value:
            return r
    raise KeyError(value)


def test_identical_codings_have_no_disagreement(tmp_path):
    res, _, _ = run_compare(tmp_path)
    assert res['stats']['disagreements'] == {'partition': 0, 'table_a': 0, 'table_b': 0, 'entry_model': 0}
    assert res['stats']['status_per_entry_and_model']['agreement'] == 1.0
    assert res['stats']['partition_pairs_of_entries']['agreement'] == 1.0


def test_key_names_do_not_matter(tmp_path):
    res, c1, c2 = run_compare(tmp_path, rename=lambda k: k + '_X')
    assert res['stats']['disagreements'] == {'partition': 0, 'table_a': 0, 'table_b': 0, 'entry_model': 0}
    assert res['stats']['source_pairs_same_entries'] == len(c1['B'])


def test_split_source_is_a_partition_disagreement(tmp_path):
    def split(wb):
        wa = wb[cmp.SHEET_A]
        wbb = wb[cmp.SHEET_B]
        src = find_row(wb, cmp.SHEET_B, 1, 'K_M4')
        rows = [r for r in range(2, wa.max_row + 1) if wa.cell(r, 7).value == 'K_M4']
        last = max(r for r in range(2, wbb.max_row + 1) if wbb.cell(r, 1).value)
        for i, r in enumerate(rows[1:], 1):
            nk = f'K_M4PART{i}'
            wa.cell(r, 7).value = nk
            for c in range(1, 32):
                wbb.cell(last + i, c).value = wbb.cell(src, c).value
            wbb.cell(last + i, 1).value = nk
    res, c1, _ = run_compare(tmp_path, second_tweak=split)
    kinds = [d['kind'] for d in res['partition']]
    assert 'source_of_first_without_counterpart' in kinds
    assert kinds.count('source_of_second_without_counterpart') >= 2
    assert res['stats']['partition_pairs_of_entries']['agreement'] < 1.0
    assert res['stats']['disagreements']['entry_model'] == 0      # the split copies the statuses
    assert res['stats']['disagreements']['table_b'] == 0


def test_status_change_is_found(tmp_path):
    def change(wb):
        r = find_row(wb, cmp.SHEET_B, 1, 'K_SOLAR')
        st = wb[cmp.SHEET_B].cell(r, 3).value
        new = 'undetermined' if st != 'undetermined' else 'absent'
        for t, v in enumerate([new, None, None, False, False, None, 'ev2']):
            wb[cmp.SHEET_B].cell(r, 3 + t).value = v
    res, _, _ = run_compare(tmp_path, second_tweak=change)
    fields = {(d['first_key'], d['model'], d['field']) for d in res['table_b']}
    assert ('K_SOLAR', 'Chronos-2', '状态') in fields
    assert all(d['first_key'] == 'K_SOLAR' and d['model'] == 'Chronos-2' for d in res['table_b'])
    assert res['stats']['status_per_entry_and_model']['agreement'] < 1.0


def test_identifier_format_and_entry_order_are_normalised(tmp_path):
    def fmt(wb):
        wa = wb[cmp.SHEET_A]
        for r in range(2, wa.max_row + 1):
            if wa.cell(r, 11).value:
                wa.cell(r, 11).value = ' 10.1234 / abc '
        wbb = wb[cmp.SHEET_B]
        for r in range(2, wbb.max_row + 1):
            for mi in range(4):
                c = 3 + 7 * mi + 5
                if wbb.cell(r, c).value == 'K001;K002':
                    wbb.cell(r, c).value = 'K002; K001'
    res, _, _ = run_compare(tmp_path, second_tweak=fmt)
    assert res['stats']['disagreements'] == {'partition': 0, 'table_a': 0, 'table_b': 0, 'entry_model': 0}


def test_variable_class_and_identifier_differences(tmp_path):
    def chg(wb):
        wa = wb[cmp.SHEET_A]
        wa.cell(2, 13).value = None
        wa.cell(3, 12).value = 'v2'
    res, _, _ = run_compare(tmp_path, second_tweak=chg)
    got = {(d['entry'], d['field']) for d in res['table_a']}
    assert got == {('A001', '变量类别'), ('A002', '版本规范编号')}


def test_two_sources_versus_one(tmp_path):
    def two(wb):
        wa, wbb = wb[cmp.SHEET_A], wb[cmp.SHEET_B]
        r = find_row(wb, cmp.SHEET_B, 1, 'K_RESTAURANT')
        rows = [x for x in range(2, wa.max_row + 1) if wa.cell(x, 7).value == 'K_RESTAURANT']
        for x in rows:
            wa.cell(x, 7).value = 'K_RESTAURANT;K_RESTAURANT2'
        last = max(x for x in range(2, wbb.max_row + 1) if wbb.cell(x, 1).value)
        for c in range(1, 32):
            wbb.cell(last + 1, c).value = wbb.cell(r, c).value
        wbb.cell(last + 1, 1).value = 'K_RESTAURANT2'
    res, _, _ = run_compare(tmp_path, first_tweak=two)
    kinds = [d['kind'] for d in res['partition']]
    assert kinds == ['same_entries_different_number_of_sources']
    assert res['stats']['disagreements']['entry_model'] == 0


def test_blank_key_reported(tmp_path):
    def blank(wb):
        wb[cmp.SHEET_A].cell(5, 7).value = None
    f = fictitious(tmp_path / 'first.xlsx')
    s = fictitious(tmp_path / 'second.xlsx', tweak=blank)
    c2 = cmp.read_coding(s)
    probs = cmp.check(c2, MASTER)
    assert any(p['code'] == 'key_blank' for p in probs)
    res = cmp.compare(cmp.read_coding(f), c2)
    assert any(d['kind'] == 'key_blank_in_one_coding' and d['entry'] == 'A004' for d in res['partition'])


def test_violations_block_the_comparison(tmp_path):
    def bad(wb):
        wbb = wb[cmp.SHEET_B]
        for r in range(2, wbb.max_row + 1):
            if wbb.cell(r, 3).value == 'absent':
                wbb.cell(r, 6).value = True
                break
        wb[cmp.SHEET_A].cell(2, 3).value = 'renamed'
    f = fictitious(tmp_path / 'first.xlsx')
    s = fictitious(tmp_path / 'second.xlsx', tweak=bad)
    codes = {p['code'] for p in cmp.check(cmp.read_coding(s), MASTER) if p['level'] == 'violation'}
    assert {'R1_list_requires_present', 'given_columns_changed'} <= codes
    with pytest.raises(SystemExit):
        cmp.main(['compare', str(f), str(s), '--master', str(MASTER), '--outdir', str(tmp_path / 'out')])
    assert cmp.main(['check', str(s), '--master', str(MASTER), '--out', str(tmp_path / 'c.json')]) == 1
    assert cmp.main(['check', str(f), '--master', str(MASTER), '--out', str(tmp_path / 'c1.json')]) == 0


def test_other_rule_violations(tmp_path):
    def bad(wb):
        wbb = wb[cmp.SHEET_B]
        done = set()
        for r in range(2, wbb.max_row + 1):
            st = wbb.cell(r, 3).value
            if st == 'present' and 'R2' not in done:
                wbb.cell(r, 6).value, wbb.cell(r, 7).value, wbb.cell(r, 8).value = False, True, 'K001'
                done.add('R2')
            elif st == 'absent' and 'R3' not in done:
                wbb.cell(r, 8).value = 'K003'
                done.add('R3')
            elif st == 'undetermined' and 'R5' not in done:
                wbb.cell(r, 4).value = 'guess'
                done.add('R5')
        wbb.cell(2, 10).value = 'maybe'
        wbb.cell(3, 8).value = 'K999'
    s = fictitious(tmp_path / 'second.xlsx', tweak=bad)
    codes = {p['code'] for p in cmp.check(cmp.read_coding(s), MASTER)}
    assert {'R2_complete_requires_list_and_entries', 'R3_no_entries_when_absent_or_undetermined', 'R5_basis_value',
            'R5_status_value', 'entry_unknown'} <= codes


def test_keys_equal_after_normalisation_and_key_sets(tmp_path):
    def bad(wb):
        wa, wbb = wb[cmp.SHEET_A], wb[cmp.SHEET_B]
        r = find_row(wb, cmp.SHEET_B, 1, 'K_HOSPITAL')
        last = max(x for x in range(2, wbb.max_row + 1) if wbb.cell(x, 1).value)
        for c in range(1, 32):
            wbb.cell(last + 1, c).value = wbb.cell(r, c).value
        wbb.cell(last + 1, 1).value = 'k_hospital'
        wbb.cell(last + 2, 1).value = 'K_UNUSED'
        wbb.cell(last + 2, 3).value = 'absent'
        wa.cell(2, 7).value = 'K-BAD'
    s = fictitious(tmp_path / 'second.xlsx', tweak=bad)
    codes = {p['code'] for p in cmp.check(cmp.read_coding(s), MASTER)}
    assert {'R4_keys_equal_after_normalisation', 'key_not_in_A', 'key_not_in_B', 'key_format'} <= codes


def test_string_booleans_are_accepted(tmp_path):
    def strings(wb):
        wbb = wb[cmp.SHEET_B]
        for r in range(2, wbb.max_row + 1):
            for mi in range(4):
                for t in (3, 4):
                    c = wbb.cell(r, 3 + 7 * mi + t)
                    if isinstance(c.value, bool):
                        c.value = 'TRUE' if c.value else 'false'
    res, _, _ = run_compare(tmp_path, second_tweak=strings)
    assert res['stats']['disagreements'] == {'partition': 0, 'table_a': 0, 'table_b': 0, 'entry_model': 0}


def test_kappa_known_values():
    assert cmp.kappa([('a', 'a'), ('b', 'b')])['kappa'] == 1.0
    k = cmp.kappa([('a', 'a')] * 20 + [('a', 'b')] * 5 + [('b', 'a')] * 10 + [('b', 'b')] * 15)
    assert k['agreement'] == 0.7 and k['kappa'] == 0.4
    assert cmp.kappa([])['kappa'] is None


def test_outputs_written_and_inputs_untouched(tmp_path):
    f = fictitious(tmp_path / 'first.xlsx')
    s = fictitious(tmp_path / 'second.xlsx', rename=lambda k: k + '_X')
    before = (hashlib.sha256(f.read_bytes()).hexdigest(), hashlib.sha256(s.read_bytes()).hexdigest())
    assert cmp.main(['compare', str(f), str(s), '--master', str(MASTER), '--outdir', str(tmp_path / 'out')]) == 0
    after = (hashlib.sha256(f.read_bytes()).hexdigest(), hashlib.sha256(s.read_bytes()).hexdigest())
    assert before == after
    wb = openpyxl.load_workbook(tmp_path / 'out/分歧清单_round1_v01.xlsx')
    assert wb.sheetnames == ['说明', '来源划分', '表A字段', '表B来源×模型', '条目×模型', '文字列对照', '统计']
    assert (tmp_path / 'out/COMPARE_round1_v01.json').exists()


def test_two_sources_each_on_the_same_entries_is_not_a_disagreement(tmp_path):
    def two(wb):
        wa, wbb = wb[cmp.SHEET_A], wb[cmp.SHEET_B]
        r = find_row(wb, cmp.SHEET_B, 1, 'K_RESTAURANT')
        for x in range(2, wa.max_row + 1):
            if wa.cell(x, 7).value == 'K_RESTAURANT':
                wa.cell(x, 7).value = 'K_RESTAURANT;K_RESTAURANT2'
        last = max(x for x in range(2, wbb.max_row + 1) if wbb.cell(x, 1).value)
        for c in range(1, 32):
            wbb.cell(last + 1, c).value = wbb.cell(r, c).value
        wbb.cell(last + 1, 1).value = 'K_RESTAURANT2'
    res, _, _ = run_compare(tmp_path, first_tweak=two, second_tweak=two)
    assert res['stats']['disagreements'] == {'partition': 0, 'table_a': 0, 'table_b': 0, 'entry_model': 0}
    assert res['stats']['unpaired_groups_same_entries_same_number'] == 1
