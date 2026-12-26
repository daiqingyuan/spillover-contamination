"""Tests of scripts/compare_prevalence_amendment_b_records_v01.py on fictitious records: equal, rounding of r, different
fields counted by name, refusals."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_prevalence_amendment_b_records_v01 as C  # noqa: E402


def rec(k, cat='S', sens='S', r=0.5):
    return dict(key=f'M|E|{k}|1', main=dict(category=cat), sensitivity=dict(category=sens), similarity=dict(kind='daily', r=r))


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def test_counts(tmp_path):
    for s in C.SOURCES:
        old = [rec(0), rec(1), rec(2), rec(3)]
        new = [rec(0), rec(1, r=0.5 + 1e-15), rec(2, sens='I'), rec(3, cat='N', r=0.7), rec(4)]
        write(tmp_path / 'amendment_a_records' / f'{s}.jsonl', old)
        write(tmp_path / 'sources' / f'{s}.jsonl', new)
        (tmp_path / 'sources' / f'{s}.done').write_text('{}', encoding='utf-8')
    res = C.run(tmp_path, tmp_path / 'out.json')['sources']['M4_COMP']
    assert (res['amendment_a'], res['amendment_b'], res['compared'], res['equal'], res['equal_but_r_rounding'], res['different']) == (
        4, 5, 4, 1, 1, 2)
    assert res['fields_differing'] == {'main.category': 1, 'sensitivity.category': 1, 'similarity.r': 1}
    with pytest.raises(C.CompareError, match='exists'):
        C.run(tmp_path, tmp_path / 'out.json')


def test_refuses_a_record_of_a_without_b(tmp_path):
    for s in C.SOURCES:
        write(tmp_path / 'amendment_a_records' / f'{s}.jsonl', [rec(0), rec(9)])
        write(tmp_path / 'sources' / f'{s}.jsonl', [rec(0)])
        (tmp_path / 'sources' / f'{s}.done').write_text('{}', encoding='utf-8')
    with pytest.raises(C.CompareError, match='without a record of amendment B'):
        C.run(tmp_path, tmp_path / 'out.json')
