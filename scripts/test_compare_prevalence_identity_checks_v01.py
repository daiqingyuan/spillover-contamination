"""Tests of scripts/compare_prevalence_identity_checks_v01.py on fictitious pairs and sheets: agreement and outcomes,
disagreements listed, a changed identity column, a missing choice and a missing evidence refused."""
import json
import sys
from pathlib import Path

import openpyxl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_prevalence_identity_checks_v01 as C  # noqa: E402
import list_prevalence_identity_conflicts_v01 as L  # noqa: E402

PAIRS = [dict(source=f'SRC_{k}', evaluation_item=f'1n{k}4nload', corpus_item=f'1n{k + 1}4nload',
              evaluation=[dict(entry='A1', row=k, variable=1, data=['repo@abc/x', k, 'target'])],
              corpus=[dict(model='M', key=['M', 'K1', k, 1], data=['repo@def/y', k, '1'])], models=['M']) for k in range(3)]


def files(tmp_path, first, second, edit=None):
    lst = tmp_path / 'list.json'
    lst.write_text(json.dumps(dict(pairs=PAIRS)), encoding='utf-8')
    out = []
    for who, choices in (('first', first), ('second', second)):
        p = tmp_path / f'{who}.xlsx'
        L.workbook(PAIRS, p)
        wb = openpyxl.load_workbook(p)
        ws = wb['核对表']
        for i, c in enumerate(choices, 2):
            ws.cell(i, 11, c)
            ws.cell(i, 12, 'fictitious evidence' if c else None)
        if edit and who == edit[0]:
            ws.cell(edit[1], edit[2]).value = edit[3]
        wb.save(p)
        out.append(p)
    return lst, out[0], out[1]


def test_agreement_and_outcomes(tmp_path):
    lst, a, b = files(tmp_path, ['无法判断', '来源方确认是两个实体', '来源方记载的改号'], ['无法判断', '来源方确认是两个实体', '无法判断'])
    r = C.run(lst, a, b, tmp_path / 'out.json')
    assert r['agree'] == 2 and r['disagree'] == [3]
    assert r['outcomes'] == {'distinct entities (table F)': 1, 'identifiers unified (renumbering)': 0, 'conflict stays': 1}
    with pytest.raises(C.CheckError, match='exists'):
        C.run(lst, a, b, tmp_path / 'out.json')


@pytest.mark.parametrize('edit, message', [(('first', 2, 5, 'changed'), 'does not hold the pair'),
                                           (('second', 3, 11, None), 'no choice'), (('second', 4, 12, None), 'no evidence')])
def test_refusals(tmp_path, edit, message):
    lst, a, b = files(tmp_path, ['无法判断'] * 3, ['无法判断'] * 3, edit=edit)
    with pytest.raises(C.CheckError, match=message):
        C.run(lst, a, b, tmp_path / 'out.json')
