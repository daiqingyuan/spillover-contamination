"""Tests of scripts/list_prevalence_identity_conflicts_v01.py on fictitious records, evaluation series and copies."""
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import list_prevalence_identity_conflicts_v01 as L  # noqa: E402


def rec(model, row, conflicts, category='T'):
    return dict(key=f'{model}|A9|{row}|1', model=model, entry='A9', benchmark='fev-bench', row=row, variable=1, tasks=[0],
                freq='1h', main=dict(category=category, conflicts=conflicts), sensitivity=dict(category=category, conflicts=conflicts),
                similarity=None, verified=None)


EVS = [dict(entry='A9', row=r, variable=1, name='target', series=dict(item=f'Zone {r}', data=('repo@1/x', r, 'target')))
       for r in (1, 2)]
COPIES = {m: [dict(item='Zone 7', key=(m, 'K1', 7, 1), data=('repo@2/y', 7, '1')),
              dict(item='Zone 8', key=(m, 'K1', 8, 1), data=('repo@2/y', 8, '1'))] for m in ('Moirai-2', 'TiRex')}


def test_conflict_records_reads_identity_fields_only(tmp_path):
    p = tmp_path / 'S.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in (rec('Moirai-2', 1, ['zone7']), rec('Moirai-2', 2, []),
                                                       rec('TiRex', 1, ['zone7']))), encoding='utf-8')
    got = L.conflict_records(p)
    assert [g['key'] for g in got] == ['Moirai-2|A9|1|1', 'TiRex|A9|1|1']
    assert all(set(g) == {'key', 'model', 'entry', 'row', 'variable', 'conflicts'} for g in got)


def test_pairs_merge_models_and_copies():
    recs = [dict(key='Moirai-2|A9|1|1', model='Moirai-2', entry='A9', row=1, variable=1, conflicts=['zone7']),
            dict(key='TiRex|A9|1|1', model='TiRex', entry='A9', row=1, variable=1, conflicts=['zone7']),
            dict(key='TiRex|A9|2|1', model='TiRex', entry='A9', row=2, variable=1, conflicts=['zone7', 'zone8'])]
    pairs = L.pairs_of('SRC', recs, EVS, COPIES)
    assert [(p['evaluation_item'], p['corpus_item'], p['models']) for p in pairs] == [
        ('Zone 1', 'Zone 7', ['Moirai-2', 'TiRex']), ('Zone 2', 'Zone 7', ['TiRex']), ('Zone 2', 'Zone 8', ['TiRex'])]
    assert pairs[0]['corpus'] == [dict(model='Moirai-2', key=['Moirai-2', 'K1', 7, 1], data=['repo@2/y', 7, '1']),
                                  dict(model='TiRex', key=['TiRex', 'K1', 7, 1], data=['repo@2/y', 7, '1'])]
    with pytest.raises(SystemExit, match='no corpus copy'):
        L.pairs_of('SRC', [dict(recs[0], conflicts=['zone9'])], EVS, COPIES)


def test_workbook_rows_and_choices(tmp_path):
    recs = [dict(key='TiRex|A9|2|1', model='TiRex', entry='A9', row=2, variable=1, conflicts=['zone8'])]
    pairs = L.pairs_of('SRC', recs, EVS, COPIES)
    L.workbook(pairs, tmp_path / 'w.xlsx')
    wb = load_workbook(tmp_path / 'w.xlsx')
    assert wb.sheetnames == ['说明', '核对表']
    rows = list(wb['核对表'].iter_rows(values_only=True))
    assert rows[0] == L.COLUMNS and rows[1][:10] == (1, 'SRC', 'A9', '2，1', 'Zone 2', 'repo@1/x｜2｜target', 'TiRex｜K1｜8｜1',
                                                     'Zone 8', 'repo@2/y｜8｜1', 'TiRex')
    assert wb.properties.lastModifiedBy in (None, '')
