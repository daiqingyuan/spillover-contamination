"""Tests of scripts/strip_office_people_v01.py on fictitious workbooks and documents: names emptied, content unchanged,
originals unchanged, other parts byte-identical, refusals."""
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strip_office_people_v01 as S  # noqa: E402


def make_xlsx(path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = '核对表'
    ws.append(['编号', '选择', 0.5])
    ws.append(['A1', '无法判断', None])
    wb.properties.creator = 'Fictitious Person'
    wb.properties.lastModifiedBy = 'Another Fictitious Person'
    wb.save(path)


def make_docx(path):
    import docx
    d = docx.Document()
    d.add_paragraph('说明')
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = 'a'
    d.core_properties.author = 'Fictitious Person'
    d.core_properties.last_modified_by = 'Fictitious Person'
    d.save(path)


def test_strip(tmp_path):
    (tmp_path / 'p').mkdir()
    x, w = tmp_path / 'p' / 'a.xlsx', tmp_path / 'p' / 'b.docx'
    make_xlsx(x)
    make_docx(w)
    before = (S.sha(x), S.sha(w))
    rows = S.run(tmp_path / 'out', [x, w], root=tmp_path)
    assert (S.sha(x), S.sha(w)) == before
    assert [r['emptied'] for r in rows] == [['dc:creator', 'cp:lastModifiedBy'], ['dc:creator', 'cp:lastModifiedBy']]
    for r in rows:
        copy = tmp_path / 'out' / r['path']
        with zipfile.ZipFile(copy) as z, zipfile.ZipFile(tmp_path / r['path']) as o:
            assert z.namelist() == o.namelist()
            for n in o.namelist():
                if n != 'docProps/core.xml':
                    assert z.read(n) == o.read(n)
            assert b'Fictitious' not in z.read('docProps/core.xml')
    m = json.loads((tmp_path / 'out' / 'MANIFEST.json').read_text(encoding='utf-8'))
    assert len(m['files']) == 2 and 'Fictitious' not in json.dumps(m)
    with pytest.raises(S.StripError, match='exists'):
        S.run(tmp_path / 'out', [x], root=tmp_path)


def test_refuses_other_files(tmp_path):
    (tmp_path / 'c.csv').write_text('a\n', encoding='utf-8')
    with pytest.raises(S.StripError, match='only'):
        S.run(tmp_path / 'out', [tmp_path / 'c.csv'], root=tmp_path)
