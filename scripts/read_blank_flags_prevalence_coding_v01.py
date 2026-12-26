"""Reading of the returned second coding of prevalence round 1 before the comparison (decided 2026-11-23): in table B the
empty 'series-level list' and 'list complete' cells of sources coded absent or undetermined are read as FALSE, the only
value the codebook admits there (codebook v1.0, sections 4.2 and 4.3). Every other cell is kept. The original file is not
edited; the reading is written to a separate file, with the list of the cells read and the author metadata cleared.

Usage: python3 scripts/read_blank_flags_prevalence_coding_v01.py ORIGINAL OUT.xlsx RECORD.json
"""
import hashlib
import json
import sys
from pathlib import Path

import openpyxl

SHEET_B = '表B_来源×模型'
MODELS = ['Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex']


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def values(wb):
    return {ws.title: {(c.row, c.column): c.value for row in ws.iter_rows() for c in row if c.value is not None}
            for ws in wb.worksheets}


def main(src, out, record):
    assert not Path(out).exists(), 'output exists'
    wb = openpyxl.load_workbook(src)
    before = values(openpyxl.load_workbook(src))
    ws = wb[SHEET_B]
    read = []
    for r in range(2, ws.max_row + 1):
        key = ws.cell(r, 1).value
        if key is None:
            continue
        for mi, m in enumerate(MODELS):
            c0 = 3 + 7 * mi
            status = (str(ws.cell(r, c0).value or '')).strip()
            if status not in ('absent', 'undetermined'):
                continue
            for t, field in ((3, '有序列级清单'), (4, '清单完整')):
                cell = ws.cell(r, c0 + t)
                if cell.value is None:
                    cell.value = False
                    read.append({'key': str(key).strip(), 'model': m, 'field': field, 'cell': cell.coordinate, 'status': status})
    wb.properties.creator = None
    wb.properties.lastModifiedBy = None
    wb.save(out)
    after = values(openpyxl.load_workbook(out))
    changed = [(s, k) for s in before for k in set(before[s]) | set(after[s]) if before[s].get(k) != after[s].get(k)]
    assert len(changed) == len(read) and all(s == SHEET_B for s, _ in changed), changed[:5]
    rec = {'decided': '2026-11-23',
           'rule': 'empty series-level list and list complete cells of sources coded absent or undetermined are read as FALSE; no other cell changes; author metadata cleared',
           'original': {'file': Path(src).name, 'sha256': sha256(src)},
           'reading': {'file': Path(out).name, 'sha256': sha256(out)},
           'script_sha256': sha256(__file__),
           'cells_read_as_false': len(read), 'by_status': {s: sum(1 for x in read if x['status'] == s) for s in ('absent', 'undetermined')},
           'cells': read}
    Path(record).write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k != 'cells'}, ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:4])
