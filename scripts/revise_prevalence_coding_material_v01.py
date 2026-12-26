"""Version 1.1 of the coding material of the prevalence study, round 1 (dataset level), written before any coding.

Changes against version 1.0 (evidence/prevalence_v01/coding_v01/MANIFEST_v1.0.json): in the workbook the GIFT-Eval term
(short, medium, long) is labelled 预测长度档 instead of 期限, a word that could be read as a deadline, and the notes sheet names
version 1.1; the instructions for the second coder are rewritten step by step (第二编码者说明_v1.1, written beforehand); the
codebook and the documents stay at version 1.0. The package for the second coder is rebuilt (second_coder_v1.1) and a copy of
the blank workbook is made for the first coding (first_coder_v1.1). The files of version 1.0 that are used must be unchanged,
and the two workbooks may differ only in the cells named above. Every run first passes verify_registered().

Usage: python3 scripts/revise_prevalence_coding_material_v01.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/prevalence_v01/coding_v01'
OLD, NEW = OUT / 'material_v1.0', OUT / 'material_v1.1'
PACKAGE, FIRST = OUT / 'second_coder_v1.1', OUT / 'first_coder_v1.1'
OLD_TERM, NEW_TERM = '；期限 ', '；预测长度档 '


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def values(path):
    wb = openpyxl.load_workbook(path)
    return {ws.title: {c.coordinate: c.value for row in ws.iter_rows() for c in row} for ws in wb.worksheets}, \
           {ws.title: len(ws.data_validations.dataValidation) for ws in wb.worksheets}


def main():
    reg = REG.verify_registered(ROOT)
    old = json.loads((OUT / 'MANIFEST_v1.0.json').read_text(encoding='utf-8'))
    used = ['material_v1.0/编码表_v1.0.xlsx', 'material_v1.0/编码手册_v1.0.docx', 'material_v1.0/编码手册_v1.0.md',
            'second_coder_v1.0/4_文档_v1.0.zip']
    for rel in used:
        require(sha(OUT / rel) == old['files'][rel], 'Changed since version 1.0: ' + rel)
    for rel, digest in old['files'].items():
        if rel.startswith('material_v1.0/'):
            require(sha(OUT / rel) == digest, 'Changed since version 1.0: ' + rel)
    require((NEW / '第二编码者说明_v1.1.md').is_file() and (NEW / '第二编码者说明_v1.1.docx').is_file(), 'Write the instructions v1.1 first')
    require(not (NEW / '编码表_v1.1.xlsx').exists() and not PACKAGE.exists() and not FIRST.exists(), 'Version 1.1 exists already')
    wb = openpyxl.load_workbook(OLD / '编码表_v1.0.xlsx')
    wb['说明']['A1'] = wb['说明']['A1'].value.replace('v1.0', 'v1.1')
    ws = wb['表A_基准数据集']
    relabelled = 0
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=5):
        for c in row:
            if isinstance(c.value, str) and OLD_TERM in c.value:
                c.value = c.value.replace(OLD_TERM, NEW_TERM)
                relabelled += 1
    wb.save(NEW / '编码表_v1.1.xlsx')
    (a, va), (b, vb) = values(OLD / '编码表_v1.0.xlsx'), values(NEW / '编码表_v1.1.xlsx')
    require(va == vb and a.keys() == b.keys(), 'Sheets or data validations differ')
    changed = sorted(f'{s}!{k}' for s in a for k in set(a[s]) | set(b[s]) if a[s].get(k) != b[s].get(k))
    expected = {'说明!A1'} | {f'表A_基准数据集!{k}' for k, v in a['表A_基准数据集'].items() if isinstance(v, str) and OLD_TERM in v}
    require(set(changed) == expected and relabelled == len(expected) - 1, 'Unexpected changes in the workbook')
    PACKAGE.mkdir(parents=True)
    shutil.copyfile(NEW / '第二编码者说明_v1.1.docx', PACKAGE / '1_第二编码者说明_v1.1.docx')
    shutil.copyfile(OLD / '编码手册_v1.0.docx', PACKAGE / '2_编码手册_v1.0.docx')
    shutil.copyfile(NEW / '编码表_v1.1.xlsx', PACKAGE / '3_编码表_第二编码者_v1.1.xlsx')
    shutil.copyfile(OUT / 'second_coder_v1.0/4_文档_v1.0.zip', PACKAGE / '4_文档_v1.0.zip')
    FIRST.mkdir(parents=True)
    shutil.copyfile(NEW / '编码表_v1.1.xlsx', FIRST / '编码表_第一编码者_v1.1.xlsx')
    files = sorted(p for d in (NEW, PACKAGE, FIRST) for p in d.rglob('*') if p.is_file())
    out = dict(record='coding material of the prevalence study, round 1 (dataset level), version 1.1; written before any coding',
               created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), registration=reg, script_sha256=sha(__file__),
               based_on=dict(manifest='MANIFEST_v1.0.json', sha256=sha(OUT / 'MANIFEST_v1.0.json')),
               changes=dict(workbook_cells=changed, relabelled_terms=relabelled, instructions='第二编码者说明_v1.1 replaces 第二编码者说明_v1.0',
                            unchanged='codebook 编码手册_v1.0 and the documents of material_v1.0/文档'),
               files={str(p.relative_to(OUT)): sha(p) for p in files},
               superseded=['second_coder_v1.0/', 'first_coder_v1.0/'],
               not_for_publication=['material_v1.0/文档/', 'second_coder_v1.1/4_文档_v1.0.zip'],
               note='Blank material: no code of any coder.')
    (OUT / 'MANIFEST_v1.1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(changed_cells=len(changed), package=sorted(p.name for p in PACKAGE.iterdir()), first=sorted(p.name for p in FIRST.iterdir())),
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
