"""Version 2.1 of the round-2 (series-level) coding material of the prevalence study, written before any round-2 coding.

Changes against version 2.0 (evidence/prevalence_v01/coding_v01/MANIFEST_v2.0.json), found while writing the check script
scripts/check_prevalence_coding_round2_v01.py:
1. Section 3: the rule that the two rows of one entry must not overlap applies to evaluation entries (an evaluation series
   has one source); a corpus series may belong to two sources, as the round-1 consensus lists K171 (FRED-MD) under FRED_MD_QD
   and BEA_PCE; several row ranges are separated by commas.
2. Section 4.1: the parts of an identifier are joined each preceded by its length and a separating letter (as implemented).
3. Section 4.2: a site identifier must single out one entity (two different series of one entry with one identifier mean
   that the written form cannot tell them apart: add a field or leave it blank); normalisation removes punctuation, so where
   joined fields could run together a separator is replaced by a letter.
4. Version labels: the two texts, the notes sheet of the workbook (cells A1 and A2) and the file names say 2.1; the
   instructions for the second coder add one common situation (item 3).
No other cell of the workbook changes (checked). The package for the second coder (second_coder_v2.1) and the copy of the
blank workbook for the first coding (first_coder_v2.1) are rebuilt; those of version 2.0 are superseded. Every run first
passes verify_registered().

Usage: python3 scripts/revise_prevalence_coding_material_round2_v01.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/prevalence_v01/coding_v01'
OLD, NEW = OUT / 'material_v2.0', OUT / 'material_v2.1'
PACKAGE, FIRST = OUT / 'second_coder_v2.1', OUT / 'first_coder_v2.1'

SUPPLEMENT = [
    ('# 普遍性研究 第二轮补充说明 v2.0（序列级）', '# 普遍性研究 第二轮补充说明 v2.1（序列级）'),
    ('本说明写于 2026-11-23，在第二轮任何编码开始之前定稿。', '本说明写于 2026-11-23，在第二轮任何编码开始之前定稿；v2.1 的改动见文末“版本说明”。'),
    ('`条目：{city} = Harbor`；`条目：{item_id} 以 HC- 开头`；`条目：第 1-40 行` |',
     '`条目：{city} = Harbor`；`条目：{item_id} 以 HC- 开头`；`条目：第 1-40 行`；`条目：第 3, 10-12 行`（多个范围用逗号隔开） |'),
    ('- 同一个条目占两行时，两行写出的序列不能重叠。',
     '- 评测条目占两行时（A024、A025），两行写出的序列不能重叠：一条评测序列只属于一个来源。语料条目中的一条序列可以同时属于两个来源，例如汇编数据库（如 FRED-MD）中含有另一个来源（如 BEA 的个人消费支出）的序列，这时两行各自写出它。'),
    ('再按固定格式拼成一个编号（每部分前面加上它的长度，不同的四部分不会拼成同一个编号）',
     '再按固定格式拼成一个编号（每部分前面加上它的长度和一个分隔字母，不同的四部分不会拼成同一个编号）'),
    ('- 来源方记载过的改号，写现行编号。\n',
     '- 来源方记载过的改号，写现行编号。\n'
     '- 站点编号要能唯一确定一个站点或实体。同一条目中两条不同的序列写出了相同的编号，说明这个写法区分不了实体，要补上能区分的字段，补不上就留空。\n'
     '- 规范化会去掉标点。几个字段拼成站点编号时，如果去掉标点后会混淆（例如门店 25 加商品 103665，与门店 2 加商品 5103665，去掉下划线后都是 25103665），用“替换”把分隔符换成一个字母，例如 `替换 _ 为 i`。\n'),
    ('1. “属于该来源的序列”只用第 3 节的写法，其中的字段、变量名、位置在这个条目中都存在；同一个条目的两行不重叠。',
     '1. “属于该来源的序列”只用第 3 节的写法，其中的字段、变量名、位置在这个条目中都存在；评测条目的两行不重叠。'),
    ('## 问答\n',
     '## 版本说明\n\n'
     'v2.1（2026-11-23，第二轮任何编码之前）：第 3 节，两行不重叠只适用于评测条目，语料条目中的一条序列可以同时属于两个来源，多个行范围用逗号隔开；'
     '第 4.1 节，拼编号时每部分前面加上长度和一个分隔字母；第 4.2 节，站点编号要能唯一确定实体，几个字段拼接时用“替换”保住分隔。\n\n## 问答\n'),
]
INSTRUCTIONS = [
    ('# 第二编码者说明 v2.0（普遍性研究，第二轮：序列级）', '# 第二编码者说明 v2.1（普遍性研究，第二轮：序列级）'),
    ('《第二轮补充说明 v2.0》', '《第二轮补充说明 v2.1》'),
    ('**1_第二编码者说明_v2.0**', '**1_第二编码者说明_v2.1**'),
    ('**2_第二轮补充说明_v2.0**', '**2_第二轮补充说明_v2.1**'),
    ('**3_编码表_第二编码者_v2.0**', '**3_编码表_第二编码者_v2.1**'),
    ('- **灰色列写“未命名”的变量**：只有能确定顺序时才写变量名，否则留空。',
     '- **灰色列写“未命名”的变量**：只有能确定顺序时才写变量名，否则留空。\n'
     '- **几个字段拼成的站点编号**：去掉标点后如果可能和别的编号混淆，用“替换”把分隔符换成一个字母（补充说明第 4.2 节）。'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def revised(text, edits, label):
    for old, new in edits:
        require(text.count(old) == 1, f'{label}: text to change not found once: {old[:40]}')
        text = text.replace(old, new)
    return text


def main():
    reg = REG.verify_registered(ROOT)
    manifest = json.loads((OUT / 'MANIFEST_v2.0.json').read_text(encoding='utf-8'))
    for rel, digest in manifest['files'].items():
        if rel.startswith('material_v2.0/'):
            require(sha(OUT / rel) == digest, 'Changed since version 2.0: ' + rel)
    require(not NEW.exists() and not PACKAGE.exists() and not FIRST.exists() and not (OUT / 'MANIFEST_v2.1.json').exists(), 'Exists already')
    NEW.mkdir(parents=True)
    texts = {}
    for old_name, new_name, edits in (('第二轮补充说明_v2.0', '第二轮补充说明_v2.1', SUPPLEMENT), ('第二编码者说明_v2.0', '第二编码者说明_v2.1', INSTRUCTIONS)):
        text = revised((OLD / f'{old_name}.md').read_text(encoding='utf-8'), edits, old_name)
        require('v2.0' not in text, f'{new_name}: a version label 2.0 is left')
        (NEW / f'{new_name}.md').write_text(text, encoding='utf-8')
        subprocess.run(['pandoc', '--columns=40', str(NEW / f'{new_name}.md'), '-o', str(NEW / f'{new_name}.docx')], check=True)
        texts[new_name] = text
    wb = openpyxl.load_workbook(OLD / '编码表_v2.0.xlsx')
    notes = wb['说明']
    require(notes['A1'].value == '编码表 v2.0（第二轮：序列级）', 'Notes title')
    notes['A1'].value = '编码表 v2.1（第二轮：序列级）'
    require(notes['A2'].value.count('《第二轮补充说明 v2.0》') == 1, 'Notes line 2')
    notes['A2'].value = notes['A2'].value.replace('《第二轮补充说明 v2.0》', '《第二轮补充说明 v2.1》')
    wb.save(NEW / '编码表_v2.1.xlsx')
    a, b = openpyxl.load_workbook(OLD / '编码表_v2.0.xlsx'), openpyxl.load_workbook(NEW / '编码表_v2.1.xlsx')
    require(a.sheetnames == b.sheetnames, 'Sheets differ')
    changed = []
    for name in a.sheetnames:
        wa, wbs = a[name], b[name]
        require((wa.max_row, wa.max_column) == (wbs.max_row, wbs.max_column), f'{name}: size differs')
        for row_a, row_b in zip(wa.iter_rows(), wbs.iter_rows()):
            for ca, cb in zip(row_a, row_b):
                if ca.value != cb.value:
                    changed.append(f'{name}!{ca.coordinate}')
        require([(str(d.sqref), d.formula1) for d in wa.data_validations.dataValidation] ==
                [(str(d.sqref), d.formula1) for d in wbs.data_validations.dataValidation], f'{name}: data validations differ')
    require(changed == ['说明!A1', '说明!A2'], 'Unexpected changes: ' + ', '.join(changed))
    PACKAGE.mkdir(parents=True)
    shutil.copyfile(NEW / '第二编码者说明_v2.1.docx', PACKAGE / '1_第二编码者说明_v2.1.docx')
    shutil.copyfile(NEW / '第二轮补充说明_v2.1.docx', PACKAGE / '2_第二轮补充说明_v2.1.docx')
    shutil.copyfile(NEW / '编码表_v2.1.xlsx', PACKAGE / '3_编码表_第二编码者_v2.1.xlsx')
    FIRST.mkdir(parents=True)
    shutil.copyfile(NEW / '编码表_v2.1.xlsx', FIRST / '编码表_第一编码者_v2.1.xlsx')
    files = sorted(p for d in (NEW, PACKAGE, FIRST) for p in d.rglob('*') if p.is_file())
    out = dict(record='coding material of the prevalence study, round 2 (series level), version 2.1; written before any round-2 coding',
               created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), registration=reg,
               script_sha256=sha(__file__), based_on=dict(manifest='MANIFEST_v2.0.json', sha256=sha(OUT / 'MANIFEST_v2.0.json')),
               changes=dict(workbook_cells=changed, supplement=len(SUPPLEMENT), instructions=len(INSTRUCTIONS),
                            summary='section 3: no overlap for evaluation entries only, a corpus series may belong to two sources, '
                                    'several row ranges; section 4.1: length and a separating letter; section 4.2: a site '
                                    'identifier singles out one entity, separators replaced by a letter where joined fields '
                                    'could run together; version labels'),
               unchanged='build record and inventory of version 2.0 (material_v2.0/BUILD_v2.0.json); every grey and coder cell of the workbook',
               files={str(p.relative_to(OUT)): sha(p) for p in files}, superseded=['second_coder_v2.0/', 'first_coder_v2.0/'],
               note='Blank material: no code of any coder.')
    (OUT / 'MANIFEST_v2.1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(changed=changed, package=sorted(p.name for p in PACKAGE.iterdir()), files=len(files),
                          manifest_sha256=sha(OUT / 'MANIFEST_v2.1.json')), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
