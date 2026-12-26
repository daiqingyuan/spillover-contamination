#!/usr/bin/env python3
"""Consensus coding of round 2, v02: v01 with the distinct entities that both coders confirmed in their check of the
identity conflicts of the first run (round-2 notes, section 6: two entities confirmed by the source are recorded in 表F)
added to 表F. Nothing else changes: every other cell of every sheet is compared with v01. The check of the coding
(scripts/check_prevalence_coding_round2_v01.py) then writes its report and the records, and the records are compared with
those of v01 (only the distinct entities may differ). Writes a short note of the change. Every output is created
exclusively.

Usage (project root): python3 scripts/make_prevalence_consensus_round2_v02_v01.py"""
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prevalence_coding_round2_v01 as C  # noqa: E402

V01_DIR = 'evidence/prevalence_v01/coding_v01/consensus_round2_v01'
V01 = f'{V01_DIR}/编码表_共识_round2_v01.xlsx'
V01_SHA256 = '75f9b84c56ba471b41eaf6473caeda1c36192c9d7cf0dff534fd24636b54aa11'
V01_RECORDS = f'{V01_DIR}/RECORDS_共识_round2_v01.json.gz'
CHECKS = 'evidence/prevalence_v01/classification_v01/identity_conflicts_run1_v01/CHECK_COMPARISON_v01.json'
OUT = 'evidence/prevalence_v01/coding_v01/consensus_round2_v02'
V02 = f'{OUT}/编码表_共识_round2_v02.xlsx'
SHEET = '表F_不同实体'
TABLE_F_OUTCOME = 'distinct entities (table F)'


class MakeError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise MakeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distinct_rows(checks):
    """表F rows from the pairs both coders confirmed as two entities: one row per source and unordered pair of identifiers."""
    rows, seen = [], {}
    for p in checks['pairs']:
        if not (p['agree'] and p['outcome'] == TABLE_F_OUTCOME):
            continue
        key = (p['source'], frozenset((p['evaluation_item'], p['corpus_item'])))
        if key in seen:
            seen[key].append(p['pair'])
            continue
        seen[key] = [p['pair']]
        rows.append([p['source'], p['evaluation_item'], p['corpus_item'], seen[key]])
    out = []
    for source, a, b, pairs in rows:
        nums = '、'.join(str(x) for x in pairs)
        out.append([source, a, b,
                    f'第一次运行的身份冲突核对（identity_conflicts_run1_v01）第 {nums} 对：两位编码者各自对照来源方资料，都选“来源方确认是两个实体”。',
                    f'两位编码者写的依据见 {CHECKS}'])
    return out


def cells(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}


def main(root=ROOT):
    import openpyxl
    root = Path(root)
    require(sha(root / V01) == V01_SHA256, 'The consensus coding v01 is not the decided one')
    require(not (root / OUT).exists(), f'{OUT} exists')
    checks = json.loads((root / CHECKS).read_text(encoding='utf-8'))
    require(not checks['disagree'], 'The coders disagree on some pairs: section 11 first')
    rows = distinct_rows(checks)
    require(rows, 'No pair confirmed as two entities')
    (root / OUT).mkdir(parents=True)
    wb = openpyxl.load_workbook(root / V01)
    ws = wb[SHEET]
    free = [i for i in range(2, ws.max_row + 1) if all(ws.cell(i, c).value in (None, '') for c in range(1, 6))]
    require(len(free) >= len(rows), '表F has no free rows')
    added = []
    for i, r in zip(free, rows):
        for c, v in enumerate(r, 1):
            ws.cell(i, c).value = v
        added.append(i)
    wb.properties.creator = ''
    wb.properties.lastModifiedBy = ''
    tmp_out = root / OUT / '.v02.tmp.xlsx'
    wb.save(tmp_out)
    a, b = cells(root / V01), cells(tmp_out)
    require(set(a) == set(b), 'Sheets differ')
    for name in a:
        ra, rb = a[name], b[name]
        n = max(len(ra), len(rb))
        for i in range(n):
            x = ra[i] if i < len(ra) else []
            y = rb[i] if i < len(rb) else []
            if name == SHEET and i + 1 in added:
                continue
            require([v for v in x if v not in (None, '')] == [v for v in y if v not in (None, '')] and x[:len(y)] == y[:len(x)],
                    f'{name} row {i + 1} changed')
    tmp_out.rename(root / V02)
    with tempfile.TemporaryDirectory() as tmp:
        rec = Path(tmp) / 'records_v02.json'
        report = C.check(str(root / V02), records_out=str(rec), report_out=str(root / OUT / 'CHECK_consensus_round2_v02.json'))
        require(report['summary']['problems'] == 0, f"The check finds {report['summary']['problems']} problems")
        with open(rec, 'rb') as f, gzip.open(root / OUT / 'RECORDS_共识_round2_v02.json.gz', 'xb') as g:
            shutil.copyfileobj(f, g)
        old = Path(tmp) / 'records_v01.json'
        with gzip.open(root / V01_RECORDS, 'rb') as f, open(old, 'wb') as g:
            shutil.copyfileobj(f, g)
        cmp_ = C.compare(str(old), str(rec), str(root / OUT / 'COMPARE_round2_v01_v02.json'))
    counts = cmp_['counts']
    others = {k: v for k, v in counts.items() if k != 'distinct' and v}
    require(not others and counts.get('distinct') == len(rows), f'The records differ beyond the distinct entities: {counts}')
    note = f"""# 第二轮共识编码 v02 说明（序列级）

日期：2026-11-24。文件：同一文件夹中的 `编码表_共识_round2_v02.xlsx`（SHA-256 {sha(root / V02)}）。

## 决定（2026-11-24）

第一次运行的身份冲突核对，两位编码者 16 对全部一致（`{CHECKS}`，SHA-256 {sha(root / CHECKS)}）：
{chr(10).join(f'- 表F 第 {i} 行：{r[0]}，{r[1]} 与 {r[2]}，来源方确认是两个实体（{r[3]}）' for i, r in zip(added, rows))}
- 其余 {sum(1 for p in checks['pairs'] if p['outcome'] == 'conflict stays')} 对两人都选“无法判断”，保持身份冲突，编码不变。

按第二轮补充说明第 6 节，来源方确认是两个实体的编号对记入表F。

## 做法与核对

在 v01（SHA-256 {V01_SHA256}）上只填表F 的 {len(rows)} 行；其余每个工作表的每一格与 v01 逐格比较，全部相同。文件属性中不留作者名。

- 检查（`scripts/check_prevalence_coding_round2_v01.py`）：{report['summary']['problems']} 处问题，{report['summary']['notes']} 条提示。见 `CHECK_consensus_round2_v02.json`（SHA-256 {sha(root / OUT / 'CHECK_consensus_round2_v02.json')}）。
- 记录：`RECORDS_共识_round2_v02.json.gz`（SHA-256 {sha(root / OUT / 'RECORDS_共识_round2_v02.json.gz')}）。与 v01 的记录相比，只有不同实体多了 {counts.get('distinct')} 对；评测序列和语料序列的来源归属、编号和覆盖记录都相同（`COMPARE_round2_v01_v02.json`）。

## 下一步

用 v02 重算表F 涉及的来源，其余来源的记录沿用第一次运行；然后汇总，并独立重算。
"""
    with open(root / OUT / '共识编码说明_round2_v02.md', 'x', encoding='utf-8') as f:
        f.write(note)
    return dict(rows=rows, added=added, counts=counts)


if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=1))
