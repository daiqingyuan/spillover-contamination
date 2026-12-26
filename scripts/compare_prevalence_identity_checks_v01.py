#!/usr/bin/env python3
"""Comparison of the two coders' checks of the identity conflicts (round-2 notes, sections 6 and 11): both returned sheets
must hold the pairs of the list as written (every identity column unchanged) and one of the three choices per pair. Per
pair: the two choices, whether they agree, the evidence each coder wrote and, when they agree, the outcome of section 6
(two entities confirmed by the source: recorded in table F as distinct entities; a renumbering recorded by the source: the
identifiers unified; not decidable: the conflict stays). Disagreements are listed for the handling of section 11.

Usage (project root): python3 scripts/compare_prevalence_identity_checks_v01.py LIST.json FIRST.xlsx SECOND.xlsx OUT.json
OUT.json is created exclusively."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import list_prevalence_identity_conflicts_v01 as L  # noqa: E402

IDENTITY = L.COLUMNS[:10]
CHOICE, EVIDENCE, NOTE = L.COLUMNS[10:13]
OUTCOME = {'来源方确认是两个实体': 'distinct entities (table F)', '来源方记载的改号': 'identifiers unified (renumbering)',
           '无法判断': 'conflict stays'}


class CheckError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise CheckError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sheet(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    require('核对表' in wb.sheetnames, f'{path}: no sheet 核对表')
    rows = list(wb['核对表'].iter_rows(values_only=True))
    require(tuple(rows[0][:len(L.COLUMNS)]) == L.COLUMNS, f'{path}: the columns were changed')
    return [dict(zip(L.COLUMNS, r)) for r in rows[1:] if r and any(x not in (None, '') for x in r)]


def expected_rows(list_path, tmp):
    """The rows of the sheet as the list script writes them for the pairs of list_path."""
    pairs = json.loads(Path(list_path).read_text(encoding='utf-8'))['pairs']
    out = Path(tmp) / 'blank.xlsx'
    L.workbook(pairs, out)
    return read_sheet(out)


def run(list_path, first, second, out):
    import tempfile
    require(not Path(out).exists(), f'{out} exists')
    with tempfile.TemporaryDirectory() as tmp:
        blank = expected_rows(list_path, tmp)
    sheets = {'first': read_sheet(first), 'second': read_sheet(second)}
    for who, rows in sheets.items():
        require(len(rows) == len(blank), f'{who}: {len(rows)} rows, {len(blank)} pairs in the list')
        for i, (r, b) in enumerate(zip(rows, blank), 1):
            require(all(str(r[c]) == str(b[c]) for c in IDENTITY), f'{who}: row {i} does not hold the pair of the list')
            require(r[CHOICE] in OUTCOME, f'{who}: row {i} has no choice of the three')
            require(r[EVIDENCE] not in (None, ''), f'{who}: row {i} has no evidence')
    pairs = []
    for b, f, s in zip(blank, sheets['first'], sheets['second']):
        agree = f[CHOICE] == s[CHOICE]
        pairs.append({'pair': b['序号'], 'source': b['来源键'], 'evaluation_item': b['评测序列编号'], 'corpus_item': b['语料序列编号'],
                      'first': dict(choice=f[CHOICE], evidence=f[EVIDENCE], note=f[NOTE]),
                      'second': dict(choice=s[CHOICE], evidence=s[EVIDENCE], note=s[NOTE]),
                      'agree': agree, 'outcome': OUTCOME[f[CHOICE]] if agree else None})
    rec = dict(record_id='prevalence_identity_check_comparison_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               list=dict(path=str(list_path), sha256=sha(list_path)), first=dict(path=str(first), sha256=sha(first)),
               second=dict(path=str(second), sha256=sha(second)), pairs=pairs,
               agree=sum(p['agree'] for p in pairs), disagree=[p['pair'] for p in pairs if not p['agree']],
               outcomes={o: sum(p['outcome'] == o for p in pairs) for o in OUTCOME.values()})
    with open(out, 'x', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 4:
        r = run(*a)
        print(json.dumps(dict(agree=r['agree'], disagree=r['disagree'], outcomes=r['outcomes']), ensure_ascii=False))
    else:
        print(__doc__)
