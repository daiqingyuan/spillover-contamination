#!/usr/bin/env python3
"""List of every identity conflict after a run of the series-level classification (rules section 9, item 4; round-2
notes, section 6): pairs of an evaluation series and a corpus series of the same source whose usable identifiers differ
while their values are identical by the frozen rule. The same list goes to both coders, who check each pair against the
source: two entities confirmed by the source (table F), a renumbering recorded by the source (unified to the current
identifier), or not decidable (the conflict stays).

Reads only the identity fields of the records (key, model, entry, row, variable, conflicts) of RUNDIR/sources/<source>.jsonl
of finished sources, and, for the sources with conflicts, the evaluation series and corpus copies as the run builds them
(prepare_source(), without scopes) to give identifiers and data locations. Categories, shares and similarities are not read.
Writes OUTDIR/IDENTITY_CONFLICTS_v01.json and OUTDIR/身份冲突核对表_v01.xlsx (a sheet of instructions and one row per pair),
both created exclusively.
Usage (project root): python3 scripts/list_prevalence_identity_conflicts_v01.py CODING.xlsx RUNDIR OUTDIR
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevalence_classify_v01 as F  # noqa: E402

JSON_NAME = 'IDENTITY_CONFLICTS_v01.json'
XLSX_NAME = '身份冲突核对表_v01.xlsx'
CHOICES = ('来源方确认是两个实体', '来源方记载的改号', '无法判断')
COLUMNS = ('序号', '来源键', '评测条目', '评测序列（行，变量）', '评测序列编号', '评测数据位置', '语料条目与序列（模型｜条目｜行｜变量）',
           '语料序列编号', '语料数据位置', '涉及的模型', '核对结果', '依据（来源方资料，写明出处）', '备注')
INSTRUCTIONS = (
    '身份冲突核对表',
    '',
    '每一行是一对序列：一条评测序列和同一来源的一条语料序列。两者的编号都可用但不相同，数值却按设计的规则相同（至少 128 个共同时间点，'
    '其中至少 99% 一致，且一致的不同数值至少 16 个）。这样的一对在判定中不计入任何确定的计数。',
    '请对照来源方的资料（站点目录、数据说明、改号记录等）逐行判断，在“核对结果”一列选一项：',
    '1. 来源方确认是两个实体：来源方资料写明这两个编号是两个不同的站点或对象（例如两个站点共用同一组读数）；',
    '2. 来源方记载的改号：来源方资料写明其中一个编号改成了另一个（同一对象）；',
    '3. 无法判断：资料不足以确认以上任何一种。',
    '“依据”一列写出处（资料名称、链接或页码）和关键内容；只凭数值相同不能选 1 或 2。',
    '两位编码者各自独立填写，填好后交回；分歧按第二轮补充说明第 11 节处理。',
)


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def conflict_records(path):
    """Identity fields of the records of one source that hold an identity conflict (main analysis)."""
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if '"conflicts": ["' not in line:
                continue
            r = json.loads(line)
            if r['main'].get('conflicts'):
                out.append(dict(key=r['key'], model=r['model'], entry=r['entry'], row=r['row'], variable=r['variable'],
                                conflicts=list(r['main']['conflicts'])))
    return out


def pairs_of(source, records, evs, copies_by_model):
    """One row per (evaluation identifier, corpus identifier) of a source, merging the models and the copies."""
    ev_by = {(e['entry'], e['row'], e['variable']): e for e in evs}
    out = {}
    for r in records:
        e = ev_by.get((r['entry'], r['row'], r['variable']))
        require(e is not None, f"{r['key']}: no evaluation series {r['entry']} {r['row']} {r['variable']}")
        ev_item = e['series']['item']
        copies = [c for c in copies_by_model.get(r['model'], []) if F.normalise(c['item'] or '') in set(r['conflicts'])]
        require(copies, f"{r['key']}: no corpus copy with the conflicting identifiers")
        for c in copies:
            k = (source, ev_item, c['item'])
            p = out.setdefault(k, dict(source=source, evaluation_item=ev_item, corpus_item=c['item'], evaluation=[],
                                       corpus=[], models=[]))
            ev = dict(entry=e['entry'], row=e['row'], variable=e['variable'], name=e.get('name'),
                      data=list(e['series']['data']) if e['series'].get('data') is not None else None)
            if ev not in p['evaluation']:
                p['evaluation'].append(ev)
            cp = dict(model=r['model'], key=list(c['key']), data=list(c['data']) if c.get('data') is not None else None)
            if cp not in p['corpus']:
                p['corpus'].append(cp)
            if r['model'] not in p['models']:
                p['models'].append(r['model'])
    return [out[k] for k in sorted(out, key=lambda k: (k[0], str(k[1]), str(k[2])))]


def workbook(pairs, path):
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = '说明'
    for line in INSTRUCTIONS:
        ws.append([line])
    ws.column_dimensions['A'].width = 120
    t = wb.create_sheet('核对表')
    t.append(list(COLUMNS))
    for i, p in enumerate(pairs, 1):
        fmt = lambda d: '' if d is None else '｜'.join(str(x) for x in d)
        t.append([i, p['source'], '、'.join(sorted({e['entry'] for e in p['evaluation']})),
                  '；'.join(f"{e['row']}，{e['variable']}" for e in p['evaluation']), p['evaluation_item'],
                  '；'.join(fmt(e['data']) for e in p['evaluation']), '；'.join(fmt(c['key']) for c in p['corpus']),
                  p['corpus_item'], '；'.join(fmt(c['data']) for c in p['corpus']), '、'.join(p['models']), '', '', ''])
    dv = DataValidation(type='list', formula1='"' + ','.join(CHOICES) + '"', allow_blank=True)
    t.add_data_validation(dv)
    if pairs:
        dv.add(f'K2:K{len(pairs) + 1}')
    wb.properties.creator = ''
    wb.properties.lastModifiedBy = ''
    wb.save(path)


def main(coding, rundir, outdir):
    import prevalence_run_v01 as RUN
    import prevalence_inputs_v01 as I
    rundir, outdir = Path(rundir), Path(outdir)
    for name in (JSON_NAME, XLSX_NAME):
        require(not (outdir / name).exists(), f'{outdir / name} exists')
    table_a, _ = I.consensus_models()
    sources = RUN.sources_in_order(dict(table_a=table_a))
    missing = [s for s in sources if not (rundir / 'sources' / f'{s}.done').exists()]
    require(not missing, 'Sources not finished: ' + ', '.join(missing[:8]))
    work = RUN._work(RUN.WORK)
    ctx = None
    pairs, counts = [], {}
    for s in sources:
        recs = conflict_records(rundir / 'sources' / f'{s}.jsonl')
        if not recs:
            continue
        ctx = ctx or RUN.load_context(coding, work)
        evs, copies, _ = RUN.prepare_source(ctx, s, scopes=False, work=work)
        got = pairs_of(s, recs, evs, copies)
        counts[s] = dict(records=len(recs), pairs=len(got))
        pairs += got
    outdir.mkdir(parents=True, exist_ok=True)
    record = dict(record_id='prevalence_identity_conflicts_v01', created_utc=datetime.now(timezone.utc).isoformat(),
                  run=str(rundir), coding=str(coding), sources=counts, pairs=pairs,
                  note='Identity fields only; every pair goes to both coders (round-2 notes, section 6).')
    with open(outdir / JSON_NAME, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    workbook(pairs, outdir / XLSX_NAME)
    return record


if __name__ == '__main__':
    rec = main(*sys.argv[1:4])
    print(json.dumps(dict(pairs=len(rec['pairs']), sources=rec['sources']), ensure_ascii=False, indent=1))
