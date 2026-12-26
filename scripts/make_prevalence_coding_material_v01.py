"""Coding material of the prevalence study, round 1 (dataset level), for process step 5 of the registered design
(protocol/prevalence_design_v01.json; https://osf.io/suy6g): two coders code, independently, the correspondence of the
benchmark datasets to their original sources and, per source and model, the source status, its basis, the documented
releases, the series-level lists and their completeness, and the corpus entries that hold the source.

The workbook is filled mechanically from the collected files (data/prevalence_v01/MANIFEST.jsonl, every file checked against
its SHA-256): table A lists the dataset entries of the three benchmarks (GIFT-Eval: the data directories its configurations
read; fev-bench: the dataset configurations of its tasks; Chronos Benchmark II: its datasets) with what the benchmark
definitions and data files state about them; the reference sheets list the entries of the public corpus repositories with
their file counts and sizes (from the repository file lists) and the documents. The workbook holds no code of any coder.
Every run first passes record_prevalence_registration_v01.verify_registered().

Usage: python3 scripts/make_prevalence_coding_material_v01.py build   workbook, document copies and their list
       python3 scripts/make_prevalence_coding_material_v01.py pack    after the codebook and the instructions are written:
                                                                     the package for the second coder and the manifest
Output: evidence/prevalence_v01/coding_v01/material_v1.0/ and evidence/prevalence_v01/coding_v01/second_coder_v1.0/.
The document copies and the package hold third-party documents for the coders only; they are not for publication.
"""
from __future__ import annotations

import collections
import datetime
import fnmatch
import glob
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import openpyxl
import pyarrow.parquet as pq
import yaml
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_prevalence_registration_v01 as REG

ROOT = Path(__file__).resolve().parents[1]
RAW = 'data/prevalence_v01/raw'
OUT = ROOT / 'evidence/prevalence_v01/coding_v01'
MATERIAL = OUT / 'material_v1.0'
PACKAGE = OUT / 'second_coder_v1.0'
WORKBOOK = '编码表_v1.0.xlsx'
MODELS = ('Chronos-2', 'TimesFM 2.5', 'Moirai-2', 'TiRex')
B_FIELDS = ('状态', '依据', '文档列出的版本', '有序列级清单', '清单完整', '语料条目', '证据')
OPTIONS = {'状态': ('present', 'absent', 'undetermined'), '依据': ('documented', 'metadata'), '有序列级清单': ('TRUE', 'FALSE'),
           '清单完整': ('TRUE', 'FALSE'), '变量类别': ('extensive', 'other')}
B_ROWS = 150
GIFT = ('Salesforce/GiftEval', '30841734ac5cfddbd0c3bad6d09d2b6b32becbb0')
FEV = ('autogluon/fev_datasets', 'd3e7e720f4158eab03ebcb021f1cce779cd92acc')
CHRONOS = ('autogluon/chronos_datasets', 'eeecad0b82a8c237e212ce6f8d1abecb513e2cec')
EXTRA = ('autogluon/chronos_datasets_extra', '84737b7a6f7e8eeb9d3be3c744c08be3a968f4ed')
PRETRAIN = ('Salesforce/GiftEvalPretrain', '6830b624de7ed2b3d3e5b85bb6959d81dcc5d874')
GIFT_CODE = 'github/SalesforceAIResearch__gift-eval/0b57dd6937eb9a69a3ae771f73ab36188bb33e47'
FEV_CODE = 'github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a'
CHRONOS_CODE = 'github/amazon-science__chronos-forecasting/1224fafa91e1ecd6674f5204066b159e40b5e4a1'
# documents: number, title (Chinese), what it describes, file patterns (relative to the raw folder)
DOCUMENTS = [
    ('D01', 'Chronos-2 技术报告（arXiv 2510.15821v1）', 'Chronos-2', ['arxiv/2510.15821v1.pdf']),
    ('D02', 'Chronos-2 模型卡（amazon/chronos-2）', 'Chronos-2', ['huggingface/models/amazon__chronos-2/*/README.md']),
    ('D03', 'Chronos-2 模型卡（autogluon/chronos-2）', 'Chronos-2', ['huggingface/models/autogluon__chronos-2/*/README.md']),
    ('D04', 'TimesFM 2.5 模型卡（google/timesfm-2.5-200m-pytorch）', 'TimesFM 2.5', ['huggingface/models/google__timesfm-2.5-200m-pytorch/*/README.md']),
    ('D05', 'TimesFM 论文（arXiv 2310.10688v4，TimesFM 2.5 模型卡引用）', 'TimesFM 2.5', ['arxiv/2310.10688v4.pdf']),
    ('D06', 'Moirai-2 技术报告（arXiv 2511.11698v3）', 'Moirai-2', ['arxiv/2511.11698v3.pdf']),
    ('D07', 'Moirai-2 模型卡（Salesforce/moirai-2.0-R-small）', 'Moirai-2', ['huggingface/models/Salesforce__moirai-2.0-R-small/*/README.md']),
    ('D08', 'TiRex 技术报告（arXiv 2505.23719v2）', 'TiRex', ['arxiv/2505.23719v2.pdf']),
    ('D09', 'TiRex 模型卡（NX-AI/TiRex）', 'TiRex', ['huggingface/models/NX-AI__TiRex/*/README.md']),
    ('D10', 'TiRex-1.1-gifteval 模型卡（NX-AI/TiRex-1.1-gifteval）', 'TiRex', ['huggingface/models/NX-AI__TiRex-1.1-gifteval/*/README.md']),
    ('D11', 'Chronos datasets 数据集卡（autogluon/chronos_datasets）', '语料仓库', ['huggingface/datasets/autogluon__chronos_datasets/*/README.md']),
    ('D12', 'Chronos datasets extra 数据集卡与加载脚本（autogluon/chronos_datasets_extra）', '语料仓库',
     ['huggingface/datasets/autogluon__chronos_datasets_extra/*/README.md', 'huggingface/datasets/autogluon__chronos_datasets_extra/*/chronos_datasets_extra.py']),
    ('D13', 'GIFT-Eval Pretrain 数据集卡（Salesforce/GiftEvalPretrain）', '语料仓库', ['huggingface/datasets/Salesforce__GiftEvalPretrain/*/README.md']),
    ('D14', 'GIFT-Eval 数据集卡（Salesforce/GiftEval）', 'GIFT-Eval', ['huggingface/datasets/Salesforce__GiftEval/*/README.md']),
    ('D15', 'fev datasets 数据集卡（autogluon/fev_datasets）', 'fev-bench', ['huggingface/datasets/autogluon__fev_datasets/*/README.md']),
    ('D16', 'Chronos 论文（arXiv 2403.07815v3）', '语料仓库', ['arxiv/2403.07815v3.pdf']),
    ('D17', 'GIFT-Eval 论文（arXiv 2410.10393v2）', 'GIFT-Eval', ['arxiv/2410.10393v2.pdf']),
    ('D18', 'fev-bench 论文（arXiv 2509.26468v5）', 'fev-bench', ['arxiv/2509.26468v5.pdf']),
    ('D19', 'Moirai 论文（arXiv 2402.02592v2，LOTSA）', '语料仓库', ['arxiv/2402.02592v2.pdf']),
    ('D20', 'GIFT-Eval 基准定义（配置、数据读取与切分代码、数据集属性、说明）', 'GIFT-Eval',
     [GIFT_CODE + '/' + p for p in ('scripts/dataset_configurations.csv', 'cli/conf/analysis/datasets/all_datasets.yaml', 'src/gift_eval/data.py',
                                    'notebooks/dataset_properties.json', 'notebooks/dataset.ipynb', 'README.md')]),
    ('D21', 'fev-bench 基准定义（任务、模型清单、说明）', 'fev-bench',
     [FEV_CODE + '/' + p for p in ('benchmarks/fev_bench/tasks.yaml', 'benchmarks/fev_bench/README.md', 'benchmarks/fev_bench/models.yaml', 'README.md')]),
    ('D22', 'Chronos Benchmark II 定义（配置与评测代码；fev 中的同一基准）', 'Chronos Benchmark II',
     [CHRONOS_CODE + '/scripts/evaluation/configs/zero-shot.yaml', CHRONOS_CODE + '/scripts/evaluation/evaluate.py',
      FEV_CODE + '/benchmarks/chronos_zeroshot/tasks.yaml', FEV_CODE + '/benchmarks/chronos_zeroshot/README.md']),
    ('D23', 'Chronos（第一代）模型的训练配置', '语料仓库', [CHRONOS_CODE + '/scripts/training/configs/*.yaml']),
    ('D24', '四个模型的代码仓库说明', '模型',
     [CHRONOS_CODE + '/README.md', 'github/google-research__timesfm/*/README.md', 'github/SalesforceAIResearch__uni2ts/*/README.md', 'github/NX-AI__tirex/*/README.md']),
    ('D25', 'GIFT-Eval 排行榜上四个模型的配置（含提交方填写的 testdata_leakage）', 'GIFT-Eval', [GIFT_CODE + '/results/*/config.json']),
    ('D26', 'ETDataset 说明（ETT 数据的原始仓库）', '基准数据', ['github/zhouhaoyi__ETDataset/*/README.md']),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise SystemExit('Refused: ' + msg)


def manifest():
    rows = [json.loads(line) for line in (ROOT / 'data/prevalence_v01/MANIFEST.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    return {r['path'][len(RAW) + 1:]: r for r in rows}


def checked(entries, rel):
    """Local path of a collected file after its SHA-256 equals the manifest."""
    require(rel in entries, 'Not in the manifest: ' + rel)
    path = ROOT / RAW / rel
    require(sha(path) == entries[rel]['sha256'], 'Changed since collection: ' + rel)
    return path


def api_snapshot(entries, repo):
    keys = [k for k in entries if k.startswith(f"huggingface/datasets/{repo.replace('/', '__')}/_api/") and 'revision_main' in k]
    require(len(keys) == 1, 'One API snapshot expected: ' + repo)
    return json.loads(checked(entries, keys[0]).read_text(encoding='utf-8'))


def data_dir(repo, revision):
    return f"huggingface/datasets/{repo.replace('/', '__')}/{revision}"


def gb(n):
    return round(n / 1e9, 3)


# ---------------------------------------------------------------- table A: benchmark entries

def gift_entries(entries):
    names = [d['name'] for d in yaml.safe_load(checked(entries, GIFT_CODE + '/cli/conf/analysis/datasets/all_datasets.yaml').read_text())['datasets']]
    names = list(dict.fromkeys(names))
    configs = list(__import__('csv').DictReader(checked(entries, GIFT_CODE + '/scripts/dataset_configurations.csv').read_text().splitlines()))
    key = lambda s: s.lower().replace('_with_missing', '').replace('saugeenday', 'saugeen')
    by_key = {key(n): n for n in names}
    terms, info = collections.defaultdict(list), {}
    for c in configs:
        parts = c['dataset'].split('/')
        base, term = '/'.join(parts[:-1]), parts[-1]
        target = by_key.get(key(base)) or by_key.get(key(parts[0]))
        require(target is not None, 'GIFT-Eval configuration without a data directory: ' + c['dataset'])
        terms[target].append(term)
        info.setdefault(target, (c['domain'], c['num_variates'], parts[1]))
    require(sorted(terms) == sorted(names), 'Every data directory of GIFT-Eval is read by a configuration')
    rows = []
    for n in names:
        d = data_dir(*GIFT) + '/' + n
        meta = json.loads(checked(entries, d + '/dataset_info.json').read_text())
        state = json.loads(checked(entries, d + '/state.json').read_text())
        for f in state['_data_files']:
            checked(entries, d + '/' + f['filename'])
        domain, variates, freq = info[n]
        order = [t for t in ('short', 'medium', 'long') if t in terms[n]]
        rows.append(dict(benchmark='GIFT-Eval', name=n, location=f'{GIFT[0]}@{GIFT[1][:8]}/{n}',
                         details=f'频率 {freq}；领域 {domain}；变量数 {variates}；期限 {", ".join(order)}',
                         series=meta['splits']['train']['num_examples']))
    return rows


def card_configs(snapshot):
    return {c['config_name']: [f['path'] for f in c['data_files']] for c in snapshot['cardData']['configs']}


def files_of(snapshot, patterns):
    return [s for s in snapshot['siblings'] if any(fnmatch.fnmatch(s['rfilename'], p) for p in patterns)]


def parquet_rows(entries, repo, revision, files):
    total = 0
    for f in files:
        total += pq.ParquetFile(checked(entries, data_dir(repo, revision) + '/' + f['rfilename'])).metadata.num_rows
    return total


def fev_entries(entries):
    tasks = yaml.safe_load(checked(entries, FEV_CODE + '/benchmarks/fev_bench/tasks.yaml').read_text())['tasks']
    snapshot = api_snapshot(entries, FEV[0])
    configs = card_configs(snapshot)
    order = list(dict.fromkeys(t['dataset_config'] for t in tasks))
    rows = []
    for c in order:
        ts = [t for t in tasks if t['dataset_config'] == c]
        files = files_of(snapshot, configs[c])
        require(files, 'fev configuration without files: ' + c)
        desc = []
        for t in ts:
            target = t.get('target')
            target = ', '.join(target) if isinstance(target, list) else target
            desc.append(f"horizon {t['horizon']}，num_windows {t['num_windows']}" + (f"，target {target}" if target else '') + (f"（{t['task_name']}）" if t.get('task_name') else ''))
        rows.append(dict(benchmark='fev-bench', name=c, location=f"{FEV[0]}@{FEV[1][:8]}/{configs[c][0].rsplit('/', 1)[0]}",
                         details='任务：' + '；'.join(desc), series=parquet_rows(entries, *FEV, files)))
    return rows


def chronos2_benchmark_entries(entries):
    items = yaml.safe_load(checked(entries, CHRONOS_CODE + '/scripts/evaluation/configs/zero-shot.yaml').read_text())
    snapshot = api_snapshot(entries, CHRONOS[0])
    configs = card_configs(snapshot)
    rows = []
    for it in items:
        details = f"prediction_length {it['prediction_length']}，offset {it['offset']}，num_rolls {it['num_rolls']}"
        if it['hf_repo'] == CHRONOS[0]:
            files = files_of(snapshot, configs[it['name']])
            rows.append(dict(benchmark='Chronos Benchmark II', name=it['name'], location=f"{CHRONOS[0]}@{CHRONOS[1][:8]}/{it['name']}",
                             details=details, series=parquet_rows(entries, *CHRONOS, files)))
        else:
            require(it['hf_repo'] == EXTRA[0], 'Unexpected repository: ' + it['hf_repo'])
            rows.append(dict(benchmark='Chronos Benchmark II', name=it['name'], location=f"{EXTRA[0]}@{EXTRA[1][:8]}（加载脚本，见 D12）",
                             details=details, series=None))
    return rows


# ---------------------------------------------------------------- reference sheets

def corpus_entries(entries):
    rows = []
    snap = api_snapshot(entries, CHRONOS[0])
    for name, patterns in card_configs(snap).items():
        files = files_of(snap, patterns)
        rows.append(dict(collection=CHRONOS[0], name=name, location=f'{CHRONOS[0]}@{CHRONOS[1][:8]}/{name}', files=len(files),
                         bytes=sum(f['size'] for f in files), note=''))
    snap = api_snapshot(entries, EXTRA[0])
    for c in snap['cardData']['dataset_info']:
        rows.append(dict(collection=EXTRA[0], name=c['config_name'], location=f"{EXTRA[0]}@{EXTRA[1][:8]}（加载脚本）", files=None, bytes=None,
                         note='数据由加载脚本从外部地址下载生成（地址见 D12）'))
    snap = api_snapshot(entries, PRETRAIN[0])
    tops = collections.defaultdict(list)
    for s in snap['siblings']:
        if '/' in s['rfilename']:
            tops[s['rfilename'].split('/')[0]].append(s)
    for name in sorted(tops):
        rows.append(dict(collection=PRETRAIN[0], name=name, location=f'{PRETRAIN[0]}@{PRETRAIN[1][:8]}/{name}', files=len(tops[name]),
                         bytes=sum(f['size'] for f in tops[name]), note=''))
    snap = api_snapshot(entries, GIFT[0])
    dirs = sorted({s['rfilename'].rsplit('/', 1)[0] for s in snap['siblings'] if s['rfilename'].endswith('/state.json')})
    for name in dirs:
        files = [s for s in snap['siblings'] if s['rfilename'].rsplit('/', 1)[0] == name]
        rows.append(dict(collection=GIFT[0] + '（训练切分）', name=name, location=f'{GIFT[0]}@{GIFT[1][:8]}/{name}', files=len(files),
                         bytes=sum(f['size'] for f in files),
                         note='GIFT-Eval 的数据目录；训练切分是各序列在测试窗口之前的部分' + ('；不在基准配置中' if name == 'jena_weather' else '')))
    for i, r in enumerate(rows, 1):
        r['id'] = f'K{i:03d}'
    return rows


def long_name(k):
    """Repository and path of a collected file in one file name (used when two files of one document share a name)."""
    parts = k.split('/')
    if parts[0] == 'github':
        repo, rest = parts[1], parts[3:]
    elif parts[0] == 'huggingface':
        repo, rest = parts[2], parts[4:]
    else:
        return Path(k).name
    return repo.split('__')[-1] + '__' + '_'.join(rest)


def documents(entries):
    out = []
    for number, title, about, patterns in DOCUMENTS:
        found = sorted(k for k in entries if any(fnmatch.fnmatch(k, p) for p in patterns) and '/_api/' not in k)
        require(found, 'No collected file for ' + number)
        for k in found:
            checked(entries, k)
        short = collections.Counter(Path(k).name for k in found)
        names = [Path(k).name if short[Path(k).name] == 1 else long_name(k) for k in found]
        require(len(set(names)) == len(names), 'Two files of one document share a name: ' + number)
        out.append(dict(id=number, title=title, about=about, files=found, names=names))
    return out


# ---------------------------------------------------------------- workbook

HEAD = Font(bold=True)
GIVEN = PatternFill('solid', fgColor='EFEFEF')
CODE = PatternFill('solid', fgColor='FFF7D6')
WRAP = Alignment(wrap_text=True, vertical='top')


def sheet(wb, title, header, rows, widths, coder_from=None, freeze='A2'):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font, c.alignment = HEAD, WRAP
        c.fill = CODE if coder_from is not None and c.column >= coder_from else GIVEN
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws.freeze_panes = freeze
    return ws


def validate(ws, column, options, first, last):
    dv = DataValidation(type='list', formula1='"' + ','.join(options) + '"', allow_blank=True, showErrorMessage=True,
                        errorTitle='取值', error='请从下拉选项中选择')
    ws.add_data_validation(dv)
    letter = openpyxl.utils.get_column_letter(column)
    dv.add(f'{letter}{first}:{letter}{last}')


def workbook(table_a, corpus, docs, path):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    notes = sheet(wb, '说明', ['编码表 v1.0（第一轮：数据集级）'], [], [120])
    for line in ('依据：《编码手册 v1.0》。冻结的设计：protocol/prevalence_design_v01.json；OSF 登记 https://osf.io/suy6g 。',
                 f'表A_基准数据集：{len(table_a)} 个条目（GIFT-Eval {sum(r["benchmark"] == "GIFT-Eval" for r in table_a)}，'
                 f'fev-bench {sum(r["benchmark"] == "fev-bench" for r in table_a)}，Chronos Benchmark II {sum(r["benchmark"] == "Chronos Benchmark II" for r in table_a)}）。'
                 '灰色列是从基准定义和数据文件中取出的，不要改动；黄色列由编码者填写。',
                 '表B_来源×模型：每个来源一行（编码者自己添加），来源键与表A一致；四个模型各一组列。',
                 f'参考_语料条目：{len(corpus)} 个语料仓库条目（Chronos datasets、Chronos datasets extra、GIFT-Eval Pretrain、GIFT-Eval 的数据目录），附文件数和大小；表B的“语料条目”填这里的编号。列在这里不代表任何模型用过它。',
                 f'参考_文档：{len(docs)} 份文档（D01–D{len(docs):02d}），文件在“文档”文件夹里。',
                 '下拉选项：状态 present / absent / undetermined；依据 documented / metadata；有序列级清单、清单完整 TRUE / FALSE；变量类别 extensive / other。',
                 '多个值用英文分号“;”隔开。无法确定的格子留空，在备注里写原因。',
                 '本表不含任何编码结果。'):
        notes.append([line])
    for row in notes.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    header_a = ['行号', '基准', '条目名（基准中的写法）', '数据位置', '基准中的信息', '序列（行）数',
                '来源键', '提供方', '测量变量', '采集网络', '来源规范编号', '版本规范编号', '变量类别', '证据', '备注']
    rows_a = [[r['id'], r['benchmark'], r['name'], r['location'], r['details'], r['series']] + [None] * 9 for r in table_a]
    ws = sheet(wb, '表A_基准数据集', header_a, rows_a, [7, 18, 30, 44, 50, 9, 14, 24, 24, 24, 20, 18, 11, 36, 30], coder_from=7, freeze='D2')
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
            c.fill = CODE if c.column >= 7 else GIVEN
    validate(ws, 13, OPTIONS['变量类别'], 2, len(rows_a) + 1)
    header_b = ['来源键', '来源说明（提供方、测量变量、采集网络）'] + [f'{m}｜{f}' for m in MODELS for f in B_FIELDS] + ['备注']
    ws = sheet(wb, '表B_来源×模型', header_b, [[None] * len(header_b) for _ in range(B_ROWS)], [14, 36] + [14, 12, 16, 12, 12, 18, 30] * len(MODELS) + [30],
               coder_from=1, freeze='C2')
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment, c.fill = WRAP, CODE
    for i, m in enumerate(MODELS):
        base = 3 + i * len(B_FIELDS)
        for j, f in enumerate(B_FIELDS):
            if f in OPTIONS:
                validate(ws, base + j, OPTIONS[f], 2, B_ROWS + 1)
    rows_k = [[r['id'], r['collection'], r['name'], r['location'], r['files'], gb(r['bytes']) if r['bytes'] is not None else None, r['note']] for r in corpus]
    ws = sheet(wb, '参考_语料条目', ['条目编号', '语料仓库', '条目名', '数据位置', '文件数', '大小（GB）', '说明'], rows_k, [9, 34, 40, 52, 8, 11, 50])
    rows_d = [[d['id'], d['title'], d['about'], '; '.join(d['names'])] for d in docs]
    ws = sheet(wb, '参考_文档', ['文档编号', '文档', '属于', '文件（在“文档”文件夹的同号子文件夹里）'], rows_d, [9, 60, 18, 80])
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# ---------------------------------------------------------------- commands

def build():
    reg = REG.verify_registered(ROOT)
    require(not MATERIAL.exists(), 'Exists already: ' + str(MATERIAL.relative_to(ROOT)))
    entries = manifest()
    table_a = gift_entries(entries) + fev_entries(entries) + chronos2_benchmark_entries(entries)
    for i, r in enumerate(table_a, 1):
        r['id'] = f'A{i:03d}'
    corpus = corpus_entries(entries)
    docs = documents(entries)
    workbook(table_a, corpus, docs, MATERIAL / WORKBOOK)
    for d in docs:
        folder = MATERIAL / '文档' / d['id']
        folder.mkdir(parents=True, exist_ok=True)
        for k, name in zip(d['files'], d['names']):
            shutil.copyfile(ROOT / RAW / k, folder / name)
    listing = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), registration=reg, script_sha256=sha(__file__),
                   table_a=dict(entries=len(table_a), by_benchmark=dict(collections.Counter(r['benchmark'] for r in table_a))),
                   corpus_entries=dict(entries=len(corpus), by_collection=dict(collections.Counter(r['collection'] for r in corpus)),
                                       bytes_listed=sum(r['bytes'] or 0 for r in corpus)),
                   documents=[dict(id=d['id'], title=d['title'], about=d['about'],
                                   files=[dict(file=k, copy=n, sha256=entries[k]['sha256'], url=entries[k]['url'], revision=entries[k].get('revision'))
                                          for k, n in zip(d['files'], d['names'])])
                              for d in docs],
                   workbook=dict(file=WORKBOOK, sha256=sha(MATERIAL / WORKBOOK)))
    (MATERIAL / 'BUILD_v1.0.json').write_text(json.dumps(listing, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(table_a=listing['table_a'], corpus_entries=listing['corpus_entries'], documents=len(docs), workbook=listing['workbook']),
                     ensure_ascii=False, indent=1))


def pack():
    reg = REG.verify_registered(ROOT)
    build_record = json.loads((MATERIAL / 'BUILD_v1.0.json').read_text(encoding='utf-8'))
    require(sha(MATERIAL / WORKBOOK) == build_record['workbook']['sha256'], 'The blank workbook changed after the build')
    needed = ['编码手册_v1.0.docx', '第二编码者说明_v1.0.docx', '编码手册_v1.0.md', '第二编码者说明_v1.0.md']
    require(all((MATERIAL / n).is_file() for n in needed), 'Write the codebook and the instructions first')
    require(not PACKAGE.exists(), 'Exists already: ' + str(PACKAGE.relative_to(ROOT)))
    PACKAGE.mkdir(parents=True)
    shutil.copyfile(MATERIAL / '第二编码者说明_v1.0.docx', PACKAGE / '1_第二编码者说明_v1.0.docx')
    shutil.copyfile(MATERIAL / '编码手册_v1.0.docx', PACKAGE / '2_编码手册_v1.0.docx')
    shutil.copyfile(MATERIAL / WORKBOOK, PACKAGE / '3_编码表_第二编码者_v1.0.xlsx')
    with zipfile.ZipFile(PACKAGE / '4_文档_v1.0.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted((MATERIAL / '文档').rglob('*')):
            if f.is_file():
                z.write(f, Path('文档') / f.relative_to(MATERIAL / '文档'))
    files = sorted(p for p in list(MATERIAL.rglob('*')) + list(PACKAGE.rglob('*')) if p.is_file() and p.name != 'MANIFEST_v1.0.json')
    out = dict(record='coding material of the prevalence study, round 1 (dataset level), version 1.0', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               registration=reg, build=dict(file='material_v1.0/BUILD_v1.0.json', sha256=sha(MATERIAL / 'BUILD_v1.0.json')), script_sha256=sha(__file__),
               files={str(p.relative_to(OUT)): sha(p) for p in files},
               not_for_publication=['material_v1.0/文档/', 'second_coder_v1.0/4_文档_v1.0.zip'],
               note='Blank material: no code of any coder. The documents are third-party copies for the coders only.')
    (OUT / 'MANIFEST_v1.0.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(package=sorted(p.name for p in PACKAGE.iterdir()), files=len(files)), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    command = (sys.argv[1:] or [''])[0]
    require(command in ('build', 'pack'), 'Usage: build | pack')
    build() if command == 'build' else pack()
