#!/usr/bin/env python3
"""Builds the package of the twenty-second addendum to https://osf.io/f8up7: the design and the code of the re-analysis of
the public Hubble evaluation table, fixed before any value of the table was read.

Writes osf_addendum_hubble_table_reanalysis_v01/: the archive to upload, README.md (uploaded beside it), the text for
the OSF form, the steps of the submission (not uploaded) and MANIFEST.json. Every file is written once.

Standard library only.   python3 scripts/build_osf_addendum_hubble_table_reanalysis_v01.py
"""
import hashlib, importlib.util, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_hubble_table_reanalysis_v01'
ZIP = FOLDER / 'Hubble_table_reanalysis_addendum_v01.zip'
OSF_FOLDER = 'addendum_hubble_table_reanalysis_v01'
SELF = 'scripts/build_osf_addendum_hubble_table_reanalysis_v01.py'
DESIGN, RECORD = 'protocol/hubble_table_reanalysis_design_v01.json', 'protocol/hubble_table_reanalysis_freeze_record_v01.json'
MEMBERS = (
    (DESIGN, 'the design, machine-readable'),
    (RECORD, 'the freeze record: time, SHA-256 of every file, what had and had not been read, the tests run at the freeze'),
    ('protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md', 'the design, English text'),
    ('protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_DRAFT_v02.md', 'the working text of the design, in Chinese'),
    ('protocol/HUBBLE_FEASIBILITY_v01.md', 'the note on what was read of the public material before the design'),
    ('evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json', 'the check of the public test-set files: items per duplication level, structure of the minimal pairs, closeness of the ELLie items'),
    ('scripts/hubble_metadata_check_v01.py', 'the script of that check'),
    ('scripts/hubble_table_reanalysis_v01.py', 'the analysis script, to be run once after the registration'),
    ('scripts/test_hubble_table_reanalysis_v01.py', 'its tests on synthetic tables'),
    ('scripts/recompute_hubble_table_reanalysis_independent_v01.py', 'the independent recomputation'),
    ('scripts/freeze_hubble_table_reanalysis_v01.py', 'the freeze script'),
    (SELF, 'the script that built this package'),
)
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs')
TITLE = ('Addendum to registration osf.io/f8up7: audit comparisons in language models pretrained with inserted test items, a re-analysis of the public Hubble '
         'evaluation table; design and code registered before any value of the table was read')


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def stamp(iso):
    return iso[:19].replace('T', ' ') + ' UTC'


def paragraphs(rec, d):
    t = d['table']
    return [
        ('Hubble (arXiv:2510.19811) pretrained pairs of language models from scratch, up to 8B parameters and 500B training tokens: a standard model on a corpus, and a '
         'perturbed model on the same corpus with test items inserted at randomly assigned numbers of duplicates (0, 1, 4, 16, 64, 256). Its repository publishes a table '
         'of evaluation results by task, model and duplication level. This addendum registers the re-analysis of that table in the terms of this project. The question, '
         'which the paper does not answer: in pretraining at this scale, by how much and in which direction is an auditor wrong who has the perturbed model alone and '
         'estimates the gain from exposure by the difference between inserted and never-inserted items, and how does that error compare with the difference between two '
         'training runs. Proposition 1 of the registered study is applied to the cells of the table. No model is run. This analysis takes the place of a comparison with a '
         'larger model of one family that the project had considered and does not do.'),
        ('What was known when the rules were fixed. Read before, from the text of the paper: inserted items are memorised from one duplicate on; never-inserted items do not '
         'improve in the perturbed models apart from small gains on PopQA and some settings of HellaSwag, and are worse on WinoGrande and a few settings of HellaSwag; on '
         'WinoGrande the minimal pair of an inserted item is answered worse than unseen items, and items inserted in one format and tested in the other lose accuracy with '
         'more duplicates; models trained on paraphrases of MMLU questions do not answer the originals; on ELLie never-inserted items exceed 50% where the standard model '
         'is near 0. Also read: the lists and licences of models and datasets, the metadata of every item of the eight test sets, the evaluation tasks, the code cells of '
         'the plotting notebook, and the column names of the table with its tasks, models, levels and metrics. Not read: any value of the columns mean and sem of the table, '
         'the figures of the appendix of the paper, any item-level output. The signs of these relations were therefore known and are not predicted; not known were their '
         'sizes, their course over the levels, what they amount to as an error of an audit, and their relation to the difference between runs. The table and the figures '
         'are public; that they were not read is a statement about this analysis.'),
        ('Rows and quantities. The evaluation scores every item once and groups the items by duplication level. For WinoGrande every row of the dataset is the first member '
         'of a minimal pair, whose second member has nearly the same wording and the opposite answer; checked on the metadata of the 8,001 rows of each format: no second '
         'member is itself a row, the inserted member is always the first, and the two formats share no pair. The table has ordinary rows (first members by their level; '
         'level 0 holds only pairs of which neither member was inserted) and rows of the second members labelled with the level of their partner. With P and S the means of '
         'the perturbed model and of its control, in points of the official metric (the outcome of the study is taken as minus the metric, and changes are reported with '
         'positive = better; ratios are unchanged): gain on inserted items g(d) = P(d) - S(d); spillover to never-inserted items s_far = P(0) - S(0); spillover to the '
         'minimal pair s_pair(d) = P_pair(d) - S_pair(d); two comparisons of an audit side by side, the ordinary held-out comparison G_far(d) = P(d) - P(0) = g - s_far + '
         'b_far and the comparison with the minimal pair G_pair(d) = P(d) - P_pair(d) = g - s_pair + b_pair, with background terms b_far = S(d) - S(0) (zero in expectation '
         'under the random assignment) and b_pair = S(d) - S_pair(d) (measured, because the inserted member is not drawn at random within the pair), and a variant that '
         'needs no control model; spillover ratios lambda = s/g and recovered shares G/g, where lambda above 0 means that the audit understates and lambda below 0 that it '
         'overstates. Further relatives: the same item in the other format, paraphrases (MMLU), and the never-inserted items of ELLie, which are minimal variants of '
         'inserted items with the same answer. One metric per test set (exact_match for PopQA, acc for the others); single levels and two pooled values.'),
        ('Contrasts and uncertainty. Primary: the perturbed against the standard model at 1B/500B, 8B/100B and 8B/500B, and the 1B/100B perturbed model against the mean of '
         'the two 1B/100B models that have insertions of another domain only (the table has no standard 1B/100B model). Secondary: the 1B/100B model with test-set '
         'insertions only, and the half-depth and double-depth models. The table gives a standard error per cell; a difference of two models on the same items is reported '
         'with the standard error under independence and its bounds from the two accuracies. Ratios are reported with intervals from 10,000 draws when the gain is at least '
         '2 points and at least twice its standard error, and marked imprecise below four standard errors or when the gain does not exceed the difference between runs. '
         'Every configuration was trained once; the scale of the difference between two runs is taken over all items of a row as the root mean square of two differences at '
         '1B/100B (the two models without test-set insertions; the two models with the same test-set insertions), and an effect exceeds it when its absolute value is '
         'larger than twice the root of the squared scale plus the squared standard error; a descriptive criterion. One check is stated in advance and is not a prediction: '
         'the background terms of the five standard models lie within two standard errors of zero in at least 90% of the cells. At the opening of the table the units are '
         'detected and the standard errors are compared with those of 0/1 outcomes over the expected numbers of items (within 2%); a row that holds another number of items '
         'sets its task aside until an amendment resolves it.'),
        (f"The design, the analysis script, its tests on synthetic tables and an independent recomputation were fixed on {stamp(rec['frozen_utc'])} (freeze record in the "
         f"archive, with the SHA-256 of every file). The table is plotting_data/testset.csv of allegro-lab/hubble at commit {t['commit']} (SHA-256 {t['sha256']}; "
         f"{t['bytes']:,} bytes, {t['rows']:,} rows). After this registration it is retrieved, read once by the script, and the result is compared with the independent "
         'recomputation. Limits stated in the design: the difference between a standard and a perturbed model is the effect of the whole insertion regimen, not of single '
         'items; one training run per configuration, with the difference between runs estimated at 1B/100B only; no item-level data, so that the standard error of a paired '
         'difference is only bounded. A later item-level evaluation of the public models is not part of this design. The result is reported with the confirmatory '
         'experiment on variants of benchmark problems (https://osf.io/p9rxs), whatever its direction.'),
    ]


def main():
    assert not FOLDER.exists(), f'{FOLDER.name} exists'
    spec = importlib.util.spec_from_file_location('words', ROOT / 'release/check_registered_words_v02.py')
    words = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(words)
    rec, d = json.loads((ROOT / RECORD).read_text()), json.loads((ROOT / DESIGN).read_text())
    assert rec['design_sha256'] == sha(DESIGN) and all(sha(rel) == h for rel, h in rec['files'].items()), 'a frozen file has changed'
    assert d['status'] == 'fixed_before_any_value_of_the_table_was_read' and len(EARLIER) == 21
    for rel, _ in MEMBERS:
        assert words.first_hit((ROOT / rel).read_text(encoding='utf-8')) is None, rel
    par = paragraphs(rec, d)
    links = ', '.join(f'https://osf.io/{x}' for x in EARLIER[:-1]) + f' and, as the twenty-first, https://osf.io/{EARLIER[-1]}'
    description = (f'Twenty-second addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: {links}. It registers, before any value '
                   'of the table was read for this study, the design and the code of a re-analysis of the evaluation table that the Hubble project (arXiv:2510.19811) '
                   'publishes for its language models pretrained from scratch with randomly inserted test items: the gain on inserted items, the spillover to '
                   'never-inserted items and to minimal pairs with the opposite answer, and the error of the comparisons an auditor would make, at every number of '
                   'duplicates, against the difference between two training runs. No model is run.')
    members = [dict(path=rel, role=role, bytes=(ROOT / rel).stat().st_size, sha256=sha(rel)) for rel, role in MEMBERS]
    readme = [f'# Twenty-second addendum to registration https://osf.io/f8up7: audit comparisons in language models pretrained with inserted test items, a re-analysis of the public Hubble evaluation table', '',
              par[0], '', par[1], '', '## Rows, quantities and signs', '', par[2], '', '## Contrasts, uncertainty and checks', '', par[3], '', '## Order and limits', '', par[4], '',
              '## Files of the archive', '', '| File | Content | SHA-256 |', '|---|---|---|'] + [f"| {m['path']} | {m['role']} | {m['sha256']} |" for m in members] + [
              '', 'The evaluation table itself is not in the archive; it is pinned by commit and SHA-256 and is retrieved after the registration.', '']
    form = ['# Text for the OSF form (copy and paste)', '', '## Registration title', TITLE, '', '## Registration description', description, '', '## Open-Ended Registration: Summary',
            '\n\n'.join(par), '', '## Metadata',
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability',
            '- License: CC-By Attribution 4.0 International', '- Tags: language models; benchmark contamination; pretraining exposure; spillover; preregistration',
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (as for the earlier addenda)',
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda', '']
    for name, text in (('README.md', '\n'.join(readme)), ('OSF_ADDENDUM_TEXT_en.md', '\n'.join(form))):
        assert words.first_hit(text) is None, (name, words.first_hit(text))
    FOLDER.mkdir()
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel, _ in MEMBERS:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, (ROOT / rel).read_bytes())
    zip_sha = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    (FOLDER / 'README.md').write_text('\n'.join(readme), encoding='utf-8')
    (FOLDER / 'OSF_ADDENDUM_TEXT_en.md').write_text('\n'.join(form), encoding='utf-8')
    readme_sha = hashlib.sha256((FOLDER / 'README.md').read_bytes()).hexdigest()
    steps = ['# 第二十二次 OSF 补登操作步骤：Hubble 公开评测表的再分析（内部说明，不上传）', '',
             '这次补登的是设计和代码，登记时评测表里的数值还没有读过。**补登生效并从 OSF 读回核对、写好登记记录之前，不取评测表、不运行分析脚本。**', '',
             f'要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`。', '',
             '0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有二十一次补登（最新的是 p9rxs），这次是第二十二次。',
             f'1. Files → OSF Storage，新建文件夹 `{OSF_FOLDER}`，进到里面上传 zip 和 README.md。以前上传的文件和文件夹都不要动。',
             '2. 核对 OSF 显示的两个文件的 SHA-256 与 `MANIFEST.json` 一致。',
             '3. Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，Create draft。',
             '4. 标题、描述、License、Subjects、Tags 按英文文件填；Summary 粘贴英文文件里 Summary 下面的全部文字（共 5 段）；数据获取声明选 “Authors have observed the data, but have not performed the proposed analyses”。',
             '5. 到 Review 页，点 Register，选 Enter registration into embargo，结束日期 2028-11-30。提交后点确认邮件里的批准链接。',
             '6. 生效后从 OSF 读回状态、标题、描述、摘要和两个文件的 SHA-256，与本地一致后写登记记录；登记记录写好之后才取评测表、运行分析脚本（只运行一次），再做独立重算。', '']
    (FOLDER / 'OSF_ADDENDUM_STEPS_zh.md').write_text('\n'.join(steps), encoding='utf-8')
    manifest = dict(addendum='twenty-second', osf_folder=OSF_FOLDER, title=TITLE, description=description, summary_paragraphs=len(par),
                    zip=dict(name=ZIP.name, bytes=ZIP.stat().st_size, sha256=zip_sha, members=members),
                    texts_sha256={n: hashlib.sha256((FOLDER / n).read_bytes()).hexdigest() for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md', 'OSF_ADDENDUM_STEPS_zh.md')},
                    text_sha256=dict(title=hashlib.sha256(TITLE.encode()).hexdigest(), description=hashlib.sha256(description.encode()).hexdigest(),
                                     summary=hashlib.sha256('\n\n'.join(par).encode()).hexdigest()),
                    lengths=dict(title=len(TITLE), description=len(description), summary=len('\n\n'.join(par))), freeze_record_sha256=sha(RECORD), design_sha256=sha(DESIGN))
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(ZIP.name, zip_sha, ZIP.stat().st_size, 'bytes,', len(members), 'members; README', readme_sha[:16], (FOLDER / 'README.md').stat().st_size, 'bytes')
    print('lengths', manifest['lengths'])


if __name__ == '__main__':
    main()
