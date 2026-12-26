#!/usr/bin/env python3
# Public copy (2026-12-23); the original, SHA-256 d5781b1f7c190a7364eb17730c5e66ff4cc04bd92d43e7d70291dec33b39350c, is not part of this release.
# The steps of a registration are worded impersonally; only such text is changed.
"""Build the OSF addendum package of the frozen prevalence design (osf_addendum_prevalence_v01/).

Run from the project root:
    python3 scripts/build_prevalence_osf_addendum_v01.py

Checks the prevalence freeze (freeze_prevalence_design_v01.verify_frozen()) and that every archived file has the SHA-256
the freeze record pins or records; refuses when the output folder exists. Writes into a new folder the archive
Prevalence_design_v01.zip (sorted entries, fixed entry times), MANIFEST.json, README.md (uploaded with the archive),
OSF_ADDENDUM_TEXT_en.md (the text of the OSF form) and OSF_ADDENDUM_STEPS_zh.md (steps; not uploaded). Changes no other file.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_prevalence_design_v01 as FZ

OUT = 'osf_addendum_prevalence_v01'
OSF_FOLDER = 'addendum_prevalence_v01'
ZIP_NAME = 'Prevalence_design_v01.zip'
ZIP_TIME = (2026, 11, 18, 0, 0, 0)
EARLIER = ['dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu']
PINNED = (FZ.RECORD, FZ.DESIGN, FZ.TEXT, FZ.SCRIPT)
RECORDED = (FZ.TESTS + (FZ.CASE_SCRIPT,) + FZ.OWN + (FZ.TEST_LOG, FZ.REVIEW_CASES) + tuple(f'{FZ.REVIEWED}/{n}' for n in FZ.REVIEWED_SHA))
AFTER = FZ.EVIDENCE + '/AFTER_FREEZE_TESTS_v01.log'
FILES = PINNED + RECORDED + (AFTER,)
IMPORTED = ('scripts/analyze_tpami_main_wiki_v01.py', 'scripts/analyze_tpami_domain_v01.py')
SECOND_CODER = ('The second coder was determined on 2026-11-18, before this registration, and is anonymous in this registration '
                'and in the public records.')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def main():
    out = ROOT / OUT
    require(not out.exists(), f'{OUT} exists; the package is built once')
    FZ.verify_frozen(ROOT)
    rec = json.loads((ROOT / FZ.RECORD).read_text(encoding='utf-8'))
    design = json.loads((ROOT / FZ.DESIGN).read_text(encoding='utf-8'))
    pinned = {rec[k]['path']: rec[k]['sha256'] for k in ('design', 'script', 'text')}
    for p in FILES:
        require((ROOT / p).is_file(), f'Missing {p}')
    for p, s in list(pinned.items()) + list(rec['recorded'].items()):
        require(sha(ROOT / p) == s, f'{p} differs from the freeze record')
    log = (ROOT / AFTER).read_text(encoding='utf-8')
    require(rec['created_utc'] in log and '69 passed' in log and 'failed' not in log, 'The after-freeze test log is not the passing run')
    files = {p: sha(ROOT / p) for p in sorted(FILES)}
    out.mkdir()
    zpath = out / ZIP_NAME
    with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(FILES):
            info = zipfile.ZipInfo(p, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    zsha, zbytes = sha(zpath), zpath.stat().st_size
    t = rec['created_utc']
    earlier = ', '.join(f'https://osf.io/{e}' for e in EARLIER)
    imported = ', '.join(f'`{p}` (SHA-256 `{sha(ROOT / p)}`)' for p in IMPORTED)
    table = '\n'.join(f'| `{p}` | `{s}` |' for p, s in files.items())
    decisions = '\n'.join(f'- {d}' for d in rec['decisions'])
    readme = f'''# Addendum to registration osf.io/f8up7: prevalence of benchmark-series siblings in the pretraining corpora of time-series foundation models

Frozen on {t} UTC, before any corpus description, training record or benchmark list was opened, and before the OSF registration of this addendum. Earlier addenda: {earlier}.

## What is fixed here

- Design: `{FZ.DESIGN}`, SHA-256 `{rec['design']['sha256']}`, status `{design['status']}`. It holds every rule; the Chinese text `{FZ.TEXT}` (SHA-256 `{rec['text']['sha256']}`) describes the same rules.
- Classification script: `{FZ.SCRIPT}`, SHA-256 `{rec['script']['sha256']}`: identity, coverage records, possible time classes, categories, bounds, projection and similarity; every rule is executable.
- Freeze record: `{FZ.RECORD}`, SHA-256 `{sha(ROOT / FZ.RECORD)}`. It pins the design, the script and the Chinese text (checked by `verify_frozen()` in `{FZ.OWN[0]}`) and records the SHA-256 of the tests, the freeze script, the review-case script, the test log, the review-case outputs and the copies of the last draft as reviewed (draft v06). Against those copies the script differs only in the status line of its module docstring (the code is identical, checked at the freeze), the Chinese text in its title, opening paragraph and the section of the decisions, and the design in its status and frozen time.

## The study

- Questions: (1) the share of the evaluation series of three common time-series benchmarks whose original source is in the pretraining corpus of each of four public foundation models, by category: the same series with target overlap (X), strictly earlier (E), later without overlap (F) or with undetermined time (T); undetermined at series level (I); siblings only, other series of the source (S); dataset level only (D); absent (N); undetermined source (U); (2) the similarity between evaluation series and their most similar sibling; (3) a projection, by scenario, of the sibling effect on evaluations restricted to unseen series, in units of the total effect tau of exposure measured in this study (a projection, not a measurement).
- Scope: {', '.join(design['scope']['models'])} (models whose training corpus is publicly described); {', '.join(design['scope']['benchmarks'])}; every dataset and series of each benchmark is counted.
- Identity: the same series by equal canonical identifiers, checkable against the source, or by identical values (at least 128 valid common timestamps, agreement on at least 99% of them, at least 16 distinct values); a different series only on entity evidence (two different canonical identifiers). Identical values under two different canonical identifiers are an identity conflict: different only when the source confirms two entities, otherwise undetermined and outside every determined count. Disagreeing values alone never establish a different series; a flag at 50% agreement is used in a pre-specified sensitivity analysis only.
- Time: every coverage record of a corpus copy counts (its own data, metadata, training records) and contradicting records are refused. Each present series has a set of possible time classes; X, E and F are used only when determined. Lower bounds count determined classes; upper bounds count every series for which a class is possible. Shares are reported by series and with equal dataset weights.
- Similarity: the frozen daily measure of this study's worlds, at the forecast origin of the earliest test window of each series; other frequencies descriptive only.
- Projection: one scenario per measurement of the stratum-wise sibling spillover ratio (domain, model family, policy, batch); the main table uses confirmed unseen daily series; series of undetermined status enter a separate sensitivity scenario; signs are kept.

## Order and conditions

1. The design, the script and the Chinese text were frozen at {t} UTC; none of {', '.join(f'`{p}`' for p in FZ.ABSENT)} existed.
2. {SECOND_CODER} The two coders code independently the correspondence of datasets to sources, the canonical identifiers, the distinct entities confirmed by the sources, list completeness, the coverage records and the variable class; every disagreement and every identity conflict is recorded with its resolution and basis.
3. Corpus descriptions, training records and benchmark lists are opened only after this registration is effective and the files of this folder, downloaded from OSF, have the SHA-256 given here; the registration record `protocol/prevalence_registration_record_v01.json` states this.
4. The series-level classification and the similarity are computed by the frozen script and recomputed independently; lists, coding tables, scripts and results are published.

## Decisions of 2026-11-18

{decisions}

## Access note

{design['access_note']}

## Archive contents

`{ZIP_NAME}` ({len(files)} files):

| Path | SHA-256 |
|---|---|
{table}

## How to check

- Hashes: `sha256sum` of every file against the table; the freeze record lists the same values for the files it pins and records.
- Freeze: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import freeze_prevalence_design_v01 as F; print(F.verify_frozen())"` from the project root.
- Tests: `python3 -m pytest -q scripts/test_prevalence_classify_v01.py scripts/test_freeze_prevalence_design_v01.py` (fictitious lists only). The test of the frozen daily similarity imports {imported}, which are part of the study's earlier materials and not of this archive.
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    rsha = sha(out / 'README.md')
    form = f'''# Text for the OSF form (copy and paste)

## Registration title
Addendum to osf.io/f8up7: prevalence of benchmark-series siblings in the pretraining corpora of time-series foundation models

## Registration description
Seventh addendum to registration https://osf.io/f8up7 (earlier addenda: {earlier}). Registered before any corpus description, training record or benchmark list is opened, it fixes the design, the coding rules and the classification script of a descriptive study: how often the evaluation series of three common time-series benchmarks, or other series of their sources (siblings), are in the pretraining corpora of four public foundation models, with bounds, and a projection by scenario of the sibling effect measured in this study. See README.md in the folder {OSF_FOLDER}.

## Open-Ended Registration: Summary
This addendum to registration https://osf.io/f8up7 fixes, before any corpus description, training record or benchmark list is opened, the design and the classification script of a descriptive study within a study of pretraining exposure in time-series foundation models: how often the evaluation series of {', '.join(design['scope']['benchmarks'])}, or other series of their sources (siblings), are in the pretraining corpora of {', '.join(design['scope']['models'])}. The design (protocol/prevalence_design_v01.json, SHA-256 {rec['design']['sha256']}), the classification script and the Chinese text were frozen on {t} UTC (freeze record SHA-256 {sha(ROOT / FZ.RECORD)}). Each evaluation series is classified for each model into exclusive categories: undetermined source, absent, dataset level only, the same series with target overlap, strictly earlier or later without overlap (each only when determined), the same series with undetermined time, undetermined at series level, and siblings only. Shares are reported with lower bounds from determined classes and upper bounds from every class the evidence allows, by series and with equal dataset weights. Identity rests on canonical identifiers checkable against the source and on identical values (at least 128 valid common timestamps, 99% agreement, 16 distinct values); disagreeing values never establish a different series, and identical values under two canonical identifiers are an identity conflict resolved only by the source; a 50% agreement flag is used in a pre-specified sensitivity analysis only. Every coverage record of a corpus copy counts, and contradicting records are refused. The similarity to the most similar sibling uses the frozen daily measure of this study at the forecast origin of the earliest test window. The sibling effect on evaluations restricted to unseen series is projected by scenario in units of the exposure effect measured in this study, with a separate sensitivity scenario for series of undetermined status. The second coder was determined before this registration and is anonymous. Lists are opened only after this registration is effective. The archive {OSF_FOLDER}/{ZIP_NAME} (SHA-256 {zsha}) contains the design, the freeze record, the scripts, their tests, the test logs before and after the freeze, the review-case outputs and the reviewed copies of the last draft.

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time series foundation models; pretraining exposure; data contamination; benchmark overlap; preregistration
- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda
'''
    (out / 'OSF_ADDENDUM_TEXT_en.md').write_text(form, encoding='utf-8')
    steps = f'''# 普遍性设计的 OSF 补登操作步骤（内部说明，不要上传）

这次补登的是普遍性统计的冻结设计。登记生效、文件核对完之前，不打开任何语料或基准清单。

要上传的是本文件夹里的两个文件：`{ZIP_NAME}`（SHA-256 {zsha}，{zbytes} 字节）和 `README.md`（SHA-256 {rsha}）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）都不用上传。

0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有六次补登（{'、'.join(EARLIER)}），这次是第七次。数目不对就先不提交，改好描述再提交。
1. 打开项目 https://osf.io/b8yr7 ，进入 Files → OSF Storage。
2. 新建文件夹 `{OSF_FOLDER}`，进到这个文件夹里，上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。
3. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与上面两个值一致。
4. 回到项目页，点 Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，点 Create draft。
5. 元数据：标题填英文文件里的 Registration title，描述填 Registration description；License、Subjects、Tags 按英文文件里的填。点 Next，Summary 一栏粘贴英文文件里的 Summary 整段。
6. 再点 Next 到 Review 页，点 Register，选 Enter registration into embargo（保密），结束日期选 2028-11-30，和前几次一样。
7. 提交后点确认邮件里的批准链接。是否生效以 OSF 页面读回的状态为准（已批准、无待批准），不以点了链接为准；不点链接要 48 小时后才自动批准。
8. 记下新登记的链接。从 OSF 读回登记状态，确认已批准、无待批准后，下载登记存档里的两个文件重算 SHA-256，与本地一致才写登记记录 `protocol/prevalence_registration_record_v01.json`。这一步做完之前，不打开任何语料或基准清单。
'''
    (out / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps, encoding='utf-8')
    manifest = dict(zip=dict(name=ZIP_NAME, sha256=zsha, bytes=zbytes), readme_sha256=rsha, osf_folder=OSF_FOLDER,
                    freeze_record=dict(path=FZ.RECORD, sha256=sha(ROOT / FZ.RECORD), created_utc=t), files=files)
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with zipfile.ZipFile(zpath) as z:
        require(sorted(z.namelist()) == sorted(files) and all(
            hashlib.sha256(z.read(p)).hexdigest() == s for p, s in files.items()), 'The archive does not hold the files listed')
    print(json.dumps(dict(folder=OUT, zip=manifest['zip'], readme_sha256=rsha, files=len(files)), indent=1))


if __name__ == '__main__':
    main()
