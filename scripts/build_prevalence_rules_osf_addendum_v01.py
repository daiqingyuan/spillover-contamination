#!/usr/bin/env python3
# Public copy (2026-12-23); the original, SHA-256 172654ed2a20b2e25bc09ed2e3efe33bd6f976af3573b5d2d5b7a5d7514ef155, is not part of this release.
# The steps of a registration are worded impersonally; only such text is changed.
"""Build the OSF addendum package of the frozen implementation rules of the prevalence study
(osf_addendum_prevalence_rules_v01/).

Run from the project root:
    python3 scripts/build_prevalence_rules_osf_addendum_v01.py

Checks the freeze (freeze_prevalence_rules_v01.verify_frozen()) and that every archived file has the SHA-256 the freeze
record pins or records; refuses when the output folder exists. Writes into a new folder the archive
Prevalence_rules_v01.zip (sorted entries, fixed entry times), MANIFEST.json, README.md (uploaded with the archive),
OSF_ADDENDUM_TEXT_en.md (the text of the OSF form) and OSF_ADDENDUM_STEPS_zh.md (steps; not uploaded). Changes no other file.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402

OUT = 'osf_addendum_prevalence_rules_v01'
OSF_FOLDER = 'addendum_prevalence_rules_v01'
ZIP_NAME = 'Prevalence_rules_v01.zip'
ZIP_TIME = (2026, 11, 24, 0, 0, 0)
EARLIER = ['dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4']
AFTER = FZ.EVIDENCE + '/AFTER_FREEZE_TESTS_v01.log'
PINNED = (FZ.RECORD, FZ.TEXT, FZ.TEXT_EN) + FZ.SCRIPTS
RECORDED = FZ.TESTS + FZ.OWN + (FZ.TEST_LOG,)
FILES = PINNED + RECORDED + (FZ.DRAFT, FZ.DRAFT_EN, AFTER)
OUTSIDE = ('scripts/prevalence_classify_v01.py', 'scripts/make_prevalence_coding_material_round2_v01.py',
           'scripts/check_prevalence_coding_round2_v01.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def description(text_en):
    """The Description section of the English OSF text."""
    i = text_en.index('## Description')
    return text_en[i + len('## Description'):].strip()


def main():
    out = ROOT / OUT
    require(not out.exists(), f'{OUT} exists; the package is built once')
    rec = FZ.verify_frozen(ROOT)
    for p in FILES:
        require((ROOT / p).is_file(), f'Missing {p}')
    pinned = {rec['text']['path']: rec['text']['sha256'], rec['text_en']['path']: rec['text_en']['sha256'], **rec['scripts']}
    reviewed = {rec['text']['reviewed']: rec['text']['reviewed_sha256'], rec['text_en']['reviewed']: rec['text_en']['reviewed_sha256']}
    for p, s in list(pinned.items()) + list(rec['recorded'].items()) + list(reviewed.items()):
        require(sha(ROOT / p) == s, f'{p} differs from the freeze record')
    log = (ROOT / AFTER).read_text(encoding='utf-8')
    require(rec['created_utc'] in log and '127 passed' in log and 'failed' not in log, 'The after-freeze test log is not the passing run')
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
    text_en = (ROOT / FZ.TEXT_EN).read_text(encoding='utf-8')
    title = text_en[text_en.index('## Title') + len('## Title'):text_en.index('## Description')].strip()
    earlier = ', '.join(f'https://osf.io/{e}' for e in EARLIER)
    table = '\n'.join(f'| `{p}` | `{s}` |' for p, s in files.items())
    inputs = '\n'.join(f'| `{p}` | `{s}` |' for p, s in rec['inputs'].items())
    outside = ', '.join(f'`{p}` (SHA-256 `{sha(ROOT / p)}`)' for p in OUTSIDE)
    decisions = '\n'.join(f'- {d}' for d in rec['decisions'])
    steps = '\n'.join(f'{i}. {s[0].upper() + s[1:]}.' for i, s in enumerate(rec['before_the_run'], 1))
    readme = f'''# {title}

Frozen on {t} UTC, before the OSF registration of this addendum, before the returned round-2 table of the second coder was opened and before any identification or classification on real data. Earlier addenda: {earlier}. The design this addendum implements is registered at https://osf.io/suy6g (seventh addendum); its frozen classification script is used unchanged.

## What is fixed here

- Rules, Chinese text: `{FZ.TEXT}`, SHA-256 `{rec['text']['sha256']}`: sections 1 (comparison with documented leakage labels) to 11. OSF text in English: `{FZ.TEXT_EN}`, SHA-256 `{rec['text_en']['sha256']}`; the Chinese text is the complete statement of the rules.
- Implementation: {', '.join(f'`{p}` (SHA-256 `{s}`)' for p, s in rec['scripts'].items())}. They read the coding and the data, compute the frozen identity rule through the exact reduction of section 7 and pass each evaluation series to the frozen classify().
- Freeze record: `{FZ.RECORD}`, SHA-256 `{sha(ROOT / FZ.RECORD)}`. It pins the two texts and the four scripts (checked by `verify_frozen()` in `{FZ.OWN[0]}`), records the SHA-256 of the tests, the freeze script and the test log, the reviewed drafts v03 and the fixed inputs of section 8. The frozen texts differ from the reviewed drafts in the title, the status paragraph, section 11 and the version notes (Chinese) and in the first line (English); the freeze script writes them from the drafts and its tests check that nothing else changes.

## Fixed inputs (section 8 of the text)

| Path | SHA-256 |
|---|---|
{inputs}

The four fev-bench result files are pinned by their git blob SHA in section 8 and had not been retrieved at the freeze.

## Order and conditions

{steps}

At the freeze none of {', '.join(f'`{p}`' for p in rec['absent_at_freeze'])} existed. An input check on the first coder's round-2 coding had read the data and counted series only (section 10 of the text).

## Decisions

{decisions}

## Archive contents

`{ZIP_NAME}` ({len(files)} files):

| Path | SHA-256 |
|---|---|
{table}

## How to check

- Hashes: `sha256sum` of every file against the table; the freeze record lists the same values for the files it pins and records.
- Freeze: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import freeze_prevalence_rules_v01 as F; print(F.verify_frozen())"` from the project root.
- Tests (fictitious data only): `python3 -m pytest -q scripts/test_prevalence_rules_v01.py scripts/test_prevalence_engine_v01.py scripts/test_prevalence_inputs_v01.py scripts/test_prevalence_run_v01.py scripts/test_freeze_prevalence_rules_v01.py`. They import {outside}, which are part of the registered design and of the round-2 coding material (section 8) and not of this archive.
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    rsha = sha(out / 'README.md')
    summary = description(text_en) + f' The archive {OSF_FOLDER}/{ZIP_NAME} (SHA-256 {zsha}) contains the two texts, the reviewed drafts, the freeze record (SHA-256 {sha(ROOT / FZ.RECORD)}), the four scripts, their tests, the freeze script and the test logs before and after the freeze.'
    form = f'''# Text for the OSF form (copy and paste)

## Registration title
{title}

## Registration description
Eleventh addendum to registration https://osf.io/f8up7 (earlier addenda: {earlier}). Registered before the series-level classification is run on real data, it fixes the implementation rules of the prevalence study registered at https://osf.io/suy6g (time points, published precision, target windows, copy scopes and the exact reduction through which the frozen classification functions are applied), with the implementation and its tests, and pre-specifies a comparison between the leakage labels documented for the four models and the series-level categories. See README.md in the folder {OSF_FOLDER}.

## Open-Ended Registration: Summary
{summary}

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time series foundation models; pretraining exposure; data contamination; benchmark overlap; preregistration
- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda
'''
    (out / 'OSF_ADDENDUM_TEXT_en.md').write_text(form, encoding='utf-8')
    count = len(EARLIER)
    steps_zh = f'''# 普遍性研究实施规则的 OSF 补登操作步骤（内部说明，不要上传）

这次补登的是普遍性研究序列级判定的实施规则（中文和英文文本）、实施脚本和测试。登记生效、文件核对完之前，不在真实数据上做任何认定或分类，也不取回 fev 结果文件。

要上传的是本文件夹里的两个文件：`{ZIP_NAME}`（SHA-256 {zsha}，{zbytes} 字节，内含 {len(files)} 个文件）和 `README.md`（SHA-256 {rsha}）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）都不用上传。

0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有十次补登（{'、'.join(EARLIER)}），这次是第十一次。数目不对就先不提交，改好描述再提交。
1. 打开项目 https://osf.io/b8yr7 ，进入 Files → OSF Storage。
2. 新建文件夹 `{OSF_FOLDER}`，进到这个文件夹里，上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。
3. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与上面两个值一致。
4. 回到项目页，点 Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，点 Create draft。
5. 元数据：标题填英文文件里的 Registration title，描述填 Registration description；License、Subjects、Tags 按英文文件里的填。点 Next，Summary 一栏粘贴英文文件里的 Summary 整段。
6. 再点 Next 到 Review 页，点 Register，选 Enter registration into embargo（保密），结束日期选 2028-11-30，和前几次一样。
7. 提交后点确认邮件里的批准链接。是否生效以 OSF 页面读回的状态为准（已批准、无待批准）；不点链接要 48 小时后才自动批准。
8. 记下新登记的链接。之后的核对：从 OSF 读回登记状态；下载登记存档里的 zip，重算其中冻结记录、两份规则文本和四个脚本的 SHA-256，与本地一致才写登记记录 `protocol/prevalence_rules_registration_record_v01.json`。运行脚本没有这份记录就拒绝运行。
'''
    (out / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps_zh, encoding='utf-8')
    manifest = dict(zip=dict(name=ZIP_NAME, sha256=zsha, bytes=zbytes), readme_sha256=rsha, osf_folder=OSF_FOLDER,
                    freeze_record=dict(path=FZ.RECORD, sha256=sha(ROOT / FZ.RECORD), created_utc=t), files=files,
                    earlier_addenda=EARLIER, this_addendum=count + 1)
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with zipfile.ZipFile(zpath) as z:
        require(sorted(z.namelist()) == sorted(files) and all(
            hashlib.sha256(z.read(p)).hexdigest() == s for p, s in files.items()), 'The archive does not hold the files listed')
    print(json.dumps(dict(folder=OUT, zip=manifest['zip'], readme_sha256=rsha, files=len(files)), indent=1))


if __name__ == '__main__':
    main()
