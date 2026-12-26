#!/usr/bin/env python3
# Public copy (2026-12-23); the original, SHA-256 75de64009afc3eda1840f9a1d7787413a009c7b6f4a3ea93d439a64b6bd80d77, is not part of this release.
# The steps of a registration are worded impersonally; only such text is changed.
"""Build the OSF addendum package of amendment A of the implementation rules of the prevalence study
(osf_addendum_prevalence_rules_amendment_a_v01/), the twelfth addendum.

Run from the project root:
    python3 scripts/build_prevalence_rules_amendment_osf_v01.py

Checks the amendment (amend_prevalence_rules_v01.verify_amended()); that every archived file has the SHA-256 the amendment
record pins or records; that the archive of the eleventh addendum has the SHA-256 of its registration record and holds the
frozen versions of the amended files, the rule texts, the scripts not amended and the freeze record with the SHA-256 of the
amendment record; and that no output of the run and no registration record of the amendment exist. Refuses when the output
folder exists. Writes into a new folder the archive Prevalence_rules_amendment_a_v01.zip (sorted entries, fixed entry
times), MANIFEST.json, README.md (uploaded with the archive), OSF_ADDENDUM_TEXT_en.md (the text of the OSF form) and
OSF_ADDENDUM_STEPS_zh.md (steps; not uploaded). Then it extracts the archive of the eleventh addendum and this archive into a
temporary folder and runs verify_amended() there. Changes no other file.
"""
import hashlib
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

OUT = 'osf_addendum_prevalence_rules_amendment_a_v01'
OSF_FOLDER = 'addendum_prevalence_rules_amendment_a_v01'
ZIP_NAME = 'Prevalence_rules_amendment_a_v01.zip'
ZIP_TIME = (2026, 11, 24, 0, 0, 0)
EARLIER = ['dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng']
RULES_URL, DESIGN_URL = 'https://osf.io/9e4ng', 'https://osf.io/suy6g'
REGISTRATION = 'protocol/prevalence_rules_amendment_a_registration_record_v01.json'
ELEVENTH = REG.ARCHIVED['Prevalence_rules_v01.zip']
ELEVENTH_LOCAL = (f'{REG.ADDENDUM}/MANIFEST.json', f'{REG.ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
TESTS = FZ.TESTS + (AM.OTHER_TESTS[1], AM.OWN[1], 'scripts/test_prevalence_classify_v01.py')
DESIGN_FILES = ('scripts/prevalence_classify_v01.py', 'scripts/test_prevalence_classify_v01.py')
ROUND2_FILES = ('scripts/make_prevalence_coding_material_round2_v01.py', 'scripts/check_prevalence_coding_round2_v01.py')
TITLE = ('Addendum to registration osf.io/f8up7: amendment A to the implementation rules of the prevalence study '
         '(osf.io/9e4ng), the similarity of every evaluation series with siblings')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def plain(text):
    """OSF stores <, > and & of the form as entities; the registered fields avoid them so that they read back unchanged."""
    return re.search('[<>&]', text) is None


def summary(zsha, record_sha):
    return '\n\n'.join([
        'Amendment A was decided on 2026-11-24 (Perth time), before any identification, classification or similarity '
        'computation on real data; the consensus coding of the second (series-level) coding round was completed afterwards. '
        f'It amends the implementation rules registered as the eleventh addendum ({RULES_URL}) and their frozen '
        'implementation.',
        f'What is amended. The prevalence design ({DESIGN_URL}) reports, for every evaluation series, the similarity to its '
        'most similar sibling: daily series by the frozen daily measure in three strata (r below 0.3; at least 0.3 and below '
        '0.6; at least 0.6), other series by the descriptive similarity, reported apart (question 2 and '
        'statistics.similarity_distribution of the design). The frozen run script computed the similarity only for daily '
        'series in category S. Amendment A computes the rest, so that the implementation matches the registered design.',
        'Rule as amended. For each model, every evaluation series with at least one sibling (a corpus series of the same '
        'source confirmed as a different series in the main analysis), whatever its category, receives a similarity record. '
        'Daily evaluation series on their period grid: the frozen sibling_similarity(), the frozen daily measure at the '
        'origin of the earliest test window. Evaluation series of other intervals: the frozen similarity_descriptive() at the '
        'frequency of the evaluation series, the largest value over the siblings for which it can be computed; siblings on a '
        'placeholder axis are not computed. Not computed, with the reason recorded: an evaluation series on a placeholder '
        'axis, a daily series compared as read, or no variable class. Each record gives its kind (daily, descriptive or not '
        'computable), the largest value, the number of siblings with a computable value, the number of siblings and whether '
        'only some siblings could be computed; daily records also give the origin and the stratum, descriptive records the '
        'frequency.',
        'Computation. The descriptive similarity is approximated for all siblings (a C routine, or numpy when no compiler is '
        'available); every sibling within 1e-9 of the largest approximation, and every sibling where cancellation can occur, '
        'is recomputed with the frozen similarity_descriptive(), and the recomputed values are used, so that the reported '
        'largest value is the value of the frozen function. The evaluation series of one evaluation entry share one grid, and '
        'results are reused when the siblings of another model have the same content.',
        'Not changed. Categories, shares, the comparison with the labels, the projection and the sensitivity analyses are '
        'unchanged; the projection and the label comparison still use the daily similarity only.',
        f'The archive {OSF_FOLDER}/{ZIP_NAME} (SHA-256 {zsha}) contains the Chinese and English texts of the amendment (the '
        f'Chinese text is the complete statement), the amendment record (SHA-256 {record_sha}), the two amended scripts and '
        'their tests, the frozen versions of these four files, the amendment script, the registration-record script, their '
        'tests, the test log, and the registration record of the eleventh addendum with two files of its package that the '
        'tests read.'])


def main():
    out = ROOT / OUT
    require(not out.exists(), f'{OUT} exists; the package is built once')
    AM.verify_amended(ROOT)
    rec = json.loads((ROOT / AM.RECORD).read_text(encoding='utf-8'))
    present = [p for p in AM.OUTPUTS + (REGISTRATION,) if (ROOT / p).exists()]
    require(not present, 'Outputs of the run or the registration record of the amendment exist: ' + ', '.join(present))
    reg = json.loads((ROOT / REG.REGISTRATION).read_text(encoding='utf-8'))
    changed = list(rec['scripts'].items()) + list(rec['tests'].items())
    pinned = dict(rec['texts'], **rec['as_frozen'], **rec['recorded'], **{p: v['amended'] for p, v in changed})
    pinned[REG.REGISTRATION] = rec['amends']['registration_record']['sha256']
    pinned.update({p: reg['files'][p] for p in ELEVENTH_LOCAL})
    expected = ({AM.TEXT, AM.TEXT_EN, AM.TEST_LOG, REG.REGISTRATION} | set(ELEVENTH_LOCAL)
                | set(AM.AMENDED + AM.AMENDED_TESTS + AM.OTHER_TESTS + AM.OWN)
                | {f'{AM.AS_FROZEN}/{Path(p).name}' for p in AM.AMENDED + AM.AMENDED_TESTS})
    require(set(pinned) == expected, 'The amendment record does not cover the files of the package')
    wrong = [p for p, s in pinned.items() if not (ROOT / p).is_file() or sha(ROOT / p) != s]
    require(not wrong, 'Differ from the amendment record: ' + ', '.join(wrong))
    files = {p: sha(ROOT / p) for p in sorted(set(pinned) | {AM.RECORD})}
    require(sha(ROOT / ELEVENTH) == reg['files'][ELEVENTH], 'The archive of the eleventh addendum differs from its registration record')
    with zipfile.ZipFile(ROOT / ELEVENTH) as z:
        registered = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    copies = {f'{AM.AS_FROZEN}/{Path(p).name}': (p, v['frozen']) for p, v in changed}
    wrong = [c for c, (p, s) in copies.items() if not registered.get(p) == s == rec['as_frozen'][c]]
    require(not wrong, 'The frozen copies are not the registered files: ' + ', '.join(wrong))
    held = dict(rec['unchanged'], **{rec['amends']['freeze_record']['path']: rec['amends']['freeze_record']['sha256']})
    wrong = [p for p, s in held.items() if registered.get(p) != s]
    require(not wrong, 'Not in the archive of the eleventh addendum as recorded: ' + ', '.join(wrong))
    lines = [line for line in (ROOT / AM.TEST_LOG).read_text(encoding='utf-8').splitlines() if FZ.SUMMARY_LINE.match(line)]
    require(len(lines) == 1 and re.match(r'^\d+ passed\b', lines[0]) and not re.search('failed|error|skipped', lines[0]),
            'The test log does not report a passing run')
    passed = int(lines[0].split()[0])

    out.mkdir()
    zpath = out / ZIP_NAME
    with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            info = zipfile.ZipInfo(p, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    zsha, zbytes = sha(zpath), zpath.stat().st_size
    t, record_sha = rec['created_utc'], sha(ROOT / AM.RECORD)
    earlier = ', '.join(f'https://osf.io/{e}' for e in EARLIER)

    def rows(d):
        return '\n'.join(f'| `{p}` | `{s}` |' for p, s in d.items())
    amended = '\n'.join(f'| `{p}` | `{v["frozen"]}` | `{v["amended"]}` |' for p, v in changed)
    steps = '\n'.join(f'{i}. {s[0].upper() + s[1:]}.' for i, s in enumerate(rec['before_the_run'], 1))
    outside = ', '.join(f'`{p}` (SHA-256 `{sha(ROOT / p)}`)' for p in DESIGN_FILES + ROUND2_FILES)
    readme = f'''# {TITLE}

Amendment A was decided on 2026-11-24 (Perth time) and recorded on {t} UTC, before any identification, classification or similarity computation on real data; the consensus coding of the second (series-level) coding round was completed afterwards. It amends the implementation rules of the prevalence study registered as the eleventh addendum ({RULES_URL}) and their frozen implementation. The design is registered at {DESIGN_URL} (seventh addendum). Earlier addenda: {earlier}.

## What is amended

The design reports, for every evaluation series, the similarity to its most similar sibling (question 2 and statistics.similarity_distribution of the design). The frozen run script computed it only for daily series in category S. Amendment A computes it for every evaluation series with at least one sibling, whatever its category: daily series with the frozen sibling_similarity(), series of other intervals with the largest value of the frozen similarity_descriptive() over the siblings for which it can be computed; where no value can be computed, the record gives the reason. Categories, shares, the comparison with the labels, the projection and the sensitivity analyses are unchanged.

- Texts: `{AM.TEXT}` (Chinese, the complete statement of the amendment), SHA-256 `{rec['texts'][AM.TEXT]}`; `{AM.TEXT_EN}` (English), SHA-256 `{rec['texts'][AM.TEXT_EN]}`.
- Amendment record: `{AM.RECORD}`, SHA-256 `{record_sha}`, written once by `{AM.OWN[0]}`. It gives the frozen and the amended SHA-256 of the amended scripts and tests, the SHA-256 of the frozen copies, of the rule texts and the scripts not amended, of the freeze record and of the registration record of the eleventh addendum, and records the amendment script, the registration-record script, their tests and the test log. `verify_amended()` in `{AM.OWN[0]}` checks these files; the run script runs only when it passes and the registration records of the rules and of this amendment exist.

## Amended files

| Path | Frozen SHA-256 | Amended SHA-256 |
|---|---|---|
{amended}

The frozen versions are kept unchanged in `{AM.AS_FROZEN}/` and are part of this archive. They are byte-identical to the files of the same paths in the archive of the eleventh addendum (`{ELEVENTH}`, SHA-256 `{reg['files'][ELEVENTH]}`).

## Files not changed

| Path | SHA-256 |
|---|---|
{rows(rec['unchanged'])}

These files and the freeze record (`{FZ.RECORD}`, SHA-256 `{rec['amends']['freeze_record']['sha256']}`) are in the archive of the eleventh addendum.

## Order and conditions

{steps}

When the amendment was recorded, no output of the run existed.

## Decision

- {rec['decision']}

## Archive contents

`{ZIP_NAME}` ({len(files)} files):

| Path | SHA-256 |
|---|---|
{rows(files)}

`{REG.REGISTRATION}` is the registration record of the eleventh addendum; `{ELEVENTH_LOCAL[0]}` and `{ELEVENTH_LOCAL[1]}` are files of its package that the registration record pins and the tests read.

## How to check

- Hashes: `sha256sum` of every file against the table; the amendment record lists the same values.
- Amendment: extract the archive of the eleventh addendum and then this archive into one folder (the amended files replace the frozen ones) and run, from that folder, `python3 -c "import sys; sys.path.insert(0, 'scripts'); import amend_prevalence_rules_v01 as A; print(A.verify_amended())"`.
- Tests (fictitious data only; {passed} passed in the test log): `python3 -m pytest -q {' '.join(TESTS)}`. Besides the files of the two archives they read {outside}, which are in the archive of {DESIGN_URL} (the first two) or pinned in section 8 of the rules (the other two), and the archive and README.md of the eleventh addendum at `{REG.ADDENDUM}/`.
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    rsha = sha(out / 'README.md')
    description = (f'Twelfth addendum to registration https://osf.io/f8up7 (earlier addenda: {earlier}). Registered before '
                   'the series-level classification is run on real data, it amends the implementation rules of the '
                   f'prevalence study registered at {RULES_URL} so that every evaluation series with siblings, whatever its '
                   'category and interval, receives a record of its similarity to the most similar sibling, as the design '
                   f'registered at {DESIGN_URL} reports it; the frozen run script computed this similarity only for daily '
                   'series in category S. Categories, shares, the comparison with the labels and the projection are '
                   f'unchanged. See README.md in the folder {OSF_FOLDER}.')
    fields = dict(title=TITLE, description=description, summary=summary(zsha, record_sha))
    require(all(plain(v) for v in fields.values()), 'A registered field holds <, > or &')
    form = f'''# Text for the OSF form (copy and paste)

## Registration title
{fields['title']}

## Registration description
{fields['description']}

## Open-Ended Registration: Summary
{fields['summary']}

## Metadata
- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability
- License: CC-By Attribution 4.0 International
- Tags: time series foundation models; pretraining exposure; data contamination; benchmark overlap; preregistration
- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda
'''
    (out / 'OSF_ADDENDUM_TEXT_en.md').write_text(form, encoding='utf-8')
    require(REG.text_sections(out / 'OSF_ADDENDUM_TEXT_en.md') == fields, 'The form does not read back as written')
    require(len(EARLIER) == 11, 'The steps name eleven earlier addenda')
    paragraphs = fields['summary'].count('\n\n') + 1
    steps_zh = f'''# 普遍性研究实施规则修正 A 的 OSF 补登操作步骤（内部说明，不要上传）

这次补登的是实施规则的修正 A：每条有兄弟序列的评测序列都计算相似度。存档里是修正的中文和英文文本、修正记录、改动后的两个脚本及其测试、这四个文件的冻结版本、修正脚本、登记记录脚本及其测试、测试记录，以及第十一次补登的登记记录和它本地包里测试要读的两个文件。登记生效、核对完之前，不在真实数据上做任何认定、分类或相似度计算。

要上传的是本文件夹里的两个文件：`{ZIP_NAME}`（SHA-256 {zsha}，{zbytes} 字节，内含 {len(files)} 个文件）和 `README.md`（SHA-256 {rsha}）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）都不用上传。

0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有十一次补登（{'、'.join(EARLIER)}），这次是第十二次。数目不对就先不提交，改好描述再提交。
1. 打开项目 https://osf.io/b8yr7 ，进入 Files → OSF Storage。
2. 新建文件夹 `{OSF_FOLDER}`，进到这个文件夹里，上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。
3. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与上面两个值一致。
4. 回到项目页，点 Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，点 Create draft。
5. 元数据：标题填英文文件里的 Registration title，描述填 Registration description；License、Subjects、Tags 按英文文件里的填。点 Next，Summary 一栏粘贴英文文件里 Summary 下面的全部文字（共 {paragraphs} 段，段间空行一起粘贴）。
6. 再点 Next 到 Review 页，点 Register，选 Enter registration into embargo（保密），结束日期选 2028-11-30，和前几次一样。
7. 提交后点确认邮件里的批准链接。是否生效以 OSF 页面读回的状态为准（已批准、无待批准）；不点链接要 48 小时后才自动批准。
8. 记下新登记的链接。之后的核对：从 OSF 接口读回登记状态、标题、描述、摘要和两个存档文件的 SHA-256，与本地一致才写修正 A 的登记记录 `{REGISTRATION}`。运行脚本没有这份记录就拒绝运行。
'''
    (out / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps_zh, encoding='utf-8')
    manifest = dict(zip=dict(name=ZIP_NAME, sha256=zsha, bytes=zbytes), readme_sha256=rsha, osf_folder=OSF_FOLDER,
                    amendment_record=dict(path=AM.RECORD, sha256=record_sha, created_utc=t),
                    eleventh_addendum=dict(url=RULES_URL, archive=ELEVENTH, sha256=reg['files'][ELEVENTH]),
                    form_sha256={k: hashlib.sha256(v.encode('utf-8')).hexdigest() for k, v in fields.items()},
                    files=files, earlier_addenda=EARLIER, this_addendum=len(EARLIER) + 1)
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with zipfile.ZipFile(zpath) as z:
        require(z.namelist() == list(files) and all(
            hashlib.sha256(z.read(p)).hexdigest() == s for p, s in files.items()), 'The archive does not hold the files listed')
    with tempfile.TemporaryDirectory() as d:
        for archive in (ROOT / ELEVENTH, zpath):
            with zipfile.ZipFile(archive) as z:
                z.extractall(d)
        AM.verify_amended(Path(d))
    print(json.dumps(dict(folder=OUT, zip=manifest['zip'], readme_sha256=rsha, files=len(files),
                          form_sha256=manifest['form_sha256']), indent=1))


if __name__ == '__main__':
    main()
