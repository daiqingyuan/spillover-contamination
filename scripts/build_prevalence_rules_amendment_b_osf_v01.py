#!/usr/bin/env python3
# Public copy (2026-12-23); the original, SHA-256 212116942ac42de5bc2b6eea844912a124d07938ade4c7181b64fe4cc1640b1b, is not part of this release.
# The steps of a registration are worded impersonally; only such text is changed.
"""Build the OSF addendum package of amendment B of the implementation rules of the prevalence study
(osf_addendum_prevalence_rules_amendment_b_v01/), the thirteenth addendum.

Run from the project root:
    python3 scripts/build_prevalence_rules_amendment_b_osf_v01.py

Checks the amendment (amend_prevalence_rules_b_v01.verify_amended_b()); that every archived file has the SHA-256 the
amendment record pins or records; that the archive of the twelfth addendum has the SHA-256 of its registration record and
holds the versions of amendment A of the amended scripts; and that no registration record of amendment B exists. Refuses
when the output folder exists. Writes into a new folder the archive Prevalence_rules_amendment_b_v01.zip (sorted entries,
fixed entry times), MANIFEST.json, README.md (uploaded with the archive), OSF_ADDENDUM_TEXT_en.md (the text of the OSF form)
and OSF_ADDENDUM_STEPS_zh.md (steps; not uploaded). Then it extracts the archives of the eleventh, twelfth and thirteenth
addenda into a temporary folder, in this order, and runs verify_amended_b() there. Changes no other file.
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
import amend_prevalence_rules_b_v01 as AMB  # noqa: E402
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_amendment_a_registration_v01 as RA  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

OUT = 'osf_addendum_prevalence_rules_amendment_b_v01'
OSF_FOLDER = 'addendum_prevalence_rules_amendment_b_v01'
ZIP_NAME = 'Prevalence_rules_amendment_b_v01.zip'
ZIP_TIME = (2026, 11, 24, 0, 0, 0)
EARLIER = ['dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7']
A_URL, RULES_URL = 'https://osf.io/y42m7', 'https://osf.io/9e4ng'
REGISTRATION = 'protocol/prevalence_rules_amendment_b_registration_record_v01.json'
ELEVENTH = REG.ARCHIVED['Prevalence_rules_v01.zip']
TWELFTH = RA.ARCHIVED[RA.ZIP_NAME]
TITLE = ('Addendum to registration osf.io/f8up7: amendment B to the implementation rules of the prevalence study '
         '(osf.io/y42m7), the 50% flag of comparisons by position and two computations with array operations')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def plain(text):
    """OSF stores <, > and & of the form as entities; the registered fields avoid them so that they read back unchanged."""
    return re.search('[<>&]', text) is None


def summary(zsha, record_sha, recompute, passed):
    return '\n\n'.join([
        'Amendment B was decided on 2026-11-24 (Perth time), during the first run of the series-level classification and '
        f'before any aggregation of its records. It amends the implementation scripts of amendment A, registered as the '
        f'twelfth addendum ({A_URL}).',
        'What is amended. First, the 50% flag of pairs compared by position. The check of the run (section 7, item 5) found '
        'that for one evaluation series of the source BOM_WEATHER the sensitivity analysis differed from the frozen '
        'classification (sibling flag), and the run stopped, as designed. The implementation flagged copies compared by '
        'position as diverging when their values disagree, while under section 2.4 such a copy gives its own data only when '
        'aligned, and then agrees on at least 99% of the positions: the frozen identity rule never flags it. For an '
        'incomplete list the search for a diverging copy stops at the first one found, so a copy compared by position '
        'stopped it before a diverging copy compared by timestamp was found. Second, the speed of two computations: the '
        'source M4_COMP (about 147,000 evaluation series, 53,000 to 100,000 corpus copies without usable identifiers for '
        'each of three models) could not be completed, because members() checked every copy of undetermined identity for a '
        'training record in a Python loop and _find_diverging() computed every batch of copies when no pair could reach 128 '
        'common readings.',
        'Computation as amended. For a pair compared by position the 50% flag is 0, as the frozen identity rule decides for '
        'the copy as given to it; identity states are computed as before. members() selects the same copies from a boolean '
        'array of the trained copies, computed once per model. _find_diverging() keeps the batches, their order and every '
        'flag; a batch in which every flag can only be 0 gets the flag 0 directly.',
        'Not changed. The rule texts, the frozen classification functions, the rules of amendment A, the content and format '
        'of the records and the other scripts are unchanged.',
        f'Checks. Tests on fictitious data ({passed} passed): without comparisons by position, members(), _find_diverging() '
        'and classify_source() give the results of the versions of amendment A, kept unchanged in the archive; with '
        'comparisons by position, the case that stopped the run is reproduced (the check fails with amendment A and passes '
        'with amendment B) and the results equal the frozen classification given every copy. '
        f'{recompute["compared"]:,} records already computed in the first run, from {len(recompute["sources"])} sources, '
        'were recomputed with amendment B and compared record by record with those of amendment A: all equal; the evaluation '
        'series that stopped the run passes the check with amendment B; the recomputed records were not written to the run.',
        'Order. Amendment B is installed after this registration is effective and its registration record is written. The '
        'records computed with amendment A for the four sources with pairs compared by position (M4_COMP, BOM_WEATHER, '
        'CIF2016, M3_COMP) are moved out of the run and kept, and these sources are computed again with amendment B; the '
        'records of the other sources are kept.',
        f'The archive {OSF_FOLDER}/{ZIP_NAME} (SHA-256 {zsha}) contains the Chinese and English texts of the amendment (the '
        f'Chinese text is the complete statement), the amendment record (SHA-256 {record_sha}), the two amended scripts, their '
        'versions of amendment A, the amended engine test and its version of amendment A, the new test, the changed test of '
        'the registration record of amendment A, the amendment '
        'script and its test, the recomputation record, the test log, and the registration record of amendment A with the '
        'script that wrote it.'])


def main():
    out = ROOT / OUT
    require(not out.exists(), f'{OUT} exists; the package is built once')
    AMB.verify_amended_b(ROOT)
    rec = json.loads((ROOT / AMB.RECORD).read_text(encoding='utf-8'))
    require(not (ROOT / REGISTRATION).exists(), f'{REGISTRATION} exists')
    pinned = dict(rec['texts'], **rec['as_amended_a'], **rec['recorded'], **{p: v['amended_b'] for p, v in rec['scripts'].items()},
                  **{p: v['amended_b'] for p, v in rec['tests'].items()})
    pinned[RA.REGISTRATION] = rec['amends']['amendment_a_registration']['sha256']
    expected = ({AMB.TEXT, AMB.TEXT_EN, AMB.RECOMPUTE, AMB.TEST_LOG, RA.REGISTRATION} | set(AMB.AMENDED + AMB.AMENDED_TESTS)
                | set(AMB.NEW_TESTS + AMB.CHANGED_TESTS + AMB.OTHER + AMB.OWN)
                | {f'{AMB.AS_AMENDED_A}/{Path(p).name}' for p in AMB.AMENDED + AMB.AMENDED_TESTS})
    require(set(pinned) == expected, 'The amendment record does not cover the files of the package')
    wrong = [p for p, s in pinned.items() if not (ROOT / p).is_file() or sha(ROOT / p) != s]
    require(not wrong, 'Differ from the amendment record: ' + ', '.join(wrong))
    files = {p: sha(ROOT / p) for p in sorted(set(pinned) | {AMB.RECORD})}
    ra = json.loads((ROOT / RA.REGISTRATION).read_text(encoding='utf-8'))
    require(sha(ROOT / TWELFTH) == ra['files'][TWELFTH], 'The archive of the twelfth addendum differs from its registration record')
    with zipfile.ZipFile(ROOT / TWELFTH) as z:
        registered = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    wrong = [c for c in rec['as_amended_a'] if registered.get(f'scripts/{Path(c).name}') != rec['as_amended_a'][c]]
    require(not wrong, 'The as-amended-A copies are not the files of the twelfth archive: ' + ', '.join(wrong))
    lines = [line for line in (ROOT / AMB.TEST_LOG).read_text(encoding='utf-8').splitlines() if FZ.SUMMARY_LINE.match(line)]
    require(len(lines) == 1 and re.match(r'^\d+ passed\b', lines[0]) and not re.search('failed|error|skipped', lines[0]),
            'The test log does not report a passing run')
    passed = int(lines[0].split()[0])
    recompute = json.loads((ROOT / AMB.RECOMPUTE).read_text(encoding='utf-8'))

    out.mkdir()
    zpath = out / ZIP_NAME
    with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            info = zipfile.ZipInfo(p, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    zsha, zbytes = sha(zpath), zpath.stat().st_size
    t, record_sha = rec['created_utc'], sha(ROOT / AMB.RECORD)
    earlier = ', '.join(f'https://osf.io/{e}' for e in EARLIER)

    def rows(d):
        return '\n'.join(f'| `{p}` | `{s}` |' for p, s in d.items())
    amended = '\n'.join(f'| `{p}` | `{v["amended_a"]}` | `{v["amended_b"]}` |'
                        for p, v in list(rec['scripts'].items()) + list(rec['tests'].items()))
    steps = '\n'.join(f'{i}. {s[0].upper() + s[1:]}.' for i, s in enumerate(rec['before_the_run'], 1))
    per_source = '\n'.join(f"| {s['source']} | {s['records_in_run1']:,} | {s['compared']} | {s['equal']} |" for s in recompute['sources'])
    readme = f'''# {TITLE}

Amendment B was decided on 2026-11-24 (Perth time) and recorded on {t} UTC, during the first run of the series-level classification and before any aggregation of its records. It amends the implementation scripts of amendment A, registered as the twelfth addendum ({A_URL}); the implementation rules are registered as the eleventh addendum ({RULES_URL}) and the design at https://osf.io/suy6g. Earlier addenda: {earlier}.

## What is amended

For a pair compared by position the 50% flag of the sensitivity analysis is 0, as section 2.4 of the rules and the frozen identity rule give it; the check of the first run (section 7, item 5) had found a difference from the frozen classification in the source BOM_WEATHER, and the run had stopped. members() and _find_diverging() of the run are computed with array operations; without comparisons by position the copies selected, the batches searched for the 50% flag, every flag set and every record are those of amendment A. The sources with pairs compared by position (M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) are computed again with amendment B. The rule texts, the frozen classification functions and the rules of amendment A are unchanged.

- Texts: `{AMB.TEXT}` (Chinese, the complete statement of the amendment), SHA-256 `{rec['texts'][AMB.TEXT]}`; `{AMB.TEXT_EN}` (English), SHA-256 `{rec['texts'][AMB.TEXT_EN]}`.
- Amendment record: `{AMB.RECORD}`, SHA-256 `{record_sha}`, written once by `{AMB.OWN[0]}`. `verify_amended_b()` checks the frozen texts, the scripts not amended, the texts and tests of amendment A, the amended scripts, the texts of amendment B and the versions of amendment A; the run script runs only when it passes and the registration records of the rules, of amendment A and of amendment B exist.

## Amended files

| Path | SHA-256, amendment A | SHA-256, amendment B |
|---|---|---|
{amended}

The versions of amendment A are kept unchanged in `{AMB.AS_AMENDED_A}/` and are part of this archive; they are byte-identical to the files of the same name in the archive of the twelfth addendum (`{TWELFTH}`, SHA-256 `{ra['files'][TWELFTH]}`).

## Checks

- Tests on fictitious data (`{AMB.NEW_TESTS[0]}`): without comparisons by position they call the versions of amendment A and compare members() on random inputs, _find_diverging() on sets of short and long series and classify_source() on fictitious worlds with incomplete and complete lists, trained copies and copies identical to evaluation series; with comparisons by position they reproduce the case that stopped the run (the check fails with amendment A and passes with amendment B) and compare the main and sensitivity results with the frozen classification given every copy. Test log `{AMB.TEST_LOG}`: {passed} passed.
- Recomputation (`{AMB.RECOMPUTE}`): records already computed in the first run, recomputed with amendment B and compared with those of amendment A; the recomputed records were not written to the run.

| Source | Records in the first run at the check | Recomputed | Equal |
|---|---|---|---|
{per_source}

## Order and conditions

{steps}

## Decision

- {rec['decision']}

## Archive contents

`{ZIP_NAME}` ({len(files)} files):

| Path | SHA-256 |
|---|---|
{rows(files)}

## How to check

- Hashes: `sha256sum` of every file against the table; the amendment record lists the same values.
- Amendment: extract the archives of the eleventh, twelfth and thirteenth addenda, in this order, into one folder (later files replace earlier ones) and run, from that folder, `python3 -c "import sys; sys.path.insert(0, 'scripts'); import amend_prevalence_rules_b_v01 as B; print(B.verify_amended_b())"`.
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    rsha = sha(out / 'README.md')
    description = (f'Thirteenth addendum to registration https://osf.io/f8up7 (earlier addenda: {earlier}). Registered during '
                   'the first run of the series-level classification and before any aggregation of its records, it amends '
                   f'the implementation scripts of amendment A ({A_URL}): for pairs compared by position the 50% flag of the '
                   'sensitivity analysis is set as section 2.4 of the rules gives it (the check of the run had found a '
                   'difference from the frozen classification in one source), and two computations use array operations so '
                   'that the run can be completed. The sources with comparisons by position are computed again. The rules and '
                   f'the frozen classification functions are unchanged. See README.md in the folder {OSF_FOLDER}.')
    fields = dict(title=TITLE, description=description, summary=summary(zsha, record_sha, recompute, passed))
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
    require(len(EARLIER) == 12, 'The steps name twelve earlier addenda')
    paragraphs = fields['summary'].count('\n\n') + 1
    steps_zh = f'''# 普遍性研究实施规则修正 B 的 OSF 补登操作步骤（内部说明，不要上传）

这次补登的是实施规则的修正 B：按位置比较的配对，敏感性分析的 50% 标记按规则 2.4 节取值（第一次运行的核对在 BOM_WEATHER 发现与冻结判定不同，运行按设计停下）；判定运行中的两处计算改用数组运算。补登生效、登记记录写好之后，修正 B 才装入项目：有按位置比较的四个来源（M4_COMP、BOM_WEATHER、CIF2016、M3_COMP）用修正 B 从头重算，其他来源已算出的记录保留，没算完的用修正 B 继续。

要上传的是本文件夹里的两个文件：`{ZIP_NAME}`（SHA-256 {zsha}，{zbytes} 字节，内含 {len(files)} 个文件）和 `README.md`（SHA-256 {rsha}）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）都不用上传。

0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有十二次补登（{'、'.join(EARLIER)}），这次是第十三次。数目不对就先不提交，改好描述再提交。
1. 打开项目 https://osf.io/b8yr7 ，进入 Files → OSF Storage。
2. 新建文件夹 `{OSF_FOLDER}`，进到这个文件夹里，上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。
3. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与上面两个值一致。
4. 回到项目页，点 Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，点 Create draft。
5. 元数据：标题填英文文件里的 Registration title，描述填 Registration description；License、Subjects、Tags 按英文文件里的填。点 Next，Summary 一栏粘贴英文文件里 Summary 下面的全部文字（共 {paragraphs} 段，段间空行一起粘贴）。
6. 再点 Next 到 Review 页，点 Register，选 Enter registration into embargo（保密），结束日期选 2028-11-30，和前几次一样。
7. 提交后点确认邮件里的批准链接。是否生效以 OSF 页面读回的状态为准（已批准、无待批准）；不点链接要 48 小时后才自动批准。
8. 提交后的核对：从 OSF 接口读回登记状态、标题、描述、摘要和两个存档文件的 SHA-256，与本地一致才写修正 B 的登记记录 `{REGISTRATION}`，然后装入修正 B、继续运行。
'''
    (out / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps_zh, encoding='utf-8')
    manifest = dict(zip=dict(name=ZIP_NAME, sha256=zsha, bytes=zbytes), readme_sha256=rsha, osf_folder=OSF_FOLDER,
                    amendment_record=dict(path=AMB.RECORD, sha256=record_sha, created_utc=t),
                    twelfth_addendum=dict(url=A_URL, archive=TWELFTH, sha256=ra['files'][TWELFTH]),
                    form_sha256={k: hashlib.sha256(v.encode('utf-8')).hexdigest() for k, v in fields.items()},
                    files=files, earlier_addenda=EARLIER, this_addendum=len(EARLIER) + 1)
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with zipfile.ZipFile(zpath) as z:
        require(z.namelist() == list(files) and all(
            hashlib.sha256(z.read(p)).hexdigest() == s for p, s in files.items()), 'The archive does not hold the files listed')
    with tempfile.TemporaryDirectory() as d:
        for archive in (ROOT / ELEVENTH, ROOT / TWELFTH, zpath):
            with zipfile.ZipFile(archive) as z:
                z.extractall(d)
        AMB.verify_amended_b(Path(d))
    print(json.dumps(dict(folder=OUT, zip=manifest['zip'], readme_sha256=rsha, files=len(files),
                          form_sha256=manifest['form_sha256']), indent=1))


if __name__ == '__main__':
    main()
