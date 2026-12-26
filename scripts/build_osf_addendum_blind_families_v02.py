"""Build the OSF package of the twenty-fifth addendum to osf.io/f8up7: the station blind test of range margins on model
families that took no part in their calibration; margins, design and code registered before the learning-rate pilot.

Checks first: the freeze record with every file it pins unchanged, the design frozen and equal to its hash in the runner
and the analysis, the pilot bundle built from the frozen design, and no output of the study (selection record, pilot
result, registration record, export, run copy, session record, analysis output). Every member of the archive and every
text written here passes the internal word check of the project (release/check_registered_words_v02.py, not published).
The archive holds the design and its reading copy, the freeze record, the margins with their script, the record of the
CPU gates, the scripts of the study with their tests, the replay of the analysis on the calibration families with its
independent recomputation, the manifest of the pilot bundle and this script. It holds no operating note. Written to
osf_addendum_blind_families_v02/: the archive, README.md, the text for the OSF form, the steps of the submission (not
uploaded) and MANIFEST.json.
Usage: python3 -I -B scripts/build_osf_addendum_blind_families_v02.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, sys, zipfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_blind_families_v02 as F          # noqa: E402

FOLDER = ROOT / 'osf_addendum_blind_families_v02'
ZIP = FOLDER / 'Blind_families_addendum_v02.zip'
OSF_FOLDER = 'addendum_blind_families_v02'
SELF = 'scripts/build_osf_addendum_blind_families_v02.py'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs', 'c457r', 'c9y82', 'y5pwk')
THIS, THIS_WORD, LAST_WORD = 25, 'Twenty-fifth', 'twenty-fourth'
TITLE = ('Addendum to registration osf.io/f8up7: blind test of range margins on forecasting model families that took no part in their calibration; '
         'margins, design and code frozen before the learning-rate pilot')
NOT_IN_ARCHIVE = ('dist/blind_families_pilot_v02.zip', 'dist/START_HERE_BLIND_FAMILIES_PILOT_v02.txt', 'notebooks/100_colab_blind_families_pilot_v02.ipynb')
LATER = tuple(p for p in F.LATER if p not in F.PILOT_OUTPUTS and p != F.REPLAY)
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def word_check():
    path = ROOT / 'release/check_registered_words_v02.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v02.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v02', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.first_hit


def clean(first_hit, text, where):
    hit = first_hit(text)
    require(hit is None, f'Word check: {hit!r} in {where}')
    require('\u2014' not in text, 'A long dash in ' + where)
    return text


def checked():
    rec = json.loads((ROOT / F.RECORD).read_text())
    d = json.loads((ROOT / F.DESIGN).read_text())
    require(d['status'] == F.STATUS == rec['status'] and F.sha(ROOT / F.DESIGN) == rec['design']['sha256'], 'The design is not the frozen one')
    changed = [p for p, s in rec['files'].items() if not (ROOT / p).is_file() or F.sha(ROOT / p) != s]
    require(not changed, 'Files differ from the freeze record: ' + ', '.join(changed[:5]))
    for rel, digest in rec['frozen_files_used_unchanged'].items():
        require(F.sha(ROOT / rel) == digest, rel + ' differs from its pin')
    h = rec['design']['sha256']
    require(f"DESIGN_SHA = '{h}'" in (ROOT / F.RUNNER).read_text() and f"DESIGN_SHA256 = '{h}'" in (ROOT / F.ANALYSIS).read_text(), 'The scripts pin another design')
    existing = [p for p in LATER if (ROOT / p).exists()]
    require(not existing, 'An output of the study exists already: ' + ', '.join(existing))
    return rec, d


def members(rec):
    keep = [p for p in rec['files'] if p not in NOT_IN_ARCHIVE]
    return sorted(set(keep) | {F.DESIGN, F.RECORD, SELF})


def addenda():
    urls = ['https://osf.io/' + x for x in EARLIER]
    return ', '.join(urls[:-1]) + f' and, as the {LAST_WORD}, ' + urls[-1]


def summary(rec, d):
    m = {(c['domain'], c['design']): c for c in json.loads((ROOT / F.MARGINS).read_text())['cells']}
    rp = rec['replay']
    c1, c2 = rp['counts_of_the_calibration_families']['S1'], rp['counts_of_the_calibration_families']['S2']
    e1, e2 = rp['in_sample_counts']['equal_number_opposite']['S1']['pooled'], rp['in_sample_counts']['equal_number_opposite']['S2']['pooled']
    require(c1['plain']['opposite'] > 1 and rp['in_sample_counts']['pairs_with_an_opposite_declaration_of_the_plain_interval']['S1']['with_one'] == 1
            and e1['largest_tolerances'] == 1 and e2['largest_tolerances'] > 1 and e1['range_margin'] == 0 and e2['range_margin'] == 0, 'The summary text does not fit the replay')
    names = ', '.join(d['candidate_names'][f] for f in d['candidates'])
    lo, hi = min(c['B_unk'] for c in m.values()), max(c['B_unk'] for c in m.values())
    pb = rec['pilot_bundle']
    return [
        ('The registered station results of this project (USGS daily discharge, 15 worlds; GHCN-Daily maximum temperature, 12 worlds) concern four pretrained forecasting '
         'families: Chronos-2, TimesFM 2.5, Moirai-2 and TiRex. A post hoc analysis compared these families with one another after the exposed units of a design are '
         'deleted, as an evaluator would who sees only models that met the exposed data, and judged each comparison against the comparison of the control models. With '
         'a range margin set from the spillovers of the four families, no declaration after deletion contradicted the clean comparison in that analysis; but the same '
         'families set the margin and were judged with it. This addendum registers a test of the margin on families that took no part in setting it.'),
        ('Margins and candidates. For each domain and each of six designs (Z with its complement, R, Q, L, S, T) the spillover of each calibration family on the retained '
         'units gives r_minus = min(0, smallest spillover) and r_plus = max(0, largest spillover); B_unk = r_plus - r_minus is the margin when both compared models were '
         'exposed, and B_t = max(-r_minus, r_plus) when one is known to be clean. The twelve margins were computed from the stored table of the post hoc analysis, '
         'which rests on the saved forecasts of the registered station sessions, and frozen '
         f'(SHA-256 {d["margins"]["sha256"]}); they lie between {lo:.6f} and {hi:.6f} scaled-MAE units and are not recomputed. The candidates, in this order, are {names}: '
         'public weights from laboratories that released none of the calibration families, each with a deterministic median or point forecast. Each adapter trains all '
         'parameters of the released module with a loss of the kind the family was pretrained with (the design states each) and reproduces the released forecast; each passed an engineering gate on synthetic '
         'series on CPU before the freeze and must pass it again on the GPU. Where every value of a standardisation window is the same, the released standardisation of '
         'Time-MoE and of Timer divides by zero; their adapters then take the standard deviation as 1 (one evaluation context of 2,880 and 16 training fragments of '
         '30,720 in the USGS worlds, counted on the input data; none in the GHCN and pilot worlds). The released forecast of t0-gamma replaces non-finite values by zero '
         'and reports their number; a forecast with a replaced value is treated as non-finite, as a non-finite forecast of any other family. Two further families were '
         'considered and are not candidates, for reasons the design states.'),
        ('Runs. A learning-rate pilot on two reserve worlds of page views, which are never evaluation units, applies the registered rule of the first pilot unchanged '
         'to every candidate (three rates, control and half exposure, one repeat), with the reference effect of that pilot. A candidate enters the test when its gate '
         'passed, all its pilot jobs ran, its repeat is identical and the rule selects a rate, which requires an admissible rate at which the point estimate of the '
         'exposure effect on the pilot pages is negative (a condition on the sign; no significance test is made). The first four such candidates are tested, and with '
         'fewer than three the test does not start. Each selected family is then trained on every world of both domains under the control and seven exposure policies, with '
         'the fragment schedules, seeds, exposure masks, training recipe, evaluation and execution code of the registered station runs, unchanged: with four families, '
         '16 sessions and 864 trained models. No session is rerun, reseeded or reordered without a written amendment, and every job must start after this registration.'),
        ('Analysis. Scaled MAE on the retained units of a design, per world, with 95% t intervals over worlds. An interval [l, u] has tolerance max(0, l, -u); the plain '
         'interval declares a winner when the tolerance is above 0 and the range margin when it is above the margin of the cell. Set S1 (primary): pairs of new families, '
         'both exposed, margin B_unk. Set S2: one new family exposed and one clean, margin B_t. Set S3, reported only: a new family against a calibration family. Stage 1 '
         'opens no forecast of a control model, computes every gap after deletion of S1 with its declarations, and seals them. The sealed file is then registered as a '
         'further addendum, and stage 2, which opens the controls and scores, does not run without the record of that registration. A comparison of S2 uses the clean '
         'forecasts of its second model, so S2 is formed in stage 2 by the rules fixed here: it is a registered secondary check and is not sealed. Coverage: the clean gap '
         'lies in the interval widened by the margin. Opposite declaration: declared, with the sign opposite to the clean gap. Three lines, applied to S1 and to S2 with '
         'both domains together: covered comparisons at least 85% of the judged comparisons (pairs with at least 8 common worlds); opposite declarations at most 5% of the '
         'declarations, rounded down (none below 20 declarations); declarations at least 20% of the judged comparisons. All three give "reliable and usable"; only the '
         'last missing gives "reliable but too conservative"; otherwise "unreliable". When nothing is declared the second line holds and the third does not, so the status '
         'follows coverage, and the direction of declarations cannot be tested. A verdict is given when, in each of the two domains, judged comparisons involve at least three new families; the lines are also applied '
         'to each domain as a description. The verdict of S1 under the range margin is primary; that of S2 is reported beside it.'),
        ('Descriptions, which enter no verdict. On the worlds of a comparison the gap equals the clean gap plus the spillover difference of the two models (S2: the '
         'spillover of the exposed model). An opposite declaration is therefore never covered, an uncovered comparison has a difference above the margin, and such a '
         'difference has a model outside the calibration range. Four nested counts are reported (a model outside the range; difference above the margin; not covered; '
         'opposite), and both scripts check the relations. Equal-number lists: where the margins declare D comparisons, the D comparisons with the largest tolerances, '
         'which is what one threshold common to all cells would declare; the lists of S1 are sealed in stage 1, and opposite, clearly reversed and clearly correct '
         'declarations are counted for the margins and for the lists, with both domains together and in each domain. Counts by pair of families and by family, the '
         'declarations that the margin gives up, and the counts with each family left out in turn are reported, because comparisons that share a family are not '
         'independent. The shares above the margin are reported beside the bounds that four exchangeable calibration families imply for one pair (at most 1/3) and for '
         'one family (at most 1/5); no share triggers a verdict. The readings of each verdict are written in the design. The result is reported whatever it is, with an '
         'independent recomputation that compares every column of the tables and every value of the summary.'),
        (f'Freeze. The design, the adapters, the runner, the bundle builder, the session verifier, the pilot analysis, the two-stage analysis, its independent '
         f'recomputation and their tests were frozen on {rec["created_utc"]} UTC, before the pilot. Design: {F.DESIGN}, SHA-256 {rec["design"]["sha256"]}; freeze record '
         f'SHA-256 {F.sha(ROOT / F.RECORD)}; pilot bundle SHA-256 {pb["sha256"]}. A first version of the design (v01) was frozen on 2026-12-21 and withdrawn on the same '
         'day after a review, before registration and before any pilot or formal job; its files are kept, and this design lists the changes. Run on the stored records of the four '
         f'calibration families, the analysis code agrees with the stored tables of the post hoc analysis ({rp["values_compared"]:,} values, largest absolute difference '
         f'{rp["largest_absolute_difference"]:.1e}) and with the independent recomputation ({rp["recomputation_values_and_flags"]:,} values and flags and '
         f'{rp["recomputation_summary_values"]:,} summary values). In that replay the plain interval declares {c1["plain"]["declared"]} of 72 comparisons with both models '
         f'exposed, {c1["plain"]["opposite"]} of them opposite, all {c1["plain"]["opposite"]} in one pair of families, and the margin {c1["margin"]["declared"]}, '
         f'{c1["margin"]["opposite"]} opposite; with one model clean the plain interval declares {c2["plain"]["declared"]} of 144, {c2["plain"]["opposite"]} opposite, and '
         f'the margin {c2["margin"]["declared"]}, {c2["margin"]["opposite"]} opposite. Among the {e1["number"]} comparisons with the largest tolerances {e1["largest_tolerances"]} '
         f'is opposite, and among the {e2["number"]} with one model clean {e2["largest_tolerances"]} are. These counts are in-sample and are no evidence for the margins; the '
         'equal-number lists and the counts by pair were added to the design after these in-sample outcomes were known. Known at this registration: the registered results '
         'of the four calibration families and the post hoc analysis of their comparisons; public material on the candidates; the CPU gates on synthetic series; rehearsals of '
         'the bundles on CPU with two training steps per job (drafts before the freeze, the frozen pilot bundle after it), on the two pilot worlds and on two rehearsal worlds '
         'of the USGS domain (not formal worlds); runs of the builder of the formal bundles with a made-up selection record, which packs the world files and runs no model. The runner computes no score; the pilot analysis was run '
         'on the rehearsal output to check that it runs and what its result file holds, and the values it computes from the two-step trainings were not inspected. One '
         'rehearsal job ended with non-finite forecasts on a constant window, which led to the count and the handling of constant windows stated above. Not known: any '
         'forecast, spillover or gap of a candidate on a formal world, and the result of the pilot. No design, rule, script or result of the earlier registrations is '
         'changed. The archive holds the design with its reading copy, the freeze record, the margins and their script, the record of the CPU gates, the scripts and tests '
         'of the study, the replay with its recomputation, the manifest of the pilot bundle and the script that built the archive.'),
    ]


def readme(rec, d, files):
    lines = ['# Addendum to registration osf.io/f8up7: station blind test of range margins on new model families', '',
             f'Package of the twenty-fifth addendum. Frozen on {rec["created_utc"]} UTC, before the learning-rate pilot and before any new family was trained or evaluated on a formal world.',
             'Design v02. A first version (v01) was frozen and withdrawn on 2026-12-21, before registration and before any pilot or formal job; the design names its files and lists the changes.', '',
             '## What is registered', '',
             f'- `{F.DESIGN}` (SHA-256 `{rec["design"]["sha256"]}`): the design. `{F.TEXT}` is a reading copy in Chinese; where the two differ, the JSON file holds.',
             f'- `{F.RECORD}`: the freeze record, which lists every file of this package with its SHA-256, the files of earlier work that are used unchanged, the state at the freeze, and the replay.',
             f'- `{F.MARGINS}`: the twelve frozen margins, with the script that computed them from the stored table of the post hoc comparison analysis.',
             f'- `{F.CPU_GATES}`: the engineering gates of the four candidates on CPU, on synthetic series.',
             f'- `{F.REPLAY}/`: the two-stage analysis run on the stored records of the four calibration families, compared with the stored tables of the post hoc comparison analysis, and its independent recomputation. In-sample; no evidence for the margins.',
             '- `dist/blind_families_pilot_bundle_manifest_v02.json`: the manifest of the pilot bundle (file hashes, the notebook hash, the design hash).',
             '- `scripts/`: adapters, CPU gate collection, runner, bundle and notebook builder, session verifier, pilot analysis, two-stage analysis, independent recomputation, tests, the builder of the package that registers the sealed stage-1 file, freeze script and the script that built this package.', '',
             '## Order of the study', '',
             '1. This registration.', '2. The learning-rate pilot (one session), its verification and its analysis, which writes the selection record.',
             '3. The formal sessions of the selected families on both station domains, each verified after export.',
             '4. Stage 1 of the analysis (no forecast of a control model is opened; the declarations and the equal-number lists of set S1 are sealed).',
             '5. Registration of the sealed stage-1 file as a further addendum.',
             '6. Stage 2 of the analysis (controls opened, declarations scored) and the independent recomputation.', '',
             '## Files', '', '| File | SHA-256 |', '|---|---|']
    lines += [f'| `{p}` | `{s}` |' for p, s in sorted(files.items())]
    lines += ['', 'The files of earlier work that the study uses unchanged are listed, with their SHA-256, in the freeze record and in the design (`frozen_files_used_unchanged`).', '']
    return '\n'.join(lines)


def form_text(paragraphs):
    return '\n'.join(['# Text for the OSF form (copy and paste)', '', '## Registration title', TITLE, '', '## Registration description',
                      (f'{THIS_WORD} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: {addenda()}. It registers, before the '
                       'learning-rate pilot and before any new family is trained or evaluated on a formal world, a blind test on the two station domains: range margins set '
                       'from the spillovers of the four calibration families are frozen, up to four further pretrained forecasting families from other laboratories are '
                       'fine-tuned and evaluated under the station protocol, and comparisons between them after deletion of exposed units are judged with the frozen margins '
                       f'against the comparisons of the control models. See README.md in the folder {OSF_FOLDER}.'), '',
                      '## Open-Ended Registration: Summary', '\n\n'.join(paragraphs), '', '## Metadata',
                      '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability',
                      '- License: CC-By Attribution 4.0 International',
                      '- Tags: time series foundation models; pretraining exposure; data contamination; spillover; model comparison; preregistration',
                      '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (the registered station results of the four calibration families have been read; no forecast of a candidate family on a formal world has been produced)',
                      '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda', ''])


def steps_zh(n_paragraphs, zip_sha, readme_sha):
    return '\n'.join([
        '# 第二十五次 OSF 补登操作步骤：站点新家族盲测（内部说明，不上传）', '',
        '这次补登的是盲测的校准余量、设计 v02、全部脚本和冻结记录。登记时学习率试点还没有运行，没有任何新家族在正式世界上训练或评测过。**补登生效并从 OSF 读回核对、写好登记记录之前，不运行 100 号 Notebook。**补登要在 2027-02-19 之前完成，OSF 项目从那天起只读。', '',
        '设计 v01 已作废：`osf_addendum_blind_families_v01/` 里的文件不要上传，`dist/blind_families_pilot_v01.zip` 和 `notebooks/100_colab_blind_families_pilot_v01.ipynb` 不要运行。', '',
        f'要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。', '',
        f'0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有二十四次补登（最新的是 {EARLIER[-1]}），这次是第二十五次。数目不对就先不提交，先改描述。',
        f'1. Files → OSF Storage，新建文件夹 `{OSF_FOLDER}`，进到里面上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。',
        '2. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与 `MANIFEST.json` 里的一致（zip 见 zip → sha256；README 见 texts_sha256 → README.md）。',
        '3. Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，Create draft。',
        f'4. 标题、描述、License、Subjects、Tags 按英文文件填；Summary 粘贴英文文件里 Summary 下面的全部文字（共 {n_paragraphs} 段，段间空行一起粘贴）；数据获取声明选 “Authors have observed the data, but have not performed the proposed analyses”，和前几次相同。',
        '5. 粘贴完对照英文文件看一眼，标点有没有少。到 Review 页，点 Register，选 Enter registration into embargo，结束日期 2028-11-30。提交后点确认邮件里的批准链接；不点链接要 48 小时后才自动批准。',
        '6. 生效后，登记状态、标题、描述、摘要和两个文件的 SHA-256 从 OSF 读回，与本地一致后写登记记录（protocol/blind_families_registration_record_v02.json），字段为 record_id、registration_url、registered_utc（登记平台给出的时间，以 +00:00 结尾）、design_sha256；登记记录写好之后才开试点会话。', '',
        '## 之后的 Colab 试点会话（登记生效并写好登记记录之后才开始）', '',
        '- 把 `dist/blind_families_pilot_v02.zip` 放到 Drive 的 `MyDrive/Pretraining_Exposure_Audit/`。',
        '- 在 Colab 打开 `notebooks/100_colab_blind_families_pilot_v02.ipynb`，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。',
        '- 某个作业显示 nonfinite 属于正常记录，会话会继续。某个家族的工程门或作业没有通过时，该家族到此为止，其余家族继续。失败或中断后不重跑、不改种子、不删除记录。',
        '- 出现 “Blind families session completed” 才算完成；跑完并导出后运行时会自动断开。结果在 Drive 的 runs/blind_families_pilot_…/export/。', '',
        '## 之后还有一次补登（第二十六次）', '',
        '- 正式会话全部核验完、分析的第一阶段生成并封存宣布之后，封存文件要再登记一次，登记生效并读回之后才运行第二阶段。',
        '- 那次要上传的文件由 `scripts/build_osf_addendum_blind_families_stage1_v02.py` 生成，步骤届时写在 `osf_addendum_blind_families_stage1_v02/` 里。', ''])


def main():
    require(not FOLDER.exists(), 'The package folder exists already: ' + FOLDER.name)
    first_hit = word_check()
    rec, d = checked()
    paths = members(rec)
    files = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in paths:
            data = (ROOT / p).read_bytes()
            clean(first_hit, data.decode('utf-8'), p)
            files[p] = sha(data)
            info = zipfile.ZipInfo(p, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, data)
    payload = buf.getvalue()
    paragraphs = [clean(first_hit, p, 'the summary') for p in summary(rec, d)]
    texts = {'README.md': clean(first_hit, readme(rec, d, files), 'README.md'), 'OSF_ADDENDUM_TEXT_en.md': clean(first_hit, form_text(paragraphs), 'the form text')}
    steps = steps_zh(len(paragraphs), sha(payload), sha(texts['README.md'].encode()))
    manifest = dict(addendum='twenty-fifth addendum to osf.io/f8up7: station blind test of range margins on new model families, before the learning-rate pilot',
                    this_addendum=THIS, earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(payload), bytes=len(payload), members=len(paths)), design_sha256=rec['design']['sha256'],
                    freeze_record_sha256=F.sha(ROOT / F.RECORD), frozen_utc=rec['created_utc'], pilot_bundle=rec['pilot_bundle'],
                    not_in_the_archive={p: rec['files'][p] for p in NOT_IN_ARCHIVE}, texts_sha256={n: sha(t.encode()) for n, t in texts.items()}, files=files)
    FOLDER.mkdir()
    ZIP.write_bytes(payload)
    for name, text in texts.items():
        (FOLDER / name).write_text(text, encoding='utf-8', newline='\n')
    (FOLDER / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps, encoding='utf-8', newline='\n')
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(folder=FOLDER.name, zip=manifest['zip'], texts=manifest['texts_sha256'], paragraphs=len(paragraphs)), indent=1))


if __name__ == '__main__':
    main()
