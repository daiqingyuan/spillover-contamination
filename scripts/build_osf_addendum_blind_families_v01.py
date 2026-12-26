"""Build the OSF package of the twenty-fifth addendum to osf.io/f8up7: the station blind test of range margins on model
families that took no part in their calibration; margins, design and code registered before the learning-rate pilot.

Checks first: the freeze record with every file it pins unchanged, the design frozen and equal to its hash in the runner
and the analysis, the pilot bundle built from the frozen design, and no output of the study (selection record, pilot
result, registration record, export, run copy, session record, analysis output). Every member of the archive and every
text written here passes the internal word check of the project (release/check_registered_words_v02.py, not published).
The archive holds the design and its reading copy, the freeze record, the margins with their script, the record of the
CPU gates, the scripts of the study with their tests, the replay of the analysis on the calibration families with its
independent recomputation, the manifest of the pilot bundle and this script. It holds no operating note. Written to
osf_addendum_blind_families_v01/: the archive, README.md, the text for the OSF form, the steps of the submission (not
uploaded) and MANIFEST.json.
Usage: python3 -I -B scripts/build_osf_addendum_blind_families_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, sys, zipfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_blind_families_v01 as F          # noqa: E402

FOLDER = ROOT / 'osf_addendum_blind_families_v01'
ZIP = FOLDER / 'Blind_families_addendum_v01.zip'
OSF_FOLDER = 'addendum_blind_families_v01'
SELF = 'scripts/build_osf_addendum_blind_families_v01.py'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2', 'p9rxs', 'c457r', 'c9y82', 'y5pwk')
THIS, THIS_WORD, LAST_WORD = 25, 'Twenty-fifth', 'twenty-fourth'
TITLE = ('Addendum to registration osf.io/f8up7: blind test of range margins on forecasting model families that took no part in their calibration; '
         'margins, design and code frozen before the learning-rate pilot')
NOT_IN_ARCHIVE = ('dist/blind_families_pilot_v01.zip', 'dist/START_HERE_BLIND_FAMILIES_PILOT_v01.txt', 'notebooks/100_colab_blind_families_pilot_v01.ipynb')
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
         '30,720 in the USGS worlds, counted on the input data; none in the GHCN and pilot worlds). Two further families were considered and are not candidates, for '
         'reasons the design states.'),
        ('Runs. A learning-rate pilot on two reserve worlds of page views, which are never evaluation units, applies the registered rule of the first pilot unchanged '
         'to every candidate (three rates, control and half exposure, one repeat), with the reference effect of that pilot. A candidate enters the test when its gate '
         'passed, all its pilot jobs ran, its repeat is identical and the rule selects a rate without a flag; the first four such candidates are tested, and with fewer '
         'than three the test does not start. Each selected family is then trained on every world of both domains under the control and seven exposure policies, with '
         'the fragment schedules, seeds, exposure masks, training recipe, evaluation and execution code of the registered station runs, unchanged: with four families, '
         '16 sessions and 864 trained models. No session is rerun, reseeded or reordered without a written amendment, and every job must start after this registration.'),
        ('Analysis. Scaled MAE on the retained units of a design, per world, with 95% t intervals over worlds. An interval [l, u] has tolerance max(0, l, -u); the plain '
         'interval declares a winner when the tolerance is above 0 and the range margin when it is above the margin of the cell. Set S1 (primary): pairs of new families, '
         'both exposed, margin B_unk. Set S2: one new family exposed and one clean, margin B_t. Set S3, reported only: a new family against a calibration family. The '
         'analysis runs in two stages: the first opens no forecast of a control model, computes every gap after deletion of S1 with its declarations and seals them; the '
         'second opens the controls and scores. Coverage: the clean gap lies in the interval widened by the margin. Opposite declaration: declared, with the sign opposite '
         'to the clean gap. Three lines, applied to S1 and to S2 with both domains together and with every rate over the judged comparisons (pairs with at least 8 common '
         'worlds): coverage at least 85%, opposite declarations at most 5% of declarations rounded down (none below 20 declarations), declarations in at least 20% of '
         'comparisons; all three give "reliable and usable", only the last missing gives "reliable but too conservative", otherwise "unreliable". A verdict needs judged '
         'comparisons of at least three new families. The verdict of S1 under the range margin is primary; the verdict of S2 is reported beside it. The shares outside '
         'the range (S1: the spillover difference of a pair; S2: the spillover of the exposed family) are reported with the values that four exchangeable calibration '
         'families imply for one pair (at most 1/3) and for one family (1/5), as a description: families and cells are not independent, and no share triggers a verdict. '
         'The readings of each verdict are written in the design. The result is reported whatever it is, with an independent recomputation of every value, flag and count.'),
        (f'Freeze. The design, the adapters, the runner, the bundle builder, the session verifier, the pilot analysis, the two-stage analysis, its independent '
         f'recomputation and their tests were frozen on {rec["created_utc"]} UTC, before the pilot. Design: {F.DESIGN}, SHA-256 {rec["design"]["sha256"]}; freeze record '
         f'SHA-256 {F.sha(ROOT / F.RECORD)}; pilot bundle SHA-256 {pb["sha256"]}. Run on the stored records of the four calibration families, the analysis code agrees '
         f'with the stored tables of the post hoc analysis ({rp["values_compared"]:,} values, largest absolute difference {rp["largest_absolute_difference"]:.1e}) and with the '
         f'independent recomputation ({rp["recomputation_values_and_flags"]:,} values and flags). In that replay the plain interval declares {c1["plain"]["declared"]} of '
         f'72 comparisons with both models exposed, {c1["plain"]["opposite"]} of them opposite, and the margin {c1["margin"]["declared"]}, {c1["margin"]["opposite"]} '
         f'opposite; with one model clean the plain interval declares {c2["plain"]["declared"]} of 144, {c2["plain"]["opposite"]} opposite, and the margin '
         f'{c2["margin"]["declared"]}, {c2["margin"]["opposite"]} opposite. These counts are in-sample and are no evidence for the margins. Known at the freeze: the '
         'registered results of the four calibration families and the post hoc analysis of their comparisons; public material on the candidates; the CPU gates on '
         'synthetic series; rehearsals of the bundles on CPU with two training steps per job, on the two pilot worlds and on two rehearsal worlds of the USGS domain '
         '(not formal worlds). The runner computes no score; the pilot analysis was run on the rehearsal output to check that it runs and what its result file holds, '
         'and the values it computes from the two-step trainings were not inspected. One rehearsal job ended with non-finite forecasts on a constant window, which led '
         'to the count and the handling of constant windows stated above. Not known: any forecast, spillover or gap of a candidate on a formal world, and the result of the pilot. No '
         'design, rule, script or result of the earlier registrations is changed. The archive holds the design with its reading copy, the freeze record, the margins and '
         'their script, the record of the CPU gates, the scripts and tests of the study, the replay with its recomputation, the manifest of the pilot bundle and the '
         'script that built the archive.'),
    ]


def readme(rec, d, files):
    lines = ['# Addendum to registration osf.io/f8up7: station blind test of range margins on new model families', '',
             f'Package of the twenty-fifth addendum. Frozen on {rec["created_utc"]} UTC, before the learning-rate pilot and before any new family was trained or evaluated on a formal world.', '',
             '## What is registered', '',
             f'- `{F.DESIGN}` (SHA-256 `{rec["design"]["sha256"]}`): the design. `{F.TEXT}` is a reading copy in Chinese; where the two differ, the JSON file holds.',
             f'- `{F.RECORD}`: the freeze record, which lists every file of this package with its SHA-256, the files of earlier work that are used unchanged, the state at the freeze, and the replay.',
             f'- `{F.MARGINS}`: the twelve frozen margins, with the script that computed them from the stored table of the post hoc comparison analysis.',
             f'- `{F.CPU_GATES}`: the engineering gates of the four candidates on CPU, on synthetic series.',
             f'- `{F.REPLAY}/`: the two-stage analysis run on the stored records of the four calibration families, compared with the stored tables of the post hoc comparison analysis, and its independent recomputation. In-sample; no evidence for the margins.',
             '- `dist/blind_families_pilot_bundle_manifest_v01.json`: the manifest of the pilot bundle (file hashes, the notebook hash, the design hash).',
             '- `scripts/`: adapters, CPU gate collection, runner, bundle and notebook builder, session verifier, pilot analysis, two-stage analysis, independent recomputation, tests, freeze script and the script that built this package.', '',
             '## Order of the study', '',
             '1. This registration.', '2. The learning-rate pilot (one session), its verification and its analysis, which writes the selection record.',
             '3. The formal sessions of the selected families on both station domains, each verified after export.',
             '4. Stage 1 of the analysis (no forecast of a control model is opened; the declarations of set S1 are sealed).',
             '5. Stage 2 of the analysis (controls opened, declarations scored) and the independent recomputation.', '',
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
        '这次补登的是盲测的校准余量、设计、全部脚本和冻结记录。登记时学习率试点还没有运行，没有任何新家族在正式世界上训练或评测过。**补登生效并从 OSF 读回核对、写好登记记录之前，不运行 100 号 Notebook。**补登要在 2027-02-19 之前完成，OSF 项目从那天起只读。', '',
        f'要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。', '',
        f'0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有二十四次补登（最新的是 {EARLIER[-1]}），这次是第二十五次。数目不对就先不提交，先改描述。',
        f'1. Files → OSF Storage，新建文件夹 `{OSF_FOLDER}`，进到里面上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。',
        '2. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与 `MANIFEST.json` 里的一致（zip 见 zip → sha256；README 见 texts_sha256 → README.md）。',
        '3. Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，Create draft。',
        f'4. 标题、描述、License、Subjects、Tags 按英文文件填；Summary 粘贴英文文件里 Summary 下面的全部文字（共 {n_paragraphs} 段，段间空行一起粘贴）；数据获取声明选 “Authors have observed the data, but have not performed the proposed analyses”，和前几次相同。',
        '5. 粘贴完对照英文文件看一眼，标点有没有少。到 Review 页，点 Register，选 Enter registration into embargo，结束日期 2028-11-30。提交后点确认邮件里的批准链接；不点链接要 48 小时后才自动批准。',
        '6. 生效后，登记状态、标题、描述、摘要和两个文件的 SHA-256 从 OSF 读回，与本地一致后写登记记录（protocol/blind_families_registration_record_v01.json）；登记记录写好之后才开试点会话。', '',
        '## 之后的 Colab 试点会话（登记生效并写好登记记录之后才开始）', '',
        '- 把 `dist/blind_families_pilot_v01.zip` 放到 Drive 的 `MyDrive/Pretraining_Exposure_Audit/`。',
        '- 在 Colab 打开 `notebooks/100_colab_blind_families_pilot_v01.ipynb`，GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。',
        '- 某个作业显示 nonfinite 属于正常记录，会话会继续。某个家族的工程门或作业没有通过时，该家族到此为止，其余家族继续。失败或中断后不重跑、不改种子、不删除记录。',
        '- 出现 “Blind families session completed” 才算完成；跑完并导出后运行时会自动断开。结果在 Drive 的 runs/blind_families_pilot_…/export/。', ''])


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
