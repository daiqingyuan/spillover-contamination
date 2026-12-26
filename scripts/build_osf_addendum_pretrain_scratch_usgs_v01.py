"""Build the OSF package of the twentieth addendum to osf.io/f8up7: the control pretrained from scratch in the streamflow domain
(E8), its design, pilot rule, readings and code, registered before any training on a GPU.

Checks first (checked): the freeze record with every file it pins unchanged, the world pack equal to its manifest and to the
design, and no decision of the pilot, bundle, session verification or result. Every member of the archive and every text
written here passes the internal word check of the project (release/check_registered_words_v02.py, not published). The archive
holds the design, the freeze record, the design text (in Chinese), the scripts of the study with their tests, the manifest of
the world pack, the record of the facts read for the design, the record of the CPU rehearsal, the two test records and this
script. It holds no operating note. Written to osf_addendum_pretrain_scratch_usgs_v01/: the archive, README.md, the text for the
OSF form, the steps of the submission (not uploaded) and MANIFEST.json.
Usage: python3 scripts/build_osf_addendum_pretrain_scratch_usgs_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_pretrain_scratch_usgs_v01 as F          # noqa: E402
import pretrain_scratch_usgs_v01 as U                 # noqa: E402

FOLDER = ROOT / 'osf_addendum_pretrain_scratch_usgs_v01'
ZIP = FOLDER / 'Pretrain_scratch_usgs_addendum_v01.zip'
OSF_FOLDER = 'addendum_pretrain_scratch_usgs_v01'
SELF = 'scripts/build_osf_addendum_pretrain_scratch_usgs_v01.py'
PACK_MANIFEST = 'data/controlled/pretrain_scratch_usgs_v01/manifest.json'
TESTS_AFTER = F.EVIDENCE + '/TESTS_AFTER_FREEZE_v01.txt'
REGISTERED_RESULT = 'evidence/pretrain_scratch_v01/analysis/RESULT.json'       # result of the registered control on Wikipedia page views
NOTEBOOK = '154'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6')
ORDINAL = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth',
           'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth', 'twentieth')
TITLE = ('Addendum to registration osf.io/f8up7: control pretrained from scratch in the streamflow domain (E8), design, pilot rule, readings and code frozen '
         'before training')
sha = lambda b: hashlib.sha256(b).hexdigest()
cap = lambda s: s[:1].upper() + s[1:]            # str.capitalize would lower-case the rest of the sentence


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def file_sha(rel):
    return sha((ROOT / rel).read_bytes())


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def clean(text, where):
    """The internal check of the words that do not belong in a registration (release/check_registered_words_v02.py, not published)."""
    path = ROOT / 'release/check_registered_words_v02.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v02.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v02', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hit = module.first_hit(text)
    require(hit is None, f'{where} contains {hit!r}')


def members(rec):
    out = (F.DESIGN, F.RECORD, F.TEXT, F.RUNNER) + F.SCRIPTS + F.TESTS + (PACK_MANIFEST,) + tuple(rec['state_at_freeze']['not_evidence']) + (TESTS_AFTER, SELF)
    require(len(set(out)) == len(out) and all((ROOT / p).is_file() for p in out), 'A member is missing or listed twice')
    return out


def checked():
    rec, d = load(F.RECORD), load(F.DESIGN)
    pinned = dict(rec['scripts'], **rec['tests'], **rec['base_files'])
    pinned.update({rec['design']['path']: rec['design']['sha256'], rec['runner']['path']: rec['runner']['sha256'], rec['design_text']['path']: rec['design_text']['sha256'],
                   rec['corpus']['plan']: rec['corpus']['plan_sha256']})
    pinned.update(rec['state_at_freeze']['not_evidence'])
    changed = [p for p, h in pinned.items() if file_sha(p) != h]
    require(not changed and d['status'] == F.STATUS and d['frozen_utc'] == rec['created_utc'], 'The design is not frozen or frozen files changed: ' + ', '.join(changed))
    pack = rec['world_pack']
    require(file_sha(pack['path'] + '/worlds_v01.npz') == pack['worlds_sha256'] == d['worlds']['pack_sha256'] and file_sha(PACK_MANIFEST) == pack['manifest_sha256'],
            'The world pack differs from the freeze record')
    later = [p for p in F.LATER if (ROOT / p).exists()]
    require(not later, 'A record of a later stage exists: ' + ', '.join(later))
    return rec, d


def addenda_list():
    links = [f'https://osf.io/{x}' for x in EARLIER]
    return ', '.join(links[:-1]) + f' and, as the {ORDINAL[len(EARLIER) - 1]}, {links[-1]}'


def context(rec, d):
    fe, reg, cpu = load(d['known_before_freeze']['record']), load(REGISTERED_RESULT), load(F.EVIDENCE + '/rehearsal_cpu_v01/RESULT.json')
    cont = fe['continued_training_same_date']
    second = fe['second_sham_set']['worlds']
    before = fe['before_training']
    public = lambda block: sum(block[f] for f in d['pilot']['public_models']['families']) / len(d['pilot']['public_models']['families'])
    return dict(n=len(EARLIER) + 1, ordinal=ORDINAL[len(EARLIER)], frozen=rec['created_utc'], design_sha=rec['design']['sha256'], record_sha=file_sha(F.RECORD),
                text_sha=rec['design_text']['sha256'], pack_sha=rec['world_pack']['worlds_sha256'], pack_manifest_sha=rec['world_pack']['manifest_sha256'],
                corpus_digest=rec['corpus']['digest'], worlds=len(d['worlds']['confirmatory']), repeats=d['exposure']['repeats'],
                sessions=[s for s, v in d['sessions'].items() if v['kind'] == 'confirmatory'],
                reg_ratio=reg['pooled']['sib_minus_far_over_tau']['point'], reg_p=reg['sensitivity']['sib_minus_far'], reg_worlds=len(reg['worlds']),
                reg_cont=sorted(v['lambda_sib'] - v['lambda_far'] for v in reg['continued_training'].values()),
                cont_ratio=sorted(v['sib_minus_far_over_tau'] for v in cont.values()), cont_below=sorted(v['worlds_sib_minus_far_below_0'] for v in cont.values()),
                kept=sorted(v['kept'] for v in second.values()), near=sorted(v['nearer_than_100_km'] for v in second.values()),
                seasonal=before['mean_over_confirmatory_worlds']['seasonal_naive_7'], last=before['mean_over_confirmatory_worlds']['last_value'],
                public=public(before['mean_over_confirmatory_worlds']), cpu_jobs=cpu['training_jobs'], cpu_scale=cpu['scale'],
                base_files=len(rec['base_files']), scripts=len(rec['scripts']) + 1, tests=len(rec['tests']))


def opening(c):
    return ('The registered control pretrained from scratch on Wikipedia page views (https://osf.io/2eqj4) found that exposure during pretraining improves the exposed '
            f"units; its sibling contrast was {100 * c['reg_ratio']:.1f}% of the exposure effect, established by the registered interval, with an exact sign-flip p-value of "
            f"{c['reg_p']:.2f} over its {c['reg_worlds']} worlds; under continued training on the same worlds the sibling contrast is {c['reg_cont'][0]:.2f} to {c['reg_cont'][-1]:.2f} "
            'of the exposure effect. In the streamflow domain of this project (USGS daily mean '
            'discharge) the siblings are neighbouring gauges of one hydrologic unit, and under continued training with the same-date control (https://osf.io/bmzn6) the '
            f"sibling contrast is {c['cont_ratio'][0]:.2f} to {c['cont_ratio'][-1]:.2f} of the exposure effect on the {c['worlds']} worlds used here. This addendum registers, "
            'before any training on a GPU, the same randomised control in the streamflow domain: a small forecasting model is pretrained from scratch three times per '
            'world, with the windows of 16 evaluation stations placed in the corpus (arm Q), with same-date windows of distant stations in their place (arm C), and with '
            'same-date windows of other distant stations (placebo arm). It asks whether exposure improves the exposed stations, whether their unexposed sibling stations '
            'gain more than far stations, and whether far stations are unaffected.')


def frozen_sentence(c):
    return (f"The design, the pilot rule, the readings, the world pack and every script with its tests were frozen on {c['frozen']} UTC. No model of the study had been "
            'trained on a GPU. No session is run before this registration is approved.')


def readme(c, d):
    w, p, r, f = d['worlds'], d['pilot'], d['readings'], d['failures']
    cond = p['conditions']
    lines = [
        f"# {c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7: control pretrained from scratch in the streamflow domain (E8), registered before any training on a GPU", '',
        opening(c) + ' ' + frozen_sentence(c), '',
        '## Unchanged from the registered control', '',
        cap(d['relation']['unchanged']) + '. The frozen files of the registered control are called as they are; the design lists them with their SHA-256 '
        '(relation.called_files). Different: ' + d['relation']['different'] + '. ' + cap(d['corpus']['related_series']) + '.', '',
        '## Worlds and material', '',
        cap(w['domain']) + f". Pilot: {', '.join(w['pilot'])}. Confirmatory: the {c['worlds']} others. Policy: {w['policy']}. Windows: {w['windows']}.", '',
        'Arm C: ' + d['arms']['C'] + '. Arm Q: ' + d['arms']['Q'] + '. Placebo arm (C2): ' + d['arms']['C2'] + '. Exposure window: ' + w['exposure_window'] + '. First sham set: '
        + w['sham'] + '. Second sham set: ' + w['second_sham'] + '. Partner: ' + w['partner_rule'] + '. ' + cap(w['not_in_the_corpus']) + '.', '',
        f"The rule of the second sham set differs from the registered control, which takes the windows of the partner world slot by slot: of the 64 same-date reserves of a "
        f"partner world, {c['near'][0]} to {c['near'][-1]} lie nearer than 100 km to a unit of the world; {c['kept'][0]} to {c['kept'][-1]} remain under the rule, and 16 are "
        'needed. ' + f"Exposure repeats: {c['repeats']} ({d['exposure']['basis']}). Seeds: {d['seeds']}.", '',
        '## Pilot', '',
        f"One session ({p['session']}) trains the three arms of the two pilot worlds. Loss: {p['loss']}. The confirmatory sessions run only when all five conditions hold:", '',
        f"- competence against simple forecasts: {cond['competent_simple']} (competence_margin {p['competence_margin']});",
        f"- competence against the public models: {cond['competent_public']} (public_factor {p['public_factor']}; {p['public_models']['basis']});",
        f"- exposure: {cond['exposure']};", f"- consistency: {cond['consistent']};", f"- placebo: {cond['placebo']}.", '',
        'Reported and no condition: ' + p['reported_not_conditions'] + '. Not passed: ' + p['not_passed'] + '. The pilot looks at ' + p['looks_at'] + '.', '',
        '## Readings', '',
        f"Scorer: {r['scorer']}. Loss: {r['loss']}. Worlds: {r['worlds']}. Test: {r['test']}. Level: {r['level']} two-sided.", '',
        '- R1, ' + r['R1'] + '.', '- R2, ' + r['R2'] + '.', '- R3, ' + r['R3'] + f" (far_margin {r['far_margin']}).", '',
        cap(r['multiplicity']) + '. Competence check first: ' + r['competence'] + f" (competence_min_worlds {r['competence_min_worlds']}). Wording: " + r['wording']
        + '. Intervals: ' + r['intervals']['use'] + '. Assumptions of the test: ' + r['assumptions'] + '. Described without a criterion: ' + '; '.join(r['descriptive']) + '.', '',
        '## Sessions and failures', '',
        'Sessions: ' + '; '.join(f"{s} ({', '.join(v['worlds'])})" for s, v in d['sessions'].items()) + '. ' + cap(d['execution']['rounds']) + '. '
        + cap(f['incomplete']) + '. ' + cap(f['more_than_one_complete_run']) + '. Non-finite values: in a gate, ' + f['nonfinite']['gate'] + '; in the pilot, '
        + f['nonfinite']['pilot'] + '; in a confirmatory session, ' + f['nonfinite']['confirmatory'] + '; ' + f['nonfinite']['code'] + '. ' + cap(f['order']) + '.', '',
        '## What was known and the state at the freeze', '',
        cap(d['known_before_freeze']['summary']) + f". Before training, the mean scaled MAE over the {c['worlds']} confirmatory worlds is {c['seasonal']:.2f} for the "
        f"seasonal-naive forecast, {c['last']:.2f} for the last-value forecast and {c['public']:.2f} for the public models (mean of the four families). No model of the study "
        f"was trained on a GPU. A CPU rehearsal in test mode trained a micro model, not the architecture of the study, for {c['cpu_scale']['steps']} steps with "
        f"{c['cpu_scale']['repeats']} repeats on a toy corpus ({c['cpu_jobs']} training jobs in the six sessions) on the material of the two pilot worlds standing in for "
        'every world; its toy values of the pilot rule and of the readings are listed in its record and have no meaning for the study. No material of a confirmatory '
        'world entered a test or the rehearsal.', '',
        '## Frozen files', '',
        f"- design `{F.DESIGN}`: SHA-256 {c['design_sha']}",
        f"- freeze record `{F.RECORD}`: SHA-256 {c['record_sha']}",
        f"- design text `{F.TEXT}` (in Chinese): SHA-256 {c['text_sha']}",
        f"- world pack `{d['worlds']['pack']}/worlds_v01.npz`: SHA-256 {c['pack_sha']} (manifest {c['pack_manifest_sha']})",
        f"- corpus digest: {c['corpus_digest']} (the corpus of the registered control)", '',
        '## Contents of the archive', '',
        f"`{ZIP.name}` holds the design, the freeze record, the design text, the {c['scripts']} scripts of the study (study module, stand-ins for tests, design writer, pack "
        f"writer, runner, bundle builder, session verifier, analysis, freeze, rehearsal, the script of the facts read for the design) and their {c['tests']} test files, the "
        'manifest of the world pack, the record of the facts read for the design, the record of the CPU rehearsal, the test records before and after the freeze, and the '
        f"script that built the archive. The arrays of the world pack, the corpus plan and the {c['base_files']} project files that the scripts import (among them the frozen "
        'files of the registered control and of the station domains) are kept with the project; the freeze record lists each with its SHA-256. No design, reading rule, '
        'script or result of the earlier registrations is changed.', '']
    return '\n'.join(lines)


def summary(c, d):
    w, p, r = d['worlds'], d['pilot'], d['readings']
    margin, level, m = f"{100 * p['competence_margin']:.0f}%", r['level'], r['far_margin']
    p1 = opening(c)
    p2 = ('Design. Model, training recipe, number of steps, base corpus and its digest, the three arms with common random numbers, the per-step checks, the scorer, the '
          'gates and the rounds of a session are those of the registered control, whose frozen files are called unchanged: a Chronos-Bolt encoder-decoder of the tiny '
          f"size with random initial weights, {d['training']['steps']:,} steps at batch {d['training']['batch']}, context {d['model']['context']} and horizon "
          f"{d['model']['horizon']}. Worlds: the 15 streamflow worlds of the second attempt of the station domains, each with 64 stations in 32 sibling pairs; policy Q "
          'exposes 16 stations, leaving 16 siblings and 32 far stations. Every window of the three arms covers the same calendar (context 2025-12-24 to 2026-04-30, target '
          '2026-05-01 to 2026-05-16). Arm C carries at each of its 64 items the same-date window of a reserve station that lies 100 km or more from every station of the '
          'world (the probe-slot block of the same-date control, https://osf.io/bmzn6); arm Q carries the own windows of the 16 exposed stations at their items; the '
          'placebo arm carries there the windows of a second sham set: the first 16 same-date reserves of a partner world that are no reserve of the world and lie 100 km '
          f"or more from every station of the world. Sibling and far stations are absent from the corpus of every arm. Every item is repeated {c['repeats']:,} times, the "
          'number chosen by the pilot of the registered control; there is no ladder of repeats and no other model size. Two worlds form the pilot (one session); the '
          f"{c['worlds']} others are confirmatory (five sessions of at most three worlds, {3 * c['worlds']} trainings).")
    p3 = ('Pilot rule and readings. The confirmatory sessions run only when five conditions hold on the pilot worlds (scaled MAE, pre period): the control model is below '
          f"the seasonal-naive forecast (period {p['season']}) and below the last-value forecast over the two worlds together and at most {margin} above the smaller of the "
          f"two in each world; it is at most {p['public_factor']} times the mean loss of the four public models before training; the 95% unit-bootstrap interval of the "
          'exposure effect on exposed stations lies below 0; the effect is below 0 in each pilot world; and it is larger in absolute value than the placebo effect. '
          'Otherwise the study stops and the pilot is reported; no other number of repeats and no other model size is tried. The pilot looks at exposed stations and the '
          f"control model only. Readings on the {c['worlds']} confirmatory worlds follow an exact sign-flip test over worlds (all 2^n sign patterns, statistic the mean; "
          f"smallest two-sided p-value 2/{2 ** c['worlds']}) at the two-sided level {level}, on the per-world quantities of the frozen scorer (tau on exposed, sigma_sib on "
          'sibling and sigma_far on far stations; policy loss minus control loss). R1, exposure improves the exposed stations: the means of tau and of tau minus its placebo '
          f"counterpart are below 0, each with p < {level}. R2, the main reading, read only when R1 is established: the mean of sigma_sib - sigma_far is below 0 with "
          f"p < {level}. R3, a negative control, read only when R1 is established: two one-sided tests at {level / 2} that the far stations changed by less than {m} of "
          f"the exposure effect (the mean of sigma_far - {m} tau above 0 and the mean of sigma_far + {m} tau below 0). A competence check comes first: over the confirmatory "
          f"worlds the control model is below both simple forecasts and at most {margin} above the smaller one in at least {r['competence_min_worlds']} worlds; when it "
          'fails, the readings are reported and not interpreted. Percentile intervals over a world bootstrap and further quantities (per world, by similarity stratum, far '
          'stations by distance, flagged target days masked, post periods, continued training on the same worlds) are reported without a criterion. A world with a '
          f"non-finite value leaves the readings (at most {U.MAX_LEFT_OUT}); the code for that case is registered by addendum before any forecast of the confirmatory "
          'stage is read.')
    p4 = (frozen_sentence(c) + f" Design: {F.DESIGN}, SHA-256 {c['design_sha']}; freeze record SHA-256 {c['record_sha']}; world pack SHA-256 {c['pack_sha']}. Known at the "
          'freeze: every result of the registered control; every registered result of continued training in the streamflow domain, per world (under the same-date control '
          f"the sibling contrast is below 0 in {c['cont_below'][0]} to {c['cont_below'][-1]} of the {c['worlds']} confirmatory worlds for the four public models); the losses "
          'of the simple forecasts and of the public models before training; the counts of the second sham set. The last-value reference, the public-model reference and '
          'its factor were set after these numbers were read and before any model was trained for the study. A CPU rehearsal in test mode trained a micro model, not the '
          'architecture of the study, on a toy corpus with the material of the two pilot worlds standing in for every world; its toy values are listed in its record. No '
          f"design, reading rule, script or result of the earlier registrations is changed. Archive: {OSF_FOLDER}/{ZIP.name}; its contents are listed in README.md.")
    return [p1, p2, p3, p4]


def form_text(c, paragraphs):
    return ('# Text for the OSF form (copy and paste)\n\n## Registration title\n' + TITLE + '\n\n'
            f"## Registration description\n{c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: "
            + addenda_list() + '. It registers, before any training on a GPU, the design, the pilot rule, the readings and the code of a randomised control pretrained '
            'from scratch in the streamflow domain: the registered control on Wikipedia page views (https://osf.io/2eqj4) repeated with streamflow stations, same-date '
            'windows of distant stations in the control arm, one fixed number of exposure repeats and readings by an exact sign-flip test over '
            f"{c['worlds']} worlds. See README.md in the folder {OSF_FOLDER}.\n\n"
            '## Open-Ended Registration: Summary\n' + '\n\n'.join(paragraphs) + '\n\n## Metadata\n'
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability\n'
            '- License: CC-By Attribution 4.0 International\n'
            '- Tags: time series foundation models; pretraining exposure; data contamination; spillover; preregistration\n'
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (as for the earlier addenda)\n'
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda\n')


def steps_zh(c, n_paragraphs, zip_sha, readme_sha):
    names = '、'.join(EARLIER)
    return ('# 第二十次 OSF 补登操作步骤：径流域的从头预训练对照（E8）（内部说明，不上传）\n\n'
            '这次补登径流域的从头预训练对照（E8）：冻结的设计、试点规则、判读方法、全部脚本和世界材料包的清单。到冻结为止没有在 GPU 上训练过任何模型。'
            f"**补登生效并从 OSF 读回核对、写好登记记录之前，试点的包和 {NOTEBOOK} 号 Notebook 不会生成。**\n\n"
            f"要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。"
            '表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。\n\n'
            f"0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有十九次补登（{names}），这次是第二十次。数目不对就先不提交，先改描述。\n"
            '1. 打开项目 https://osf.io/b8yr7 ，进入 Files → OSF Storage。\n'
            f"2. 新建文件夹 `{OSF_FOLDER}`，进到这个文件夹里，上传 zip 和 README.md。以前上传的文件和文件夹都不要动，也不要覆盖。\n"
            '3. 上传后点开两个文件，核对 OSF 显示的 SHA-256 与 `MANIFEST.json` 里的一致（zip 见 zip → sha256；README 见 texts_sha256 → README.md）。\n'
            '4. 回到项目页，点 Registrations → Add a Registration，勾选“提交的是研究计划”的声明，类型选 Open-Ended Registration，点 Create draft。\n'
            '5. 元数据：标题填英文文件里的 Registration title，描述填 Registration description；License、Subjects、Tags 按英文文件里的填。点 Next，'
            f"Summary 一栏粘贴英文文件里 Summary 下面的全部文字（共 {n_paragraphs} 段，段间空行一起粘贴）。数据获取声明（data access）选 "
            '“Authors have observed the data, but have not performed the proposed analyses”，和前几次相同。\n'
            '6. 粘贴完对照英文文件看一眼描述，标点有没有少。\n'
            '7. 再点 Next 到 Review 页，点 Register，选 Enter registration into embargo（保密），结束日期选 2028-11-30，和前几次一样。\n'
            '8. 提交后点确认邮件里的批准链接。是否生效以 OSF 页面读回的状态为准（已批准、无待批准）；不点链接要 48 小时后才自动批准。\n'
            '9. 提交后，登记状态、标题、描述、摘要和两个文件的 SHA-256 从 OSF 读回，与本地一致后写登记记录；登记记录写好之后才生成试点的包。\n\n'
            '## 之后的 Colab 会话（登记生效并写好登记记录之后）\n\n'
            f"- 试点：一个会话（{NOTEBOOK} 号 Notebook），两个试点世界各训练三个模型，外加一次重复的对照。包和 Notebook 在登记记录写好之后生成，说明随包写在 `dist/` 里。\n"
            '- 试点会话核验通过后按冻结的规则判定；判为满足才生成确认性的包（五个会话，155–159 号 Notebook，可以同时运行）；判为不满足则研究到此为止，如实报告。\n'
            '- 中断或失败的会话从头重新运行同一个 Notebook；每次运行的记录都留在 Drive 上，不删、不改。\n')


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec, d = checked()
    names = members(rec)
    for rel in names:
        clean((ROOT / rel).read_text(encoding='utf-8'), rel)
    c = context(rec, d)
    readme_text = readme(c, d)
    paragraphs = summary(c, d)
    text_en = form_text(c, paragraphs)
    clean(readme_text, 'README.md')
    clean(text_en, 'OSF_ADDENDUM_TEXT_en.md')
    date = tuple(int(x) for x in rec['created_utc'][:10].split('-')) + (0, 0, 0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(names):
            info = zipfile.ZipInfo(p, date_time=date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    data = buf.getvalue()
    FOLDER.mkdir(exist_ok=True)
    ZIP.write_bytes(data)
    (FOLDER / 'README.md').write_text(readme_text, encoding='utf-8')
    (FOLDER / 'OSF_ADDENDUM_TEXT_en.md').write_text(text_en, encoding='utf-8')
    steps = steps_zh(c, len(paragraphs), sha(data), file_sha(FOLDER.name + '/README.md'))
    clean(steps, 'OSF_ADDENDUM_STEPS_zh.md')
    (FOLDER / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps, encoding='utf-8')
    texts = {n: file_sha(FOLDER.name + '/' + n) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md')}
    manifest = dict(addendum=f"{c['ordinal']} addendum to osf.io/f8up7: control pretrained from scratch in the streamflow domain (E8), before any training on a GPU",
                    this_addendum=c['n'], earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(names)),
                    design_sha256=c['design_sha'], freeze_record_sha256=c['record_sha'], frozen_utc=c['frozen'],
                    world_pack=dict(worlds_sha256=c['pack_sha'], manifest_sha256=c['pack_manifest_sha']),
                    texts_sha256=texts, files={p: file_sha(p) for p in sorted(names)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(names), texts=texts,
                          readme_words=len(readme_text.split()), summary_words=sum(len(p.split()) for p in paragraphs),
                          description_chars=len(text_en.split('## Registration description\n')[1].split('\n\n## ')[0])), indent=1))


if __name__ == '__main__':
    main()
