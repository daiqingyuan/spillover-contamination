"""Build the OSF package of the nineteenth addendum to osf.io/f8up7: the same-date control in every station world (E2), its design,
readings and code, registered before any training session of the study.

Checks first (checked): both freeze records with every file they pin unchanged, the same-date inputs of both domains equal to
their manifests, the session bundle built from the frozen design, inputs, runner and builder, the dry run made with the frozen
analysis script, and no export, run copy, verification record or result of a session. Every member of the archive and every
text written here passes the internal word check of the project (release/check_registered_words_v02.py, not published). The
archive holds the design, the two freeze records, the working draft of the design, the manifests of the inputs, the scripts of
the study with their tests, the record of the dry run, the count that preceded the construction rule, the manifest of the
session bundle and this script. It holds no operating note. Written to osf_addendum_station_same_date_v01/: the archive,
README.md, the text for the OSF form, the steps of the submission (not uploaded) and MANIFEST.json.
Usage: python3 scripts/build_osf_addendum_station_same_date_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, re, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_station_same_date_v01 as F1             # noqa: E402
import freeze_station_same_date_analysis_v01 as F2    # noqa: E402

FOLDER = ROOT / 'osf_addendum_station_same_date_v01'
ZIP = FOLDER / 'Station_same_date_addendum_v01.zip'
OSF_FOLDER = 'addendum_station_same_date_v01'
SELF = 'scripts/build_osf_addendum_station_same_date_v01.py'
SECOND = F2.RECORD
DRAFT = 'protocol/STATION_SAME_DATE_DESIGN_DRAFT_v02.md'
COUNT = ('scripts/e2_reserve_count_v01.py', 'evidence/station_same_date_v01/feasibility/reserve_count_usgs_v01.json',
         'evidence/station_same_date_v01/feasibility/reserve_count_ghcn_v01.json')
LATER = tuple('evidence/station_same_date_v01/' + f for f in F2.RESULT_FOLDERS)
FREEZE_TEST_B = 'scripts/test_freeze_station_same_date_v01b.py'    # the pinned freeze test, run on the frozen project (written after the freezes)
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8')
ORDINAL = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth',
           'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth', 'twentieth')
TITLE = 'Addendum to registration osf.io/f8up7: same-date control in every station world (E2), design, readings and code frozen before training'
sha = lambda b: hashlib.sha256(b).hexdigest()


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


def members(rec1):
    inputs = tuple(rec1['inputs'][dom]['path'] + '/manifest.json' for dom in F1.DOMAINS)
    out = (F1.DESIGN, F1.RECORD, SECOND, DRAFT) + inputs + (F1.BUILDER, F1.RUNNER, F1.BUNDLER) + F1.OTHERS + F2.FILES + (FREEZE_TEST_B, F2.DRY_RUN, F2.BUNDLE) + COUNT + (SELF,)
    require(len(set(out)) == len(out) and all((ROOT / p).is_file() for p in out), 'A member is missing or listed twice')
    return out


def checked():
    rec1, rec2, d = load(F1.RECORD), load(SECOND), load(F1.DESIGN)
    changed = [p for p, h in list(rec1['files'].items()) + list(rec2['files'].items()) if file_sha(p) != h]
    require(not changed and d['status'] == F1.STATUS and file_sha(F1.DESIGN) == rec1['design']['sha256'], 'The design is not frozen or frozen files changed: ' + ', '.join(changed))
    require(rec2['first_freeze_record_sha256'] == file_sha(F1.RECORD) and rec2['design_sha256'] == rec1['design']['sha256'], 'The second freeze record does not belong to the first')
    for dom in F1.DOMAINS:
        path = rec1['inputs'][dom]['path']
        require(file_sha(path + '/manifest.json') == rec1['inputs_manifest_sha256'][dom], 'The manifest of the same-date inputs changed: ' + dom)
        man = load(path + '/manifest.json')
        bad = [rel for rel, h in man['files'].items() if file_sha(path + '/' + rel) != h]
        require(not bad and len(man['files']) == rec1['inputs'][dom]['files'], f'Input files of {dom} differ from their manifest: ' + ', '.join(bad[:5]))
    bundle = F2.bundle_state(ROOT, rec1)
    require(bundle == rec2['session_bundle'], 'The session bundle is not the one of the second freeze record')
    dry = load(F2.DRY_RUN)
    require(file_sha(F2.DRY_RUN) == rec2['dry_run']['sha256'] and dry['analysis_script_sha256'] == rec2['files'][F2.ANALYSIS], 'The dry run is not the one of the second freeze record')
    later = [p for p in LATER if (ROOT / p).exists()]
    require(not later, 'An export, run copy, verification record or result of a session exists: ' + ', '.join(later))
    return rec1, rec2, d, bundle, dry


def addenda_list():
    links = [f'https://osf.io/{x}' for x in EARLIER]
    return ', '.join(links[:-1]) + f' and, as the {ORDINAL[len(EARLIER) - 1]}, {links[-1]}'


def passed(text):
    m = re.match(r'(\d+) passed', text or '')
    return int(m.group(1)) if m else None


def context(rec1, rec2, d, bundle):
    dom = d['domains']
    return dict(n=len(EARLIER) + 1, ordinal=ORDINAL[len(EARLIER)], t1=rec1['created_utc'], t2=rec2['created_utc'], design_sha=rec1['design']['sha256'],
                rec1_sha=file_sha(F1.RECORD), rec2_sha=file_sha(SECOND), inputs_sha=rec1['inputs_manifest_sha256'],
                bundle_zip=bundle['zip'], bundle_zip_sha=bundle['zip_sha256'], bundle_manifest_sha=bundle['manifest']['sha256'], notebooks=sorted(bundle['notebooks']),
                new={k: len(dom[k]['new_worlds']) for k in F1.DOMAINS}, replaced={k: dom[k]['replaced_slots_total'] for k in F1.DOMAINS},
                slots={k: dom[k]['slots_of_new_worlds'] for k in F1.DOMAINS}, models=d['sessions']['trained_models'],
                tests=(passed((rec1['tests'] or {}).get('summary')), passed(rec2['tests'])), dry_cells=rec2['dry_run']['cells'],
                dry_max=rec2['dry_run']['largest_difference_from_the_registered_control_bridge'])


def opening(c):
    return ('The control of the two station domains of this project (USGS daily discharge and GHCN-Daily maximum temperature) puts the previous-year window of a reserve '
            'station into a probe slot, while the true window of an exposed unit carries the weather of the target dates, which stations share. Part of the spillover '
            'measured against that control can therefore come from the shared weather of the target dates and not from the neighbouring station. The first four worlds of '
            'each domain (bridge worlds) were also trained against a same-date control, in which the probe slots hold the same-date windows of reserve stations; their '
            'results are reported per world and as means, without intervals. This addendum registers, before any training session, the same three same-date policies '
            f"(C_sd, Z_sd, Q_sd) in the other worlds of the second attempt of the station domains: {c['new']['usgs']} USGS worlds and {c['new']['ghcn']} GHCN worlds, for "
            f"Chronos-2, TimesFM 2.5, Moirai-2 and TiRex ({c['models']} trained models), so that the estimands under the same-date control and their differences from the "
            'previous-year control have intervals over all worlds of a domain.')


def frozen_sentence(c):
    return (f"The design, the input builder, the runner, the session bundle builder, their tests and the same-date inputs of both domains were frozen on {c['t1']} UTC; "
            f"the session verifier, the analysis script, their tests and a dry run of the analysis on the bridge worlds on {c['t2']} UTC. No same-date model of a new world "
            'had been trained at either time. No training session is run before this registration is approved.')


def readme(c, d):
    a, k = d['analysis'], d['construction']
    r = a['readings']
    lines = [
        f"# {c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7: same-date control in every station world (E2), registered before any training session", '',
        opening(c) + ' ' + frozen_sentence(c), '',
        '## Construction of the same-date inputs', '',
        k['rule'], '',
        k['layout'], '',
        f"Outcome on the downloaded records, without a request: every slot filled; {c['replaced']['usgs']} of {c['slots']['usgs']} slots replaced in the USGS worlds and "
        f"{c['replaced']['ghcn']} of {c['slots']['ghcn']} in the GHCN worlds; no world left out. " + k['comparison_with_the_formal_build'].capitalize() + '. '
        + 'Leak check: ' + k['leak_check'] + ' ' + k['earlier_count'].capitalize() + '.', '',
        '## Sessions', '',
        d['sessions']['definition'].capitalize() + '. Jobs of a session, in this order: ' + '; '.join(d['sessions']['jobs']) + '. Training and evaluation are those of the '
        'domain runs, with their learning rates and their execution code, unchanged. ' + d['reproduction'], '',
        '## Analysis and readings', '',
        a['method'].capitalize() + '.', '',
        'World sets. Primary: ' + a['world_sets']['primary'] + '. New worlds: ' + a['world_sets']['new_worlds'] + '. Sensitivity: ' + a['world_sets']['sensitivity'] + '.', '',
        'Quantities. Quarter saturation: ' + a['quantities']['quarter_saturation'] + '. Half saturation: ' + a['quantities']['half_saturation'] + '. Previous-year side: '
        + a['quantities']['previous_year_side'] + '. Paired differences: ' + a['paired_differences'] + '.', '',
        'Bootstrap. Worlds: ' + a['bootstrap']['world'] + '. Worlds and clusters: ' + a['bootstrap']['world_and_cluster'] + '. Intervals: ' + a['bootstrap']['intervals'] + '.', '',
        'Readings (' + r['set'] + '). ' + r['detectable_exposure'].capitalize() + '. Near spillover: ' + r['near_spillover'] + '. Far spillover: ' + r['far_spillover']
        + '. Half saturation: ' + r['half_saturation'] + '. Described without a criterion: ' + '; '.join(a['descriptive']) + '. No p-values.', '',
        '## Stated before the runs, and what was known', '',
        d['stated_before_the_runs'], '', d['prior_contact'], '',
        '## Frozen files', '',
        f"- design `{F1.DESIGN}`: SHA-256 {c['design_sha']}",
        f"- first freeze record `{F1.RECORD}`: SHA-256 {c['rec1_sha']}",
        f"- second freeze record `{SECOND}`: SHA-256 {c['rec2_sha']}",
        f"- manifests of the same-date inputs: USGS {c['inputs_sha']['usgs']}, GHCN {c['inputs_sha']['ghcn']}",
        f"- session bundle `{c['bundle_zip']}`: SHA-256 {c['bundle_zip_sha']} (manifest {c['bundle_manifest_sha']})", '',
        f"The dry run of the analysis script on the bridge worlds read the registered sessions only: in all {c['dry_cells']} combinations of family and domain the per-world "
        f"values equalled the registered ones (largest difference {c['dry_max']:g}). Tests at the freezes: {c['tests'][0]} and {c['tests'][1]} passed. A further test file "
        'rehearses both freezes, the bundle build, this archive and the registration record in a copy of the project. It passed on the drafts before the first freeze and is '
        f"pinned by the first freeze record; on the frozen project the same tests run through `{FREEZE_TEST_B}`, written after the freezes, which prepares the copy from the "
        'frozen files.', '',
        '## Contents of the archive', '',
        f"`{ZIP.name}` holds the design, the two freeze records, the working draft of the design (in Chinese), the manifests of the same-date inputs of both domains, the "
        'scripts of the study (input builder, runner, session bundle builder, session verifier, analysis, the two freeze scripts) and their tests, the record of the dry run, '
        'the script and the two records of the count that preceded the construction rule, the manifest of the session bundle, and the script that built the archive. The '
        'inputs themselves, the session bundle and the frozen code of the domain runs are kept with the project; they are listed with their SHA-256 in the manifests of the '
        'inputs, the bundle manifest and the first freeze record. No design, reading rule, script or result of the earlier registrations is changed.', '']
    return '\n'.join(lines)


def summary(c, d):
    p1 = opening(c)
    p2 = ('Same-date inputs. In a new world the probe slot of the same-date control holds the same-date window of the main reserve station of the slot when that station '
          'passes the bridge rules of the frozen world builder (the screening rules on the same-date context and labels on every day of the same-date label window). '
          'Otherwise the slot takes a replacement: in the candidate order of the construction, the next station that passes the main-reserve rules and the bridge rules, '
          'lies 100 km or more from every unit of the world and is not a main reserve of that world; a station serves at most twice in all, and a replacement fills one '
          f"slot. On the downloaded records every slot is filled without a request: {c['replaced']['usgs']} of {c['slots']['usgs']} slots are replaced in the USGS worlds and "
          f"{c['replaced']['ghcn']} of {c['slots']['ghcn']} in the GHCN worlds, and no world is left out. C_sd, Z_sd and Q_sd of a world share the same reserves, so the "
          'estimands under the same-date control do not depend on a replacement for their internal comparison; in a replaced slot the comparison with the previous-year '
          'control differs in the station as well as in the calendar. One session per family and domain (8 sessions) trains the three policies with the training and '
          'evaluation code of the domain runs, unchanged, and trains C_sd of the bridge world world_01 once more; its forecasts and the base forecasts are compared with '
          'those of the registered sessions as a record of numerical agreement, not as a gate.')
    p3 = ('Analysis. The registered analysis plan of the station domains, its scorer, pooling and bootstrap are applied to the same-date policies (controls C_sd for Z_sd '
          'and Q_sd, C for Z and Q; primary loss scaled MAE). Three sets of worlds are analysed: the primary set (every world with the same-date control: bridge worlds and '
          'new worlds), the new worlds alone (the same-date results of the bridge worlds were known when the design was written) and a sensitivity set without the new '
          'worlds in which more than 16 of the 64 slots are replaced. At quarter saturation (Q_sd): tau, lambda_sib, lambda_far and (sigma_sib - sigma_far)/tau; at half '
          'saturation (Z_sd): tau, lambda_X and the direct share DE/tau, with the between-group comparison G/tau reported together with its baseline term, which a single '
          'policy does not cancel. Each quantity is compared with the same policy under the previous-year control on the same worlds and with the same resampled worlds '
          '(10,000 world-bootstrap draws; also the world x cluster bootstrap of the plan: HUC2 for USGS, 5-degree cells for GHCN). Readings on the primary set, per domain '
          'and family: near-neighbour spillover is called present under the same-date control when the pooled (sigma_sib - sigma_far)/tau at Q_sd is positive and its 95% '
          'world-bootstrap interval lies above 0, with the addition under world resampling only when the world x cluster interval includes 0; far spillover is called lower '
          'when the 95% interval of lambda_far(Q_sd) - lambda_far(Q) lies below 0; a reading is not read when the interval of a tau it divides by includes 0; the '
          'half-saturation quantities are reported without a criterion. No p-values. Stated in advance, without effect on the readings: for temperature a clearly lower '
          'far spillover, near spillover remaining and a higher direct share at half saturation; for discharge small changes.')
    p4 = (frozen_sentence(c) + f" Design: {F1.DESIGN}, SHA-256 {c['design_sha']}; first freeze record SHA-256 {c['rec1_sha']}; second freeze record SHA-256 {c['rec2_sha']}; "
          f"session bundle SHA-256 {c['bundle_zip_sha']}. A dry run of the analysis script on the bridge worlds, from the registered sessions only, gave their registered "
          f"per-world values in all {c['dry_cells']} combinations of family and domain. Known when the design was written: the registered results of both domains under the "
          'previous-year control and the results of the bridge worlds under the same-date control (per world and as means, without intervals); not known: any same-date '
          'model of a new world. No design, reading rule, script or result of the earlier registrations is changed. The archive '
          f"{OSF_FOLDER}/{ZIP.name} holds the design, the two freeze records, the working draft of the design, the manifests of the inputs, the scripts and tests of the "
          'study, the record of the dry run, the count that preceded the construction rule, the manifest of the session bundle and the script that built the archive.')
    return [p1, p2, p3, p4]


def form_text(c, paragraphs):
    return ('# Text for the OSF form (copy and paste)\n\n## Registration title\n' + TITLE + '\n\n'
            f"## Registration description\n{c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: "
            + addenda_list() + ' in the same project. It registers, before any training session, the design, the readings and the code of a same-date control in every world '
            'of the two station domains: the three same-date policies of the bridge worlds are trained in the remaining worlds for the four model families, and near spillover, '
            f"far spillover and the direct share under the same-date control are compared with the previous-year control. See README.md in the folder {OSF_FOLDER}.\n\n"
            '## Open-Ended Registration: Summary\n' + '\n\n'.join(paragraphs) + '\n\n## Metadata\n'
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability\n'
            '- License: CC-By Attribution 4.0 International\n'
            '- Tags: time series foundation models; pretraining exposure; data contamination; spillover; preregistration\n'
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (as for the earlier addenda)\n'
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda\n')


def steps_zh(c, n_paragraphs, zip_sha, readme_sha):
    names = '、'.join(EARLIER)
    nb = c['notebooks']
    zh = {17: '十七', 18: '十八', 19: '十九', 20: '二十'}
    before, this = zh[len(EARLIER)], zh[len(EARLIER) + 1]
    return (f"# 第{this}次 OSF 补登操作步骤：站点域同日期对照（E2）（内部说明，不上传）\n\n"
            '这次补登站点域同日期对照（E2）：冻结的设计、判读方法、全部脚本（含核验和分析脚本）和两个领域的输入清单。分析脚本已在桥接世界上空跑，逐世界的数与已登记的结果一致。'
            f"**补登生效并从 OSF 读回核对之前，不开 {nb[0][:3]}–{nb[-1][:3]} 号 Notebook。**\n\n"
            f"要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。"
            '表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。\n\n'
            f"0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有{before}次补登（{names}），这次是第{this}次。数目不对就先不提交，先改描述。\n"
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
            '9. 提交后，登记状态、标题、描述、摘要和两个文件的 SHA-256 从 OSF 读回，与本地一致后写登记记录；登记记录写好之后才开训练会话。\n\n'
            '## 之后的 Colab 训练会话（登记生效并写好登记记录之后才开始）\n\n'
            f"- 把 `dist/{c['bundle_zip']}` 放到 Drive 的 `MyDrive/Pretraining_Exposure_Audit/`。\n"
            f"- 在 Colab 打开 `notebooks/` 里的 {len(nb)} 个 Notebook（{nb[0]} 到 {nb[-1]}；可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。"
            '一个会话从头到尾用同一种 A100；第 2 步提示是别的型号时运行时会自动断开，重新连接后再点“全部运行”。\n'
            '- 某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里，记录回存到 Drive 后运行时自动断开；失败或中断后不重跑、不改种子、不删除记录。\n'
            '- 出现 “Same-date session completed” 才算完成；跑完并导出后运行时会自动断开。每个会话的结果在 Drive 的 runs/station_same_date_<会话>_…/export/。\n')


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec1, rec2, d, bundle, dry = checked()
    names = members(rec1)
    for rel in names:
        clean((ROOT / rel).read_text(encoding='utf-8'), rel)
    c = context(rec1, rec2, d, bundle)
    readme_text = readme(c, d)
    paragraphs = summary(c, d)
    text_en = form_text(c, paragraphs)
    clean(readme_text, 'README.md')
    clean(text_en, 'OSF_ADDENDUM_TEXT_en.md')
    date = tuple(int(x) for x in rec2['created_utc'][:10].split('-')) + (0, 0, 0)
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
    manifest = dict(addendum=f"{c['ordinal']} addendum to osf.io/f8up7: same-date control in every station world (E2), before any training session",
                    this_addendum=c['n'], earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(names)),
                    design_sha256=c['design_sha'], first_freeze_record_sha256=c['rec1_sha'], second_freeze_record_sha256=c['rec2_sha'],
                    frozen_utc=dict(first=c['t1'], second=c['t2']), inputs_manifest_sha256=c['inputs_sha'],
                    bundle=dict(zip=c['bundle_zip'], sha256=c['bundle_zip_sha'], manifest_sha256=c['bundle_manifest_sha'], notebooks=bundle['notebooks']),
                    dry_run_sha256=file_sha(F2.DRY_RUN), texts_sha256=texts, files={p: file_sha(p) for p in sorted(names)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(names), texts=texts,
                          readme_words=len(readme_text.split()), summary_words=sum(len(p.split()) for p in paragraphs),
                          description_chars=len(text_en.split('## Registration description\n')[1].split('\n\n## ')[0])), indent=1))


if __name__ == '__main__':
    main()
