#!/usr/bin/env python3
# Public copy (2026-12-23); the original, SHA-256 035684cb1d2ed1703759bcd64aaa139946b2c39a66859d71b96297a31d316038, is not part of this release.
# Instructions to the person who runs a session are worded impersonally and the steps of a registration are worded impersonally; only such text is changed.
"""Archive and texts of the OSF addendum of the persistence study (E3), Wikipedia domain; its number follows from EARLIER.

Writes once, in osf_addendum_persistence_v01/: Persistence_study_addendum_v01.zip (fixed member dates, sorted members), README.md
(uploaded beside the zip), OSF_ADDENDUM_TEXT_en.md (the texts of the form), OSF_ADDENDUM_STEPS_zh.md (steps for the submission;
not uploaded) and MANIFEST.json. The texts are generated from the design and the records. Requires: both freeze records of the
study with every file they pin unchanged; the inputs equal to their manifest; the session bundle built from the frozen design and
inputs; the rehearsal summary passed, made with the runner that the first freeze pinned (before its two pinned lines were set);
the dry run made with the frozen analysis script; and no export, run copy, verification record or result of a training session.
Every member and every text is scanned for words that do not belong in a registration.
Usage: python3 scripts/build_osf_addendum_persistence_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, re, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_persistence_wiki_v01 as F1             # noqa: E402
import freeze_persistence_wiki_analysis_v01 as F2    # noqa: E402

FOLDER = ROOT / 'osf_addendum_persistence_v01'
ZIP = FOLDER / 'Persistence_study_addendum_v01.zip'
OSF_FOLDER = 'addendum_persistence_v01'
SELF = 'scripts/build_osf_addendum_persistence_v01.py'
SECOND = 'protocol/persistence_wiki_analysis_freeze_record_v01.json'
INPUTS_MANIFEST = F1.INPUTS + '/manifest.json'
BUNDLE = 'dist/persistence_wiki_bundle_manifest_v01.json'
START = 'dist/START_HERE_PERSISTENCE_WIKI_v01.txt'
REHEARSAL = 'evidence/persistence_wiki_v01/rehearsal/summary_v03.json'
ATTEMPTS = ('evidence/persistence_wiki_v01/rehearsal/attempt1_v01.json', 'evidence/persistence_wiki_v01/rehearsal/attempt2_v02.json')
REHEARSAL_FILES = ('scripts/check_persistence_wiki_rehearsal_v01.py', REHEARSAL) + ATTEMPTS + ('data/controlled/persistence_wiki_rehearsal_v01/manifest.json',
                   'dist/persistence_wiki_rehearsal_bundle_manifest_v01.json', 'dist/persistence_wiki_rehearsal_bundle_manifest_v02.json',
                   'dist/persistence_wiki_rehearsal_bundle_manifest_v03.json')
DRAFT = 'protocol/PERSISTENCE_DESIGN_DRAFT_v01.md'
LATER = ('evidence/persistence_wiki_v01/exports', 'evidence/persistence_wiki_v01/run_copies', 'evidence/persistence_wiki_v01/sessions',
         'evidence/persistence_wiki_v01/analysis')
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da')
MEMBERS = ((F1.DESIGN, F1.RECORD, SECOND, DRAFT, INPUTS_MANIFEST, F1.BUILDER, F1.RUNNER, F1.BUNDLER) + F1.OTHERS + F2.FILES + REHEARSAL_FILES
           + (BUNDLE, START, SELF))
ORDINAL = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth',
           'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth')
sha = lambda b: hashlib.sha256(b).hexdigest()
num = lambda v: ('%g' % v).replace('e-0', 'e-')
cap = lambda t: t[0].upper() + t[1:]


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def file_sha(rel):
    return sha((ROOT / rel).read_bytes())


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def clean(text, where):
    """The internal check of the words that do not belong in a registration (release/check_registered_words_v01.py, not published)."""
    path = ROOT / 'release/check_registered_words_v01.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v01.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v01', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hit = module.first_hit(text)
    require(hit is None, f'{where} contains {hit!r}')


def unfrozen_runner():
    """The runner as the rehearsal ran it: the frozen runner with its two pinned lines put back to the draft lines."""
    out = []
    for line in (ROOT / F1.RUNNER).read_text(encoding='utf-8').splitlines(keepends=True):
        hit = [draft for draft in F1.RUNNER_LINES if line.startswith(draft.split(' = ')[0] + " = '")]
        out.append(hit[0] if hit else line)
    return sha(''.join(out).encode())


def checked():
    rec1, rec2, d = load(F1.RECORD), load(SECOND), load(F1.DESIGN)
    pins = {rec1[k]['path']: rec1[k]['sha256'] for k in ('design', 'input_builder', 'runner', 'bundle_builder')}
    pins.update(rec1['base_files'])
    pins.update(rec1['files'])
    changed = [p for p, h in pins.items() if file_sha(p) != h]
    require(not changed, 'Files of the first freeze record changed: ' + ', '.join(changed))
    require(d['status'] == F1.STATUS and file_sha(INPUTS_MANIFEST) == rec1['inputs']['manifest_sha256'], 'The design is not frozen or the inputs differ from the record')
    man = load(INPUTS_MANIFEST)
    bad = [rel for rel, h in man['files'].items() if file_sha(F1.INPUTS + '/' + rel) != h]
    require(not bad and len(man['files']) == F1.N_FILES, 'Input files differ from their manifest: ' + ', '.join(bad[:5]))
    changed = [p for p, h in rec2['files'].items() if file_sha(p) != h]
    require(rec2['first_freeze_record_sha256'] == file_sha(F1.RECORD) and rec2['design_sha256'] == rec1['design']['sha256'] and not changed,
            'The second freeze record does not belong to the first or its files changed: ' + ', '.join(changed))
    bundle = load(BUNDLE)
    require(bundle['kind'] == 'formal' and bundle['design_sha256'] == rec1['design']['sha256'] and bundle['design_frozen'] is True
            and bundle['inputs_manifest_sha256'] == rec1['inputs']['manifest_sha256'] and bundle['builder_sha256'] == rec1['bundle_builder']['sha256']
            and bundle['files'][F1.RUNNER] == rec1['runner']['sha256'] and file_sha('dist/' + bundle['zip_name']) == bundle['zip_sha256'],
            'The session bundle was not built from the frozen design, inputs and runner, or differs from its manifest')
    reh = load(REHEARSAL)
    require(reh['status'] == 'passed' and sorted(reh['families']) == sorted(d['families']) and all(f['status'] == 'passed' for f in reh['families'].values())
            and reh['runner_sha256'] == unfrozen_runner(), 'The rehearsal did not pass, or ran another runner than the one the first freeze pinned')
    dry = load(F2.DRY_RUN)
    require(dry['analysis_sha256'] == rec2['files'][F2.FILES[1]], 'The dry run was made with another analysis script')
    later = [p for p in LATER if (ROOT / p).exists()]
    require(not later, 'An export, run copy, verification record or result of a training session exists: ' + ', '.join(later))
    require(len(set(MEMBERS)) == len(MEMBERS) and all((ROOT / p).is_file() for p in MEMBERS), 'A member is missing or listed twice')
    return rec1, rec2, d, man, bundle, reh, dry


def addenda_list():
    links = [f'https://osf.io/{x}' for x in EARLIER]
    return ', '.join(links[:-1]) + f' and, as the {ORDINAL[len(EARLIER) - 1]}, {links[-1]}'


def context(rec1, rec2, d, man, bundle, reh, dry):
    tests = re.match(r'(\d+) passed', rec2['tests'] or '')
    fam = reh['families']
    return dict(
        n=len(EARLIER) + 1, ordinal=ORDINAL[len(EARLIER)], t1=rec1['created_utc'], t2=rec2['created_utc'], design_sha=rec1['design']['sha256'],
        rec1_sha=file_sha(F1.RECORD), rec2_sha=file_sha(SECOND), inputs_sha=rec1['inputs']['manifest_sha256'], inputs_files=len(man['files']),
        bundle_zip=bundle['zip_name'], bundle_zip_sha=bundle['zip_sha256'], bundle_manifest_sha=file_sha(BUNDLE), notebooks=sorted(bundle['notebooks']),
        lr=d['learning_rate'], tests=int(tests.group(1)) if tests else None,
        rehearsal_checks={f: v['checks'] for f, v in sorted(fam.items())}, rehearsal_gpu=sorted({g for v in fam.values() for g in v['gpu']}),
        dry_values={f: v['values_compared'] for f, v in dry['families'].items()},
        dry_max=max(v['max_abs_difference'] for v in dry['families'].values()))


def readme(c, d):
    a, ph, r = d['analysis'], d['phases'], d['analysis']['readings']
    lr = (f"{num(c['lr']['chronos2'])} for both" if len(set(c['lr'].values())) == 1 else ', '.join(f'{num(v)} for {f}' for f, v in c['lr'].items()))
    lines = [
        f"# {c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7: persistence study (E3), Wikipedia domain, registered before any training session", '',
        'In the main grid of this project, each time-series foundation model is evaluated as soon as the 96 steps of continued training that expose it end. '
        'In pretraining, exposed data are followed by much further training on other data. This addendum registers '
        'a persistence study on the 16 Wikipedia worlds of the main grid: every model of the policies C, Z and Z_complement is trained as in the main grid and then '
        'trained further on background fragments only; it is evaluated at the end of the exposure and at three points of the further training. '
        f"The design, the input builder, the runner, the session bundle builder, their tests and the manifest of the inputs were frozen on {c['t1']} UTC; the "
        f"session verifier, the analysis script, their tests and a dry run of the analysis on the registered main grid on {c['t2']} UTC. No training job of the study "
        'had run at either time. No training session is run before this registration is approved.', '',
        'Earlier addenda: ' + addenda_list() + '.', '',
        '## What is fixed here', '',
        f"- Design: `{F1.DESIGN}`, SHA-256 `{c['design_sha']}`.",
        f"- First freeze record: `{F1.RECORD}`, SHA-256 `{c['rec1_sha']}`. It lists the SHA-256 of the design, the input builder, the runner, the session bundle "
        'builder and their tests, of the frozen code of the main grid and of the exposure-strength study that they call, and of the manifest of the inputs.',
        f"- Second freeze record: `{SECOND}`, SHA-256 `{c['rec2_sha']}`. It lists the SHA-256 of the session verifier, the analysis script, their tests "
        + (f"({c['tests']} passed at the freeze)" if c['tests'] else '') + ', the freeze script and the dry run.',
        f"- Inputs: `{INPUTS_MANIFEST}`, SHA-256 `{c['inputs_sha']}` ({c['inputs_files']} files, built by the frozen input builder from the pinned files "
        'of the main grid; no data were requested).',
        f"- Session bundle: `dist/{c['bundle_zip']}`, SHA-256 `{c['bundle_zip_sha']}`, and its manifest `{BUNDLE}`, SHA-256 `{c['bundle_manifest_sha']}`, "
        'which lists the three Colab notebooks of the sessions (' + ', '.join(c['notebooks']) + ') with their SHA-256.', '',
        '## Design in brief', '',
        f"- **Question.** {d['purpose']}",
        f"- **Worlds and models.** The 16 worlds: {d['worlds']} Families: Chronos-2 and TimesFM 2.5, learning rate {lr} (the frozen values of the main grid). Policies: "
        + '; '.join(f'{k} ({v})' for k, v in d['policies'].items()) + f". {cap(d['models'])}.",
        f"- **Exposure phase.** {ph['exposure']['description'][0].upper() + ph['exposure']['description'][1:]}.",
        f"- **Background phase.** {ph['background']['description'][0].upper() + ph['background']['description'][1:]}. Checkpoints: "
        + '; '.join(f'{k}: {v}' for k, v in d['checkpoints'].items()) + '.',
        f"- **Inputs.** Input set B: {d['input_sets']['B']}. Input set P: {d['input_sets']['P']} {d['world_index'][0].upper() + d['world_index'][1:]}. "
        f"{d['background_material']}",
        '- **Checks of the inputs.** ' + cap('; '.join(d['leak_checks'])) + '.',
        f"- **Training and evaluation.** {d['training'][0].upper() + d['training'][1:]}. Evaluation {d['evaluation']}.",
        f"- **Sessions.** {d['sessions']['definition']} Order: {d['sessions']['order']}. Runner: {d['sessions']['runner']}. GPU: {d['gpu']}.",
        f"- **Failures.** {cap(d['failure_policy'])}",
        f"- **Analysis.** Per checkpoint: {a['per_checkpoint']}. Comparisons: {a['comparisons']}.",
        f"- **Readings** ({r['applies_to']}): changed, {r['changed']}; stable, {r['stable']}; {r['both']}; undetermined, {r['undetermined']}; "
        f"{r['no_detectable_exposure_effect']}. Primary: {r['primary']}. Summary: {r['summary']}. For Z and Z_complement pooled together the baseline term of the "
        'between-group comparison cancels, so the pooled recovery_G equals 1 - lambda_X and the difference of recovery_G equals minus the difference of lambda_X; '
        'the two readings are one difference read against two margins, and both are reported as the design states.',
        f"- **Described without readings.** {a['descriptive'][0].upper() + a['descriptive'][1:]}. {a['baseline_reproduction'][0].upper() + a['baseline_reproduction'][1:]}.",
        f"- **Stated before the runs.** {d['stated_before_the_runs']}",
        f"- **Interpretation.** {d['interpretation']}", '',
        '## Checks before the freezes', '',
        f"- **Rehearsal.** {cap(d['rehearsal'])} Both families passed every check of `scripts/check_persistence_wiki_rehearsal_v01.py` ("
        + ', '.join(f'{f} {n} checks' for f, n in c['rehearsal_checks'].items()) + f"; {', '.join(c['rehearsal_gpu'])}): the two phases and the four evaluations ran; "
        'the exposure phase equalled the control job of the learning-rate pilot on the same world bit for bit (final state, losses and predictions); the base '
        'model F equalled F of the pilot; the repeated job was identical bit for bit; and the job checks of the session verifier accepted the records of the '
        f"rehearsal. The rehearsal ran the runner that the first freeze pinned, before its two lines that pin the design and the inputs were set. Summary: `{REHEARSAL}`. "
        'Two earlier attempts are recorded in the archive. The first (rehearsal bundle v01) stopped at the first training job of Chronos-2, before its first '
        'step: the runner gave the audit ledger of the frozen execution code the start state under another key than the one the audited trainer reads; the key '
        f"was corrected and a test added (`{ATTEMPTS[0]}`). The second (bundle v02) stopped in the setup cell of the Chronos-2 notebook, before any job: its run "
        "names were those of the first attempt, and the notebook's guard against rerunning a session refused them "
        f"(`{ATTEMPTS[1]}`). The rehearsal that passed used the zip of v02 with notebooks whose run names carry their version (v03).",
        '- **Dry run of the analysis** (`scripts/dry_run_persistence_analysis_v01.py`): the verified main-grid predictions of F, C, Z and Z_complement were put in '
        'the place of every checkpoint. The pooled values at k000 equal those formed from the registered main-grid results of Z and Z_complement ('
        + ', '.join(f'{f} {n} values' for f, n in sorted(c['dry_values'].items())) + f"; largest difference {c['dry_max']:.1e}), and every later checkpoint compares "
        f'as equal to k000. The pooled values are those of Z and Z_complement; the half_pooled values of the main grid also contain policy R, which this study '
        f"does not train. Record: `{F2.DRY_RUN}`.", '',
        '## Order', '',
        '\n'.join(f'{i}. {x[0].upper() + x[1:]}.' for i, x in enumerate(d['order'], 1)), '',
        f"Prior contact: {d['prior_contact']}", '',
        '## What this addendum does not change', '',
        'No design, analysis plan, reading rule or script of the earlier registrations is changed. The exposure phase of every job equals the training of the main '
        'grid batch for batch; the background phase, the checkpoints and their readings are new and are fixed here.', '',
        '## Contents of the archive', '',
        f"`{ZIP.name}` holds {len(MEMBERS)} files: the design, the two freeze records, the working draft of the design in Chinese, the manifest of the inputs, the "
        'scripts of the study (input builder, runner, session bundle builder, session verifier, analysis, the two freeze scripts, the dry run and the check of the '
        'rehearsal) and their tests, the record of the dry run, the summary and the manifests of the rehearsal, the manifest and the instructions of the session '
        'bundle, and the script that built the archive. The inputs themselves (fragments and schedules), the session bundle, the rehearsal exports and the frozen '
        'code of the main grid are kept with the project; they are listed with their SHA-256 in the manifest of the inputs, the bundle manifest, the rehearsal '
        'summary and the first freeze record.', '']
    return '\n'.join(lines)


def summary(c, d):
    r = d['analysis']['readings']
    lr = c['lr']
    p1 = ('The main grid of this project (registration https://osf.io/f8up7 and its addenda) evaluates each time-series foundation model as soon as the 96 steps '
          'of continued training that expose it end. This addendum registers, before any training session, a persistence study (E3) on the 16 Wikipedia worlds of '
          'the main grid for Chronos-2 and TimesFM 2.5. Every model of the control policy C and of the half-saturation policies Z and Z_complement is first trained '
          'as in the main grid (exposure phase: 96 steps on the files of the main grid, copied byte for byte) and then trained further on background fragments '
          'only (background phase: 384 steps from the exposure weights, a new AdamW optimizer and a linear decay of the learning rate to zero; 1,024 fragments of '
          'reserve pages, each presented three times; no fragment contains a 16-day target window of any evaluation unit of the 16 worlds). Each model is evaluated '
          'at the end of the exposure phase (k000) and after 128, 256 and 384 background steps (k128, k256, k384): 96 training jobs and 384 evaluated states, with '
          + (f"the learning rate of the main grid ({num(lr['chronos2'])} for both families)." if lr['chronos2'] == lr['timesfm25'] else
           f"the learning rates of the main grid ({num(lr['chronos2'])} for Chronos-2, {num(lr['timesfm25'])} for TimesFM 2.5)."))
    p2 = ('The scoring and pooling functions of the main grid are applied per family and checkpoint (primary loss: scaled MAE with the frozen lag-7 scale; Z and '
          'Z_complement pooled over the 16 worlds as ratios of means). Each of k128, k256 and k384 is compared with k000 on the same worlds with the world bootstrap '
          'of the analysis plan (10,000 draws, both batches of worlds resampled, the same resampled worlds for both checkpoints): the ratio of the exposure effect '
          'tau, and the differences of the sibling spillover ratio lambda_X and of the share of the exposure effect recovered by the between-group comparison, '
          f"recovery_G. Readings of the two differences: changed when {r['changed']}; stable when {r['stable']}; each criterion is applied on its own, and an interval "
          'that meets both is reported as changed_within_stable_margin; undetermined otherwise or when a bootstrap draw was dropped; not read when the interval of '
          'tau at the checkpoint includes 0. The readings at k384 are primary; those at k128 and k256 describe the course. For Z and Z_complement pooled together '
          'recovery_G equals 1 - lambda_X, so the two readings are one difference read against two margins. No direction is expected in advance; the readings are '
          'applied as written. No p-values.')
    p3 = (f"The design (protocol/persistence_wiki_design_v01.json, SHA-256 {c['design_sha']}), the input builder, the runner, the session bundle builder, their tests "
          f"and the manifest of the inputs were frozen on {c['t1']} UTC (protocol/persistence_wiki_freeze_record_v01.json, SHA-256 {c['rec1_sha']}); the session "
          f"verifier, the analysis script and their tests on {c['t2']} UTC (protocol/persistence_wiki_analysis_freeze_record_v01.json, SHA-256 {c['rec2_sha']}). "
          'The exposure phase calls the frozen execution code of the main grid unchanged; the background phase is new code, and its differences from the frozen '
          'code are listed in the runner and tested. Before the freezes an engineering rehearsal on a world of reserve pages of the learning-rate pilot (control '
          'policy only; not evidence) ran both phases and the four evaluations for both families: the exposure phase equalled the job of the learning-rate pilot bit '
          'for bit, the repeated job was identical, and the session verifier accepted its records. Two earlier attempts, recorded in the archive, stopped before any '
          "training step: one at a key of the audit ledger, since corrected, and one at the notebook's guard against rerunning a session. A dry run of the "
          'analysis script with the main-grid predictions '
          'at every checkpoint reproduced the registered main-grid values of Z and Z_complement. The session bundle has SHA-256 '
          f"{c['bundle_zip_sha']}. No training session is run before this registration is approved.")
    p4 = ('No design, reading rule or script of the earlier registrations is changed. The archive '
          f"{OSF_FOLDER}/{ZIP.name} contains the design, the two freeze records, the working draft of the design in Chinese, the manifest of the inputs, the scripts "
          'and tests of the study, the record of the dry run, the summary and manifests of the rehearsal, the manifest and instructions of the session bundle, and '
          'the script that built the archive.')
    return [p1, p2, p3, p4]


def form_text(c, paragraphs):
    return ('# Text for the OSF form (copy and paste)\n\n## Registration title\n'
            'Addendum to registration osf.io/f8up7: persistence study (E3), Wikipedia domain, design, readings and code frozen before training\n\n'
            f"## Registration description\n{c['ordinal'].capitalize()} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: "
            + addenda_list() + ' in the same project. It registers, before any training session, the design, the readings and the code of a persistence study: '
            'on the 16 Wikipedia worlds of the main grid, Chronos-2 and TimesFM 2.5 are trained as in the main grid and then trained further on background data '
            'only, and the spillover ratio and the recovery of the between-group comparison after 128, 256 and 384 further steps are compared with those at the end '
            f"of the exposure. See README.md in the folder {OSF_FOLDER}.\n\n"
            '## Open-Ended Registration: Summary\n' + '\n\n'.join(paragraphs) + '\n\n## Metadata\n'
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability\n'
            '- License: CC-By Attribution 4.0 International\n'
            '- Tags: time series foundation models; pretraining exposure; data contamination; forgetting; preregistration\n'
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (as for the earlier addenda)\n'
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda\n')


def steps_zh(c, n_paragraphs, zip_sha, readme_sha):
    names = '、'.join(EARLIER)
    nb = c['notebooks']
    zh = {16: '十六', 17: '十七', 18: '十八', 19: '十九'}
    before, this = zh[len(EARLIER)], zh[len(EARLIER) + 1]
    return (f"# 第{this}次 OSF 补登操作步骤：持久性实验（E3）（内部说明，不要上传）\n\n"
            '这次补登持久性实验（E3）：冻结的设计、判读方法、全部脚本（含核验和分析脚本）和输入清单。工程预演已通过：两段训练和四个评测点都跑通，'
            '曝光段与学习率试跑的同一作业逐位相同，重复作业逐位相同，核验脚本接受预演记录。分析脚本在已登记的主网格上空跑一遍，结果一致。'
            f"**补登生效、读回核对之前，不开 {nb[0][:3]}–{nb[-1][:3]} 号 Notebook。**\n\n"
            f"要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。"
            '表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。\n\n'
            f"0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有{before}次补登（{names}），这次是第{this}次。数目不对就先不提交，改好描述再提交。\n"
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
            '9. 提交后从 OSF 读回登记状态、标题、描述、摘要和两个文件的 SHA-256，与本地一致后写登记记录，然后才开训练会话。\n\n'
            '## 之后的 Colab 训练会话（登记生效并核对之后才开始）\n\n'
            f"- 把 `dist/{c['bundle_zip']}` 放到 Drive 的 `MyDrive/Pretraining_Exposure_Audit/`。\n"
            f"- 在 Colab 打开 `notebooks/` 里的三个 Notebook（{'、'.join(nb)}；可以同时开，也可以依次跑），GPU 选 A100（40GB 或 80GB），运行全部，授权 Drive。"
            '一个会话从头到尾用同一种 A100；第 2 步提示是别的型号时运行时会自动断开，重新连接后再点“全部运行”。\n'
            '- 某个作业显示 nonfinite 属于正常记录，会话会继续。其他任何失败都会停在那里，记录回存到 Drive 后运行时自动断开；不要重跑、改种子或删除记录。\n'
            '- 出现 “Persistence session completed” 才算完成；跑完并导出后运行时会自动断开。\n'
            '- 三个会话都完成后从 Drive 取回 export/ 里的文件。\n')


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec1, rec2, d, man, bundle, reh, dry = checked()
    for rel in MEMBERS:
        clean((ROOT / rel).read_text(encoding='utf-8'), rel)
    c = context(rec1, rec2, d, man, bundle, reh, dry)
    readme_text = readme(c, d)
    paragraphs = summary(c, d)
    text_en = form_text(c, paragraphs)
    clean(readme_text, 'README.md')
    clean(text_en, 'OSF_ADDENDUM_TEXT_en.md')
    date = tuple(int(x) for x in rec2['created_utc'][:10].split('-')) + (0, 0, 0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(MEMBERS):
            info = zipfile.ZipInfo(p, date_time=date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (ROOT / p).read_bytes())
    data = buf.getvalue()
    FOLDER.mkdir(exist_ok=True)
    ZIP.write_bytes(data)
    (FOLDER / 'README.md').write_text(readme_text, encoding='utf-8')
    (FOLDER / 'OSF_ADDENDUM_TEXT_en.md').write_text(text_en, encoding='utf-8')
    (FOLDER / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps_zh(c, len(paragraphs), sha(data), file_sha(FOLDER.name + '/README.md')), encoding='utf-8')
    texts = {n: file_sha(FOLDER.name + '/' + n) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md')}
    manifest = dict(addendum=f"{c['ordinal']} addendum to osf.io/f8up7: persistence study (E3), Wikipedia domain, before any training session",
                    this_addendum=c['n'], earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=c['design_sha'], first_freeze_record_sha256=c['rec1_sha'], second_freeze_record_sha256=c['rec2_sha'],
                    frozen_utc=dict(first=c['t1'], second=c['t2']), inputs_manifest_sha256=c['inputs_sha'],
                    bundle=dict(zip=c['bundle_zip'], sha256=c['bundle_zip_sha'], manifest_sha256=c['bundle_manifest_sha'], notebooks=bundle['notebooks']),
                    rehearsal_summary_sha256=file_sha(REHEARSAL), dry_run_sha256=file_sha(F2.DRY_RUN), texts_sha256=texts,
                    files={p: file_sha(p) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS), texts=texts,
                          readme_words=len(readme_text.split()), summary_words=sum(len(p.split()) for p in paragraphs)), indent=1))


if __name__ == '__main__':
    main()
