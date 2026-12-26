"""Build the OSF package of the twenty-first addendum to osf.io/f8up7: the confirmatory experiment of the language-model
variants study (E9), its design, materials, code and predictions, registered before any training of the design.

Checks first (checked): the design is frozen and every file pinned by its freeze record is unchanged; the three sessions of
the calculation without training are verified (passed, complete, not a test run, this design and these worlds); the prediction
record names this design and the three verification records, was written after the freeze and counts no verified training
session; no registration record, no training bundle and no export of a training session exists. Every member of the archive
passes the internal word check of the project (release/check_registered_words_v02.py, not published) and holds no text of the
GSM-Symbolic data, which are not distributed. The archive holds the design, its freeze record and design text (in Chinese);
the materials with their freeze record, amendment A, the review list of the templates and the comparison with GSM8K; the pins
and manifests of the worlds; the scripts of the study with their tests; the prediction record with the three verification
records and the manifest of the session bundle; the frozen designs, freeze records, verification records and results of the
pilot and of the calculation without training that preceded it; and this script. It holds no world, no text of GSM-Symbolic
or MGSM and no operating note. Written to osf_addendum_llm_variants_confirmatory_v01/: the archive, README.md, the text for
the OSF form, the steps of the submission (not uploaded) and MANIFEST.json.
Usage: python3 scripts/build_osf_addendum_llm_variants_confirmatory_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'osf_addendum_llm_variants_confirmatory_v01'
ZIP = FOLDER / 'Llm_variants_confirmatory_addendum_v01.zip'
OSF_FOLDER = 'addendum_llm_variants_confirmatory_v01'
SELF = 'scripts/build_osf_addendum_llm_variants_confirmatory_v01.py'
DESIGN = 'protocol/llm_variants_confirmatory_design_v01.json'
RECORD = 'protocol/llm_variants_confirmatory_freeze_record_v01.json'
TEXT = 'protocol/LLM_VARIANTS_CONFIRMATORY_DESIGN_DRAFT_v03.md'
PREDICTIONS = 'protocol/llm_variants_confirmatory_predictions_v01.json'
REGISTRATION = 'protocol/llm_variants_confirmatory_registration_record_v01.json'
MATERIALS = 'protocol/llm_variants_confirmatory_materials_v01.json'
MATERIALS_RECORD = 'protocol/llm_variants_confirmatory_materials_freeze_record_v01.json'
AMENDMENT_A = 'protocol/llm_variants_confirmatory_materials_amendment_a_v01.json'
PILOT_DESIGN = 'protocol/llm_variants_pilot_design_v01.json'
PILOT_RECORD = 'protocol/llm_variants_pilot_freeze_record_v01.json'
PILOT_RESULT = 'evidence/llm_variants_v01/pilot/analysis/RESULT.json'
PRECHECK_RECORD = 'protocol/llm_variants_precheck_freeze_record_v01.json'
SYMBOLIC_DATA = 'data/llm_variants_v01/gsm_symbolic/main/test.jsonl'
STATUS = 'frozen_before_any_model_is_run_on_the_worlds'
FAMILIES = (('qwen3_17b', 'Qwen3-1.7B'), ('eurollm_17b', 'EuroLLM-1.7B'), ('granite4_1b', 'Granite-4.0-1B'))
VERIFICATION = tuple(f'evidence/llm_variants_v01/confirmatory/sessions/{f}_variants_emulation_verification.json' for f, _ in FAMILIES)
LATER = (REGISTRATION, 'dist/pretraining_exposure_llm_variants_confirmatory_v01.zip', 'dist/llm_variants_confirmatory_bundle_manifest_v01.json')
NOTEBOOKS = '169–180'
EARLIER = ('dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7', '5dcxg', 'urhs2', 'sqxjg', 'vsk3w',
           'ej7da', 'x5wv8', 'bmzn6', 'x5uw2')
ORDINAL = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth',
           'fourteenth', 'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth', 'twentieth', 'twenty-first')
TITLE = ('Addendum to registration osf.io/f8up7: variants of benchmark problems in language models (E9), confirmatory design, materials, code and '
         'predictions registered before training')

MEMBERS = (
    # the design, its freeze record and its text; the prediction record and what it rests on
    DESIGN, RECORD, TEXT, PREDICTIONS, *VERIFICATION, 'dist/llm_variants_emulation_bundle_manifest_v01.json',
    # the materials, their freeze record and amendment A; the pins and manifests of the worlds
    MATERIALS, MATERIALS_RECORD, AMENDMENT_A, 'protocol/LLM_VARIANTS_TEMPLATES_REVIEW_v04.md',
    'evidence/llm_variants_v01/confirmatory/templates_comparison_v02.json',
    'protocol/llm_variants_confirmatory_worlds_pin_v01.json', 'protocol/llm_variants_symbolic_worlds_pin_v01.json',
    'protocol/llm_variants_symbolic_worlds_pin_v02.json', 'data/llm_variants_v01/confirmatory/worlds/manifest.json',
    'data/llm_variants_v01/confirmatory/symbolic_worlds_v02/manifest.json', 'data/llm_variants_v01/gsm_symbolic/acquisition_record_v01.json',
    'data/llm_variants_v01/pilot/token_pieces/manifest.json',
    # the pilot and the calculation without training that preceded it: designs, freeze records, texts, verification records, results
    PILOT_DESIGN, PILOT_RECORD, 'protocol/LLM_VARIANTS_FORMAL_DESIGN_DRAFT_v03.md', PILOT_RESULT,
    *(f'evidence/llm_variants_v01/pilot/sessions/{f}_variants_pilot_{c}_verification.json' for f, _ in FAMILIES for c in 'ab'),
    'protocol/llm_variants_precheck_design_v01.json', PRECHECK_RECORD, 'protocol/llm_variants_precheck_worlds_pin_v01.json',
    'protocol/LLM_VARIANTS_PRECHECK_DESIGN_DRAFT_v03.md', 'protocol/LLM_VARIANTS_TEMPLATES_REVIEW_v02.md',
    'evidence/llm_variants_v01/precheck/analysis/RESULT.json', 'evidence/llm_variants_v01/templates_gsm8k_comparison_v01.json',
    *(f'evidence/llm_variants_v01/precheck/sessions/{f}_precheck_verification.json' for f, _ in FAMILIES),
    'data/llm_variants_v01/mgsm/acquisition_record_v01.json',
    # the scripts of the study and their tests
    *(f'scripts/{n}.py' for n in (
        'acquire_llm_variants_gsm_symbolic_v01', 'acquire_llm_variants_mgsm_v01', 'amend_llm_variants_confirmatory_materials_a_v01',
        'analyze_llm_variants_confirmatory_v01', 'analyze_llm_variants_pilot_v01', 'analyze_llm_variants_precheck_v01',
        'build_llm_variants_confirmatory_colab_v01', 'build_llm_variants_pilot_colab_v01', 'build_llm_variants_precheck_colab_release_v01',
        'build_llm_variants_precheck_colab_v01', 'build_llm_variants_token_pieces_v01', 'check_llm_variants_templates_v01',
        'check_llm_variants_templates_v02', 'freeze_llm_variants_confirmatory_materials_v01', 'freeze_llm_variants_confirmatory_v01',
        'freeze_llm_variants_pilot_v01', 'freeze_llm_variants_precheck_v01', 'llm_variants_answers_v01', 'llm_variants_templates_v01',
        'llm_variants_templates_v02', 'predict_llm_variants_confirmatory_v01', 'prepare_llm_variants_confirmatory_worlds_v01',
        'prepare_llm_variants_symbolic_worlds_v01', 'prepare_llm_variants_symbolic_worlds_v02', 'prepare_llm_variants_worlds_v01',
        'run_llm_variants_confirmatory_v01', 'run_llm_variants_emulation_v01', 'run_llm_variants_pilot_v01', 'run_llm_variants_precheck_v01',
        'test_llm_variants_confirmatory_v01', 'test_llm_variants_pilot_v01', 'test_llm_variants_precheck_v01', 'test_llm_variants_templates_v01',
        'test_llm_variants_templates_v02', 'verify_llm_variants_confirmatory_session_v01', 'verify_llm_variants_emulation_session_v01',
        'verify_llm_variants_pilot_session_v01', 'verify_llm_variants_precheck_session_v01')),
    SELF)
PILOT_RATIOS = dict(a_r0='1.006, 1.089 and 1.046', a_H='0.67, 1.27 and 0.99', b_r0='1.92, 0.33 and 1.86')     # as the design states them (checked)
sha = lambda b: hashlib.sha256(b).hexdigest()
cap = lambda s: s[:1].upper() + s[1:]            # str.capitalize would lower-case the rest of the sentence
utc = lambda s: s[:19].replace('T', ' ')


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


def not_distributed():
    """Openings of every question and answer of the GSM-Symbolic file, and the texts of its marker column."""
    rows = [json.loads(x) for x in (ROOT / SYMBOLIC_DATA).read_text(encoding='utf-8').splitlines() if x.strip()]
    keys = {r[k][:60] for r in rows for k in ('question', 'answer', 'original_question', 'original_answer') if len(r[k]) > 60}
    return keys | {r['canary'] for r in rows}


def checked():
    rec, d, pred = load(RECORD), load(DESIGN), load(PREDICTIONS)
    require(len(set(MEMBERS)) == len(MEMBERS) and all((ROOT / p).is_file() for p in MEMBERS),
            'A member is missing or listed twice: ' + ', '.join(p for p in MEMBERS if not (ROOT / p).is_file()))
    pinned = dict(rec['files'])
    pinned[rec['design']['path']] = rec['design']['sha256']
    pinned.update({v: rec['base'][k + '_sha256'] for k, v in rec['base'].items() if k + '_sha256' in rec['base']})
    changed = [p for p, h in pinned.items() if file_sha(p) != h]
    require(not changed and d['status'] == STATUS and d['frozen_utc'] == rec['created_utc'], 'The design is not frozen or frozen files changed: ' + ', '.join(changed))
    for other in (MATERIALS_RECORD, PILOT_RECORD, PRECHECK_RECORD):          # members pinned by the earlier freeze records are unchanged
        files = load(other)['files']
        moved = [p for p in MEMBERS if p in files and file_sha(p) != files[p]]
        require(not moved, f'{other}: changed since its freeze: ' + ', '.join(moved))
    design_sha = rec['design']['sha256']
    ver = {}
    for (family, _), path in zip(FAMILIES, VERIFICATION):
        v = load(path)
        require(v['status'] == 'passed' and v['complete'] and not v['test_mode'] and v['family'] == family and v['design_sha256'] == design_sha
                and v['worlds_manifest_sha256'] == rec['worlds']['manifest_sha256'] and not v['nonfinite_jobs'] and not v['scaled_nonfinite_jobs']
                and v['repeat']['identical'] and v['started_utc'] > rec['created_utc'], f'{path}: not a verified run of this design')
        ver[family] = v
    require(pred['design_sha256'] == design_sha and pred['design_frozen'] and not pred['test_mode'] and pred['verified_training_sessions_of_the_design'] == 0
            and pred['created_utc'] > max(v['created_utc'] for v in ver.values())
            and set(pred['verification_records_sha256'].values()) == {file_sha(p) for p in VERIFICATION}
            and all(pred['families'][f][rate]['available'] for f, _ in FAMILIES for rate in ('r0', 'H')), 'The prediction record does not fit the verified runs')
    stated = d['predictions']
    require('ratios 1.006, 1.089, 1.046' in stated['r0'] and 'ratios 0.67, 1.27, 0.99' in stated['H'] and '1.92, 0.33 and 1.86' in stated['cell_b'],
            'The ratios of the pilot are not those that the design states')
    later = [p for p in LATER if (ROOT / p).exists()]
    later += [str(p.relative_to(ROOT)) for p in (ROOT / 'evidence/llm_variants_v01/confirmatory').rglob('*') if 'confirm_' in p.name or 'symbolic' in p.name]
    require(not later, 'A record of a later stage exists: ' + ', '.join(later))
    return rec, d, pred, ver


def addenda_list():
    links = [f'https://osf.io/{x}' for x in EARLIER]
    return ', '.join(links[:-1]) + f' and, as the {ORDINAL[len(EARLIER) - 1]}, {links[-1]}'


def rate(x):
    return f'{x:.0e}'.replace('e-0', 'e-')


def context(rec, d, pred, ver):
    mat, am, pilot = load(MATERIALS), load(AMENDMENT_A), load(PILOT_RESULT)
    cells = {c: [k for f, k in FAMILIES if f in pilot['decision'][c]['families_supporting_at_strong']] for c in 'ab'}
    return dict(n=len(EARLIER) + 1, ordinal=ORDINAL[len(EARLIER)], frozen=rec['created_utc'], design_sha=rec['design']['sha256'], record_sha=file_sha(RECORD),
                text_sha=d['design_document']['sha256'], pred_sha=file_sha(PREDICTIONS), pred_created=pred['created_utc'],
                materials_sha=file_sha(MATERIALS), materials_frozen=mat['frozen_utc'], amendment_sha=file_sha(AMENDMENT_A), amendment_created=am['created_utc'],
                worlds_manifest=rec['worlds']['manifest_sha256'], worlds_pin=rec['worlds']['pin_sha256'], symbolic_manifest=rec['symbolic']['manifest_sha256'],
                symbolic_pin=rec['symbolic']['pin_sha256'], pilot_result_sha=file_sha(PILOT_RESULT), pilot_created=pilot['created_utc'],
                pilot_strong=cells, pilot_r0={c: len(pilot['decision'][c]['families_supporting_at_r0']) for c in 'ab'},
                first_start=min(v['started_utc'] for v in ver.values()), last_start=max(v['started_utc'] for v in ver.values()),
                last_verified=max(v['created_utc'] for v in ver.values()), checks=sorted({v['checks'] for v in ver.values()}),
                jobs=sorted({v['jobs'] for v in ver.values()}), gpus=sorted({v['gpu'] for v in ver.values()}), bundle=sorted({v['bundle_zip_sha256'] for v in ver.values()}),
                tests=rec['tests']['summary'].split(' in ')[0], pinned=len(rec['files']), scripts=sum(1 for p in MEMBERS if p.startswith('scripts/')))


def predicted_rows(pred):
    out = []
    for f, name in FAMILIES:
        e = pred['families'][f]
        lo, hi = {k: e[k]['measured_lambda_X_that_confirms'][0] for k in e}, {k: e[k]['measured_lambda_X_that_confirms'][1] for k in e}
        out.append((name, *(x for k in ('r0', 'H') for x in (e[k]['lambda_X'], lo[k], hi[k], e[k]['sib_minus_far_over_tau']))))
    return out


def opening(c):
    return ('The registered language-model module of this project (https://osf.io/gfn5z; predictions https://osf.io/twqfg) exposed the opening passage of a '
            'Wikipedia article and measured the effect on the same article in the other language. This addendum registers, before any training of its design, a '
            'confirmatory experiment on a second kind of relative, the variant of a benchmark problem: two instances of one template of an arithmetic word problem, '
            'which differ in the names, in every number and in the answer. Three language models (Qwen3-1.7B, EuroLLM-1.7B, Granite-4.0-1B) are trained for 96 '
            'steps on fragments in which the probe slot of a problem holds that problem or sham content, each policy against a control of the same world. The '
            'experiment asks whether exposure lowers the loss of the exposed problems (reading E, the premise), whether the unexposed variants change as well, so '
            'that the perturbation audit, the comparison of exposed problems with their unexposed variants, misstates the effect of exposure (reading B, the main '
            'reading), and whether the other instance of an exposed template changes more than the problems of other templates (reading S). It runs on eight new '
            'worlds per cell, built from 256 templates written for this study, at the learning rate of the module (r0) and at a strong learning rate fixed by a '
            'pilot (H), in two cells: the target of a problem is its worked solution with the answer (cell a) or the answer alone (cell b). The predictions of the '
            'frozen-gradient emulation for cell a, computed without training after the freeze of the design, are registered with it.')


def frozen_sentence(c):
    return (f"The materials (templates and rules of the worlds) were frozen on {utc(c['materials_frozen'])} UTC, before any world was built, and amended once on "
            f"{utc(c['amendment_created'])} UTC (amendment A). The design and every script with its tests were frozen on {utc(c['frozen'])} UTC, before any "
            'model was run on the worlds of the experiment. After that freeze, three sessions computed the emulation without training on the eight worlds of cell a '
            f"(started {utc(c['first_start'])} to {utc(c['last_start'])} UTC), each was verified, and the prediction record was written on {utc(c['pred_created'])} "
            'UTC. No model has been trained for this design. The bundle of the training sessions is built only after this registration is approved and recorded.')


def prediction_table(pred):
    lines = ['| Model | predicted λ_X at r0 | confirmed when the measured value lies in | predicted λ_X at H | confirmed when the measured value lies in |',
             '|---|---|---|---|---|']
    for name, a, alo, ahi, _, b, blo, bhi, _ in predicted_rows(pred):
        lines.append(f'| {name} | {a:.3f} | [{alo:.3f}, {ahi:.3f}] | {b:.3f} | [{blo:.3f}, {bhi:.3f}] |')
    return lines


def readme(c, d, pred):
    r, s, p, t, e, lr = d['readings'], d['sessions'], d['predictions'], d['training'], d['emulation'], d['learning_rates']
    rows = predicted_rows(pred)
    lines = [
        f"# {cap(c['ordinal'])} addendum to registration https://osf.io/f8up7: variants of benchmark problems in language models (E9), confirmatory design, "
        'materials, code and predictions registered before training', '',
        opening(c), '', frozen_sentence(c), '',
        '## Worlds and materials', '',
        'A template is an arithmetic word problem with one or two names and several integer slots, and a worked solution in the format of GSM8K (one sentence '
        'per step, every calculation written as expression = <<expression=value>>value, and a last line #### answer). Instances 0 and 1 of a template are '
        'two problems with different names, a different number in every slot and a different answer; they form a sibling pair. The 256 templates of the '
        'experiment (T101 to T356, `scripts/llm_variants_templates_v02.py`) were written for this study and are not taken or adapted from an existing benchmark; '
        'they were checked by program against every problem of GSM8K and against each other, and reviewed one by one (`protocol/LLM_VARIANTS_TEMPLATES_REVIEW_v04.md`).', '',
        f"Worlds: {d['worlds']['note']}. A world has 64 units in 32 sibling pairs, in four strata of similarity; each of the 256 templates is a unit template in "
        'one world only and occurs in no background or reserve fragment. Background and reserve fragments come from the 100 templates of the first module, which '
        'are units in no world of the experiment. Cell a and cell b of one index hold the same units; the fragments differ (with or without the worked solution). '
        f"Policies: {', '.join(d['policies'])} (C the control; Z and Z_complement half saturation, each exposing one problem of every pair; Q quarter saturation: "
        '16 exposed problems, their 16 siblings and 32 far problems).', '',
        f"Public benchmark: {d['symbolic']['role']}. {cap(d['symbolic']['build'])}. {cap(d['symbolic']['note'])}. The GSM-Symbolic data "
        '(licence CC BY-NC-ND 4.0) are downloaded by a script at a pinned revision; the archive holds the record of the download and the pins and manifests of '
        'the worlds, and no text of the data.', '',
        '## Conditions and sessions', '',
        'Models: ' + '; '.join(f"{d['families'][f]['repo']} at revision {d['families'][f]['revision'][:12]}" for f, _ in FAMILIES) + '. Learning rates: '
        + '; '.join(f"{name}: r0 {rate(lr[f]['r0'])}, H {rate(lr[f]['H']['a'])} in cell a and {rate(lr[f]['H']['b'])} in cell b" for f, name in FAMILIES)
        + f". Here {d['learning_rate_note']}.", '',
        f"Training: {t['steps']} steps, batch size {t['batch_size']}, {t['optimizer']}, weight decay {t['weight_decay']}, {t['schedule']}; {t['loss']}; a fresh "
        f"copy of the released weights for every training. Evaluations: {d['evaluations']['token_losses']}; {d['evaluations']['generation']}.", '',
        f"Sessions: {s['count']}, four per model: " + '; '.join(f"{k} ({v}; {s['trainings'][k]} trainings)" for k, v in s['worlds'].items())
        + f". {s['trainings']['total']} trainings in all. Jobs of a session: " + '; '.join(s['jobs']) + f". {cap(s['nonfinite'])}. {cap(s['interrupted'])}.", '',
        '## Readings', '',
        f"Loss: {r['loss']}. Records: {r['records']}. Strata: {r['strata']}. World values at half saturation: {r['world_values']['half']}; at quarter "
        f"saturation: {r['world_values']['quarter']}. Test: {r['test']}. Level: {r['level']}.", '',
        '- E, ' + r['E'] + '.', '- B, ' + r['B'] + '.', '- S, ' + r['S'] + '.', '',
        f"Summary: {r['summary']} (families_min {r['families_min']}). Secondary readings: " + '; '.join(r['secondary']) + f". {cap(r['cell_b'])}. Intervals: "
        f"{r['intervals']['use']} ({r['intervals']['draws']:,} draws over {r['intervals']['unit']}). Non-finite values: {r['nonfinite']}. GSM-Symbolic worlds: "
        f"{r['symbolic']}. {cap(d['scale_comparison'])}.", '',
        '## Predictions registered for cell a', '',
        f"{cap(e['role'])}. Sessions: one per model ({e['sessions']}), {e['emulations']['per_family']} emulations each; jobs: " + '; '.join(e['jobs']) + '. '
        f"The three sessions ran on {', '.join(c['gpus'])} from the bundle with SHA-256 {c['bundle'][0]}; each passed its verification ({c['jobs'][0]} jobs and "
        f"{c['checks'][0]} checks per session; no job with a non-finite value at either displacement scale; the repeated first emulation identical to its first "
        'run).', '',
        f"Registered quantity: {p['quantity']}. At r0: {p['r0'].split(';')[0]}. At H: {p['H'].split(';')[0]}. Criterion: {p['criterion']} (ratio_min "
        f"{p['ratio_min']}, ratio_max {p['ratio_max']}). {cap(p['worlds'])}. Reported: {p['reported']}. Cell b: {p['cell_b']}.", '',
        *prediction_table(pred), '',
        'Predicted (σ_sib − σ_far)/τ of policy Q, reported without a criterion: ' + '; '.join(f'{x[0]} {x[4]:.2f} at r0 and {x[8]:.2f} at H' for x in rows)
        + '. The prediction record lists the predicted values of every world.', '',
        '## Order', '',
        cap(d['registration']['order']) + '. The analysis recomputes the world-level numbers of the predictions from the verified runs and requires that they '
        'equal the registered record.', '',
        '## What was known at the freeze', '',
        'A calculation without training on worlds of the first module and a pilot with training on three worlds per cell preceded this design; both were frozen '
        'before they ran, neither was registered, and their designs, freeze records, verification records and results are in the archive. The pilot was '
        f"exploratory, without intervals. Its rules gave: the strong learning rates H above (rule 1); cell a supported by {c['pilot_r0']['a']} of 3 models at r0 "
        f"and by {len(c['pilot_strong']['a'])} of 3 at H, cell b by {c['pilot_r0']['b']} of 3 at r0 and by {len(c['pilot_strong']['b'])} of 3 at H "
        f"({' and '.join(c['pilot_strong']['b'])}), so that both cells enter this experiment (rules 2 and 3); and, for the emulation in cell a at r0, ratios of "
        f"predicted to measured lambda_X of Z alone, over three worlds, of {PILOT_RATIOS['a_r0']}, all within [{p['ratio_min']}, {p['ratio_max']}] (rule 4). At H the "
        f"same comparison, reported in the pilot without a rule, gave ratios of {PILOT_RATIOS['a_H']}; in cell b the ratios at r0 were {PILOT_RATIOS['b_r0']}, and no "
        'prediction is registered for that cell. The units of the pilot are instances of the 100 templates '
        'of the first module and are units in no world of this experiment. When the design was frozen, no model had been run on the worlds of the experiment; '
        'when this addendum was built, the emulation without training had been run on the eight worlds of cell a and no model had been trained on any world of '
        'the design.', '',
        '## Amendment A of the materials', '',
        'After the materials were frozen and the worlds built, the token-piece tables were checked on the built worlds: they give every fragment of the sixteen '
        'worlds of the experiment back exactly, but not every unit fragment of the first build of the GSM-Symbolic worlds, where currency and division signs are '
        'split into several tokens, so that the answers module cannot read those targets. The rule that makes a GSM-Symbolic template usable gained one condition '
        '(the tables of all three models give the cell-a fragments of instances 0 and 1 back exactly); 68 of 100 templates are usable instead of 81, and the '
        'two worlds per cell were built again. The first build is kept unchanged and no session reads it. The amendment was written before any model was run on '
        'these worlds; the sixteen worlds of the experiment and the 256 templates are not affected.', '',
        '## Frozen files', '',
        f"- design `{DESIGN}`: SHA-256 {c['design_sha']}",
        f"- freeze record `{RECORD}`: SHA-256 {c['record_sha']} ({c['pinned']} pinned files; tests: {c['tests']})",
        f"- design text `{TEXT}` (in Chinese): SHA-256 {c['text_sha']}",
        f"- prediction record `{PREDICTIONS}`: SHA-256 {c['pred_sha']}",
        f"- materials `{MATERIALS}`: SHA-256 {c['materials_sha']}; amendment A `{AMENDMENT_A}`: SHA-256 {c['amendment_sha']}",
        f"- worlds of the experiment: manifest SHA-256 {c['worlds_manifest']} (pin {c['worlds_pin']})",
        f"- GSM-Symbolic worlds, second build: manifest SHA-256 {c['symbolic_manifest']} (pin {c['symbolic_pin']})",
        f"- result of the pilot `{PILOT_RESULT}`: SHA-256 {c['pilot_result_sha']}", '',
        '## Contents of the archive', '',
        f"`{ZIP.name}` holds {len(MEMBERS)} files: the design, its freeze record and its text; the prediction record, the three verification records it rests "
        'on and the manifest of the session bundle; the materials with their freeze record and amendment A, the review list of the templates and the record of '
        'their comparison with GSM8K; the pins and manifests of the worlds, the record of the download of GSM-Symbolic and the manifest of the token-piece '
        'tables; the designs, freeze records, design texts, verification records and results of the pilot and of the calculation without training that preceded '
        f"it; the {c['scripts']} scripts of the study with their tests (templates, world builders, runners, session verifiers, analyses, the prediction script, "
        'bundle builders, freeze scripts); and the script that built the archive. The worlds, the token-piece tables and the project files that the scripts '
        'import from the registered language-model module are kept with the project; the freeze record lists each with its SHA-256. The archive holds no text of '
        'GSM-Symbolic. No design, reading rule, script or result of the earlier registrations is changed.', '']
    return '\n'.join(lines)


def summary(c, d, pred):
    r, s, p, lr = d['readings'], d['sessions'], d['predictions'], d['learning_rates']
    rows = predicted_rows(pred)
    p1 = opening(c)
    p2 = ('Design. A template is an arithmetic word problem with a worked solution in the format of GSM8K; instances 0 and 1 of a template differ in the names, '
          'in every number and in the answer and form a sibling pair. The 256 templates of the experiment were written for this study, checked by program '
          'against every problem of GSM8K and against each other, and reviewed one by one. Each of the eight worlds of a cell has 64 units in 32 sibling pairs; '
          'a template is a unit template in one world only; background and reserve fragments come from the 100 templates of the first module, which are units in '
          'no world. Policies: C (control), Z and Z_complement (half saturation, one problem of every pair exposed), Q (quarter saturation: 16 exposed problems, '
          '16 siblings, 32 far problems). Models, revisions, weights and the training recipe are those of the registered module (96 steps, batch size 8, AdamW, '
          'linear decay, a fresh copy of the released weights for every training). Learning rates: r0, the learning rate of the module ('
          + ', '.join(f"{rate(lr[f]['r0'])} for {name}" for f, name in FAMILIES) + '), and H, the strong learning rate selected by rule 1 of the pilot (ten times '
          'r0 in cell a; in cell b ' + ', '.join(f"{rate(lr[f]['H']['b'])} for {name}" for f, name in FAMILIES) + f"). {s['count']} sessions, four per model, "
          f"with {s['trainings']['total']} trainings: {s['trainings']['per_family'] - s['trainings']['symbolic']} per model on the sixteen worlds of the experiment "
          f"and {s['trainings']['symbolic']} per model in a descriptive repeat at H on two worlds per cell built from GSM-Symbolic (68 usable templates under "
          'amendment A of the materials; no test and no reading; the models trained on these worlds are not released and the data are not distributed).')
    p3 = ('Readings, per model, cell and learning rate (12 strata of 8 worlds), on the mean negative log-likelihood of the target tokens of a unit, a policy '
          'against the control of the same world and learning rate by the frozen scorer; exact sign-flip test over the worlds (all 2^8 sign patterns, statistic '
          f"the mean, two-sided; smallest p-value 2/256) at level {r['level']}. E, exposure effect, the premise: the mean over worlds of tau at half saturation "
          '(mean of Z and Z_complement) is below 0, and likewise tau of Q at quarter saturation. B, audit bias, the main reading, read only when E holds at half '
          'saturation: the mean of sigma_X at half saturation differs from 0; below 0, the unexposed variants improve too and the perturbation audit '
          'underestimates the exposure effect; above 0, it overestimates. lambda_X (sum of sigma_X over sum of tau) and the share recovered by the audit are '
          'reported with 95% percentile intervals over a world bootstrap; their size is not tested. S, sibling spillover, read only when E holds at quarter '
          'saturation: the mean of sigma_sib - sigma_far differs from 0. Per cell and learning rate each reading is stated as k of 3 models, with every p-value '
          f"of the 12 strata listed; a reading is stated for a cell and learning rate when it holds in at least {r['families_min']} models with the same "
          'direction; the models are not pooled and no correction across strata is applied. Secondary readings with the same rules: in cell a the loss of the '
          'tokens that hold the results of the calculations, and the accuracy of the generated answer. A world with a non-finite training at a learning rate '
          f"leaves the readings of that learning rate; a stratum with fewer than {r['min_worlds']} worlds is not evaluable.")
    p4 = ('Predictions, cell a only. After the freeze of the design, one session per model computed the frozen-gradient emulation of the registered module '
          'without training on the eight worlds of cell a (policies C, Z, Z_complement and Q at r0; the released weights plus the displacement, and plus ten '
          f"times the displacement). The three sessions were verified ({c['jobs'][0]} jobs and {c['checks'][0]} checks each, no non-finite value). Registered "
          'quantity: lambda_X at half saturation, Z and Z_complement merged, the eight worlds as a ratio of sums; the displacement times 1 against the measured '
          'value at r0, and times 10 against the measured value at H. Predicted lambda_X at r0 and at H: '
          + '; '.join(f'{x[0]} {x[1]:.3f} and {x[5]:.3f}' for x in rows) + f". A prediction is confirmed for a model when predicted and measured have the same "
          f"sign and predicted / measured lies in [{p['ratio_min']}, {p['ratio_max']}]; each of the two predictions is stated as k of 3 models. The predicted "
          '(sigma_sib - sigma_far)/tau is reported beside the measured one without a criterion. No prediction is registered for cell b: in the pilot the '
          'emulation did not agree with the measurement there. The analysis recomputes the world-level numbers from the verified runs and requires that they '
          'equal the registered record.')
    p5 = (frozen_sentence(c) + f" Design: {DESIGN}, SHA-256 {c['design_sha']}; freeze record SHA-256 {c['record_sha']}; prediction record SHA-256 "
          f"{c['pred_sha']}; materials SHA-256 {c['materials_sha']}, amendment A SHA-256 {c['amendment_sha']}; manifest of the worlds SHA-256 "
          f"{c['worlds_manifest']}. Known at the freeze: the results of an exploratory pilot with training on three worlds per cell, whose units are instances of "
          'the 100 templates of the first module, and of the calculation without training that preceded it (both frozen before they ran, not registered; '
          f"designs, freeze records and results in the archive): cell a was supported by 3 of 3 models at both learning rates and cell b by "
          f"{c['pilot_r0']['b']} of 3 at r0 and {len(c['pilot_strong']['b'])} of 3 at H; in cell a the ratios of predicted to measured lambda_X of Z were "
          f"{PILOT_RATIOS['a_r0']} at r0 and {PILOT_RATIOS['a_H']} at H, in cell b {PILOT_RATIOS['b_r0']} at r0. Amendment A of the materials, written before any "
          'model was run on the worlds, adds one condition to the rule that makes a GSM-Symbolic template usable; it does not affect the sixteen worlds of the '
          'experiment. A larger model of one family is not part of this design. No design, reading rule, script or result of the earlier registrations is '
          f"changed. Archive: {OSF_FOLDER}/{ZIP.name}; its contents are listed in README.md.")
    return [p1, p2, p3, p4, p5]


def form_text(c, paragraphs):
    return ('# Text for the OSF form (copy and paste)\n\n## Registration title\n' + TITLE + '\n\n'
            f"## Registration description\n{cap(c['ordinal'])} addendum to registration https://osf.io/f8up7 of this project. Earlier addenda, in this order: "
            + addenda_list() + '. It registers, before any training of its design, the design, the materials, the code and the predictions of a confirmatory '
            'experiment on variants of benchmark problems in three language models: exposure to one instance of a problem template, its effect on the other '
            'instance and on other templates, and the bias of the perturbation audit, on eight new worlds per cell at two learning rates, with readings by an '
            'exact sign-flip test over worlds and with the predictions of the frozen-gradient emulation for one cell. '
            f"See README.md in the folder {OSF_FOLDER}.\n\n"
            '## Open-Ended Registration: Summary\n' + '\n\n'.join(paragraphs) + '\n\n## Metadata\n'
            '- Subjects: Physical Sciences and Mathematics > Computer Sciences > Artificial Intelligence and Robotics; Physical Sciences and Mathematics > Statistics and Probability\n'
            '- License: CC-By Attribution 4.0 International\n'
            '- Tags: language models; benchmark contamination; pretraining exposure; spillover; preregistration\n'
            '- Data access statement: Authors have observed the data, but have not performed the proposed analyses (as for the earlier addenda)\n'
            '- Registration type: Open-Ended Registration; embargo until 2028-11-30, as the earlier addenda\n')


def steps_zh(c, n_paragraphs, zip_sha, readme_sha):
    names = '、'.join(EARLIER)
    return ('# 第二十一次 OSF 补登操作步骤：语言模型的基准题变体（E9），确认性实验（内部说明，不上传）\n\n'
            '这次补登 E9 的确认性实验：冻结的设计、材料（含修订 A）、世界的钉、全部脚本、预测记录，以及试点和预检的冻结记录与结果。到现在为止，本设计没有训练过任何模型；'
            '预测用的不训练的计算（三个会话）已经跑完并核验。'
            f"**补登生效并从 OSF 读回核对、写好登记记录之前，训练用的会话包和 {NOTEBOOKS} 号 Notebook 不会生成（生成脚本会拒绝）。**\n\n"
            f"要上传的是本文件夹里的两个文件：`{ZIP.name}`（SHA-256 {zip_sha[:12]}…）和 `README.md`（SHA-256 {readme_sha[:12]}…；完整值见 `MANIFEST.json`）。"
            '表格里要填的英文都在 `OSF_ADDENDUM_TEXT_en.md`，直接复制粘贴。本文件夹里其余的文件（本说明、MANIFEST.json）不用上传。\n\n'
            f"0. 提交前在项目 https://osf.io/b8yr7 的 Registrations 里数一下：原登记 f8up7 之后应有二十次补登（{names}），这次是第二十一次。数目不对就先不提交，先改描述。\n"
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
            '9. 提交后，登记状态、标题、描述、摘要和两个文件的 SHA-256 从 OSF 读回，与本地一致后写登记记录（写明这份设计和这份预测记录的 SHA-256、登记时间和网址）；'
            '登记记录写好之后才生成训练用的会话包。\n\n'
            '## 之后的 Colab 会话（登记生效并写好登记记录之后）\n\n'
            f"- 训练：12 个会话（{NOTEBOOKS} 号 Notebook，每个模型四个：A 格前四个世界、A 格后四个世界、B 格八个世界、GSM-Symbolic 的两个世界）。包和 Notebook 在登记记录写好之后生成，"
            '说明随包写在 `dist/` 里。\n'
            '- 训练的包里带有 GSM-Symbolic 的数据，只用于这些会话，不随代码和数据归档分发；在这些世界上训练的模型不保存、不发布。\n'
            '- 中断或失败的会话从头重新运行同一个 Notebook；每次运行的记录都留在 Drive 上，不删、不改。\n'
            '- 12 个会话都核验通过后，分析只运行一次。\n')


def main():
    require(not ZIP.exists() and not (FOLDER / 'MANIFEST.json').exists(), 'The archive exists already')
    rec, d, pred, ver = checked()
    blocked = not_distributed()
    for rel in MEMBERS:
        text = (ROOT / rel).read_text(encoding='utf-8')
        clean(text, rel)
        require(not any(k in text for k in blocked), f'{rel} holds text of the GSM-Symbolic data')
    c = context(rec, d, pred, ver)
    readme_text = readme(c, d, pred)
    paragraphs = summary(c, d, pred)
    text_en = form_text(c, paragraphs)
    clean(readme_text, 'README.md')
    clean(text_en, 'OSF_ADDENDUM_TEXT_en.md')
    date = tuple(int(x) for x in pred['created_utc'][:10].split('-')) + (0, 0, 0)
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
    steps = steps_zh(c, len(paragraphs), sha(data), file_sha(FOLDER.name + '/README.md'))
    clean(steps, 'OSF_ADDENDUM_STEPS_zh.md')
    (FOLDER / 'OSF_ADDENDUM_STEPS_zh.md').write_text(steps, encoding='utf-8')
    texts = {n: file_sha(FOLDER.name + '/' + n) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md')}
    manifest = dict(addendum=f"{c['ordinal']} addendum to osf.io/f8up7: variants of benchmark problems in language models (E9), confirmatory design, materials, "
                             'code and predictions, before any training of the design',
                    this_addendum=c['n'], earlier_addenda=list(EARLIER), osf_folder=OSF_FOLDER,
                    zip=dict(name=ZIP.name, sha256=sha(data), bytes=len(data), members=len(MEMBERS)),
                    design_sha256=c['design_sha'], freeze_record_sha256=c['record_sha'], frozen_utc=c['frozen'],
                    prediction_record=dict(path=PREDICTIONS, sha256=c['pred_sha'], created_utc=c['pred_created']),
                    materials=dict(sha256=c['materials_sha'], amendment_a_sha256=c['amendment_sha']),
                    worlds=dict(manifest_sha256=c['worlds_manifest'], symbolic_manifest_sha256=c['symbolic_manifest']),
                    texts_sha256=texts, files={p: file_sha(p) for p in sorted(MEMBERS)})
    (FOLDER / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(dict(zip=str(ZIP.relative_to(ROOT)), sha256=manifest['zip']['sha256'], bytes=len(data), members=len(MEMBERS), texts=texts,
                          readme_words=len(readme_text.split()), summary_words=sum(len(p.split()) for p in paragraphs),
                          description_chars=len(text_en.split('## Registration description\n')[1].split('\n\n## ')[0])), indent=1))


if __name__ == '__main__':
    main()
