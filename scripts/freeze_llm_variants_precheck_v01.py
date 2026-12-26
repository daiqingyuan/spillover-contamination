"""Design and freeze of the calculation without training of the language-model variants study (E9).

  draft    writes protocol/llm_variants_precheck_design_v01.json as a draft (status draft_not_frozen) for the present files
           (the SHA-256 of the templates and of the files of the language-model module that the calculation calls)
  check    every check of the freeze except the tests and the comparison with GSM8K; nothing is written
  freeze   1. the tests of the templates and of the scripts of the calculation pass (pytest, temporary folder outside the
              project)
           2. the comparison of the templates with GSM8K passes; its record is written
              (evidence/llm_variants_v01/templates_gsm8k_comparison_v01.json)
           3. the design: status frozen_before_the_download_of_mgsm_and_before_any_emulation, frozen_utc
           4. DESIGN_SHA in the worlds builder and in the runner = SHA-256 of the frozen design
           5. protocol/llm_variants_precheck_freeze_record_v01.json: the design, the scripts, the tests, the files they read
Before anything is written: the design file is the draft that this script writes for the present files; the builder and
the runner carry the placeholder line; and nothing of the calculation exists yet (MGSM files, worlds, worlds pin, bundle,
notebooks, sessions). The calculation is not registered; the freeze fixes the design, the templates, the rule and the code
before MGSM is downloaded and before any model is run.
  verify   after the freeze: every file of the freeze record is unchanged
Usage (project root): python3 scripts/freeze_llm_variants_precheck_v01.py draft | check | freeze | verify
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DESIGN = 'protocol/llm_variants_precheck_design_v01.json'
RECORD = 'protocol/llm_variants_precheck_freeze_record_v01.json'
DOCUMENT = 'protocol/LLM_VARIANTS_PRECHECK_DESIGN_DRAFT_v03.md'
REVIEW = 'protocol/LLM_VARIANTS_TEMPLATES_REVIEW_v02.md'
FORMAL_DESIGN = 'protocol/llm_module_formal_design_v01.json'
COMPARISON = 'evidence/llm_variants_v01/templates_gsm8k_comparison_v01.json'
GSM8K = 'data/llm_variants_v01/gsm8k'
BUILDER, RUNNER = 'scripts/prepare_llm_variants_worlds_v01.py', 'scripts/run_llm_variants_precheck_v01.py'
PLACEHOLDER = "DESIGN_SHA = None                                  # set at the freeze\n"
STATUS = 'frozen_before_the_download_of_mgsm_and_before_any_emulation'
SEED_STRING = 'llm_variants_precheck_v01|templates_and_mgsm|2026-11-27'
BASE = dict(formal_design=FORMAL_DESIGN, pilot_runner='scripts/run_llm_module_pilot_v01.py', emulation='scripts/llm_module_emulation_v01.py',
            scorer='scripts/score_tpami_wiki_v01.py', policies='scripts/tpami_policies_v01.py', module_worlds='scripts/prepare_llm_module_worlds_v01.py',
            module_text='scripts/llm_module_text_v01.py', pilot_verifier='scripts/verify_llm_module_pilot_session_v01.py',
            pilot_bundle_builder='scripts/build_llm_module_pilot_colab_v01.py', first_bundle_builder='scripts/build_tpami_lr_pilot_colab_v01.py',
            reviewed_bootstrap='scripts/build_scientific_colab_bundle_v01.py')
SCRIPTS = ('scripts/llm_variants_templates_v01.py', 'scripts/check_llm_variants_templates_v01.py', 'scripts/acquire_llm_variants_mgsm_v01.py',
           'scripts/verify_llm_variants_precheck_session_v01.py', 'scripts/analyze_llm_variants_precheck_v01.py', 'scripts/build_llm_variants_precheck_colab_v01.py',
           'scripts/freeze_llm_variants_precheck_v01.py')
TESTS = ('scripts/test_llm_variants_templates_v01.py', 'scripts/test_llm_variants_precheck_v01.py')
LATER = ('data/llm_variants_v01/mgsm', 'data/llm_variants_v01/precheck', 'protocol/llm_variants_precheck_worlds_pin_v01.json', 'evidence/llm_variants_v01/precheck',
         'dist/pretraining_exposure_llm_variants_precheck_v01.zip', 'dist/llm_variants_precheck_bundle_manifest_v01.json', 'dist/START_HERE_LLM_VARIANTS_PRECHECK_v01.txt', COMPARISON)
MGSM = dict(repo='juletxara/mgsm', revision='b2f13d426afe3be8d69a7e739b36724db8b66bbc', files=dict(en='en/test-00000-of-00001.parquet', de='de/test-00000-of-00001.parquet'),
            bytes=dict(en=39072, de=43336), sha256=dict(en='3d0e84285dfb00d40e73d264628b0b0c65ca42e7112ff115b65787b20e1214dd', de='8a18ae04bd783a0fe1ed7148a36d5eade77dca1c94c2143216892963f9c95201'))
GSM8K_FILES = {'train.jsonl': '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465', 'test.jsonl': '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'}


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def frozen_line(design_sha):
    return f"DESIGN_SHA = '{design_sha}'      # frozen design ({RECORD})\n"


def design_draft(root=ROOT):
    """The design as a draft, for the files as they are now."""
    import llm_variants_templates_v01 as LT
    root = Path(root)
    formal = json.loads((root / FORMAL_DESIGN).read_text())
    base = {}
    for key, rel in BASE.items():
        base[key], base[key + '_sha256'] = rel, sha(root / rel)
    base['note'] = ('the frozen files of the language-model module that this calculation calls unchanged; families, revisions, weight pins and learning rates are those of '
                    'the formal design of the module')
    cells = dict(
        a=dict(material='templates', siblings='instances 0 and 1 of a template (other names, another value in every number slot, another answer), wording 1',
               fragment='Question: <question>\\nAnswer: <worked solution ending with #### answer>', target='the worked solution and the answer'),
        b=dict(material='templates', siblings='as cell a (the same units)', fragment='Question: <question>\\nAnswer: <answer>', target='the answer'),
        c=dict(material='mgsm', siblings='the English and the German version of a problem (same answer)',
               fragment='Question: <question>\\nAnswer: <answer> and Frage: <question>\\nAntwort: <answer>', target='the answer'),
        d=dict(material='templates', siblings='wording 1 and wording 2 of instance 0 of a template (same persons, integers and answer)',
               fragment='Question: <question>\\nAnswer: <answer>', target='the answer'))
    return dict(
        design_id='llm_variants_precheck_design_v01', status='draft_not_frozen', frozen_utc=None, created_date_perth='2026-11-27',
        role='calculation without training; exploratory; it decides whether a formal experiment is designed for a kind of sibling; not evidence and no part of any reading of the paper',
        purpose='Size of the spillover that the frozen gradient emulation of the language-model module predicts when the sibling of an exposed problem is a variant of it: '
                'another instance of the same template (cells a, b), its translation (cell c) or the same problem in other words (cell d).',
        decisions=['2026-11-27: the calculation precedes any formal experiment; four cells; thresholds 0.20 and 0.15 in at least two of the three families, not changed afterwards',
                   '2026-11-27: cells a, b and d use problems generated from templates written for the study; cell c uses MGSM; GSM-Symbolic is not used; no larger model',
                   '2026-11-27: every template was read; the wording of 24 templates and the number range of one were revised; the revised templates were read again; '
                   'consecutive instances of a template differ in every number slot'],
        design_document=DOCUMENT, master_seed_string=SEED_STRING, master_seed=int(hashlib.sha256(SEED_STRING.encode()).hexdigest()[:8], 16),
        master_seed_rule='int(sha256(master_seed_string).hexdigest()[:8], 16), as in the module',
        base=base, families=formal['families'], policies=['C', 'Z', 'Z_complement', 'Q'], training=formal['training'],
        displacement_scales=[1, 10],
        displacement_scale_note='the emulated model is evaluated with the displacement and with ten times the displacement; with weights that are never updated and weight decay 0 the '
                                'displacement is proportional to the learning rate; one job per session runs the emulation at ten times the learning rate for comparison',
        cells=cells,
        materials=dict(
            templates=dict(script='scripts/llm_variants_templates_v01.py', sha256=LT.source_sha256(), written='2026-11-27', count=len(LT.TEMPLATES),
                           master_seed_string=LT.MASTER_SEED_STRING, tests=TESTS[0], review_list=REVIEW,
                           gsm8k_comparison='scripts/check_llm_variants_templates_v01.py: against every single GSM8K problem a wording shares at most 0.25 of its word 4-grams and a run of at most 8 tokens',
                           note='no template is taken or adapted from an existing benchmark item; the templates postdate the release of the three families'),
            mgsm=dict(MGSM, license='CC BY-SA 4.0', fields=['question', 'answer_number'], acquisition='scripts/acquire_llm_variants_mgsm_v01.py',
                      note='250 GSM8K test problems translated by annotators; the problems predate the three families. Bytes and SHA-256 are those of the file listing of the '
                           'repository at the revision, read on 2026-11-27; the files are downloaded after the freeze and must equal them'),
            gsm8k=dict(folder=GSM8K, files=GSM8K_FILES,
                       note='downloaded on 2026-11-27 for the comparison of the templates (text only). The English MGSM questions are GSM8K test problems, so their text was in the '
                            'project before the freeze; no model was run on it.')),
        worlds=dict(folder='data/llm_variants_v01/precheck/worlds', pin='protocol/llm_variants_precheck_worlds_pin_v01.json', per_cell=3,
                    keys=[f'{c}_{w:02d}' for c in cells for w in (1, 2, 3)], max_chars=1200, max_tokens=256, builder=BUILDER,
                    rules='the rules in the module text of the builder: split of the templates [master, 2] and of the usable MGSM problems [master, 3]; reserve and background from the '
                          'other templates or problems of a world; an MGSM problem is usable when its questions are not empty, its two answers are the same integer and its fragments '
                          'are within the limits; strata = quartiles of the Jaccard similarity of the two questions of a pair within the world; masks, schedule and training seed of '
                          'the module for the world index 0, 1, 2, the same in every cell; token ids from the tokenizers of the families'),
        sessions=dict(names='<family>_precheck', jobs=['gate_<family>', 'f_eval_<family>_<world> for the 12 worlds', 'emu_<family>_<world>_<policy> for the 12 worlds and the 4 policies',
                                                        'emu_<family>_a_01_C_again: identical bit for bit (required)', 'emu10_<family>_a_01_Z: the emulation at ten times the learning rate'],
                      runner=RUNNER, gpu='one of the GPUs allowed by the pilot runner; one GPU model for all jobs of a session',
                      nonfinite='a job with a non-finite loss or gradient norm, or with non-finite losses of the emulated model, ends with the status nonfinite and the session goes on; '
                                'the cell is then not evaluated for that family. Non-finite losses at ten times the displacement alone are recorded and leave the job passed',
                      interrupted='a session that is interrupted is started again from the beginning as a new run; every run is kept; the run with all jobs is verified and analysed '
                                  '(the emulation is deterministic and no model is trained)',
                      verifier='scripts/verify_llm_variants_precheck_session_v01.py', bundle_builder='scripts/build_llm_variants_precheck_colab_v01.py'),
        analysis=dict(script='scripts/analyze_llm_variants_precheck_v01.py', input='the verified runs of the three sessions',
                      quantities='per family, cell and displacement scale: the records of the frozen scorer for Z, Z_complement and Q against C of the same world; half saturation pooled over '
                                 'Z and Z_complement of the three worlds as ratios of sums (lambda_X, Ghat/tau, DE/tau); Q over the three worlds (lambda_sib, lambda_far, '
                                 '(sigma_sib - sigma_far)/tau); primary loss = mean negative log-likelihood of the target tokens; no interval'),
        decision_rule=dict(read_at_scale=1, lambda_X_half_min_abs=0.20, sibling_contrast_min_abs=0.15, families_min=2,
                           text='a family supports a cell when tau < 0 in every record of the cell (three worlds; Z, Z_complement, Q), |lambda_X| at half saturation >= 0.20 and '
                                '|(sigma_sib - sigma_far)/tau| at Q >= 0.15; a cell is worth a formal experiment when at least two of the three families support it. A negative lambda_X '
                                'counts: exposure that worsens the sibling makes a between-group comparison overstate tau. A family with a job of the cell without finite losses does '
                                'not support the cell.',
                           if_no_cell='E9 is not run; the numbers are reported as an exploratory calculation',
                           if_a_cell='a design of a formal experiment is drafted for that cell (inference, registered reading rules, predictions registered before training, a stronger '
                                     'exposure condition, a reading of answer accuracy, larger models, a repetition on a public benchmark)'),
        checks=['the tests of the templates and of the scripts, and the comparison with GSM8K, are run at the freeze',
                'leak checks of the builder: no unit fragment and no unit template or problem among the background and reserve fragments of its world; distinct fragments',
                'emulation: parameters unchanged (state SHA-256 before and after), displacement not zero, the first emulation job repeated bit for bit',
                'the evaluation at ten times the displacement is compared with one emulation at ten times the learning rate (reported)'],
        registration='not registered on OSF; frozen with a SHA-256 record before MGSM is downloaded; the design and the result are archived with the registration of a formal experiment')


def checks(root=ROOT):
    """Every check before anything is written; returns the draft design, the texts of the two scripts and the files to pin."""
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    existing = [p for p in LATER if (root / p).exists()] + [n.name for n in (root / 'notebooks').glob('*_colab_llm_variants_*')]
    require(not existing, 'The freeze precedes the download of MGSM, the worlds, the bundle, the notebooks and every session: ' + ', '.join(existing))
    d = design_draft(root)
    require((root / DESIGN).is_file() and (root / DESIGN).read_text(encoding='utf-8') == dump(d), 'The design file is not the draft that this script writes for the present files')
    require((root / DOCUMENT).is_file() and (root / REVIEW).is_file(), 'The design document or the review list of the templates is missing')
    require(all(sha(root / GSM8K / name) == digest for name, digest in GSM8K_FILES.items()), 'A GSM8K file differs from the design')
    scripts = {rel: (root / rel).read_text(encoding='utf-8') for rel in (BUILDER, RUNNER)}
    require(all(text.count(PLACEHOLDER) == 1 for text in scripts.values()), 'The builder or the runner does not carry the placeholder line once')
    import analyze_llm_variants_precheck_v01 as A
    import prepare_llm_variants_worlds_v01 as B
    rule = d['decision_rule']
    require((rule['lambda_X_half_min_abs'], rule['sibling_contrast_min_abs'], rule['families_min']) == (A.LAMBDA_X_MIN, A.CONTRAST_MIN, A.FAMILIES_MIN)
            and d['displacement_scales'] == [1, A.X.SCALE] and d['materials']['mgsm']['files'] == B.MGSM_FILES and tuple(d['cells']) == B.CELLS,
            'The rule, the scales, the cells or the MGSM files of the scripts differ from the design')
    pins = sorted(set(SCRIPTS) | set(TESTS) | set(BASE.values()) | {DOCUMENT, REVIEW} | {f'{GSM8K}/{name}' for name in GSM8K_FILES})
    missing = [p for p in pins if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    return d, scripts, pins


def run_tests(root=ROOT):
    base = tempfile.mkdtemp(prefix='e9_freeze_tests_')
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', *TESTS], cwd=root,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'A test failed:\n' + p.stdout[-3000:])
    return dict(command='python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> ' + ' '.join(TESTS), summary=tail, started_utc=started,
                finished_utc=datetime.now(timezone.utc).isoformat())


def freeze(root=ROOT, now=None, write=True):
    root = Path(root)
    d, scripts, pins = checks(root)
    before = {p: sha(root / p) for p in pins + [BUILDER, RUNNER, DESIGN]}
    if not write:
        return dict(checked=len(pins), design_sha256_as_draft=before[DESIGN])
    tests = run_tests(root)
    import check_llm_variants_templates_v01 as C
    comparison = C.compare(root / GSM8K)
    require(comparison['all_passed'] and comparison['templates_sha256'] == d['materials']['templates']['sha256'] and comparison['gsm8k_files'] == GSM8K_FILES,
            'The comparison of the templates with GSM8K did not pass')
    require(before == {p: sha(root / p) for p in before}, 'A file changed while the tests ran')
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    frozen = {rel: text.replace(PLACEHOLDER, frozen_line(design_sha)) for rel, text in scripts.items()}
    comparison_text = json.dumps(comparison, indent=1) + '\n'
    files = dict({p: before[p] for p in pins}, **{rel: text_sha(text) for rel, text in frozen.items()})
    record = dict(record_id='llm_variants_precheck_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha), files=dict(sorted(files.items())),
                  base=d['base'], templates=dict(sha256=d['materials']['templates']['sha256'], count=d['materials']['templates']['count'], review_list=REVIEW,
                                                 review='2026-11-27: every template read; 24 wordings and one number range revised; the revised templates read again'),
                  gsm8k_comparison=dict(path=COMPARISON, sha256=text_sha(comparison_text), questions=comparison['gsm8k_questions'], wordings=comparison['wordings'],
                                        largest_share=comparison['largest_share'], longest_run=comparison['longest_run'], all_passed=comparison['all_passed']),
                  mgsm=d['materials']['mgsm'], decision_rule=d['decision_rule'], tests=tests,
                  state_at_freeze=dict(mgsm='not downloaded', worlds='none', worlds_pin='none', bundle='none', sessions='none', registration='none (the calculation is not registered)'),
                  note=('Frozen before MGSM is downloaded and before any model is run. The builder and the runner refuse real runs unless the design equals DESIGN_SHA; the '
                        'runner also requires the pinned pilot runner, emulation module and worlds; the verifier requires the runner and itself to equal the values here.'))
    (root / COMPARISON).parent.mkdir(parents=True, exist_ok=True)
    with open(root / COMPARISON, 'x', encoding='utf-8', newline='\n') as f:
        f.write(comparison_text)
    for rel, out in ((DESIGN, design_text), *frozen.items(), (RECORD, dump(record))):
        (root / rel).write_text(out, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and all(sha(root / rel) == files[rel] for rel in frozen), 'Written files differ from the recorded hashes')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists and every file that it pins is unchanged."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The calculation is not frozen')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    pinned = dict(rec['files'], **{rec['design']['path']: rec['design']['sha256'], rec['gsm8k_comparison']['path']: rec['gsm8k_comparison']['sha256']})
    changed = [p for p, h in pinned.items() if sha(root / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return rec


if __name__ == '__main__':
    args = sys.argv[1:]
    require(args in (['draft'], ['check'], ['freeze'], ['verify']), 'Usage: draft | check | freeze | verify')
    if args == ['draft']:
        require(not (ROOT / RECORD).exists(), 'Already frozen: ' + RECORD)
        text = dump(design_draft())
        (ROOT / DESIGN).write_text(text, encoding='utf-8', newline='\n')
        print(DESIGN, text_sha(text)[:16], 'draft_not_frozen')
    elif args == ['verify']:
        rec = verify_frozen()
        print(json.dumps(dict(record_id=rec['record_id'], design=rec['design'], files=len(rec['files']), unchanged=True), indent=1))
    else:
        rec = freeze(write=args == ['freeze'])
        print(json.dumps({k: v for k, v in rec.items() if k in ('record_id', 'created_utc', 'design', 'gsm8k_comparison', 'tests', 'checked', 'design_sha256_as_draft')}, indent=1))
