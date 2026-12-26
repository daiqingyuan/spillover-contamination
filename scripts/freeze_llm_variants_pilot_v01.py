"""Design and freeze of the pilot with training of the language-model variants study (E9).

  draft    writes protocol/llm_variants_pilot_design_v01.json as a draft (status draft_not_frozen) for the present files
           (the SHA-256 of the token-piece tables, of the pinned worlds and of the frozen files that the pilot calls)
  check    every check of the freeze except the tests; nothing is written
  freeze   1. the tests of the scripts of the pilot pass (pytest, temporary folder outside the project)
           2. the design: status frozen_before_any_training, frozen_utc
           3. DESIGN_SHA in the runner = SHA-256 of the frozen design
           4. protocol/llm_variants_pilot_freeze_record_v01.json: the design, the scripts, the tests, the files they read
Before anything is written: the design file is the draft that this script writes for the present files; the runner carries
the placeholder line; the token-piece tables are those of the present builder and answers module; the calculation without
training is frozen and unchanged; and nothing of the pilot exists yet (bundle, notebooks, sessions). The pilot is not
registered; the freeze fixes the design, the rules and the code before any model is trained on a variant.
  verify   after the freeze: every file of the freeze record is unchanged
Usage (project root): python3 scripts/freeze_llm_variants_pilot_v01.py draft | check | freeze | verify
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DESIGN = 'protocol/llm_variants_pilot_design_v01.json'
RECORD = 'protocol/llm_variants_pilot_freeze_record_v01.json'
DOCUMENT = 'protocol/LLM_VARIANTS_FORMAL_DESIGN_DRAFT_v03.md'
PRECHECK_DESIGN = 'protocol/llm_variants_precheck_design_v01.json'
PRECHECK_RESULT = 'evidence/llm_variants_v01/precheck/analysis/RESULT.json'
PRECHECK_RECORDS = 'evidence/llm_variants_v01/precheck/sessions/{family}_precheck_verification.json'
WORLDS = 'data/llm_variants_v01/precheck/worlds'
WORLDS_PIN = 'protocol/llm_variants_precheck_worlds_pin_v01.json'
PIECES = 'data/llm_variants_v01/pilot/token_pieces'
RUNNER = 'scripts/run_llm_variants_pilot_v01.py'
PLACEHOLDER = "DESIGN_SHA = None                                  # set at the freeze\n"
STATUS = 'frozen_before_any_training'
CELLS = dict(a=['a_01', 'a_02', 'a_03'], b=['b_01', 'b_02', 'b_03'])
WORLD_FILES = ('world_metadata.json', 'arrays.npz', 'texts.json')
LEARNING_RATES = dict(qwen3_17b=[1e-07, 1e-06, 3e-06, 1e-05, 3e-05], eurollm_17b=[1e-07, 1e-06, 3e-06, 1e-05, 3e-05], granite4_1b=[3e-08, 3e-07, 1e-06, 3e-06, 1e-05])
LIMITS = dict(a=160, b=16)
BASE = dict(precheck_design=PRECHECK_DESIGN, precheck_freeze_record='protocol/llm_variants_precheck_freeze_record_v01.json', worlds_pin=WORLDS_PIN,
            pilot_runner='scripts/run_llm_module_pilot_v01.py', answers='scripts/llm_variants_answers_v01.py', scorer='scripts/score_tpami_wiki_v01.py',
            block1_scorer='scripts/real_exposure_scoring_v01.py', policies='scripts/tpami_policies_v01.py', pilot_verifier='scripts/verify_llm_module_pilot_session_v01.py',
            module_worlds='scripts/prepare_llm_module_worlds_v01.py', emulation='scripts/llm_module_emulation_v01.py',
            precheck_runner='scripts/run_llm_variants_precheck_v01.py', precheck_verifier='scripts/verify_llm_variants_precheck_session_v01.py',
            precheck_analysis='scripts/analyze_llm_variants_precheck_v01.py', precheck_freeze='scripts/freeze_llm_variants_precheck_v01.py',
            precheck_tests='scripts/test_llm_variants_precheck_v01.py', pilot_bundle_builder='scripts/build_llm_module_pilot_colab_v01.py', first_bundle_builder='scripts/build_tpami_lr_pilot_colab_v01.py',
            reviewed_bootstrap='scripts/build_scientific_colab_bundle_v01.py', precheck_bundle_builder='scripts/build_llm_variants_precheck_colab_v01.py',
            precheck_release_builder='scripts/build_llm_variants_precheck_colab_release_v01.py', release_code='scripts/build_intensity_wiki_colab_v01.py')
SCRIPTS = ('scripts/build_llm_variants_token_pieces_v01.py', 'scripts/verify_llm_variants_pilot_session_v01.py', 'scripts/analyze_llm_variants_pilot_v01.py',
           'scripts/build_llm_variants_pilot_colab_v01.py', 'scripts/freeze_llm_variants_pilot_v01.py')
TESTS = ('scripts/test_llm_variants_pilot_v01.py',)
LATER = ('evidence/llm_variants_v01/pilot', 'dist/pretraining_exposure_llm_variants_pilot_v01.zip', 'dist/llm_variants_pilot_bundle_manifest_v01.json',
         'dist/START_HERE_LLM_VARIANTS_PILOT_v01.txt')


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
    root = Path(root)
    pre = json.loads((root / PRECHECK_DESIGN).read_text())
    pieces = json.loads((root / PIECES / 'manifest.json').read_text())
    result = json.loads((root / PRECHECK_RESULT).read_text())
    base = {}
    for key, rel in BASE.items():
        base[key], base[key + '_sha256'] = rel, sha(root / rel)
    base['note'] = ('the frozen files that the pilot calls unchanged, and the answers module of the pilot; families, revisions, weight pins and the training recipe are '
                    'those of the calculation without training, which took them from the formal design of the language-model module')
    records = {f: PRECHECK_RECORDS.format(family=f) for f in pre['families']}
    state = {f: json.loads((root / p).read_text())['initial_state_sha256'] for f, p in records.items()}
    return dict(
        design_id='llm_variants_pilot_design_v01', status='draft_not_frozen', frozen_utc=None, created_date_perth='2026-11-27',
        role='pilot with training; exploratory; it fixes the strong learning rate of the confirmatory experiment, decides which cells enter it and whether predictions of the '
             'emulation are registered; no interval and no reading of the paper',
        purpose='Stage 1 of the formal experiment on variants of benchmark problems: models are trained on the worlds of the calculation without training, where the sibling of an '
                'exposed problem is another instance of the same template, with the worked solution in the fragment (cell a) or without it (cell b). The pilot measures what the '
                'calculation without training predicted, at the learning rate of the module and at four larger ones, on token losses and on answers.',
        decisions=['2026-11-27: the calculation without training supports cell a in three families and cell b in two; a formal experiment follows in two stages, and this pilot is '
                   'stage 1; cells c and d are not continued',
                   '2026-11-27: the pilot uses the pinned worlds of the calculation without training, policies C, Z and Q, and five learning rates per family; it is not registered',
                   '2026-11-27: the strong learning rate is selected per family and per cell with one rule (tau_ref -0.30, control ratio at most 1.10)',
                   '2026-11-27: answers are generated with a limit of 160 new tokens in cell a and 16 in cell b and a stop once the answer is complete; the token losses of cell a '
                   'are also reported for the calculation results and the answer digits; a teacher-forced record of the most probable token is kept',
                   '2026-11-27: the thresholds 0.20 and 0.15 of the calculation without training are read on trained models; the four rules are fixed before any training and read '
                   'the primary loss only'],
        design_document=DOCUMENT,
        base=base,
        precheck=dict(result=PRECHECK_RESULT, result_sha256=sha(root / PRECHECK_RESULT),
                      decision={c: result['decision'][c] for c in ('a', 'b')},
                      verification_records={f: dict(path=p, sha256=sha(root / p)) for f, p in records.items()}),
        families=pre['families'], learning_rates=LEARNING_RATES,
        learning_rate_note='index 0 is the learning rate of the module (the one of the calculation without training); index 1 is ten times it, the learning rate of the repetition '
                           'of the module with stronger exposure; indices 2 to 4 follow the grid 1, 3, 10 upwards',
        policies=['C', 'Z', 'Q'], cells={c: pre['cells'][c] for c in ('a', 'b')}, training=pre['training'],
        worlds=dict(folder=WORLDS, pin=WORLDS_PIN, pin_sha256=sha(root / WORLDS_PIN), manifest_sha256=sha(root / WORLDS / 'manifest.json'), master_seed=pre['master_seed'],
                    cells=CELLS, note='the worlds of cells a and b of the calculation without training, unchanged: 64 units in 32 sibling pairs, 256 fragments, masks, schedule and '
                                      'training seed per world; cells a and b hold the same units'),
        released_weights=dict(state_sha256=state, note='SHA-256 of the parameters of the released weights in FP32 as recorded by the verified sessions of the calculation without '
                                                       'training; every job of the pilot must start from this state'),
        evaluations=dict(
            token_losses='evaluate() of the pilot runner of the module, unchanged: the negative log-likelihood of every predicted token of the 64 units; primary loss = mean over '
                         'the target tokens',
            teacher_forced='the token with the largest logit at every predicted position of the units, given the reference text before it, from a second pass with the batches and '
                           'the padding of evaluate(); the token losses of the second pass must equal those of the first bit for bit',
            generation='greedy continuation of the context of every unit (the tokens before its target), one unit at a time and without a cache: at every step the whole sequence '
                       'is passed through the model and the token with the largest logit at the last position is appended; the new token ids and the stop reason are saved',
            models='the released weights on every world, and every trained model'),
        generation=dict(
            limits=LIMITS, limit_note='the limit of new tokens is the same for every unit and family of a cell and does not follow the length of the reference target '
                                      '(the longest reference target of cell a has 133 tokens)',
            eos_token_ids={f: v['eos_token_ids'] for f, v in pieces['families'].items()},
            pieces=dict(folder=PIECES, manifest_sha256=sha(root / PIECES / 'manifest.json'), builder='scripts/build_llm_variants_token_pieces_v01.py',
                        files={f: dict(file=v['file'], sha256=v['sha256'], entries=v['entries']) for f, v in pieces['families'].items()},
                        note='the text piece of every token id, from the pinned tokenizers; the session applies the stop rule to the pieces and loads no tokenizer; the tables give '
                             'every fragment of the six worlds back exactly'),
            stop_rule='after every new token, in this order: the token is the end-of-sequence token of the family; cell a: the text holds ####, a number after it and one more '
                      'character that cannot continue the number, cell b: the text holds a number and one more such character; the limit is reached',
            scoring='local, after the sessions: cell a: the number that follows the first #### of the generated text; cell b: the first number of the text; commas are removed; the '
                    'answer is correct when the number equals the answer of the unit (a decimal part of zeros is allowed); no number at that place is wrong. A second reading is '
                    'reported beside it: the digits of the number begin with the digits of the answer; the fragments end with the last digit of the answer, so training does not '
                    'show a model what follows the answer',
            token_classes='cell a: results = the digits of the value of every calculation where it first appears (after = inside <<expression=value>>); answer = the digits after '
                          '####; other = every other target token; a token belongs to a class when one of its characters lies in a span of the class',
            module='scripts/llm_variants_answers_v01.py'),
        sessions=dict(names='<family>_variants_pilot_<cell>', count=6,
                      jobs=['gate_<family>: the engineering gate of the pilot runner of the module', 'f_eval_<family>_<world> for the 3 worlds of the cell',
                            'train_<family>_<world>_<policy>_lr<i> for the 3 worlds, the 5 learning rates and the 3 policies (45 jobs)',
                            'train_<family>_<first world>_C_lr0_again: identical bit for bit (required)'],
                      runner=RUNNER, gpu='one of the GPUs allowed by the pilot runner of the module; one GPU model for all jobs of a session',
                      nonfinite='a training job with a non-finite loss or gradient norm, or with non-finite losses of the trained model, ends with the status nonfinite and the session '
                                'goes on; its learning rate is then not complete in the cell',
                      interrupted='a session that is interrupted is started again from the beginning as a new run; every run is kept; the first run with all jobs is verified and used',
                      weights_saved=False, verifier='scripts/verify_llm_variants_pilot_session_v01.py', bundle_builder='scripts/build_llm_variants_pilot_colab_v01.py',
                      notebooks='160-165'),
        analysis=dict(script='scripts/analyze_llm_variants_pilot_v01.py', input='the verified runs of the six sessions and the verified runs of the calculation without training',
                      quantities='per family, cell and learning rate, from the records of the frozen scorer against the control of the same world and learning rate, the three worlds '
                                 'pooled as ratios of sums: tau, tau_rel, the control loss and its ratio to the released weights; Z: lambda_X, Ghat/tau; Q: lambda_sib, lambda_far, '
                                 '(sigma_sib - sigma_far)/tau; the same by world; cell a also by token class; accuracies (generated answer in its two readings; teacher-forced answer '
                                 'tokens, and in cell a teacher-forced result tokens) with their differences between policy and control; predicted against measured for the displacement times 1 '
                                 '(learning rate index 0) and times 10 (index 1); no interval'),
        rules=dict(
            strong_learning_rate=dict(tau_ref=-0.30, control_ratio_max=1.10, candidates=[1, 2, 3, 4], function='select_learning_rate of the pilot runner of the module, unchanged',
                                      text='per family and cell, on the three worlds of the cell: tau_rel = sum over the units exposed under Z of (s_Z - s_C) divided by the sum of '
                                           's_C over the same units; control ratio of a learning rate = mean of s_C over all units divided by the smallest such mean among the '
                                           'learning rates up to it; a learning rate is admissible when its nine training jobs passed and its control ratio is at most 1.10; among the '
                                           'admissible learning rates with tau_rel < 0 the one with the smallest |ln(tau_rel / -0.30)| is selected, the smaller one in a tie; '
                                           'without such a learning rate the largest admissible one is selected and flagged; without an admissible one the family has no strong '
                                           'learning rate in the cell'),
            support=dict(lambda_X_min_abs=0.20, sibling_contrast_min_abs=0.15,
                         text='a family supports a cell at a learning rate when the nine training jobs of the learning rate passed, tau < 0 in the six records (three worlds; Z, Q), '
                              '|lambda_X| of Z pooled over the worlds >= 0.20 and |(sigma_sib - sigma_far)/tau| of Q pooled over the worlds >= 0.15; primary loss'),
            stage_2=dict(families_min=2, text='a cell enters the confirmatory experiment when at least two families support it at learning rate index 0, or at least two families '
                                              'support it at their strong learning rate of the cell; a cell that enters is run at both; if no cell enters, E9 ends and the numbers of '
                                              'the calculation without training and of the pilot are reported as exploratory'),
            predictions=dict(cell='a', rate_index=0, scale=1, ratio_min=0.5, ratio_max=2.0, families_min=2,
                             text='predictions of the emulation are registered for the confirmatory experiment when, in cell a at learning rate index 0, the lambda_X of the '
                                  'calculation without training (Z of the three worlds, displacement times 1) divided by the measured lambda_X lies in [0.5, 2] for at least two '
                                  'families; otherwise only the comparison of the pilot is reported'),
            note='the rules read the primary loss; the token classes and the accuracies are reported'),
        checks=['the tests of the scripts are run at the freeze',
                'every job records the SHA-256 of the runner, the design, the pilot runner of the module, the answers module, the token-piece table and the worlds manifest',
                'training: the batches and the seed of the world, the learning-rate schedule, 96 steps, a changed state; the first training job repeated bit for bit',
                'generation: replaying the stop rule on the generated tokens stops every unit where the job stopped it',
                'the generated token against the teacher-forced token wherever the generation still follows the reference target (counted, reported)',
                'the released weights are those of the calculation without training (state SHA-256); their token losses are compared with that run (reported)'],
        registration='not registered on OSF; frozen with a SHA-256 record before any training; the designs, rules and results of the calculation without training and of this pilot '
                     'are archived with the registration of the confirmatory experiment')


def checks(root=ROOT):
    """Every check before anything is written; returns the draft design, the text of the runner and the files to pin."""
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    existing = [p for p in LATER if (root / p).exists()] + [n.name for n in (root / 'notebooks').glob('*_colab_llm_variants_pilot_*')]
    require(not existing, 'The freeze precedes the bundle, the notebooks and every session: ' + ', '.join(existing))
    import freeze_llm_variants_precheck_v01 as FP
    FP.verify_frozen(root)
    d = design_draft(root)
    require((root / DESIGN).is_file() and (root / DESIGN).read_text(encoding='utf-8') == dump(d), 'The design file is not the draft that this script writes for the present files')
    require((root / DOCUMENT).is_file(), 'The design document is missing')
    runner = (root / RUNNER).read_text(encoding='utf-8')
    require(runner.count(PLACEHOLDER) == 1, 'The runner does not carry the placeholder line once')
    man, pin = json.loads((root / WORLDS / 'manifest.json').read_text()), json.loads((root / WORLDS_PIN).read_text())
    require(pin['worlds_manifest_sha256'] == d['worlds']['manifest_sha256'] and pin['design_sha256'] == sha(root / PRECHECK_DESIGN), 'The worlds are not the pinned worlds')
    worlds = [f'{WORLDS}/{w}/{name}' for keys in CELLS.values() for w in keys for name in WORLD_FILES]
    require(all(sha(root / p) == man['files'][p[len(WORLDS) + 1:]] for p in worlds), 'A world file differs from the worlds manifest')
    pieces = json.loads((root / PIECES / 'manifest.json').read_text())
    require(pieces['script_sha256'] == sha(root / 'scripts/build_llm_variants_token_pieces_v01.py') and pieces['answers_module_sha256'] == sha(root / BASE['answers'])
            and pieces['worlds_manifest_sha256'] == d['worlds']['manifest_sha256'] and set(pieces['world_keys']) == {w for keys in CELLS.values() for w in keys}
            and all(sha(root / PIECES / v['file']) == v['sha256'] and v['checked'] == dict(fragments=1920, targets=384, sequence_start_space=v['checked']['sequence_start_space'])
                    for v in pieces['families'].values()), 'The token-piece tables are not those of the present builder, answers module and worlds')
    import analyze_llm_variants_pilot_v01 as N
    X, rules = N.X, d['rules']
    require((rules['strong_learning_rate']['tau_ref'], rules['strong_learning_rate']['control_ratio_max'], tuple(rules['strong_learning_rate']['candidates'])) == (N.TAU_REF, N.CONTROL_MAX, N.CANDIDATES)
            and (rules['support']['lambda_X_min_abs'], rules['support']['sibling_contrast_min_abs'], rules['stage_2']['families_min']) == (N.LAMBDA_X_MIN, N.CONTRAST_MIN, N.FAMILIES_MIN)
            and {k: rules['predictions'][k] for k in N.PREDICTION} == N.PREDICTION and tuple(d['policies']) == X.POLICIES and tuple(d['cells']) == X.A.CELLS
            and all(len(v) == X.RATES for v in d['learning_rates'].values()), 'The rules, the policies, the cells or the learning rates of the scripts differ from the design')
    require(all(d['learning_rates'][f][0] == v['learning_rate'] and abs(d['learning_rates'][f][1] / v['learning_rate'] - 10) < 1e-9 for f, v in d['families'].items()),
            'The first two learning rates are not those of the module and of its repetition with stronger exposure')
    pins = sorted(set(SCRIPTS) | set(TESTS) | set(BASE.values()) | {DOCUMENT, PRECHECK_RESULT, f'{WORLDS}/manifest.json', f'{PIECES}/manifest.json'} | set(worlds)
                  | {f'{PIECES}/{v["file"]}' for v in pieces['families'].values()} | {v['path'] for v in d['precheck']['verification_records'].values()})
    missing = [p for p in pins if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    return d, runner, pins


def run_tests(root=ROOT):
    base = tempfile.mkdtemp(prefix='e9_pilot_freeze_tests_')
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', *TESTS], cwd=root,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'A test failed:\n' + p.stdout[-3000:])
    return dict(command='python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> ' + ' '.join(TESTS), summary=tail, started_utc=started,
                finished_utc=datetime.now(timezone.utc).isoformat())


def freeze(root=ROOT, now=None, write=True, tests=None):
    root = Path(root)
    d, runner, pins = checks(root)
    before = {p: sha(root / p) for p in pins + [RUNNER, DESIGN]}
    if not write:
        return dict(checked=len(pins), design_sha256_as_draft=before[DESIGN])
    tests = tests or run_tests(root)
    require(before == {p: sha(root / p) for p in before}, 'A file changed while the tests ran')
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    frozen = runner.replace(PLACEHOLDER, frozen_line(design_sha))
    files = dict({p: before[p] for p in pins}, **{RUNNER: text_sha(frozen)})
    record = dict(record_id='llm_variants_pilot_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha), files=dict(sorted(files.items())),
                  base=d['base'], rules=d['rules'], learning_rates=d['learning_rates'], generation=dict(limits=d['generation']['limits'], eos_token_ids=d['generation']['eos_token_ids']),
                  worlds=dict(manifest_sha256=d['worlds']['manifest_sha256'], cells=d['worlds']['cells']), tests=tests,
                  state_at_freeze=dict(bundle='none', notebooks='none', sessions='none', trained_models='none', registration='none (the pilot is not registered)'),
                  note=('Frozen before any model is trained on a variant. The runner refuses real runs unless the design equals DESIGN_SHA and requires the pinned pilot runner of '
                        'the module, answers module, token-piece tables and worlds; the verifier requires the runner and itself to equal the values here.'))
    for rel, out in ((DESIGN, design_text), (RUNNER, frozen), (RECORD, dump(record))):
        (root / rel).write_text(out, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == files[RUNNER], 'Written files differ from the recorded hashes')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists and every file that it pins is unchanged."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The pilot is not frozen')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    pinned = dict(rec['files'], **{rec['design']['path']: rec['design']['sha256']})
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
        print(json.dumps({k: v for k, v in rec.items() if k in ('record_id', 'created_utc', 'design', 'tests', 'checked', 'design_sha256_as_draft')}, indent=1))
