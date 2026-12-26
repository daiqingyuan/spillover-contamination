"""Design and freeze of the confirmatory experiment of the language-model variants study (E9).

  draft    writes protocol/llm_variants_confirmatory_design_v01.json as a draft (status draft_not_frozen) for the present
           files (the pins of the built worlds, the result of the pilot and the SHA-256 of the frozen files that are called)
  check    every check of the freeze except the tests; nothing is written
  freeze   1. the tests of the scripts of the experiment pass (pytest, temporary folder outside the project)
           2. the design: status frozen_before_any_model_is_run_on_the_worlds, frozen_utc
           3. DESIGN_SHA in the runner = SHA-256 of the frozen design
           4. protocol/llm_variants_confirmatory_freeze_record_v01.json: the design, the scripts, the tests, the files they
              read, and the check of the token-piece tables on the twenty worlds
Before anything is written: the design file is the draft that this script writes for the present files; the runner carries
the placeholder line; the pilot, the materials and amendment A of the materials are frozen and unchanged; the worlds are
those of their pins and manifests; the token-piece tables give every fragment and every target of the twenty worlds back;
the constants of the scripts are those of the design; and nothing of the experiment exists yet (bundles, notebooks,
sessions, prediction record, registration record). The freeze precedes every model run on the worlds: the calculation
without training that gives the predictions, and the training.
  verify   after the freeze: every file of the freeze record is unchanged
Usage (project root): python3 scripts/freeze_llm_variants_confirmatory_v01.py draft | check | freeze | verify
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, math, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DESIGN = 'protocol/llm_variants_confirmatory_design_v01.json'
RECORD = 'protocol/llm_variants_confirmatory_freeze_record_v01.json'
DOCUMENT = 'protocol/LLM_VARIANTS_CONFIRMATORY_DESIGN_DRAFT_v03.md'
PILOT_DESIGN = 'protocol/llm_variants_pilot_design_v01.json'
PILOT_RECORD = 'protocol/llm_variants_pilot_freeze_record_v01.json'
PILOT_RESULT = 'evidence/llm_variants_v01/pilot/analysis/RESULT.json'
MATERIALS = 'protocol/llm_variants_confirmatory_materials_v01.json'
MATERIALS_RECORD = 'protocol/llm_variants_confirmatory_materials_freeze_record_v01.json'
WORLDS_PIN = 'protocol/llm_variants_confirmatory_worlds_pin_v01.json'
AMENDMENT = 'protocol/llm_variants_confirmatory_materials_amendment_a_v01.json'
SYMBOLIC_PIN = 'protocol/llm_variants_symbolic_worlds_pin_v02.json'
VARIANTS_PILOT_RUNNER = 'scripts/run_llm_variants_pilot_v01.py'
POLICIES = ['C', 'Z', 'Z_complement', 'Q']
LEVEL, WORLDS, MIN_WORLDS, FAMILIES_MIN = 0.05, 8, 6, 2
INTERVALS = dict(key=[20261128, 9], draws=10000)
PREDICTION = dict(cell='a', scales=dict(r0=1, H=10), ratio_min=0.5, ratio_max=2.0, same_sign=True)
EMULATION_RUNNER, EMULATION_VERIFIER = 'scripts/run_llm_variants_emulation_v01.py', 'scripts/verify_llm_variants_emulation_session_v01.py'
PREDICT, PREDICTIONS = 'scripts/predict_llm_variants_confirmatory_v01.py', 'protocol/llm_variants_confirmatory_predictions_v01.json'
RUNNER = 'scripts/run_llm_variants_confirmatory_v01.py'
PLACEHOLDER = "DESIGN_SHA = None                                  # set at the freeze\n"
STATUS = 'frozen_before_any_model_is_run_on_the_worlds'
REGISTRATION = 'protocol/llm_variants_confirmatory_registration_record_v01.json'
EVIDENCE = 'evidence/llm_variants_v01/confirmatory'
SCRIPTS = (EMULATION_RUNNER, EMULATION_VERIFIER, PREDICT, 'scripts/verify_llm_variants_confirmatory_session_v01.py', 'scripts/analyze_llm_variants_confirmatory_v01.py',
           'scripts/build_llm_variants_confirmatory_colab_v01.py', 'scripts/freeze_llm_variants_confirmatory_v01.py', 'scripts/prepare_llm_variants_symbolic_worlds_v02.py',
           'scripts/amend_llm_variants_confirmatory_materials_a_v01.py', 'scripts/build_llm_variants_token_pieces_v01.py', 'scripts/verify_llm_variants_pilot_session_v01.py',
           'scripts/analyze_llm_variants_pilot_v01.py', 'scripts/build_llm_variants_pilot_colab_v01.py')
TESTS = ('scripts/test_llm_variants_confirmatory_v01.py',)
WORLD_FILES = ('world_metadata.json', 'arrays.npz', 'texts.json')
LATER = (f'{EVIDENCE}/sessions', f'{EVIDENCE}/run_copies', f'{EVIDENCE}/analysis', PREDICTIONS, REGISTRATION,
         'dist/pretraining_exposure_llm_variants_emulation_v01.zip', 'dist/llm_variants_emulation_bundle_manifest_v01.json', 'dist/START_HERE_LLM_VARIANTS_EMULATION_v01.txt',
         'dist/pretraining_exposure_llm_variants_confirmatory_v01.zip', 'dist/llm_variants_confirmatory_bundle_manifest_v01.json', 'dist/START_HERE_LLM_VARIANTS_CONFIRMATORY_v01.txt')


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
    root = Path(root)
    read = lambda p: json.loads((root / p).read_text())
    pilot, result, materials, pin, spin, amendment = read(PILOT_DESIGN), read(PILOT_RESULT), read(MATERIALS), read(WORLDS_PIN), read(SYMBOLIC_PIN), read(AMENDMENT)
    require(pilot['status'] == 'frozen_before_any_training' and read(PILOT_RECORD)['design']['sha256'] == sha(root / PILOT_DESIGN), 'The pilot is not frozen')
    require(result['design_sha256'] == sha(root / PILOT_DESIGN) and result['test_mode'] is False and all(result['decision'][c]['enters_the_confirmatory_experiment'] for c in 'ab')
            and result['predictions']['predictions_are_registered'] is True, 'The result of the pilot does not carry this design')
    require(materials['status'] == 'frozen_before_the_worlds_are_built' and read(MATERIALS_RECORD)['materials']['sha256'] == sha(root / MATERIALS)
            and pin['materials_sha256'] == sha(root / MATERIALS) == spin['materials_sha256'], 'The materials are not frozen or the worlds belong to other materials')
    require(amendment['amends']['materials']['sha256'] == sha(root / MATERIALS) and amendment['worlds']['pin'] == SYMBOLIC_PIN and spin['amendment_sha256'] == sha(root / AMENDMENT)
            and spin['builder_sha256'] == amendment['builder']['sha256'] == sha(root / amendment['builder']['path']), 'The GSM-Symbolic worlds are not the second build of amendment A of the materials')
    families = list(pilot['families'])
    rates = {f: dict(r0=pilot['learning_rates'][f][0], H={c: result['decision'][c]['strong_learning_rates'][f] for c in 'ab'}) for f in families}
    require(all(v['r0'] == pilot['families'][f]['learning_rate'] and all(v['H'][c] in pilot['learning_rates'][f][1:] for c in 'ab') for f, v in rates.items()), 'Unexpected learning rates')
    require(all(math.isclose(v['H']['a'], 10 * v['r0'], rel_tol=1e-9) for v in rates.values()), 'The strong learning rate of cell a is not ten times r0')
    w, s = materials['worlds'], dict(materials['symbolic'], folder=amendment['worlds']['folder'], keys=amendment['worlds']['keys'])
    for spec, p in ((w, pin), (s, spin)):
        require(p['worlds_folder'] == spec['folder'] and sha(root / spec['folder'] / 'manifest.json') == p['worlds_manifest_sha256'], 'A worlds manifest differs from its pin')
    usable = json.loads((root / s['folder'] / 'manifest.json').read_text())['templates']
    require(usable['usable'] == amendment['usable_templates']['second_rule'], 'The GSM-Symbolic worlds do not carry the count of the amendment')
    cells = lambda spec: {c: [k for k in spec['keys'] if k.startswith(c + '_')] for c in ('a', 'b')}
    base = dict(pilot['base'], pilot_design=PILOT_DESIGN, pilot_design_sha256=sha(root / PILOT_DESIGN), pilot_freeze_record=PILOT_RECORD, pilot_freeze_record_sha256=sha(root / PILOT_RECORD),
                pilot_result=PILOT_RESULT, pilot_result_sha256=sha(root / PILOT_RESULT), materials=MATERIALS, materials_sha256=sha(root / MATERIALS),
                materials_freeze_record=MATERIALS_RECORD, materials_freeze_record_sha256=sha(root / MATERIALS_RECORD),
                materials_amendment_a=AMENDMENT, materials_amendment_a_sha256=sha(root / AMENDMENT),
                variants_pilot_runner=VARIANTS_PILOT_RUNNER, variants_pilot_runner_sha256=sha(root / VARIANTS_PILOT_RUNNER))
    return dict(
        design_id='llm_variants_confirmatory_design_v01', status='draft_not_frozen', frozen_utc=None, created_date_perth='2026-11-28',
        role=('confirmatory experiment of the language-model variants study: exposure to one instance of a problem template, its effect on the other instance and on other templates, '
              'and the bias of the perturbation audit, on new worlds, at the learning rate of the module and at the strong learning rate fixed by the pilot'),
        design_document=dict(path=DOCUMENT, sha256=sha(root / DOCUMENT)), base=base, families=pilot['families'], learning_rates=rates,
        learning_rate_note='r0 is the learning rate of the module; H is the strong learning rate of the family and cell selected by rule 1 of the pilot; in cell a H is ten times r0 in every family',
        policies=POLICIES, cells=['a', 'b'], training=pilot['training'], released_weights=pilot['released_weights'], evaluations=pilot['evaluations'], generation=pilot['generation'],
        worlds=dict(folder=w['folder'], pin=WORLDS_PIN, pin_sha256=sha(root / WORLDS_PIN), manifest_sha256=pin['worlds_manifest_sha256'], master_seed=materials['base']['master_seed'],
                    cells=cells(w), note='eight new worlds per cell; the same index gives the same units in both cells; unit templates of the second module, background and reserve of the first'),
        symbolic=dict(folder=s['folder'], pin=SYMBOLIC_PIN, pin_sha256=sha(root / SYMBOLIC_PIN), manifest_sha256=spin['worlds_manifest_sha256'], cells=cells(s), rate='H',
                      role='descriptive repeat on GSM-Symbolic: no test and no reading; the class of result tokens does not exist on these worlds',
                      build=(f"second build, under amendment A of the materials: a template is usable only when the token-piece tables of the three families give the fragments of its "
                             f"instances 0 and 1 back exactly; {usable['usable']} of {usable['count']} templates are usable ({usable['usable_by_the_rule_of_the_first_build']} under the rule of "
                             'the first build); the first build is kept unchanged and no session reads it'),
                      note=s['source']['note']),
        sessions=dict(names=['<family>_variants_confirm_a1', '<family>_variants_confirm_a2', '<family>_variants_confirm_b', '<family>_variants_symbolic'], count=12,
                      worlds=dict(confirm_a1='the first four worlds of cell a', confirm_a2='the last four worlds of cell a', confirm_b='the eight worlds of cell b',
                                  symbolic='the GSM-Symbolic worlds of cell a, then of cell b'),
                      jobs=['gate_<family>: the engineering gate of the pilot runner of the module on the first world of the session',
                            'f_eval_<family>_<world> for every world of the session',
                            'train_<family>_<world>_<policy>_<rate>: worlds in order; rates r0 then H (GSM-Symbolic: H only); policies C, Z, Z_complement, Q',
                            'train_<family>_<first world>_C_<first rate>_again: identical bit for bit (required)'],
                      trainings=dict(confirm_a1=32, confirm_a2=32, confirm_b=64, symbolic=16, per_family=144, total=432),
                      runner='scripts/run_llm_variants_confirmatory_v01.py', gpu='one of the GPUs allowed by the pilot runner of the module; one GPU model for all jobs of a session',
                      nonfinite='a training job with a non-finite loss or gradient norm, or with non-finite losses of the trained model, ends with the status nonfinite and the session goes on',
                      interrupted=('a session that is interrupted is started again from the beginning with the same bundle and notebook, as a new run; every run is kept and reported; '
                                   'the verifier accepts only a run with every job, and the analysis reads the earliest complete run'),
                      weights_saved=False),
        emulation=dict(
            role='the calculation without training on the eight worlds of cell a; it gives the predictions that are recorded and registered before any training of this design',
            sessions='<family>_variants_emulation', count=3, cell='a', learning_rate='r0', displacement_scales=[1, 10], policies=POLICIES,
            jobs=['gate_<family>: the engineering gate of the pilot runner of the module on the first world',
                  'f_eval_<family>_<world> for the eight worlds',
                  'emu_<family>_<world>_<policy>: the frozen emulation at r0; worlds in order; policies C, Z, Z_complement, Q; the released weights plus the displacement (evaluation.npz) and plus ten times the displacement (evaluation_x10.npz)',
                  'emu_<family>_<first world>_C_again: identical bit for bit (required)',
                  'emu10_<family>_<first world>_Z: the emulation at ten times the learning rate, compared with evaluation_x10.npz of that world and policy (reported; no tolerance is required)'],
            emulations=dict(per_family=34, total=102), runner=EMULATION_RUNNER, verifier=EMULATION_VERIFIER,
            prediction_record=dict(script=PREDICT, path=PREDICTIONS),
            order='after the freeze of this design and before the registration; no model is trained in these sessions',
            nonfinite='a job with a non-finite loss or gradient norm, or with non-finite losses of the emulated model, ends with the status nonfinite and the session goes on; a scale at which a job of a family has no finite losses gives no prediction for that family and learning rate, and the prediction counts as not confirmed'),
        readings=dict(
            loss='mean negative log-likelihood of the target tokens of a unit (primary); a benefit is negative',
            records='the frozen scorer (scripts/score_tpami_wiki_v01.py): a policy against the control C of the same world and learning rate, with the released weights as reference',
            strata='per family, cell and learning rate: 3 x 2 x 2 = 12 strata of 8 worlds',
            world_values=dict(half='tau_half = (tau(Z) + tau(Z_complement)) / 2 and sigma_X_half = (sigma_X(Z) + sigma_X(Z_complement)) / 2',
                              quarter='tau_Q, sigma_sib and sigma_far of Q'),
            test='exact sign-flip test over the worlds: all 2^n sign patterns, statistic the mean, two-sided p (with 8 worlds the smallest p is 2/256)',
            level=LEVEL, worlds=WORLDS, min_worlds=MIN_WORLDS,
            E='exposure effect, the premise: half saturation: the mean of tau_half below 0 with p < level; quarter saturation: the mean of tau_Q below 0 with p < level; a mean above 0 with p < level reads as opposite',
            B=('audit bias, the main reading: undetermined unless E holds at half saturation; then the mean of sigma_X_half differs from 0 with p < level, and the direction is reported: '
               'below 0, the unexposed variants improve too and the perturbation audit underestimates the exposure effect; above 0, it overestimates. '
               'lambda_X = sum of sigma_X_half / sum of tau_half and Ghat/tau are reported with intervals; their size is not tested'),
            S='sibling spillover: undetermined unless E holds at quarter saturation; then the mean of sigma_sib - sigma_far differs from 0 with p < level, and the direction is reported',
            summary=('per cell and learning rate, E, B and S are each stated as k of 3 models, and every p-value of the 12 strata is listed; a reading is stated for a cell and learning rate '
                     'when it holds in at least families_min models with the same direction; the models are not pooled and no correction across strata is applied'),
            families_min=FAMILIES_MIN,
            secondary=['cell a: the loss of the result tokens, with the same E, B and S',
                       'the accuracy of the generated answer (the strict reading; the second reading is reported), with the same decomposition; a benefit is positive'],
            cell_b='the target of cell b is the answer alone, so its readings do not rest on wording that the two instances share',
            intervals=dict(INTERVALS, unit='worlds', use='95% percentile intervals of lambda_X, Ghat/tau, lambda_sib, lambda_far and (sigma_sib - sigma_far)/tau; descriptive, no reading rests on them'),
            nonfinite='a world with a non-finite training job at a learning rate leaves the readings of that learning rate; a stratum with fewer than min_worlds worlds is not evaluable',
            symbolic='the same quantities per world and pooled over the two worlds, with the accuracies; no test'),
        predictions=dict(
            PREDICTION, registered_for='cell a only',
            emulation=('the calculation without training of the frozen emulation on the eight worlds of cell a, policies C, Z, Z_complement and Q, with the displacement times 1 and times 10; '
                       'one session per family, run and verified before the registration; the prediction record is registered with this design, and the analysis requires that the '
                       'world-level numbers recomputed from the verified runs equal those of the record'),
            worlds='the registered number is over the eight worlds; the comparison is made over the worlds that enter the measured value of the learning rate',
            quantity='lambda_X at half saturation: Z and Z_complement merged, the eight worlds as a ratio of sums',
            r0='the displacement times 1 against the measured lambda_X at r0; the criterion of rule 4 of the pilot (there: Z alone, three worlds; ratios 1.006, 1.089, 1.046)',
            H='the displacement times 10 against the measured lambda_X at H; this comparison was reported in the pilot without a rule (ratios 0.67, 1.27, 0.99)',
            criterion='confirmed for a family when predicted and measured have the same sign and predicted / measured lies in [ratio_min, ratio_max]; each of the two predictions is stated as k of 3 models',
            reported='the predicted and the measured (sigma_sib - sigma_far)/tau side by side, without a criterion',
            cell_b='no prediction is registered: in the pilot the ratios at r0 were 1.92, 0.33 and 1.86'),
        scale_comparison='a larger model of one family (Qwen3-8B-Base) is not part of this design; it has its own design and registration and does not enter the 12 strata',
        registration=dict(what=('one OSF registration before any training of this design: the design and its freeze record, the materials with amendment A, the pins of the worlds, the '
                                'scripts, the prediction record, and the frozen records and the result of the pilot'),
                          record=REGISTRATION,
                          order=('the prediction record is older than the registration, and the registration is older than the first training run; the builder of the training bundle '
                                 'and the analysis require the registration record, which names this design and the prediction record')))


def world_paths(d):
    """[(folder, world key)] of the twenty worlds of the design."""
    return [(d[name]['folder'], w) for name in ('worlds', 'symbolic') for c in d['cells'] for w in d[name]['cells'][c]]


def check_tables(root, d):
    """{worlds | symbolic: {family: counts}}: check_worlds of the builder of the token-piece tables on the worlds of the design."""
    import build_llm_variants_token_pieces_v01 as TB
    g, out = d['generation']['pieces'], {}
    require(sha(root / g['folder'] / 'manifest.json') == g['manifest_sha256'], 'The manifest of the token-piece tables is not the pinned one')
    for name in ('worlds', 'symbolic'):
        keys = [w for c in d['cells'] for w in d[name]['cells'][c]]
        out[name] = {f: TB.check_worlds(f, TB.A.load_pieces(root / g['folder'] / v['file'], v['sha256']), worlds=root / d[name]['folder'], keys=keys) for f, v in g['files'].items()}
        require(all((v['fragments'], v['targets']) == (320 * len(keys), 64 * len(keys)) for v in out[name].values()), 'Unexpected counts of the check of the token-piece tables')
    return out


def checks(root=ROOT):
    """Every check before anything is written; returns the draft design, the text of the runner, the files to pin and the
    check of the token-piece tables."""
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    existing = [p for p in LATER if (root / p).exists()] + [n.name for pattern in ('*_colab_llm_variants_emulation_*', '*_colab_llm_variants_confirm_*') for n in (root / 'notebooks').glob(pattern)]
    require(not existing, 'The freeze precedes the bundles, the notebooks, every session and the prediction record: ' + ', '.join(existing))
    import amend_llm_variants_confirmatory_materials_a_v01 as AM
    import freeze_llm_variants_confirmatory_materials_v01 as FM
    import freeze_llm_variants_pilot_v01 as FP
    FP.verify_frozen(root)
    amended = AM.verify(root)
    require(FM.verify_frozen(root)['unchanged'] and amended['unchanged'] and amended['second_build'] is not None and amended['second_build']['as_pinned'],
            'The materials or amendment A of the materials changed')
    d = design_draft(root)
    require((root / DESIGN).is_file() and (root / DESIGN).read_text(encoding='utf-8') == dump(d), 'The design file is not the draft that this script writes for the present files')
    runner = (root / RUNNER).read_text(encoding='utf-8')
    require(runner.count(PLACEHOLDER) == 1, 'The runner does not carry the placeholder line once')
    worlds = []
    for folder, w in world_paths(d):
        man = json.loads((root / folder / 'manifest.json').read_text())
        for name in WORLD_FILES:
            require(sha(root / folder / w / name) == man['files'][f'{w}/{name}'], f'A world file differs from the worlds manifest: {folder}/{w}/{name}')
            worlds.append(f'{folder}/{w}/{name}')
    tables = check_tables(root, d)
    import analyze_llm_variants_confirmatory_v01 as AN
    import run_llm_variants_emulation_v01 as G
    K, read, rule = G.K, d['readings'], d['predictions']
    require((read['level'], read['worlds'], read['min_worlds'], read['families_min']) == (AN.LEVEL, AN.WORLDS, AN.MIN_WORLDS, AN.FAMILIES_MIN) == (LEVEL, WORLDS, MIN_WORLDS, FAMILIES_MIN)
            and {k: read['intervals'][k] for k in AN.INTERVALS} == AN.INTERVALS == INTERVALS and {k: rule[k] for k in AN.PREDICTION} == AN.PREDICTION == PREDICTION
            and AN.REGISTRATION == REGISTRATION == d['registration']['record'] and tuple(d['policies']) == K.POLICIES and tuple(d['cells']) == K.A.CELLS
            and d['emulation']['displacement_scales'] == [1, G.SCALE] and (d['emulation']['runner'], d['sessions']['runner']) == (EMULATION_RUNNER, RUNNER),
            'The rules, the policies, the cells or the scales of the scripts differ from the design')
    counts = dict(confirm_a1=0, confirm_a2=0, confirm_b=0, symbolic=0)
    for session in K.sessions(d):
        counts[K.parts(session)[1]] += sum(1 for j in K.job_list(session, d) if j['kind'] == 'train' and 'same_as' not in j)
    t = d['sessions']['trainings']
    require(len(K.sessions(d)) == d['sessions']['count'] and counts == {k: 3 * t[k] for k in counts} and sum(counts.values()) == t['total'] == 3 * t['per_family'],
            'The job lists of the runner differ from the counts of the design')
    emu = [sum(1 for j in G.job_list(s, d) if j['kind'] in ('emu', 'emu10')) for s in G.sessions(d)]
    require(len(emu) == d['emulation']['count'] and set(emu) == {d['emulation']['emulations']['per_family']} and sum(emu) == d['emulation']['emulations']['total'],
            'The job lists of the runner of the calculation without training differ from the counts of the design')
    g, base = d['generation']['pieces'], d['base']
    pins = sorted(set(SCRIPTS) | set(TESTS) | {v for k, v in base.items() if not k.endswith('_sha256') and k != 'note'} | {DOCUMENT, WORLDS_PIN, SYMBOLIC_PIN, f"{g['folder']}/manifest.json"}
                  | {f"{g['folder']}/{v['file']}" for v in g['files'].values()} | {f"{d[name]['folder']}/manifest.json" for name in ('worlds', 'symbolic')} | set(worlds))
    missing = [p for p in pins if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    require(all(sha(root / v) == base[k + '_sha256'] for k, v in base.items() if not k.endswith('_sha256') and k != 'note' and k + '_sha256' in base), 'A file differs from its pin in the design')
    return d, runner, pins, tables


def run_tests(root=ROOT):
    base = tempfile.mkdtemp(prefix='e9_confirmatory_freeze_tests_')
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', *TESTS], cwd=root,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'A test failed:\n' + p.stdout[-3000:])
    return dict(command='python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> ' + ' '.join(TESTS), summary=tail, started_utc=started,
                finished_utc=datetime.now(timezone.utc).isoformat())


def freeze(root=ROOT, now=None, write=True, tests=None):
    root = Path(root)
    d, runner, pins, tables = checks(root)
    before = {p: sha(root / p) for p in pins + [RUNNER, DESIGN]}
    if not write:
        return dict(checked=len(pins), design_sha256_as_draft=before[DESIGN], token_pieces_check=tables)
    tests = tests or run_tests(root)
    require(before == {p: sha(root / p) for p in before}, 'A file changed while the tests ran')
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    frozen = runner.replace(PLACEHOLDER, frozen_line(design_sha))
    files = dict({p: before[p] for p in pins}, **{RUNNER: text_sha(frozen)})
    record = dict(record_id='llm_variants_confirmatory_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha), files=dict(sorted(files.items())),
                  base=d['base'], learning_rates=d['learning_rates'], worlds={k: d['worlds'][k] for k in ('folder', 'pin', 'pin_sha256', 'manifest_sha256', 'cells')},
                  symbolic={k: d['symbolic'][k] for k in ('folder', 'pin', 'pin_sha256', 'manifest_sha256', 'cells', 'build')}, sessions=d['sessions']['trainings'],
                  emulation={k: d['emulation'][k] for k in ('sessions', 'count', 'emulations', 'displacement_scales', 'prediction_record')},
                  rules=dict(level=LEVEL, worlds=WORLDS, min_worlds=MIN_WORLDS, families_min=FAMILIES_MIN, intervals=INTERVALS, predictions=PREDICTION),
                  token_pieces_check=tables, tests=tests,
                  state_at_freeze=dict(bundles='none', notebooks='none', sessions='none', models_run_on_the_worlds='none', prediction_record='none',
                                       registration='none: the design, the materials and the prediction record are registered together before any training'),
                  note=('Frozen before any model is run on the worlds of the experiment. The two runners refuse real runs unless the design equals DESIGN_SHA of the runner of the '
                        'experiment and the files that they call are the pinned ones; the verifiers require the runners and themselves to equal the values here; the builder of the '
                        'training bundle and the analysis require the registration record.'))
    for rel, out in ((DESIGN, design_text), (RUNNER, frozen), (RECORD, dump(record))):
        (root / rel).write_text(out, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == files[RUNNER], 'Written files differ from the recorded hashes')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists and every file that it pins is unchanged."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The experiment is not frozen')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    pinned = dict(rec['files'], **{rec['design']['path']: rec['design']['sha256']})
    changed = [p for p, h in pinned.items() if not (root / p).is_file() or sha(root / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return rec


def main(argv=None):
    cmd = (argv or sys.argv[1:] or [''])[0]
    require(cmd in ('draft', 'check', 'freeze', 'verify'), 'Usage: draft | check | freeze | verify')
    if cmd == 'draft':
        require(not (ROOT / RECORD).exists(), 'Already frozen: ' + RECORD)
        (ROOT / DESIGN).write_text(dump(design_draft()), encoding='utf-8', newline='\n')
        print(json.dumps(dict(written=DESIGN, sha256=sha(ROOT / DESIGN), status='draft_not_frozen')))
    elif cmd == 'verify':
        rec = verify_frozen()
        print(json.dumps(dict(record_id=rec['record_id'], design=rec['design'], files=len(rec['files']), unchanged=True), indent=1))
    else:
        rec = freeze(write=cmd == 'freeze')
        print(json.dumps({k: v for k, v in rec.items() if k in ('record_id', 'created_utc', 'design', 'tests', 'checked', 'design_sha256_as_draft', 'token_pieces_check')}, indent=1))


if __name__ == '__main__':
    main()
