"""Freeze E4 (the language-model module with ten times the learning rates) before any emulation or training session.

  1. protocol/llm_module_strength_design_v01.json          status frozen_before_any_emulation_or_training, frozen_utc
  2. scripts/run_llm_module_strength_v01.py                 DESIGN_SHA set to the SHA-256 of the frozen design
  3. protocol/llm_module_strength_freeze_record_v01.json    the design, the scripts, the tests and the files they read
Before anything is written: the design is the draft, in the layout of this script, and every file that it pins equals its
pin; the derivation record names the frozen formal files and every derived file is the derivation of its source; the
learning rates are ten times the formal ones, and the families, the master seed, the worlds, the policies, the recipe, the
evaluation, the reading rules and the prediction criteria equal those of the formal design; the runner carries the
placeholder line; nothing of E4 exists yet (evidence, bundles, notebooks, OSF package); and every test of E4 passes. The
tests run in two batches, each in its own call (--test-batch K --log FILE, the log outside the project, a temporary folder
for pytest): a log holds the result of its batch and the SHA-256 of every file that the freeze pins, read before the tests
ran. The freeze takes one passed log per batch and requires that every pinned file still has the SHA-256 of the logs; the
logs go into the record. The files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_strength_v01.py --test-batch K --log FILE      (K = 0, 1)
       python3 scripts/freeze_llm_module_strength_v01.py --logs FILE0 FILE1             (the freeze)
       python3 scripts/freeze_llm_module_strength_v01.py --check                        (every check except the tests; nothing is written)
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/llm_module_strength_design_v01.json'
FORMAL_DESIGN = 'protocol/llm_module_formal_design_v01.json'
FORMAL_RECORD = 'protocol/llm_module_formal_freeze_record_v01.json'
RECORD = 'protocol/llm_module_strength_freeze_record_v01.json'
DERIVATION = 'protocol/llm_strength_derivation_v01.json'
RUNNER = 'scripts/run_llm_module_strength_v01.py'
PLACEHOLDER = "DESIGN_SHA = None      # written when the E4 design is frozen\n"
STATUS = 'frozen_before_any_emulation_or_training'
NAMED = dict(verifier='scripts/verify_llm_module_strength_session_v01.py', analysis='scripts/analyze_llm_module_strength_v01.py',       # read by the scripts as <name>_sha256
             comparison='scripts/compare_llm_module_strength_predictions_v01.py', with_formal='scripts/compare_llm_strength_with_formal_v01.py',
             criteria='scripts/gradpred_domain_criteria_v01.py', scorer='scripts/score_tpami_wiki_v01.py', main_analysis='scripts/analyze_tpami_main_wiki_v01.py',
             emulation='scripts/llm_module_emulation_v01.py', pilot_runner='scripts/run_llm_module_pilot_v01.py', builder='scripts/build_llm_module_strength_colab_v01.py',
             repack='scripts/repack_llm_module_strength_mirror_v01.py', derive='scripts/derive_llm_strength_v01.py')
TESTS = (('scripts/test_llm_strength_derivation_v01.py', 'scripts/test_analyze_llm_module_strength_sessions_v01.py', 'scripts/test_verify_llm_module_strength_session_v01.py',
          'scripts/test_analyze_llm_module_strength_v01.py', 'scripts/test_repack_llm_module_strength_mirror_v01.py'),
         ('scripts/test_compare_llm_module_strength_predictions_v01.py', 'scripts/test_build_llm_module_strength_colab_v01.py', 'scripts/test_run_llm_module_strength_v01.py',
          'scripts/test_compare_llm_strength_with_formal_v01.py'))
OTHERS = ('scripts/freeze_llm_module_strength_v01.py', 'protocol/LLM_STRENGTH_DESIGN_DRAFT_v01.md', FORMAL_DESIGN, FORMAL_RECORD,
          'protocol/llm_module_formal_worlds_pin_v01.json', 'data/llm_module_v01/formal/worlds/manifest.json', 'dist/llm_pilot_bundle_manifest_v01.json',
          'notebooks/71_colab_llm_pilot_qwen3_17b_pilot_v01.ipynb', 'notebooks/72_colab_llm_pilot_eurollm_17b_pilot_v01.ipynb',
          'notebooks/73_colab_llm_pilot_granite4_1b_pilot_v01.ipynb')
LATER = ('evidence/llm_strength_v01', 'dist/pretraining_exposure_llm_strength_emulation_v01.zip', 'dist/llm_strength_emulation_bundle_manifest_v01.json',
         'dist/START_HERE_LLM_STRENGTH_EMULATION_v01.txt', 'dist/pretraining_exposure_llm_strength_training_v01.zip', 'dist/llm_strength_training_bundle_manifest_v01.json',
         'notebooks/124_colab_llm_strength_qwen3_17b_emu_a_v01.ipynb', 'osf_addendum_llm_strength_v01')
SAME_AS_FORMAL = ('master_seed_string', 'master_seed', 'master_seed_rule', 'policies', 'training', 'evaluation', 'worlds')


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
    return f"DESIGN_SHA = '{design_sha}'      # frozen E4 design ({RECORD})\n"


def files_to_pin(root, spec, fr0):
    """The files of the record besides the design, the runner and the named scripts: the tests, the derivation, the formal sources
    and every frozen file of the formal run that the scripts and tests of E4 read."""
    formal = {fr0['scripts'][k] for k in fr0['scripts']} | set(fr0['files'])
    derived = {e['derived'] for e in spec['files']}
    return sorted((formal | derived | set(OTHERS) | {t for batch in TESTS for t in batch} | {DERIVATION}) - {DESIGN, RUNNER} - set(NAMED.values()))


def pinned_now(root, pins):
    """The SHA-256 of every file that the freeze pins, as the files are now (the design and the runner as drafts)."""
    return {p: sha(Path(root) / p) for p in sorted(set(pins) | {DESIGN, RUNNER} | set(NAMED.values()))}


def run_batch(root, k, log):
    """Run batch k of the tests (pytest in a temporary folder outside the project) and write its log, created exclusively."""
    root, log = Path(root), Path(log).resolve()
    require(k in range(len(TESTS)) and root.resolve() not in log.parents, 'A batch is 0 or 1, and its log is written outside the project')
    pins = checks(root)[1]
    before = pinned_now(root, pins)
    started = datetime.now(timezone.utc).isoformat()
    base = tempfile.mkdtemp(prefix='e4_freeze_tests_')
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', *TESTS[k]], cwd=root,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    after = pinned_now(root, pins)
    out = dict(batch=k, tests=list(TESTS[k]), returncode=p.returncode, summary=tail, started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
               files_unchanged_during_the_run=before == after, files=before)
    with open(log, 'x', encoding='utf-8') as f:
        f.write(json.dumps(out, indent=1) + '\n')
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'A test of E4 failed:\n' + p.stdout[-3000:])
    return out


def read_logs(root, logs, pins):
    """One passed log per batch, each taken on files that still have the SHA-256 they have now."""
    got = [json.loads(Path(x).read_text(encoding='utf-8')) for x in logs]
    require(sorted(g['batch'] for g in got) == list(range(len(TESTS))), 'One log per batch of tests is required')
    now = pinned_now(root, pins)
    for g in sorted(got, key=lambda g: g['batch']):
        require(g['tests'] == list(TESTS[g['batch']]) and g['returncode'] == 0 and ' passed' in g['summary'] and 'failed' not in g['summary']
                and 'error' not in g['summary'] and g['files_unchanged_during_the_run'] is True, f"Batch {g['batch']} did not pass")
        require(g['files'] == now, f"Files changed after batch {g['batch']} of the tests ran")
    return [dict(batch=g['batch'], tests=g['tests'], summary=g['summary'], started_utc=g['started_utc'], finished_utc=g['finished_utc'],
                 log_sha256=sha(x)) for g, x in sorted(zip(got, logs), key=lambda gx: gx[0]['batch'])]


def checks(root=ROOT):
    """Every check before anything is written; returns the draft design and the files to pin."""
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes every session, bundle, notebook and registration package of E4: ' + ', '.join(existing))
    text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft_not_frozen' and d['frozen_utc'] is None and dump(d) == text, 'The design is not the draft in the layout of the freeze')
    b = d['base']
    for key in [k for k in b if k + '_sha256' in b]:
        require(b[key + '_sha256'] is not None and (root / b[key]).is_file() and sha(root / b[key]) == b[key + '_sha256'], f'{b[key]} differs from its pin in the design')
    f0, fr0 = json.loads((root / FORMAL_DESIGN).read_text()), json.loads((root / FORMAL_RECORD).read_text())
    require(b['formal_design'] == FORMAL_DESIGN and b['formal_freeze_record'] == FORMAL_RECORD and fr0['design']['sha256'] == sha(root / FORMAL_DESIGN)
            and b['derivation'] == DERIVATION, 'The design does not pin the frozen formal design, its freeze record and the derivation record')
    require(all(d[k] == f0[k] for k in SAME_AS_FORMAL) and {k: v for k, v in d['reading_rules'].items() if k in ('R1', 'R2', 'R3', 'conditions', 'module_conclusion', 'role')}
            == {k: v for k, v in f0['reading_rules'].items() if k in ('R1', 'R2', 'R3', 'conditions', 'module_conclusion', 'role')}
            and d['prediction_comparison']['criteria_sha256'] == f0['prediction_comparison']['criteria_sha256'] == sha(root / NAMED['criteria'])
            and d['prediction_comparison']['statement'] == f0['prediction_comparison']['statement'] and d['analysis']['base_sha256'] == f0['analysis']['base_sha256'],
            'The master seed, worlds, policies, recipe, evaluation, reading rules or prediction criteria differ from the formal design')
    require(list(d['families']) == list(f0['families']), 'The families differ from the formal design')
    for f, v in d['families'].items():
        v0 = f0['families'][f]
        require(v['learning_rate'] == 10 * v0['learning_rate'] == 10 * v['learning_rate_formal'] and {k: v[k] for k in v0 if k != 'learning_rate'} == {k: v0[k] for k in v0 if k != 'learning_rate'},
                'A family is not the formal family with ten times its learning rate: ' + f)
    spec = json.loads((root / DERIVATION).read_text(encoding='utf-8'))
    pinned = {fr0['scripts'][k]: fr0[k + '_sha256'] for k in fr0['scripts'] if k + '_sha256' in fr0}
    pinned.update(fr0['files'])
    require(spec['formal_freeze_record']['sha256'] == sha(root / FORMAL_RECORD) and all(pinned.get(e['source']) == e['source_sha256'] == sha(root / e['source']) for e in spec['files']),
            'The derivation record does not name the frozen formal files')
    sys.path.insert(0, str(root / 'scripts'))
    import derive_llm_strength_v01 as DV
    for e in spec['files']:
        require((root / e['derived']).read_text(encoding='utf-8') == DV.derive(e, spec['header'], root), 'A derived file is not the derivation of its source: ' + e['derived'])
    runner = (root / RUNNER).read_text(encoding='utf-8')
    require(runner.count(PLACEHOLDER) == 1, 'The runner does not carry the placeholder line')
    pins = files_to_pin(root, spec, fr0)
    missing = [p for p in pins + list(NAMED.values()) if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    return d, pins, f0, runner


def freeze(root=ROOT, logs=None, now=None, write=True):
    root = Path(root)
    d, pins, f0, runner = checks(root)
    tests = read_logs(root, logs, pins) if logs is not None else [dict(note='tests not run (check only)')]
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    runner_text = runner.replace(PLACEHOLDER, frozen_line(text_sha(design_text)))
    record = dict(record_id='llm_module_strength_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=text_sha(design_text)),
                  runner_sha256=text_sha(runner_text), **{name + '_sha256': sha(root / rel) for name, rel in NAMED.items()},
                  scripts=dict(runner=RUNNER, **NAMED), derivation=dict(path=DERIVATION, sha256=sha(root / DERIVATION)), base=d['base'],
                  learning_rates={f: v['learning_rate'] for f, v in d['families'].items()}, formal_learning_rates={f: v['learning_rate'] for f, v in f0['families'].items()},
                  tests=dict(command='python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> <tests of the batch>', batches=tests),
                  files={p: sha(root / p) for p in pins},
                  state_at_freeze=dict(emulation_sessions='none', training_sessions='none', evidence='none', bundles='none', registration='not yet'),
                  note=('Frozen before any emulation or training session of E4. The runner refuses real jobs unless the E4 design equals DESIGN_SHA and the pilot '
                        'runner, the emulation module and the worlds are the pinned ones; the verifier, the analysis, the prediction comparison and the comparison '
                        'with the formal run refuse to run unless their files equal the values here.'))
    if not write:
        return record
    for rel, out in ((DESIGN, design_text), (RUNNER, runner_text), (RECORD, json.dumps(record, indent=1, ensure_ascii=False) + '\n')):
        (root / rel).write_text(out, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == record['design']['sha256'] and sha(root / RUNNER) == record['runner_sha256'], 'Written files differ from the recorded hashes')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists and every file it pins is unchanged; the runner carries the hash of the frozen design."""
    root = Path(root)
    require((root / RECORD).is_file(), 'E4 is not frozen')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    pinned = dict(rec['files'], **{rec['design']['path']: rec['design']['sha256'], RUNNER: rec['runner_sha256'], DERIVATION: rec['derivation']['sha256']},
                  **{rel: rec[name + '_sha256'] for name, rel in rec['scripts'].items() if name != 'runner'})
    changed = [p for p, h in pinned.items() if sha(root / p) != h]
    require(not changed, 'Frozen files of E4 changed: ' + ', '.join(changed))
    require(frozen_line(rec['design']['sha256']) in (root / RUNNER).read_text(encoding='utf-8'), 'The runner does not carry the hash of the frozen design')
    return rec


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--test-batch']:
        require(len(args) == 4 and args[2] == '--log', 'Usage: --test-batch K --log FILE')
        print(json.dumps({k: v for k, v in run_batch(ROOT, int(args[1]), args[3]).items() if k != 'files'}, indent=1))
        sys.exit(0)
    require(args == ['--check'] or (args[:1] == ['--logs'] and len(args) == 1 + len(TESTS)), 'Usage: --check | --logs FILE0 FILE1 | --test-batch K --log FILE')
    check = args == ['--check']
    rec = freeze(logs=None if check else args[1:], write=not check)
    print(json.dumps({k: rec[k] for k in ('record_id', 'created_utc', 'design', 'runner_sha256', 'learning_rates', 'tests')}, indent=1))
