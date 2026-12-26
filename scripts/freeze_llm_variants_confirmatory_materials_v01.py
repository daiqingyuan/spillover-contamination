"""Materials of the confirmatory experiment of the language-model variants study (E9): file and freeze.

The materials are the 256 templates of the second module, the rules of the worlds of the experiment and the source and
rules of the descriptive repeat on GSM-Symbolic. They are frozen before any world is built; the design of the experiment
(runner, sessions, readings) is frozen separately afterwards and pins the built worlds.

  draft    writes protocol/llm_variants_confirmatory_materials_v01.json as a draft (status draft_not_frozen) for the present
           files; needs the tokenizers of the families (HF_HOME) to count the usable GSM-Symbolic templates
  check    every check of the freeze except the tests and the comparison; nothing is written
  freeze   1. the tests of the template module pass (pytest, temporary folder outside the project)
           2. the comparison of the templates with GSM8K, the first module and one another is written as a record
              (evidence/llm_variants_v01/confirmatory/templates_comparison_v02.json) and every template passes
           3. the materials file: status frozen_before_the_worlds_are_built, frozen_utc
           4. MATERIALS_SHA in the builder of the worlds = SHA-256 of the frozen materials file
           5. protocol/llm_variants_confirmatory_materials_freeze_record_v01.json: the files and their SHA-256
Before anything is written: the materials file is the draft that this script writes for the present files; the builder
carries the placeholder line; the files of the calculation without training that the builders call are those of its freeze
record; and no world, pin or comparison record of the confirmatory experiment exists yet.
  verify   after the freeze: every file of the freeze record is unchanged
Usage (project root): HF_HOME=... python3 scripts/freeze_llm_variants_confirmatory_materials_v01.py draft | check | freeze | verify
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
MATERIALS = 'protocol/llm_variants_confirmatory_materials_v01.json'
RECORD = 'protocol/llm_variants_confirmatory_materials_freeze_record_v01.json'
COMPARISON = 'evidence/llm_variants_v01/confirmatory/templates_comparison_v02.json'
PRECHECK_DESIGN = 'protocol/llm_variants_precheck_design_v01.json'
PRECHECK_RECORD = 'protocol/llm_variants_precheck_freeze_record_v01.json'
PILOT_RECORD = 'protocol/llm_variants_pilot_freeze_record_v01.json'
BUILDER = 'scripts/prepare_llm_variants_confirmatory_worlds_v01.py'
SYMBOLIC_BUILDER = 'scripts/prepare_llm_variants_symbolic_worlds_v01.py'
TEMPLATES, FIRST_MODULE = 'scripts/llm_variants_templates_v02.py', 'scripts/llm_variants_templates_v01.py'
CHECK, REVIEW = 'scripts/check_llm_variants_templates_v02.py', 'protocol/LLM_VARIANTS_TEMPLATES_REVIEW_v04.md'
ACQUIRE, SOURCE = 'scripts/acquire_llm_variants_gsm_symbolic_v01.py', 'data/llm_variants_v01/gsm_symbolic'
GSM8K = 'data/llm_variants_v01/gsm8k'
TESTS = ('scripts/test_llm_variants_templates_v02.py',)
PLACEHOLDER = "MATERIALS_SHA = None                                  # set at the freeze of the materials\n"
STATUS = 'frozen_before_the_worlds_are_built'
BASE = ('scripts/prepare_llm_variants_worlds_v01.py', 'scripts/prepare_llm_module_worlds_v01.py', 'scripts/tpami_policies_v01.py', FIRST_MODULE,
        'scripts/check_llm_variants_templates_v01.py', GSM8K + '/train.jsonl', GSM8K + '/test.jsonl')          # in the freeze record of the calculation without training
PILOT_BASE = ('scripts/llm_variants_answers_v01.py',)                                                           # in the freeze record of the pilot
OWN = (TEMPLATES, CHECK, REVIEW, ACQUIRE, SYMBOLIC_BUILDER, SOURCE + '/acquisition_record_v01.json', SOURCE + '/main/test.jsonl',
       SOURCE + '/LICENSE-CC-BY-NC-ND-4.0.md', SOURCE + '/README.md', 'scripts/freeze_llm_variants_confirmatory_materials_v01.py') + TESTS
LATER = ('data/llm_variants_v01/confirmatory', 'protocol/llm_variants_confirmatory_worlds_pin_v01.json', 'protocol/llm_variants_symbolic_worlds_pin_v01.json', COMPARISON, RECORD)


def require(ok, msg):
    if not ok:
        raise SystemExit(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def frozen_line(materials_sha):
    return f"MATERIALS_SHA = '{materials_sha}'      # frozen materials (protocol/llm_variants_confirmatory_materials_freeze_record_v01.json)\n"


def materials_draft(root=ROOT):
    import llm_variants_templates_v01 as T1
    import llm_variants_templates_v02 as T2
    import prepare_llm_variants_confirmatory_worlds_v01 as C1
    import prepare_llm_variants_symbolic_worlds_v01 as S1
    import prepare_llm_variants_worlds_v01 as B1
    root = Path(root)
    base = B1.design()
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in base['families'].items()}
    templates, source_sha = S1.load()
    good, left = S1.usable(templates, tokenizers)
    acquisition = json.loads((root / SOURCE / 'acquisition_record_v01.json').read_text())
    return dict(
        materials_id='llm_variants_confirmatory_materials_v01', status='draft_not_frozen', frozen_utc=None, created_date_perth='2026-11-28',
        role=('materials of the confirmatory experiment of the language-model variants study (E9): the templates, the rules of the worlds and the source of the descriptive repeat; '
              'frozen before any world is built; the design of the experiment is frozen separately and pins the built worlds'),
        base=dict(precheck_design=PRECHECK_DESIGN, precheck_design_sha256=sha(root / PRECHECK_DESIGN), master_seed=int(base['master_seed']),
                  families={f: base['families'][f]['revision'] for f in base['families']},
                  world_builder='scripts/prepare_llm_variants_worlds_v01.py: build_world, fragment and template_item, unchanged',
                  files={p: sha(root / p) for p in BASE + PILOT_BASE}),
        templates=dict(script=TEMPLATES, sha256=T2.source_sha256(), count=len(T2.TEMPLATES), numbers=[T2.FIRST, T2.FIRST + T2.COUNT - 1], wordings=1,
                       master_seed_string=T2.MASTER_SEED_STRING, written='2026-11-28', tests=list(TESTS), review_list=REVIEW,
                       review='2026-11-28: every template read; 51 templates revised (meaning or numbers 21, a number outside the solution removed 7, conditions 5, wording 17, one range)',
                       rules='one wording; every integer slot occurs in the question and enters the solution; every slot has at least three values and a minimum of 2; instances as in the first module',
                       comparison=dict(script=CHECK, record=COMPARISON, max_share=0.25, max_run=8,
                                       against='every GSM8K problem, both wordings of the 100 templates of the first module, and every other template of this module')),
        first_module=dict(script=FIRST_MODULE, sha256=T1.source_sha256(), use='background and reserve fragments only: instances 2 to 5, wording 1; instances 0 and 1, the units of the pilot, are in no world'),
        worlds=dict(folder=C1.FOLDER, pin=C1.PIN, builder=BUILDER, cells=list(C1.CELLS), indices=list(C1.INDICES),
                    keys=[f'{c}_{w + 1:02d}' for c in C1.CELLS for w in C1.INDICES], stream_units=C1.STREAM_UNITS, stream_other=C1.STREAM_OTHER,
                    target_tokens_max_a=C1.TARGET_MAX_A, max_chars=B1.MAX_CHARS, max_tokens=B1.MAX_TOKENS,
                    rules=('units: the 256 templates permuted with [master, 40], world w takes positions 32(w-10) to 32(w-10)+31, instances 0 and 1 are a sibling pair; other templates: '
                           'the 100 templates of the first module permuted with [master, 41, w], the first 64 in ascending order, reserve from instance 5 and background from instances '
                           '2 to 4; strata, masks, schedule and training seed of the world index as in the calculation without training; the same index gives the same units in cells a and b')),
        symbolic=dict(source=dict(repo=acquisition['repo'], revision=acquisition['revision'], file=S1.SOURCE_FILE, bytes=acquisition['files'][S1.SOURCE_FILE]['bytes'], sha256=source_sha,
                                  license='CC BY-NC-ND 4.0', acquisition_script=ACQUIRE, acquisition_record=SOURCE + '/acquisition_record_v01.json',
                                  note=('every row carries a text saying that the data should not appear in training corpora: the models trained on these worlds serve the '
                                        'measurement only and are not released; the texts and the worlds are not distributed with the code or the data archives')),
                      folder=S1.FOLDER, pin=S1.PIN, builder=SYMBOLIC_BUILDER, cells=list(S1.CELLS), indices=list(S1.INDICES),
                      keys=[f'{c}_{w + 1:02d}' for c in S1.CELLS for w in S1.INDICES], stream_units=S1.STREAM_UNITS, key_offset=S1.KEY_OFFSET, instances=S1.INSTANCES,
                      templates=len(templates), usable_templates=len(good), left_out={k: len(v) for k, v in sorted(left.items())},
                      usable_rule=('the integers after #### of instances 0 and 1 differ; the target of cell a of instances 0 and 1 has at most 160 tokens under every tokenizer; '
                                   'the fragments of cell a of instances 0 to 5 have at most 1,200 characters and 256 tokens under every tokenizer'),
                      rules=('units: the usable templates in ascending order of original_id permuted with [master, 42], world w takes positions 32(w-20) to 32(w-20)+31; other templates '
                             'as in the worlds of the experiment; two worlds, because 81 usable templates do not give the 96 units of three worlds'),
                      result_tokens='none: the solutions of GSM-Symbolic carry no annotation of the calculations'))


def base_pins(root):
    """The SHA-256 that the earlier freeze records hold for the files that the builders call."""
    pre, pilot = json.loads((root / PRECHECK_RECORD).read_text()), json.loads((root / PILOT_RECORD).read_text())
    found = {}
    for p in BASE:
        require(p in pre['files'], 'Not in the freeze record of the calculation without training: ' + p)
        found[p] = pre['files'][p]
    for p in PILOT_BASE:
        require(p in pilot['files'] or pilot['base'].get('answers') == p, 'Not in the freeze record of the pilot: ' + p)
        found[p] = pilot['files'].get(p) or pilot['base']['answers_sha256']
    return found


def checks(root=ROOT):
    root = Path(root)
    require(all(not (root / p).exists() for p in LATER), 'Something of the confirmatory experiment exists already: ' + ', '.join(p for p in LATER if (root / p).exists()))
    builder = (root / BUILDER).read_text(encoding='utf-8')
    require(builder.count(PLACEHOLDER) == 1, 'The builder does not carry the placeholder line')
    pins = base_pins(root)
    require(all(sha(root / p) == h for p, h in pins.items()), 'A file of an earlier freeze changed: ' + ', '.join(p for p, h in pins.items() if sha(root / p) != h))
    require((root / MATERIALS).exists(), 'No materials file; write the draft first')
    m = json.loads((root / MATERIALS).read_text())
    require(m['status'] == 'draft_not_frozen' and m == materials_draft(root), 'The materials file is not the draft for the present files')
    require(m['symbolic']['usable_templates'] >= 64 and m['templates']['count'] == 256, 'Unexpected numbers of templates')
    return m, builder, sorted(set(OWN) | set(pins))


def run_tests(root=ROOT):
    base = tempfile.mkdtemp(prefix='e9_confirmatory_materials_tests_')
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={base}/t', *TESTS], cwd=root,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    require(p.returncode == 0 and ' passed' in tail and 'failed' not in tail and 'error' not in tail, 'A test failed:\n' + p.stdout[-3000:])
    return dict(command='python3 -m pytest -q -p no:cacheprovider --basetemp=<temporary folder> ' + ' '.join(TESTS), summary=tail, started_utc=started,
                finished_utc=datetime.now(timezone.utc).isoformat())


def freeze(root=ROOT, write=True):
    import check_llm_variants_templates_v02 as CK
    root = Path(root)
    m, builder, files = checks(root)
    before = {p: sha(root / p) for p in files + [BUILDER, MATERIALS]}
    if not write:
        return dict(checked=len(files), materials_sha256_as_draft=before[MATERIALS])
    tests = run_tests(root)
    comparison = CK.compare(root / GSM8K)
    require(comparison['all_passed'] and comparison['templates'] == 256 and comparison['templates_sha256'] == m['templates']['sha256'], 'A template does not pass the comparison')
    require(before == {p: sha(root / p) for p in before}, 'A file changed while the tests and the comparison ran')
    utc = datetime.now(timezone.utc).isoformat()
    comparison_text = dump(comparison)
    m.update(status=STATUS, frozen_utc=utc)
    materials_text = dump(m)
    materials_sha = text_sha(materials_text)
    frozen = builder.replace(PLACEHOLDER, frozen_line(materials_sha))
    hashes = dict({p: before[p] for p in files}, **{BUILDER: text_sha(frozen), COMPARISON: text_sha(comparison_text)})
    record = dict(record_id='llm_variants_confirmatory_materials_freeze_record_v01', created_utc=utc, materials=dict(path=MATERIALS, sha256=materials_sha),
                  files=dict(sorted(hashes.items())),
                  comparison={k: comparison[k] for k in ('gsm8k_questions', 'templates', 'largest_share_with_gsm8k', 'longest_run_with_gsm8k', 'largest_share_with_another_template',
                                                         'longest_run_with_another_template', 'all_passed')},
                  templates=dict(sha256=m['templates']['sha256'], count=m['templates']['count']), symbolic=dict(usable_templates=m['symbolic']['usable_templates'], left_out=m['symbolic']['left_out']),
                  tests=tests, state_at_freeze=dict(worlds='none', pins='none', design_of_the_experiment='not frozen', sessions='none', registration='none'),
                  note=('Frozen before any world of the confirmatory experiment is built. The builders refuse a build outside the test mode unless the materials file equals '
                        'MATERIALS_SHA and the templates are those of the materials file.'))
    (root / COMPARISON).parent.mkdir(parents=True, exist_ok=True)
    for rel, out in ((COMPARISON, comparison_text), (MATERIALS, materials_text), (BUILDER, frozen), (RECORD, dump(record))):
        (root / rel).write_text(out, encoding='utf-8', newline='\n')
    require(sha(root / MATERIALS) == materials_sha and sha(root / BUILDER) == hashes[BUILDER], 'Written files differ from the recorded hashes')
    return record


def verify_frozen(root=ROOT):
    root = Path(root)
    record = json.loads((root / RECORD).read_text())
    changed = [p for p, h in record['files'].items() if not (root / p).exists() or sha(root / p) != h]
    if sha(root / MATERIALS) != record['materials']['sha256']:
        changed.append(MATERIALS)
    return dict(files=len(record['files']) + 1, changed=changed, unchanged=not changed)


def main(argv=None):
    cmd = (argv or sys.argv[1:] or [''])[0]
    require(cmd in ('draft', 'check', 'freeze', 'verify'), 'Usage: draft | check | freeze | verify')
    if cmd == 'draft':
        require(not (ROOT / RECORD).exists(), 'The materials are frozen already')
        (ROOT / MATERIALS).write_text(dump(materials_draft()), encoding='utf-8', newline='\n')
        print(json.dumps(dict(written=MATERIALS, sha256=sha(ROOT / MATERIALS))))
    elif cmd == 'check':
        print(json.dumps(freeze(write=False), indent=1))
    elif cmd == 'freeze':
        r = freeze()
        print(json.dumps(dict(materials=r['materials'], files=len(r['files']), tests=r['tests']['summary'], comparison=r['comparison']), indent=1))
    else:
        out = verify_frozen()
        print(json.dumps(out, indent=1))
        require(out['unchanged'], 'A frozen file changed')


if __name__ == '__main__':
    main()
