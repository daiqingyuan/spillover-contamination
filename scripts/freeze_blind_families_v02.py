"""Freeze the station blind test of new model families: design, adapters, runner, bundle builder, session verifier, pilot
analysis, two-stage analysis and its independent recomputation, before the learning-rate pilot and before any new family
is trained or evaluated on a formal world.

  1. protocol/blind_families_design_v02.json                status, frozen_utc
  2. scripts/run_blind_families_v02.py                      DESIGN_SHA set
  3. scripts/blind_families_analysis_v02.py                 DESIGN_SHA256 set
  4. evidence/blind_families_v02/replay_calibration_v02     replay of the pinned analysis on the four calibration families
                                                            and its independent recomputation
  5. dist/blind_families_pilot_v02.zip, its manifest, the start note and the pilot notebook, by the pinned builder
  6. protocol/blind_families_freeze_record_v02.json         the design, the scripts and every file above, by SHA-256
Design v02 supersedes design v01, which was frozen and withdrawn on 2026-12-21 before any registration; the files of v01
are not touched, and the design names them with their SHA-256.
Refuses unless the design is a draft in the layout of this script and every file it pins equals its pin: the frozen files
it uses unchanged, the margins, the inputs of the pilot, the pins of the adapter module, and the record of the CPU gates
(all gates passed, on the adapter module, model files and package lists of the design). Refuses when anything of the
study exists already: selection record, pilot result, registration records, bundles, notebooks, exports, run copies,
session records, analysis output or the replay folder. Before any file is changed, the tests of the analysis must pass on
the draft scripts. When a step after the pinning fails, the three pinned files are put back as drafts; files written by
the replay or the builder stay for inspection and are named.
Usage: python3 -I -B scripts/freeze_blind_families_v02.py
"""
from datetime import datetime, timezone
from pathlib import Path
import ast, hashlib, json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/blind_families_design_v02.json'
TEXT = 'protocol/BLIND_FAMILIES_DESIGN_v02_zh.md'
RECORD = 'protocol/blind_families_freeze_record_v02.json'
RUNNER, ANALYSIS = 'scripts/run_blind_families_v02.py', 'scripts/blind_families_analysis_v02.py'
ADAPTERS, BUILDER, RECOMPUTE = 'scripts/blind_families_adapters_v02.py', 'scripts/build_blind_families_colab_v02.py', 'scripts/blind_families_recompute_v02.py'
TEST = 'scripts/test_blind_families_analysis_v02.py'
RUNNER_LINE = "DESIGN_SHA = None                 # SHA-256 of the frozen design; set when the design is frozen\n"
ANALYSIS_LINE = "DESIGN_SHA256 = None              # SHA-256 of the frozen design; set when the design is frozen\n"
STATUS = 'frozen_before_the_pilot_and_before_any_new_family_on_a_formal_world'
OTHERS = ('scripts/verify_blind_families_session_v02.py', 'scripts/analyze_blind_families_pilot_v02.py', 'scripts/collect_blind_families_cpu_gates_v02.py',
          'scripts/build_osf_addendum_blind_families_stage1_v02.py', 'scripts/blind_families_margins_v01.py', 'scripts/freeze_blind_families_v02.py')
MARGINS = 'evidence/blind_families_v01/BLIND_MARGINS_v01.json'
CPU_GATES = 'evidence/blind_families_v02/ENGINEERING_GATES_CPU_v02.json'
REPLAY = 'evidence/blind_families_v02/replay_calibration_v02'
REPLAY_FILES = ('STAGE1_DECLARATIONS.json', 'STAGE1_SEAL.json', 'S1_COMPARISONS.csv', 'S2_COMPARISONS.csv', 'S3_COMPARISONS.csv', 'FAMILY_SPILLOVERS.csv',
                'STAGE2_RESULT.json', 'REPLAY_RESULT.json', 'RECOMPUTATION.json')
PILOT_OUTPUTS = ('dist/blind_families_pilot_v02.zip', 'dist/blind_families_pilot_bundle_manifest_v02.json', 'dist/START_HERE_BLIND_FAMILIES_PILOT_v02.txt',
                 'notebooks/100_colab_blind_families_pilot_v02.ipynb')
LATER = ('protocol/blind_families_selection_v02.json', 'protocol/blind_families_registration_record_v02.json',
         'protocol/blind_families_stage1_registration_record_v02.json', 'osf_addendum_blind_families_stage1_v02', 'evidence/blind_families_v02/PILOT_RESULT_v02.json',
         'evidence/blind_families_v02/exports', 'evidence/blind_families_v02/run_copies', 'evidence/blind_families_v02/sessions',
         'evidence/blind_families_v02/analysis', REPLAY, 'dist/blind_families_usgs_v02.zip', 'dist/blind_families_ghcn_v02.zip') + PILOT_OUTPUTS


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def call(root, script, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith('TPAMI_PILOT_')}
    return subprocess.run([sys.executable, '-I', '-B', str(root / script), *args], cwd=root, capture_output=True, text=True, env=env)


def adapter_pins(root):
    """The PINS literal of the adapter module, read from its text (the module itself needs the model packages)."""
    tree = ast.parse((root / ADAPTERS).read_text(encoding='utf-8'))
    nodes = [n.value for n in tree.body if isinstance(n, ast.Assign) and [getattr(t, 'id', None) for t in n.targets] == ['PINS']]
    require(len(nodes) == 1, 'The adapter module has no single PINS assignment')
    return eval(compile(ast.Expression(nodes[0]), ADAPTERS, 'eval'), {'__builtins__': {}, 'dict': dict})


def check_draft(root):
    d_text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(d_text)
    require(d['status'] == 'draft_not_frozen' and d['frozen_utc'] is None, 'Not a draft: ' + DESIGN)
    require(dump(d) == d_text, 'The design is not in the layout that the freeze writes')
    scripts = (RUNNER, ANALYSIS, ADAPTERS, BUILDER, RECOMPUTE, TEST) + OTHERS
    missing = [p for p in scripts + (TEXT, MARGINS, CPU_GATES) + tuple(d['frozen_files_used_unchanged']) if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    require(sorted(d['scripts'].values()) == sorted(set(scripts) - {'scripts/blind_families_margins_v01.py'}), 'The design names other scripts than the freeze pins')
    existing = [p for p in LATER + (RECORD,) if (root / p).exists()]
    require(not existing, 'The freeze precedes every output of the study: ' + ', '.join(existing))
    for rel, digest in d['frozen_files_used_unchanged'].items():
        require(sha(root / rel) == digest, rel + ' differs from its pin in the design')
    old = d['supersedes']
    require(sha(root / old['design']) == old['sha256'] and sha(root / old['freeze_record']) == old['freeze_record_sha256'], 'The files of design v01 differ from their pins in the design')
    m = d['margins']
    require(m['path'] == MARGINS and sha(root / MARGINS) == m['sha256'] and sha(root / m['script']) == m['script_sha256']
            and sha(root / m['input']['path']) == m['input']['sha256'], 'The margins, their script or their input differ from the design')
    p = d['pilot']
    for pin in (p['tau_ref_source'], p['design_of_the_first_pilot'], d['formal']['domain_run_design']):
        require(sha(root / pin['path']) == pin['sha256'], pin['path'] + ' differs from its pin in the design')
    require(sha(root / p['worlds_path'] / 'manifest.json') == p['worlds_manifest_sha256'], 'The pilot worlds differ from the design')
    require(json.loads((root / p['tau_ref_source']['path']).read_text())['tau_ref'] == p['tau_ref'], 'tau_ref differs from its source')
    require(adapter_pins(root) == d['pins'] and list(d['pins']) == d['candidates'], 'The pins of the adapter module differ from the design')
    g = json.loads((root / CPU_GATES).read_text())
    require(g['all_gates_passed'] is True and sorted(g['families']) == sorted(d['candidates']) and all(g['families'][f]['gate_passed'] for f in d['candidates']),
            'The record of the CPU gates does not show every candidate passing')
    require(g['adapters']['sha256'] == sha(root / ADAPTERS) and g['base_adapters']['sha256'] == d['frozen_files_used_unchanged']['scripts/tpami_model_adapters_v01.py'],
            'The CPU gates ran on another adapter module')
    require(g['model_files'] == d['model_files'], 'The CPU gates ran on other model files than the design names')
    for name, spec in d['environments'].items():
        have = {x for x in g['environments'][name]['packages'] if x.split('==')[0] not in ('torch', 'pip')}
        require(have == set(spec['packages']) | set(spec['no_deps']), f'The CPU gates ran in another package set than the design names: {name}')
    runner, analysis = (root / RUNNER).read_text(encoding='utf-8'), (root / ANALYSIS).read_text(encoding='utf-8')
    require(runner.count(RUNNER_LINE) == 1 and analysis.count(ANALYSIS_LINE) == 1, 'No line to pin in the runner or the analysis')
    require(f"MARGINS_SHA256 = '{m['sha256']}'" in analysis, 'The analysis pins other margins than the design')
    return d, d_text, runner, analysis, scripts, g


def freeze(root=ROOT, now=None):
    root = Path(root)
    d, d_text, runner, analysis, scripts, gates = check_draft(root)
    with tempfile.TemporaryDirectory() as tmp:        # the tests of the analysis must pass before any file is changed
        t = call(root, TEST, str(Path(tmp) / 'tests'))
        require(t.returncode == 0 and t.stdout.strip().endswith('all tests passed'), 'The tests of the analysis do not pass; nothing was changed: ' + (t.stdout + t.stderr)[-800:])
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    drafts = ((DESIGN, d_text), (RUNNER, runner), (ANALYSIS, analysis))
    pinned = ((DESIGN, design_text),
              (RUNNER, runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")),
              (ANALYSIS, analysis.replace(ANALYSIS_LINE, f"DESIGN_SHA256 = '{design_sha}'   # frozen design ({RECORD})\n")))
    try:
        for rel, new in pinned:
            (root / rel).write_text(new, encoding='utf-8', newline='\n')
        return finish(root, d, design_sha, utc, scripts, gates)
    except BaseException:
        for rel, old in drafts:               # any failure after the first write: the three pinned files are drafts again
            (root / rel).write_text(old, encoding='utf-8', newline='\n')
        left = [p for p in (REPLAY, RECORD) + PILOT_OUTPUTS if (root / p).exists()]
        print('The freeze stopped; the drafts were put back; written and left for inspection: ' + ', '.join(left), file=sys.stderr)
        raise


def finish(root, d, design_sha, utc, scripts, gates):
    """Everything after the pinning: replay and recomputation, pilot bundle, checks, freeze record."""
    def step(result, what):
        require(result.returncode == 0, f'{what} stopped: ' + (result.stdout + result.stderr)[-1200:])
        return result
    step(call(root, ANALYSIS, 'replay', '--out', str(root / REPLAY)), 'The replay of the analysis')
    step(call(root, RECOMPUTE, '--replay', str(root / REPLAY)), 'The independent recomputation of the replay')
    built = json.loads(step(call(root, BUILDER, 'pilot'), 'The builder of the pilot bundle').stdout)['pilot']
    replay = json.loads((root / REPLAY / 'REPLAY_RESULT.json').read_text())
    recomputed = json.loads((root / REPLAY / 'RECOMPUTATION.json').read_text())
    summary = json.loads((root / REPLAY / 'STAGE2_RESULT.json').read_text())['summary']
    manifest = json.loads((root / PILOT_OUTPUTS[1]).read_text())
    require(replay['status'] == 'agrees with the frozen comparison tables' and recomputed['status'] == 'agrees with the analysis', 'The replay or its recomputation does not agree')
    require(manifest['design_sha256'] == design_sha and manifest['status'] == 'for_runs' and manifest['zip_sha256'] == sha(root / PILOT_OUTPUTS[0]) == built['zip_sha256'],
            'The pilot bundle is not built from the frozen design')
    stated = d['known_replay_of_the_calibration_families']
    desc = summary['descriptive']
    seen = dict(values_compared=replay['values_compared'],
                **{s: {rule: {k: summary[s][rule][k] for k in ('declared', 'opposite', 'covered', 'clearly_correct')} for rule in ('plain', 'margin')} for s in ('S1', 'S2')},
                equal_number_opposite={s: {scope: dict(number=e['range_margin']['number'], range_margin=e['range_margin']['opposite'], largest_tolerances=e['largest_tolerances']['opposite'])
                                           for scope, e in desc[s]['equal_number'].items()} for s in ('S1', 'S2')},
                pairs_with_an_opposite_declaration_of_the_plain_interval={s: dict(pairs=desc[s]['pairs'], with_one=desc[s]['pairs_with_an_opposite_declaration']['plain']) for s in ('S1', 'S2')},
                given_up_by_the_margin={s: {k: desc[s]['given_up_by_the_margin']['pooled'][k] for k in ('number', 'opposite', 'clearly_correct')} for s in ('S1', 'S2')})
    require(all(e['largest_tolerances']['number'] == e['range_margin']['number'] for s in ('S1', 'S2') for e in desc[s]['equal_number'].values()), 'An equal-number list has another size than the declarations of the margin')
    require(seen == {k: v for k, v in stated.items() if k != 'note'}, 'The replay differs from the counts that the design states: ' + json.dumps(seen))
    files = {p: sha(root / p) for p in scripts + (TEXT, MARGINS, CPU_GATES) + PILOT_OUTPUTS + tuple(f'{REPLAY}/{n}' for n in REPLAY_FILES)}
    counts = {s: {rule: {k: summary[s][rule][k] for k in ('declared', 'covered', 'opposite', 'clear_reversals')} for rule in ('plain', 'margin')} for s in ('S1', 'S2')}
    record = dict(record_id='blind_families_freeze_record_v02', created_utc=utc, status=STATUS, design=dict(path=DESIGN, sha256=design_sha),
                  runner=dict(path=RUNNER, sha256=files[RUNNER]), analysis=dict(path=ANALYSIS, sha256=files[ANALYSIS]), files=files,
                  frozen_files_used_unchanged=d['frozen_files_used_unchanged'], margins=d['margins'], candidates=d['candidates'], pins=d['pins'],
                  cpu_gates=dict(path=CPU_GATES, sha256=files[CPU_GATES], created_utc=gates['created_utc'],
                                 passed={f: gates['families'][f]['gate_passed'] for f in d['candidates']}),
                  replay=dict(folder=REPLAY, values_compared=replay['values_compared'], largest_absolute_difference=replay['largest_absolute_difference'],
                              recomputation_values_and_flags=recomputed['values_and_flags_compared'], recomputation_summary_values=recomputed['summary_values_compared'],
                              recomputation_largest_absolute_difference=recomputed['largest_absolute_difference'],
                              exact_ties=recomputed['exact_ties']['number'], counts_of_the_calibration_families=counts, in_sample_counts=seen,
                              note='in-sample: these families set the margins; the counts are no evidence for the margins'),
                  pilot_bundle=dict(zip=PILOT_OUTPUTS[0], sha256=built['zip_sha256'], bytes=built['zip_bytes'], files=built['files'], notebook=PILOT_OUTPUTS[3],
                                    sessions=manifest['sessions']),
                  tests=dict(command='python3 -I -B ' + TEST + ' SCRATCH', summary='all tests passed'),
                  supersedes=d['supersedes'],
                  state_at_freeze=dict(pilot='not run', selection_record='none', formal_sessions='none: no new family was trained or evaluated on a formal world',
                                       formal_bundles='not built: they are built after the pilot analysis wrote the selection record', analysis_output='none'),
                  note=('Frozen before the learning-rate pilot. The runner refuses real jobs unless the design equals DESIGN_SHA; the bundle builder, the session verifier and the '
                        'pilot analysis read that constant from the runner; the analysis refuses its formal stages unless the design file and the selection record name the '
                        'same design. The session verifier, the pilot analysis, the builder of the formal bundles and the formal stages of the analysis require the scripts '
                        'to equal this record. The formal bundles and their notebooks are built by the pinned builder from the selection record and the pinned worlds. '
                        'Stage 2 of the analysis requires the record of the registration of the sealed stage-1 file.'))
    (root / RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == files[RUNNER] and sha(root / ANALYSIS) == files[ANALYSIS], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    out = freeze()
    print(json.dumps({k: out[k] for k in ('record_id', 'created_utc', 'design', 'replay', 'pilot_bundle', 'tests')}, indent=1))
