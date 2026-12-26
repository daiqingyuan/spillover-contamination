"""Freeze the formal run of the language-model module: its three designs and its scripts, before any article of the
formal window is requested.

  1. protocol/llm_module_formal_acquisition_design_v01.json   status, frozen_utc
  2. protocol/llm_module_formal_worlds_design_v01.json        SHA-256 of 1, status, frozen_utc
  3. protocol/llm_module_formal_design_v01.json               SHA-256 of 1 and 2, status, frozen_utc
  4. scripts/llm_module_formal_inputs_v01.py                  ACQ_DESIGN_SHA and WORLDS_DESIGN_SHA set
  5. scripts/run_llm_module_formal_v01.py                     DESIGN_SHA set
  6. protocol/llm_module_formal_freeze_record_v01.json        the designs, the scripts and the files below
Refuses unless the three designs are drafts written in the layout of this script, every file that a design pins equals
its pin, G1 of the pilot passed under the pinned pilot design, the learning rates of the formal design are the selected
ones, the families are those of the pilot design, and the criteria module is the one named by the formal design. Refuses
when anything of the formal run exists already: acquisition, worlds, pins, session bundles, evidence. Everything is
checked first; the files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_formal_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
ACQ_DESIGN = 'protocol/llm_module_formal_acquisition_design_v01.json'
WORLDS_DESIGN = 'protocol/llm_module_formal_worlds_design_v01.json'
DESIGN = 'protocol/llm_module_formal_design_v01.json'
RECORD = 'protocol/llm_module_formal_freeze_record_v01.json'
INPUTS, RUNNER = 'scripts/llm_module_formal_inputs_v01.py', 'scripts/run_llm_module_formal_v01.py'
INPUT_LINES = ("ACQ_DESIGN_SHA = None         # written when the formal designs are frozen\n", "WORLDS_DESIGN_SHA = None      # written when the formal designs are frozen\n")
RUNNER_LINE = "DESIGN_SHA = None      # written when the formal design is frozen\n"
STATUS = 'frozen_before_formal_acquisition'
NAMED = dict(verifier='scripts/verify_llm_module_formal_session_v01.py', analysis='scripts/analyze_llm_module_formal_v01.py',          # read by the scripts as <name>_sha256
             comparison='scripts/compare_llm_module_formal_predictions_v01.py', criteria='scripts/gradpred_domain_criteria_v01.py', scorer='scripts/score_tpami_wiki_v01.py',
             main_analysis='scripts/analyze_tpami_main_wiki_v01.py', emulation='scripts/llm_module_emulation_v01.py', pilot_runner='scripts/run_llm_module_pilot_v01.py',
             builder='scripts/build_llm_module_formal_colab_v01.py', repack='scripts/repack_llm_module_formal_mirror_v01.py')
OTHERS = ('scripts/acquire_llm_module_pilot_v01.py', 'scripts/llm_module_text_v01.py', 'scripts/compute_llm_module_similarity_v01.py', 'scripts/prepare_llm_module_worlds_v01.py',
          'scripts/tpami_policies_v01.py', 'scripts/verify_llm_module_pilot_session_v01.py', 'scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
          'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py', 'protocol/tpami_analysis_plan_v01.json',
          'scripts/freeze_llm_module_formal_v01.py', 'scripts/test_freeze_llm_module_formal_v01.py', 'scripts/test_llm_module_emulation_v01.py', 'scripts/test_llm_module_formal_inputs_v01.py',
          'scripts/test_run_llm_module_formal_v01.py', 'scripts/test_verify_llm_module_formal_session_v01.py', 'scripts/test_analyze_llm_module_formal_v01.py',
          'scripts/test_analyze_llm_module_formal_sessions_v01.py', 'scripts/test_compare_llm_module_formal_predictions_v01.py', 'scripts/test_build_llm_module_formal_colab_v01.py',
          'scripts/test_repack_llm_module_formal_mirror_v01.py', 'scripts/test_prepare_llm_module_worlds_v01.py')
LATER = ('data/llm_module_v01/formal', 'protocol/llm_module_formal_acquisition_pin_v01.json', 'protocol/llm_module_formal_worlds_pin_v01.json', 'evidence/llm_module_v01/formal',
         'dist/pretraining_exposure_llm_formal_emulation_v01.zip', 'dist/llm_formal_emulation_bundle_manifest_v01.json',
         'dist/pretraining_exposure_llm_formal_training_v01.zip', 'dist/llm_formal_training_bundle_manifest_v01.json')
REHEARSAL = ('dist/llm_formal_rehearsal_bundle_manifest_v01.json', 'evidence/llm_module_v01/formal_rehearsal/summary_v01.json')          # recorded when present; not evidence


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def read_draft(root, rel):
    text = (root / rel).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft_not_frozen' and d['frozen_utc'] is None, 'Not a draft: ' + rel)
    require(dump(d) == text, 'The file is not in the layout that the freeze writes: ' + rel)
    base = d['base']
    for key in [k for k in base if k + '_sha256' in base and base[k + '_sha256'] is not None]:
        require((root / base[key]).is_file() and sha(root / base[key]) == base[key + '_sha256'], f'{base[key]} differs from its pin in {rel}')
    return d


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (ACQ_DESIGN, WORLDS_DESIGN, DESIGN, INPUTS, RUNNER) + tuple(NAMED.values()) + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the acquisition, the worlds, the bundles and every result of the formal run: ' + ', '.join(existing))
    acq, worlds, d = (read_draft(root, rel) for rel in (ACQ_DESIGN, WORLDS_DESIGN, DESIGN))
    b = d['base']
    require(b['acquisition_design'] == ACQ_DESIGN and b['worlds_design'] == WORLDS_DESIGN and b['acquisition_design_sha256'] is None and b['worlds_design_sha256'] is None
            and worlds['acquisition']['design'] == ACQ_DESIGN and worlds['acquisition']['design_sha256'] is None and d['worlds']['design'] == WORLDS_DESIGN,
            'The designs do not name one another as this script expects')
    require(acq['master_seed'] == d['master_seed'] and set(acq['families']) == set(worlds['families']) == set(d['families']), 'The three designs differ in master seed or families')
    pilot = json.loads((root / b['pilot_design']).read_text())
    for f, v in d['families'].items():
        require({k: v[k] for k in ('repo', 'revision', 'weights', 'files')} == {k: pilot['families'][f][k] for k in ('repo', 'revision', 'weights', 'files')}, 'A family differs from the pilot design: ' + f)
    g1, selection = json.loads((root / b['g1_result']).read_text()), json.loads((root / b['learning_rate_selection']).read_text())
    require(g1['g1_passed'] is True and g1['design_sha256'] == b['pilot_design_sha256'], 'G1 of the pilot did not pass under the pinned pilot design')
    require(all(selection['families'][f]['selected_lr'] == v['learning_rate'] for f, v in d['families'].items()), 'A learning rate of the design is not the selected one')
    require(sha(root / NAMED['criteria']) == d['prediction_comparison']['criteria_sha256'] and NAMED['criteria'] in d['prediction_comparison']['criteria']
            and all(sha(root / q) == h for q, h in d['analysis']['base_sha256'].items()), 'The criteria module or a base file of the analysis differs from the formal design')
    for key in ('emulation', 'prediction_comparison', 'analysis', 'reading_rules'):
        require(isinstance(d.get(key), dict) and d[key], 'The formal design has no section ' + key)
    inputs, runner = (root / INPUTS).read_text(encoding='utf-8'), (root / RUNNER).read_text(encoding='utf-8')
    require(all(inputs.count(line) == 1 for line in INPUT_LINES) and runner.count(RUNNER_LINE) == 1, 'No line to pin in the inputs script or the runner')
    utc = now or datetime.now(timezone.utc).isoformat()
    acq.update(status=STATUS, frozen_utc=utc)
    acq_text = dump(acq)
    worlds['acquisition']['design_sha256'] = text_sha(acq_text)
    worlds.update(status=STATUS, frozen_utc=utc)
    worlds_text = dump(worlds)
    b.update(acquisition_design_sha256=text_sha(acq_text), worlds_design_sha256=text_sha(worlds_text), note='the SHA-256 of the scripts of the formal run are in ' + RECORD)
    d.pop('draft_note', None)
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    inputs_text = (inputs.replace(INPUT_LINES[0], f"ACQ_DESIGN_SHA = '{text_sha(acq_text)}'         # frozen formal acquisition design ({RECORD})\n")
                   .replace(INPUT_LINES[1], f"WORLDS_DESIGN_SHA = '{text_sha(worlds_text)}'      # frozen formal worlds design ({RECORD})\n"))
    runner_text = runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{text_sha(design_text)}'      # frozen formal design ({RECORD})\n")
    record = dict(record_id='llm_module_formal_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=text_sha(design_text)),
                  acquisition_design=dict(path=ACQ_DESIGN, sha256=text_sha(acq_text)), worlds_design=dict(path=WORLDS_DESIGN, sha256=text_sha(worlds_text)),
                  runner_sha256=text_sha(runner_text), inputs_sha256=text_sha(inputs_text), **{name + '_sha256': sha(root / rel) for name, rel in NAMED.items()},
                  scripts=dict(runner=RUNNER, inputs=INPUTS, **NAMED), base=d['base'], learning_rates={f: v['learning_rate'] for f, v in d['families'].items()},
                  files={p: sha(root / p) for p in OTHERS},
                  state_at_freeze=dict(formal_acquisition='not started: no page of the formal window was requested', formal_worlds='not built', sessions='none',
                                       rehearsal={p: sha(root / p) for p in REHEARSAL if (root / p).is_file()}),
                  note=('Frozen before any article of the formal window is requested. The inputs script refuses to acquire or to build worlds unless the two input designs equal '
                        'ACQ_DESIGN_SHA and WORLDS_DESIGN_SHA; the runner refuses real jobs unless the formal design equals DESIGN_SHA and the pilot runner, the emulation module and '
                        'the worlds are the pinned ones; the verifier, the analysis and the comparison refuse to run unless their files equal the values here.'))
    for rel, text in ((ACQ_DESIGN, acq_text), (WORLDS_DESIGN, worlds_text), (DESIGN, design_text), (INPUTS, inputs_text), (RUNNER, runner_text), (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == record['design']['sha256'] and sha(root / RUNNER) == record['runner_sha256'] and sha(root / INPUTS) == record['inputs_sha256']
            and sha(root / ACQ_DESIGN) == record['acquisition_design']['sha256'] and sha(root / WORLDS_DESIGN) == record['worlds_design']['sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
