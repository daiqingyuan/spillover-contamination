"""Freeze the design of the pilot of the language-model module, before any pilot training.

  1. protocol/llm_module_pilot_design_v01.json: status frozen_before_pilot_training, frozen_utc, input_pins (the SHA-256 of
     the worlds manifest)
  2. scripts/run_llm_module_pilot_v01.py: DESIGN_SHA set
  3. protocol/llm_module_pilot_freeze_record_v01.json: design, runner, verifier, analysis script, scorer, worlds manifest
     and the other files below
Refuses unless the worlds design is frozen and the pilot worlds are the built worlds of that design with unchanged files,
and refuses when a pilot bundle, run copy, verification record or analysis result exists. Everything is checked first;
the files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_pilot_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/llm_module_pilot_design_v01.json'
RUNNER = 'scripts/run_llm_module_pilot_v01.py'
VERIFIER = 'scripts/verify_llm_module_pilot_session_v01.py'
ANALYSIS = 'scripts/analyze_llm_module_pilot_v01.py'
SCORER = 'scripts/score_tpami_wiki_v01.py'
RECORD = 'protocol/llm_module_pilot_freeze_record_v01.json'
WORLDS_RECORD = 'protocol/llm_module_pilot_worlds_freeze_record_v01.json'
OTHERS = ('scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/build_scientific_colab_bundle_v01.py',
          'scripts/build_controlled_colab_bundle_v02.py', 'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py',
          'scripts/test_run_llm_module_pilot_v01.py', 'scripts/test_build_llm_module_pilot_colab_v01.py', 'scripts/test_verify_analyze_llm_module_pilot_v01.py',
          'scripts/freeze_llm_module_pilot_v01.py', 'scripts/test_freeze_llm_module_pilot_v01.py',
          'protocol/llm_module_pilot_worlds_design_v01.json', WORLDS_RECORD, 'protocol/llm_module_pilot_acquisition_design_v01.json',
          'protocol/llm_module_pilot_acquisition_freeze_record_v01.json')
RUNNER_LINE = "DESIGN_SHA = None      # written when the pilot design is frozen\n"
LATER = ('dist/pretraining_exposure_llm_pilot_v01.zip', 'dist/llm_pilot_bundle_manifest_v01.json', 'evidence/llm_module_v01/pilot')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worlds_state(root, design):
    """The pilot worlds are the built worlds of the frozen worlds design; returns the SHA-256 of their manifest."""
    rec = json.loads((root / WORLDS_RECORD).read_text())
    wd = root / design['worlds']['design']
    require(rec['design']['path'] == design['worlds']['design'] and rec['design']['sha256'] == sha(wd), 'The worlds design is not the frozen one')
    folder = root / design['worlds']['folder']
    require((folder / 'manifest.json').is_file(), 'The pilot worlds are not built: ' + design['worlds']['folder'])
    man = json.loads((folder / 'manifest.json').read_text())
    require(man['status'] == 'built' and man['mode'] == 'pilot' and man['design_frozen'] and man['design_sha256'] == rec['design']['sha256']
            and man['acquisition']['manifest_sha256'] == rec['acquisition']['manifest_sha256'] and man['master_seed'] == design['master_seed']
            and man['families'] == {f: v['revision'] for f, v in design['families'].items()}, 'The worlds are not the pilot worlds of the frozen worlds design')
    for rel, digest in man['files'].items():
        require(sha(folder / rel) == digest, 'A world file differs from the worlds manifest: ' + rel)
    return sha(folder / 'manifest.json'), int(man['worlds'])


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, RUNNER, VERIFIER, ANALYSIS, SCORER) + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the pilot bundle and every pilot result: ' + ', '.join(existing))
    design = json.loads((root / DESIGN).read_text())
    require(design['status'] == 'draft_not_frozen', 'The pilot design is not a draft')
    manifest_sha, n_worlds = worlds_state(root, design)
    runner = (root / RUNNER).read_text()
    require(runner.count(RUNNER_LINE) == 1, 'No line to pin in the runner')
    utc = now or datetime.now(timezone.utc).isoformat()
    design.update(status='frozen_before_pilot_training', frozen_utc=utc, input_pins=dict(worlds_manifest_sha256=manifest_sha))
    design_text = json.dumps(design, indent=1, ensure_ascii=False) + '\n'
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    runner_text = runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{design_sha}'      # frozen pilot design ({RECORD})\n")
    record = dict(record_id='llm_module_pilot_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  runner_sha256=hashlib.sha256(runner_text.encode()).hexdigest(), verifier_sha256=sha(root / VERIFIER), analysis_sha256=sha(root / ANALYSIS),
                  scorer_sha256=sha(root / SCORER), worlds=dict(manifest_sha256=manifest_sha, worlds=n_worlds), files={p: sha(root / p) for p in OTHERS},
                  note=('Frozen after the pilot worlds were built and after the rehearsal of the gates, before any pilot training. The runner refuses '
                        'real jobs unless the design SHA-256 equals DESIGN_SHA and the worlds manifest equals the pin; the verifier and the analysis '
                        'script refuse to run unless their SHA-256 equal the values here.'))
    for rel, text in ((DESIGN, design_text), (RUNNER, runner_text), (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == record['runner_sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
