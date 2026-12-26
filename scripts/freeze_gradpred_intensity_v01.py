"""Freeze the emulation under the conditions of the exposure-intensity study (E1) before any emulation of the study.

  1. protocol/gradpred_intensity_design_v01.json        status frozen_before_any_emulation_of_the_study, frozen_utc
  2. scripts/run_gradpred_intensity_v01.py               DESIGN_SHA set to the SHA-256 of the frozen design
  3. the tests of scripts/test_gradpred_intensity_v01.py are run; every test must pass
  4. protocol/gradpred_intensity_freeze_record_v01.json  the design, the study's scripts and tests, the frozen code they import,
                                                         the step-0 reference, the inputs manifests and the intensity results
Refuses unless the design is the draft, the runner carries the placeholder line, and nothing of the study exists yet
(bundle, notebooks, exports, results).
Usage: python3 scripts/freeze_gradpred_intensity_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/gradpred_intensity_design_v01.json'
RUNNER = 'scripts/run_gradpred_intensity_v01.py'
RECORD = 'protocol/gradpred_intensity_freeze_record_v01.json'
PLACEHOLDER = "DESIGN_SHA = None                             # set when the design is frozen (protocol/gradpred_intensity_freeze_record_v01.json)\n"
STATUS = 'frozen_before_any_emulation_of_the_study'
STUDY = ('scripts/gradpred_intensity_inputs_v01.py', 'scripts/run_gradpred_intensity_v01.py', 'scripts/analyze_gradpred_intensity_v01.py',
         'scripts/build_gradpred_intensity_colab_v01.py', 'scripts/test_gradpred_intensity_v01.py', 'scripts/extract_intensity_step0_v01.py',
         'scripts/freeze_gradpred_intensity_v01.py', 'protocol/gradpred_intensity_step0_reference_v01.json',
         'protocol/EMULATION_STRENGTH_DESIGN_DRAFT_v01.md', 'protocol/NEW_EXPERIMENTS_PLAN_v01.md')
FROZEN_CODE = ('scripts/gradpred_core_v01.py', 'scripts/gradpred_core_v01a.py', 'scripts/run_gradpred_wiki_v01.py', 'scripts/run_intensity_wiki_v01.py',
               'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/tpami_model_adapters_v01.py',
               'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/analyze_intensity_wiki_v01.py',
               'scripts/verify_intensity_wiki_session_v01.py', 'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/score_tpami_wiki_v01.py',
               'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_intensity_wiki_colab_v01.py',
               'scripts/test_gradpred_v01.py')
DESIGNS = ('protocol/gradpred_wiki_design_v01.json', 'protocol/gradpred_wiki_design_v01_amendment_a.json', 'protocol/gradpred_domain_prediction_design_v01.json',
           'protocol/intensity_wiki_design_v01.json', 'protocol/intensity_wiki_freeze_record_v01.json', 'protocol/intensity_wiki_analysis_freeze_record_v01.json',
           'protocol/tpami_main_wiki_design_v01.json', 'protocol/tpami_analysis_plan_v01.json')
DATA = ('data/controlled/intensity_wiki_v01/manifest.json', 'data/controlled/real_exposure_v01/manifest.json',
        'data/controlled/wiki_block1_extension_v01/manifest.json', 'data/controlled/wiki_batch2_v01/manifest.json',
        'evidence/intensity_wiki_v01/analysis/chronos2/RESULT.json', 'evidence/intensity_wiki_v01/analysis/timesfm25/RESULT.json')
LATER = ('dist/pretraining_exposure_gradpred_intensity_v01.zip', 'dist/gradpred_intensity_bundle_manifest_v01.json', 'evidence/gradpred_intensity_v01',
         'notebooks/120_colab_gradpred_intensity_chronos2_a_v01.ipynb')


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    require(not (ROOT / RECORD).exists(), RECORD + ' exists')
    require(not any((ROOT / p).exists() for p in LATER), 'Something of the study exists already: ' + ', '.join(p for p in LATER if (ROOT / p).exists()))
    d = json.loads((ROOT / DESIGN).read_text())
    require(d['status'] == 'draft_not_frozen' and 'frozen_utc' not in d, 'The design is not the draft')
    runner = (ROOT / RUNNER).read_text()
    require(runner.count(PLACEHOLDER) == 1, 'The runner does not carry the placeholder line')
    frozen_utc = datetime.now(timezone.utc).isoformat()
    d['status'] = STATUS
    d['frozen_utc'] = frozen_utc
    (ROOT / DESIGN).write_text(json.dumps(d, indent=1) + '\n')
    design_sha = sha(DESIGN)
    (ROOT / RUNNER).write_text(runner.replace(PLACEHOLDER, f"DESIGN_SHA = '{design_sha}'  # frozen design (protocol/gradpred_intensity_freeze_record_v01.json)\n"))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    test = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'scripts/test_gradpred_intensity_v01.py'],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    tail = test.stdout.strip().splitlines()[-1] if test.stdout.strip() else ''
    require(test.returncode == 0 and 'passed' in tail and 'failed' not in tail and 'skipped' not in tail, 'Tests did not all pass: ' + tail + test.stderr[-500:])
    files = {p: sha(p) for p in (DESIGN,) + STUDY + FROZEN_CODE + DESIGNS + DATA}
    record = dict(record_id='gradpred_intensity_freeze_record_v01', created_utc=frozen_utc, design=DESIGN, design_sha256=design_sha, status=STATUS,
                  tests=dict(command='python3 -m pytest -q -p no:cacheprovider scripts/test_gradpred_intensity_v01.py', summary=tail),
                  note='Frozen before any emulation of the study; the measured values of the intensity study are known (design, role).',
                  files=files)
    (ROOT / RECORD).write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(dict(record=RECORD, record_sha256=sha(RECORD), design_sha256=design_sha, tests=tail, files=len(files)), indent=1))


if __name__ == '__main__':
    main()
