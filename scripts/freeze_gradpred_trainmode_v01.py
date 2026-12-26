"""Freeze the training-mode emulation of Chronos-2 (diagnostic E1b) before any training-mode emulation.

  1. protocol/gradpred_trainmode_design_v01.json        status frozen_before_any_training_mode_emulation, frozen_utc
  2. scripts/run_gradpred_trainmode_v01.py               DESIGN_SHA set to the SHA-256 of the frozen design
  3. the tests of the diagnostic are run; every test must pass and none may be skipped; every module of the project that the
     diagnostic's scripts and tests import must be among the recorded files
  4. protocol/gradpred_trainmode_freeze_record_v01.json  the SHA-256 of the design, of the diagnostic's scripts, tests and draft,
                                                         of the frozen code and designs they rest on, of the inputs manifests,
                                                         of the results of the intensity study and of E1, and of the exports
                                                         and bundle manifest of E1 that the analysis reads
Refuses unless the design is the draft, the runner carries the placeholder line, the diagnostic's own files are free of the
words that registered files must not contain (the internal check release/check_registered_words_v01.py, not published), and
nothing of the diagnostic exists yet (bundle, notebooks, exports, results).
If the tests fail, the design and the runner are put back as they were and no record is written.
Usage: python3 scripts/freeze_gradpred_trainmode_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, importlib.util, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/gradpred_trainmode_design_v01.json'
RUNNER = 'scripts/run_gradpred_trainmode_v01.py'
RECORD = 'protocol/gradpred_trainmode_freeze_record_v01.json'
PLACEHOLDER = "DESIGN_SHA = None   # set when the design is frozen\n"
FROZEN_LINE = "DESIGN_SHA = '{}'  # frozen design (protocol/gradpred_trainmode_freeze_record_v01.json)\n"
STATUS = 'frozen_before_any_training_mode_emulation'
TESTS = ('scripts/test_gradpred_core_v01b.py', 'scripts/test_run_gradpred_trainmode_v01.py', 'scripts/test_build_gradpred_trainmode_colab_v01.py',
         'scripts/test_analyze_gradpred_trainmode_v01.py', 'scripts/test_freeze_gradpred_trainmode_v01.py')
STUDY = ('scripts/gradpred_core_v01b.py', RUNNER, 'scripts/build_gradpred_trainmode_colab_v01.py', 'scripts/analyze_gradpred_trainmode_v01.py',
         'scripts/freeze_gradpred_trainmode_v01.py', 'protocol/GRADPRED_TRAINMODE_DESIGN_DRAFT_v01.md') + TESTS
FROZEN_CODE = ('scripts/gradpred_core_v01.py', 'scripts/gradpred_core_v01a.py', 'scripts/gradpred_intensity_inputs_v01.py', 'scripts/run_gradpred_intensity_v01.py',
               'scripts/analyze_gradpred_intensity_v01.py', 'scripts/build_gradpred_intensity_colab_v01.py', 'scripts/run_gradpred_wiki_v01.py',
               'scripts/run_intensity_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/tpami_model_adapters_v01.py',
               'scripts/tpami_policies_v01.py', 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py',
               'scripts/real_exposure_scoring_v01.py', 'scripts/analyze_intensity_wiki_v01.py', 'scripts/verify_intensity_wiki_session_v01.py',
               'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/verify_tpami_main_wiki_session_v01.py', 'scripts/score_tpami_wiki_v01.py',
               'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
               'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_intensity_wiki_colab_v01.py', 'scripts/test_gradpred_v01.py')
DESIGNS = ('protocol/gradpred_intensity_design_v01.json', 'protocol/gradpred_intensity_freeze_record_v01.json', 'protocol/gradpred_intensity_step0_reference_v01.json',
           'protocol/gradpred_wiki_design_v01.json', 'protocol/gradpred_wiki_design_v01_amendment_a.json', 'protocol/intensity_wiki_design_v01.json',
           'protocol/intensity_wiki_freeze_record_v01.json', 'protocol/intensity_wiki_analysis_freeze_record_v01.json', 'protocol/tpami_main_wiki_design_v01.json',
           'protocol/tpami_analysis_plan_v01.json', 'protocol/wiki_batch2_design_v01.json', 'protocol/wiki_batch2_freeze_record_v01.json')
DATA = ('data/controlled/intensity_wiki_v01/manifest.json', 'data/controlled/real_exposure_v01/manifest.json', 'data/controlled/wiki_block1_extension_v01/manifest.json',
        'data/controlled/wiki_batch2_v01/manifest.json', 'evidence/intensity_wiki_v01/analysis/chronos2/RESULT.json', 'evidence/gradpred_intensity_v01/analysis/RESULT.json',
        'evidence/gradpred_intensity_v01/exports/chronos2_a/export_index.json', 'evidence/gradpred_intensity_v01/exports/chronos2_b/export_index.json',
        'dist/gradpred_intensity_bundle_manifest_v01.json')
LATER = ('dist/pretraining_exposure_gradpred_trainmode_v01.zip', 'dist/gradpred_trainmode_bundle_manifest_v01.json', 'dist/START_HERE_GRADPRED_TRAINMODE_v01.txt',
         'notebooks/141_colab_gradpred_trainmode_chronos2_tm_a_v01.ipynb', 'notebooks/142_colab_gradpred_trainmode_chronos2_tm_b_v01.ipynb',
         'evidence/gradpred_trainmode_v01')
MODULES = ('run_gradpred_trainmode_v01', 'gradpred_core_v01b', 'build_gradpred_trainmode_colab_v01', 'analyze_gradpred_trainmode_v01') \
    + tuple(Path(t).stem for t in TESTS)
NOTE = ('Frozen before any training-mode emulation. Post hoc diagnostic: the measured values of the intensity study and the emulation of E1 '
        'in evaluation mode are known (design, role and what_is_known).')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def word_check():
    """first_hit(text) of the internal check of the words that registered files must not contain (release/, not published)."""
    path = ROOT / 'release/check_registered_words_v01.py'
    require(path.is_file(), 'The internal word check is missing: release/check_registered_words_v01.py')
    spec = importlib.util.spec_from_file_location('check_registered_words_v01', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.first_hit


def recorded(d):
    """The recorded files, in order, without repetition: the design, the diagnostic, the code, designs and data it rests on,
    and every file the design pins."""
    pins = [v['path'] for v in d['base'].values() if 'path' in v] + [v['path'] for v in d['base']['e1_exports'].values()]
    out = []
    for p in (DESIGN,) + STUDY + FROZEN_CODE + DESIGNS + DATA + tuple(pins):
        if p not in out:
            out.append(p)
    return out


def imported(root):
    """The modules of the project's scripts folder that the diagnostic's scripts and tests import (in a fresh interpreter)."""
    code = ('import importlib, json, sys\nfrom pathlib import Path\nsys.path.insert(0, "scripts")\n'
            f'for m in {list(MODULES)!r}:\n    importlib.import_module(m)\n'
            'here = Path("scripts").resolve()\n'
            'print(json.dumps(sorted("scripts/" + Path(v.__file__).name for v in list(sys.modules.values())\n'
            '                        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == here)))\n')
    out = subprocess.run([sys.executable, '-c', code], cwd=root, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    require(out.returncode == 0, 'Import of the diagnostic failed: ' + out.stderr[-500:])
    return json.loads(out.stdout)


def run_tests(root):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', str(Path(tmp) / 'pt')] + list(TESTS)
        test = subprocess.run(cmd, cwd=root, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    tail = test.stdout.strip().splitlines()[-1] if test.stdout.strip() else ''
    ok = test.returncode == 0 and 'passed' in tail and not any(w in tail for w in ('failed', 'skipped', 'error', 'xfail'))
    return ok, tail, test.stdout[-1500:] + test.stderr[-500:]


def freeze(root=ROOT, checks=True):
    """checks=False leaves out the import check and the tests (used by the tests of this script on a copy)."""
    root = Path(root)
    require(not (root / RECORD).exists(), RECORD + ' exists')
    present = [p for p in LATER if (root / p).exists()]
    require(not present, 'Something of the diagnostic exists already: ' + ', '.join(present))
    design_bytes, runner_text = (root / DESIGN).read_bytes(), (root / RUNNER).read_text()
    d = json.loads(design_bytes)
    require(d['status'] == 'draft_not_frozen' and 'frozen_utc' not in d, 'The design is not the draft')
    require(runner_text.count(PLACEHOLDER) == 1, 'The runner does not carry the placeholder line')
    first_hit = word_check()
    for p in (DESIGN,) + STUDY:
        hit = first_hit((root / p).read_text(encoding='utf-8'))
        require(hit is None, f'{p} contains {hit!r}')
    files = recorded(d)
    missing = [p for p in files if not (root / p).is_file()]
    require(not missing, 'Recorded files missing: ' + ', '.join(missing))
    if checks:
        extra = sorted(set(imported(root)) - set(files))
        require(not extra, 'Modules imported by the diagnostic but not recorded: ' + ', '.join(extra))
    frozen_utc = datetime.now(timezone.utc).isoformat()
    d['status'], d['frozen_utc'] = STATUS, frozen_utc
    (root / DESIGN).write_text(json.dumps(d, indent=1) + '\n')
    design_sha = sha(root / DESIGN)
    (root / RUNNER).write_text(runner_text.replace(PLACEHOLDER, FROZEN_LINE.format(design_sha)))
    tests = dict(command='python3 -m pytest -q -p no:cacheprovider ' + ' '.join(TESTS), summary='not run')
    if checks:
        ok, tail, detail = run_tests(root)
        if not ok:
            (root / DESIGN).write_bytes(design_bytes)
            (root / RUNNER).write_text(runner_text)
            raise RuntimeError('Tests did not all pass; the design and the runner are put back: ' + tail + '\n' + detail)
        tests['summary'] = tail
    record = dict(record_id='gradpred_trainmode_freeze_record_v01', created_utc=frozen_utc, design=DESIGN, design_sha256=design_sha, status=STATUS,
                  tests=tests, note=NOTE, files={p: sha(root / p) for p in files})
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n')
    return record


def main():
    record = freeze()
    print(json.dumps(dict(record=RECORD, record_sha256=sha(ROOT / RECORD), design_sha256=record['design_sha256'], tests=record['tests']['summary'],
                          files=len(record['files'])), indent=1))


if __name__ == '__main__':
    main()
