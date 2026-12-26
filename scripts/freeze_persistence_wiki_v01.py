"""Freeze the persistence study (first freeze record): design, input builder, runner, bundle builder and the inputs, before any
training job of the study.

  1. protocol/persistence_wiki_design_v01.json          status, frozen_utc
  2. scripts/prepare_persistence_wiki_v01.py            DESIGN_SHA set
  3. scripts/run_persistence_wiki_v01.py                DESIGN_SHA set
  4. data/controlled/persistence_wiki_v01               built by the pinned input builder (its own leak and schedule checks)
  5. scripts/run_persistence_wiki_v01.py                INPUTS_SHA set (SHA-256 of the manifest of the inputs)
  6. protocol/persistence_wiki_freeze_record_v01.json   the design, the scripts, the manifest of the inputs and the files below
Refuses unless the design is a draft in the layout of this script and every file it pins equals its pin. Refuses when
anything of the study beyond the rehearsal exists already: inputs, session bundle, exports or results. The session verifier
and the analysis script are not part of this record: they are frozen with a second record before any export of a training
session is opened (design, order). The same steps as scripts/freeze_intensity_wiki_v01.py, with the files of this study.
Usage: python3 scripts/freeze_persistence_wiki_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/persistence_wiki_design_v01.json'
RECORD = 'protocol/persistence_wiki_freeze_record_v01.json'
BUILDER, RUNNER, BUNDLER = 'scripts/prepare_persistence_wiki_v01.py', 'scripts/run_persistence_wiki_v01.py', 'scripts/build_persistence_wiki_colab_v01.py'
INPUTS = 'data/controlled/persistence_wiki_v01'
BUILDER_LINE = "DESIGN_SHA = None   # set when the design is frozen\n"
RUNNER_LINES = ("DESIGN_SHA = None   # set when the design is frozen\n", "INPUTS_SHA = None   # set when the inputs are frozen\n")
STATUS = 'frozen_before_any_training_job_of_the_study'
N_FILES = 144
BASE = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
        'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
        'scripts/build_scientific_colab_bundle_v01.py', 'scripts/score_tpami_wiki_v01.py', 'scripts/analyze_tpami_main_wiki_v01.py',
        'scripts/prepare_intensity_wiki_v01.py', 'scripts/build_intensity_wiki_colab_v01.py')
OTHERS = ('scripts/test_prepare_persistence_wiki_v01.py', 'scripts/test_run_persistence_wiki_v01.py', 'scripts/test_build_persistence_wiki_colab_v01.py',
          'scripts/freeze_persistence_wiki_v01.py', 'scripts/test_freeze_persistence_wiki_v01.py')
LATER = (INPUTS, 'dist/pretraining_exposure_persistence_wiki_v01.zip', 'dist/persistence_wiki_bundle_manifest_v01.json', 'evidence/persistence_wiki_v01/exports',
         'evidence/persistence_wiki_v01/sessions', 'evidence/persistence_wiki_v01/analysis')
REHEARSAL = ('data/controlled/persistence_wiki_rehearsal_v01/manifest.json', 'dist/persistence_wiki_rehearsal_bundle_manifest_v01.json',
             'evidence/persistence_wiki_v01/rehearsal/attempt1_v01.json', 'dist/persistence_wiki_rehearsal_bundle_manifest_v02.json',
             'evidence/persistence_wiki_v01/rehearsal/attempt2_v02.json', 'dist/persistence_wiki_rehearsal_bundle_manifest_v03.json',
             'evidence/persistence_wiki_v01/rehearsal/summary_v03.json')   # recorded when present; not evidence


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, BUILDER, RUNNER, BUNDLER) + BASE + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the inputs, the session bundle and every result of the study: ' + ', '.join(existing))
    text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft_not_frozen' and 'frozen_utc' not in d, 'Not a draft: ' + DESIGN)
    require(dump(d) == text, 'The design is not in the layout that the freeze writes')
    b = d['base']
    pins = [b['main_grid_design'], b['main_grid_freeze_record'], b['analysis_plan'], b['learning_rate_pilot_result'], b['intensity_design'],
            *b['input_manifests'].values(), *b['main_grid_results'].values(), *b['intensity_results'].values()]
    for pin in pins:
        require((root / pin['path']).is_file() and sha(root / pin['path']) == pin['sha256'], pin['path'] + ' differs from its pin in the design')
    main = json.loads((root / b['main_grid_design']['path']).read_text())
    require(all(main['learning_rates'][f] == d['learning_rate'][f] for f in d['families']), 'The learning rates are not those of the main grid')
    for key in ('analysis', 'leak_checks', 'sessions', 'order', 'failure_policy', 'stated_before_the_runs', 'phases', 'checkpoints'):
        require(d.get(key), 'The design has no item ' + key)
    builder, runner = (root / BUILDER).read_text(encoding='utf-8'), (root / RUNNER).read_text(encoding='utf-8')
    require(builder.count(BUILDER_LINE) == 1 and all(runner.count(line) == 1 for line in RUNNER_LINES), 'No line to pin in the input builder or the runner')
    with tempfile.TemporaryDirectory() as tmp:   # the draft builder must pass all its checks before any file is changed
        trial = subprocess.run([sys.executable, '-B', str(root / BUILDER), '--out', str(Path(tmp) / 'inputs')], capture_output=True, text=True)
    require(trial.returncode == 0, 'The input builder does not pass on the draft; nothing was changed: ' + (trial.stdout + trial.stderr)[-800:])
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    builder_text = builder.replace(BUILDER_LINE, f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    runner_text = runner.replace(RUNNER_LINES[0], f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    for rel, new in ((DESIGN, design_text), (BUILDER, builder_text), (RUNNER, runner_text)):
        (root / rel).write_text(new, encoding='utf-8', newline='\n')
    run = subprocess.run([sys.executable, '-B', str(root / BUILDER)], capture_output=True, text=True)
    if run.returncode != 0:                        # put the drafts back; a partly written inputs folder is reported
        for rel, old_text in ((DESIGN, text), (BUILDER, builder), (RUNNER, runner)):
            (root / rel).write_text(old_text, encoding='utf-8', newline='\n')
    require(run.returncode == 0, 'The input builder stopped; the drafts were put back; check ' + INPUTS + ': ' + (run.stdout + run.stderr)[-800:])
    manifest = json.loads((root / INPUTS / 'manifest.json').read_text())
    require(manifest['design_sha256'] == design_sha and manifest['design_frozen'] is True and manifest['builder_sha256'] == text_sha(builder_text)
            and manifest['model_predictions_exist'] is False and len(manifest['files']) == N_FILES, 'The manifest of the inputs is not what the freeze expects')
    inputs_sha = sha(root / INPUTS / 'manifest.json')
    runner_text = runner_text.replace(RUNNER_LINES[1], f"INPUTS_SHA = '{inputs_sha}'   # manifest of the formal inputs ({RECORD})\n")
    (root / RUNNER).write_text(runner_text, encoding='utf-8', newline='\n')
    record = dict(record_id='persistence_wiki_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  input_builder=dict(path=BUILDER, sha256=text_sha(builder_text)), runner=dict(path=RUNNER, sha256=text_sha(runner_text)),
                  bundle_builder=dict(path=BUNDLER, sha256=sha(root / BUNDLER)),
                  inputs=dict(path=INPUTS, manifest_sha256=inputs_sha, files=len(manifest['files']), master_seed=manifest['master_seed'], numpy=manifest['numpy']),
                  base_files={p: sha(root / p) for p in BASE}, files={p: sha(root / p) for p in OTHERS}, base=d['base'], learning_rate=d['learning_rate'],
                  state_at_freeze=dict(training_jobs='none: no model was trained under the background phase of the study other than the control trainings of the rehearsal on a learning-rate-pilot world',
                                       exports='none', rehearsal={p: sha(root / p) for p in REHEARSAL if (root / p).is_file()}),
                  second_record='the session verifier and the analysis script are frozen with protocol/persistence_wiki_analysis_freeze_record_v01.json before any export of a training session is opened',
                  note=('Frozen before any training job of the study. The input builder refuses a design other than DESIGN_SHA; the runner refuses real jobs unless the design equals DESIGN_SHA '
                        'and the manifest of the inputs equals INPUTS_SHA, and checks every input file against that manifest.'))
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == record['runner']['sha256'] and sha(root / BUILDER) == record['input_builder']['sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1)[:3000])
