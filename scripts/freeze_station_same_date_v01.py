"""Freeze the same-date control in every station world (E2; first freeze record): design, input builder, runner, bundle builder
and the same-date inputs of both domains, before any training job of the study.

  1. protocol/station_same_date_design_v01.json           status, frozen_utc
  2. scripts/prepare_station_same_date_v01.py             DESIGN_SHA set
  3. scripts/run_station_same_date_v01.py                 DESIGN_SHA set
  4. data/domains_v02/<domain>/same_date_v01              built by the pinned input builder for usgs and ghcn (its own checks)
  5. scripts/run_station_same_date_v01.py                 INPUTS_SHA set (SHA-256 of the manifests of the inputs)
  6. protocol/station_same_date_freeze_record_v01.json    the design, the scripts, the manifests of the inputs and the files below
Refuses unless the design is a draft in the layout of this script and every file it pins equals its pin. Refuses when anything
of the study exists already: inputs, session bundle, exports or results. Before any file is changed the draft builder must pass
for both domains in a temporary folder. The formal inputs must be what the design states: every new world built, none left out,
the stated number of replaced slots in every world. The session verifier and the analysis script are frozen with a second
record before any export of a session is opened (design, order).
Usage: python3 scripts/freeze_station_same_date_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/station_same_date_design_v01.json'
RECORD = 'protocol/station_same_date_freeze_record_v01.json'
BUILDER, RUNNER, BUNDLER = 'scripts/prepare_station_same_date_v01.py', 'scripts/run_station_same_date_v01.py', 'scripts/build_station_same_date_colab_v01.py'
DOMAINS = ('usgs', 'ghcn')
BUILDER_LINE = "DESIGN_SHA = None   # set when the design is frozen\n"
RUNNER_LINES = ("DESIGN_SHA = None                      # set when the design is frozen\n",
                "INPUTS_SHA = dict(usgs=None, ghcn=None)   # manifest.json of the same-date inputs of a domain, set at the freeze\n")
STATUS = 'frozen_before_any_training_job_of_the_study'
BASE = ('scripts/run_tpami_domain_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
        'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/prepare_station_worlds_v01.py', 'scripts/prepare_station_worlds_v02.py',
        'scripts/station_second_attempt_v01.py', 'scripts/ghcn_static_source_v01.py', 'scripts/build_tpami_domain_colab_v01.py',
        'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/score_tpami_wiki_v01.py',
        'scripts/analyze_tpami_domain_v01.py', 'scripts/verify_tpami_domain_session_v01.py')
OTHERS = ('scripts/test_prepare_station_same_date_v01.py', 'scripts/test_run_station_same_date_v01.py', 'scripts/test_build_station_same_date_colab_v01.py',
          'scripts/freeze_station_same_date_v01.py', 'scripts/test_freeze_station_same_date_v01.py')
TESTS = OTHERS[:3]
LATER = ('dist/pretraining_exposure_station_same_date_v01.zip', 'dist/station_same_date_bundle_manifest_v01.json', 'evidence/station_same_date_v01/exports',
         'evidence/station_same_date_v01/run_copies', 'evidence/station_same_date_v01/sessions', 'evidence/station_same_date_v01/analysis',
         'evidence/station_same_date_v01/dry_run')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1, ensure_ascii=False) + '\n'


def run_tests(root):
    out = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *TESTS], cwd=root, capture_output=True, text=True)
    require(out.returncode == 0, 'The tests do not pass on the frozen files: ' + out.stdout[-1500:])
    return dict(command='python3 -B -m pytest -q -p no:cacheprovider ' + ' '.join(TESTS), summary=out.stdout.strip().splitlines()[-1])


def freeze(root=ROOT, now=None, tests=True):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, BUILDER, RUNNER, BUNDLER) + BASE + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft_not_frozen' and d['frozen_utc'] is None, 'Not a draft: ' + DESIGN)
    require(dump(d) == text, 'The design is not in the layout that the freeze writes')
    inputs = {dom: d['domains'][dom]['inputs'] for dom in DOMAINS}
    existing = [p for p in LATER + tuple(inputs.values()) if (root / p).exists()]
    require(not existing, 'The freeze precedes the inputs, the session bundle and every result of the study: ' + ', '.join(existing))
    pins = [v for v in d['base'].values() if isinstance(v, dict)]
    for dom in DOMAINS:
        spec = d['domains'][dom]
        pins += [dict(path=spec['formal_worlds']['path'] + '/manifest.json', sha256=spec['formal_worlds']['manifest_sha256']), *spec['registered_results'].values()]
    for pin in pins:
        require((root / pin['path']).is_file() and sha(root / pin['path']) == pin['sha256'], pin['path'] + ' differs from its pin in the design')
    runs = json.loads((root / d['base']['domain_runs_design']['path']).read_text())
    require(runs['learning_rates'] == d['learning_rates'] and runs['families'] == d['families'], 'Families or learning rates are not those of the domain runs')
    for key in ('construction', 'sessions', 'reproduction', 'analysis', 'order', 'failure_policy', 'stated_before_the_runs', 'prior_contact'):
        require(d.get(key), 'The design has no item ' + key)
    builder, runner = (root / BUILDER).read_text(encoding='utf-8'), (root / RUNNER).read_text(encoding='utf-8')
    require(builder.count(BUILDER_LINE) == 1 and all(runner.count(line) == 1 for line in RUNNER_LINES), 'No line to pin in the input builder or the runner')
    with tempfile.TemporaryDirectory() as tmp:   # the draft builder must pass all its checks before any file is changed
        for dom in DOMAINS:
            trial = subprocess.run([sys.executable, '-B', str(root / BUILDER), '--domain', dom, '--out', str(Path(tmp) / dom)], capture_output=True, text=True)
            require(trial.returncode == 0, f'The input builder does not pass on the draft ({dom}); nothing was changed: ' + (trial.stdout + trial.stderr)[-800:])
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = text_sha(design_text)
    builder_text = builder.replace(BUILDER_LINE, f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    runner_text = runner.replace(RUNNER_LINES[0], f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    drafts = ((DESIGN, text), (BUILDER, builder), (RUNNER, runner))
    for rel, new in ((DESIGN, design_text), (BUILDER, builder_text), (RUNNER, runner_text)):
        (root / rel).write_text(new, encoding='utf-8', newline='\n')
    built = {}
    for dom in DOMAINS:
        run = subprocess.run([sys.executable, '-B', str(root / BUILDER), '--domain', dom, '--formal'], capture_output=True, text=True)
        if run.returncode != 0:                    # put the drafts back; inputs written so far are reported
            for rel, old_text in drafts:
                (root / rel).write_text(old_text, encoding='utf-8', newline='\n')
        require(run.returncode == 0, f'The input builder stopped ({dom}); the drafts were put back; check {inputs[dom]} and the folder of the other domain: '
                + (run.stdout + run.stderr)[-800:])
        man = json.loads((root / inputs[dom] / 'manifest.json').read_text())
        spec = d['domains'][dom]
        ok = (man['design_sha256'] == design_sha and man['design_frozen'] is True and man['builder_sha256'] == text_sha(builder_text)
              and man['world_keys'] == spec['new_worlds'] and man['excluded_worlds'] == []
              and {w['world_key']: w['replaced_slots'] for w in man['worlds']} == spec['replaced_slots_expected']
              and man['replaced_slots'] == spec['replaced_slots_total'] and man['formal_manifest']['sha256'] == spec['formal_worlds']['manifest_sha256'])
        if not ok:
            for rel, old_text in drafts:
                (root / rel).write_text(old_text, encoding='utf-8', newline='\n')
        require(ok, f'The inputs of {dom} are not what the design states; the drafts were put back; the folders written stay for inspection: {inputs[dom]}')
        built[dom] = dict(path=inputs[dom], manifest_sha256=sha(root / inputs[dom] / 'manifest.json'), files=len(man['files']), world_keys=man['world_keys'],
                          replaced_slots={w['world_key']: w['replaced_slots'] for w in man['worlds']}, excluded_worlds=man['excluded_worlds'],
                          npz_containers_equal_to_the_formal_build=all(w['npz_containers_equal'] for w in man['worlds']), python=man['python'], numpy=man['numpy'])
    pinned = "INPUTS_SHA = dict(usgs='{usgs}', ghcn='{ghcn}')   # manifests of the formal same-date inputs ({record})\n".format(
        record=RECORD, **{dom: built[dom]['manifest_sha256'] for dom in DOMAINS})
    runner_text = runner_text.replace(RUNNER_LINES[1], pinned)
    (root / RUNNER).write_text(runner_text, encoding='utf-8', newline='\n')
    files = {p: sha(root / p) for p in (BUILDER, RUNNER, BUNDLER) + BASE + OTHERS}
    record = dict(record_id='station_same_date_freeze_record_v01', created_utc=utc, status=STATUS, design=dict(path=DESIGN, sha256=design_sha),
                  input_builder=dict(path=BUILDER, sha256=files[BUILDER]), runner=dict(path=RUNNER, sha256=files[RUNNER]),
                  bundle_builder=dict(path=BUNDLER, sha256=files[BUNDLER]), inputs=built,
                  inputs_manifest_sha256={dom: built[dom]['manifest_sha256'] for dom in DOMAINS}, files=files, base=d['base'],
                  learning_rates=d['learning_rates'], tests=run_tests(root) if tests else None,
                  state_at_freeze=dict(training_jobs='none: no same-date model of a new world was trained', exports='none', session_bundle='not built'),
                  second_record='the session verifier and the analysis script are frozen with protocol/station_same_date_analysis_freeze_record_v01.json before any export of a session is opened',
                  note=('Frozen before any training job of the study. The input builder refuses a design other than DESIGN_SHA; the runner refuses real jobs unless the design equals '
                        'DESIGN_SHA and the manifest of the same-date inputs of the domain equals INPUTS_SHA, and checks every input file against that manifest. The formal worlds are '
                        'read through the loaders of the runner of the domain runs, with the pins of its frozen design.'))
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == files[RUNNER] and sha(root / BUILDER) == files[BUILDER], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    out = freeze()
    print(json.dumps({k: out[k] for k in ('record_id', 'created_utc', 'design', 'inputs', 'tests')}, indent=1))
