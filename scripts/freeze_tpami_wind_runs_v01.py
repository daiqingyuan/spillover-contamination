"""Freeze the wind runs once: after the formal wind worlds exist and the run design of the station domains is frozen,
before any wind prediction is generated (protocol/wind_design_v01.json runs_amendment).

Order (each step pins the previous one), mirroring scripts/freeze_tpami_domain_runs_v01.py:
  1. protocol/wind_runs_design_v01.json: input_pins.wind filled (SHA-256 of the worlds manifest, of every
     world_metadata.json, and of daily.npz and passed_pairs.json of the formal acquisition), status frozen; its SHA-256 is
     written into scripts/run_tpami_wind_v01.py (DESIGN_SHA).
  2. protocol/wind_analysis_plan_v01.json: status frozen; its SHA-256 is written into scripts/analyze_tpami_wind_v01.py
     (PLAN_SHA).
  3. protocol/wind_runs_freeze_record_v01.json: SHA-256 of every frozen file, of each family's Wikipedia RESULT.json and
     DRAWS.npz (wikipedia_inputs), of the frozen station plan and station freeze record, and the time.
Checks first, in memory: no record yet; design and plan are drafts; the wind design is frozen and equals its freeze
record; the station runs are frozen and the station plan, runner and analysis script equal the station freeze record
(the wind analysis imports the station analysis); the wind worlds are formal, built, eight worlds in the layout
pairs_32 with the label of the domain, built from the frozen wind design, and every world file equals the manifest; the
two acquisition files are those the manifest names; no wind prediction exists (no folder of emulated or measured wind
results); every family has its Wikipedia RESULT.json and DRAWS.npz (the check of the station freeze script). Files are
written only at the end, the record last. The training bundle is not built at this freeze.
Usage (project root): python3 scripts/freeze_tpami_wind_runs_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_domain_runs_v01 as SF   # the station freeze script: sha, require, replaced, replace_line, wikipedia_pins

DESIGN = 'protocol/wind_runs_design_v01.json'
PLAN = 'protocol/wind_analysis_plan_v01.json'
RUNNER = 'scripts/run_tpami_wind_v01.py'
ANALYSIS = 'scripts/analyze_tpami_wind_v01.py'
RECORD = 'protocol/wind_runs_freeze_record_v01.json'
WIND_DESIGN_RECORD = 'protocol/wind_freeze_record_v01.json'
STATION_RECORD, STATION_PLAN = SF.RECORD, SF.PLAN
STATION_RUNNER, STATION_ANALYSIS = SF.RUNNER, SF.ANALYSIS
OTHERS = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/controlled_training_cuda_runtime.py',
          'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/score_tpami_wiki_v01.py', 'scripts/real_exposure_scoring_v01.py',
          'scripts/tpami_policies_v01.py', 'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
          STATION_ANALYSIS, STATION_RUNNER, 'scripts/tpami_domain_common_v01.py', 'scripts/freeze_tpami_domain_runs_v01.py',
          'scripts/acquire_wind_v01.py', 'scripts/prepare_wind_worlds_v01.py', 'scripts/acquire_usgs_v01.py', 'scripts/tpami_wiki_worlds_v01.py',
          'scripts/prepare_real_exposure_v01.py', 'scripts/acquire_real_exposure_v01.py',     # loaded by the two wind modules
          'scripts/build_tpami_wind_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
          'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py',       # loaded by the builders
          'scripts/verify_tpami_wind_session_v01.py', 'scripts/run_gradpred_wind_v01.py', 'scripts/run_gradpred_domain_v01.py',
          'scripts/run_gradpred_wiki_v01.py', 'scripts/gradpred_core_v01.py', 'scripts/gradpred_core_v01a.py',       # loaded by the emulation runner
          'scripts/test_run_tpami_wind_v01.py', 'scripts/test_build_tpami_wind_colab_v01.py', 'scripts/test_verify_tpami_wind_session_v01.py',
          'scripts/test_gradpred_wind_v01.py', 'scripts/test_analyze_tpami_wind_v01.py', 'scripts/test_analyze_tpami_wind_review_v01.py',
          'scripts/tpami_wind_bruteforce_v01.py', 'scripts/freeze_tpami_wind_runs_v01.py',
          'scripts/test_freeze_tpami_wind_runs_v01.py',
          'protocol/tpami_analysis_plan_v01.json', SF.WIKI_RECORD, STATION_PLAN, STATION_RECORD, 'protocol/wind_design_v01.json', WIND_DESIGN_RECORD,
          'protocol/tpami_domains_gpu_amendment_v01.json', 'protocol/gradpred_domain_prediction_design_v01.json')
RUNNER_LINE = "DESIGN_SHA = None   # filled at freezing (protocol/wind_runs_freeze_record_v01.json)\n"
ACQUISITION_FILES = ('daily.npz', 'passed_pairs.json')
PREDICTION_FOLDERS = ('evidence/gradpred_domain_v01/wind', 'evidence/tpami_domain_v01/wind')
PREDICTION_GLOBS = ('evidence/tpami_domain_v01/run_copies/tpami_wind_*', 'evidence/tpami_domain_v01/sessions/*_wind_*')   # run copies, verification records
LABEL, LAYOUT, WORLDS = 'non-blind supplementary domain', 'pairs_32', 8
sha, require = SF.sha, SF.require


def station_state(root):
    """The station runs are frozen, and the station plan, runner and analysis script are the frozen ones."""
    rec = json.loads((root / STATION_RECORD).read_text())
    require(rec['plan_sha256'] == sha(root / STATION_PLAN) and rec['analysis_script_sha256'] == sha(root / STATION_ANALYSIS)
            and rec['runner_sha256'] == sha(root / STATION_RUNNER), 'Station plan, runner or analysis script differs from the station freeze record')
    require(f"PLAN_SHA = '{rec['plan_sha256']}'" in (root / STATION_ANALYSIS).read_text(), 'The station analysis script does not pin the frozen station plan')
    return rec


def wind_pins(root, d):
    """Check the formal wind worlds against the frozen wind design and return the pins."""
    spec = d['domains']['wind']
    fr = json.loads((root / WIND_DESIGN_RECORD).read_text())
    design_path = root / fr['design']['path']
    require(fr['design']['path'] == spec['design'] and sha(design_path) == fr['design']['sha256'] == spec['design_sha256']
            and sha(root / WIND_DESIGN_RECORD) == spec['freeze_record_sha256'], 'The wind design differs from its freeze record or from the run design')
    require(json.loads(design_path.read_text())['status'] == 'frozen_before_formal_acquisition', 'The wind design is not frozen')
    wdir = root / spec['worlds']
    man_path = wdir / 'manifest.json'
    require(man_path.is_file(), f'No formal wind worlds: {man_path}')
    man = json.loads(man_path.read_text())
    require(man['mode'] == 'formal' and man.get('status') == 'built', 'The wind worlds are not formal and built')
    require(man.get('layout') == LAYOUT and int(man['worlds']) == WORLDS and man.get('non_blind_label') == LABEL,
            'The wind worlds are not eight worlds in the layout pairs_32 with the label of the domain')
    require(man['design_sha256'] == fr['design']['sha256'], 'The wind worlds were built from another design')
    worlds = [f'world_{i:02d}' for i in range(1, WORLDS + 1)]
    require(all((wdir / w / 'world_metadata.json').is_file() for w in worlds), 'World metadata missing for wind')
    for rel, digest in man['files'].items():
        require(sha(wdir / rel) == digest, f'wind world file differs from its manifest: {rel}')
    acq = root / spec['acquisition']
    pins = {}
    for name in ACQUISITION_FILES:
        require((acq / name).is_file(), f'No {name} in the wind acquisition: {acq}')
        pins[name] = sha(acq / name)
        require(man['acquisition']['files'].get(name) == pins[name], f'{name} of the wind acquisition is not the file the worlds were built from')
    return dict(manifest_sha256=sha(man_path), world_metadata_sha256={w: sha(wdir / w / 'world_metadata.json') for w in worlds},
                acquisition_sha256=pins), len(worlds)


def freeze(root=ROOT, now=None):
    """Everything is computed in memory and checked first; files are written only at the end, the record last."""
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    require((root / STATION_RECORD).is_file(), 'The run design of the station domains is not frozen yet; the wind freeze follows it')
    missing = [p for p in (DESIGN, PLAN, RUNNER, ANALYSIS) + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    design, plan = json.loads((root / DESIGN).read_text()), json.loads((root / PLAN).read_text())
    require(design['status'] == 'draft_not_frozen' and plan['status'] == 'draft_not_frozen', 'Design or plan is not a draft')
    station = station_state(root)
    existing = [p for p in PREDICTION_FOLDERS if (root / p).exists()] + sorted(str(p.relative_to(root)) for g in PREDICTION_GLOBS for p in root.glob(g))
    require(not existing, 'A wind prediction or result folder exists; the freeze precedes every wind prediction: ' + ', '.join(existing))
    pins, worlds = wind_pins(root, design)
    wiki = SF.wikipedia_pins(root, design['families'])
    utc = now or datetime.now(timezone.utc).isoformat()
    design['input_pins']['wind'] = pins
    design.update(status='frozen_before_wind_runs', frozen_utc=utc)
    design_text = json.dumps(design, indent=1, ensure_ascii=False) + '\n'
    h = lambda text: hashlib.sha256(text.encode()).hexdigest()
    design_sha = h(design_text)
    runner_text = SF.replaced((root / RUNNER).read_text(), RUNNER_LINE,
                              f"DESIGN_SHA = '{design_sha}'  # frozen design (protocol/wind_runs_freeze_record_v01.json)\n", RUNNER)
    plan.update(status='frozen_before_wind_predictions', frozen_utc=utc)
    plan_text = json.dumps(plan, indent=1, ensure_ascii=False) + '\n'
    plan_sha = h(plan_text)
    analysis_text = SF.replace_line((root / ANALYSIS).read_text(), 'PLAN_SHA = None', f"PLAN_SHA = '{plan_sha}'  # frozen wind plan\n", ANALYSIS)
    record = dict(record_id='wind_runs_freeze_record_v01', created_utc=utc, label=LABEL,
                  design=dict(path=DESIGN, sha256=design_sha), runner_sha256=h(runner_text), plan_sha256=plan_sha,
                  analysis_script_sha256=h(analysis_text), station_plan_sha256=station['plan_sha256'],
                  station_freeze_record=dict(path=STATION_RECORD, sha256=sha(root / STATION_RECORD), created_utc=station.get('created_utc')),
                  input_pins=dict(wind=pins), worlds=dict(wind=worlds), wikipedia_inputs=wiki,
                  files={p: sha(root / p) for p in OTHERS},
                  note=('Frozen after the formal wind worlds were built and after the freeze of the station runs, before any wind '
                        'prediction (emulated or measured). The runner refuses real jobs unless the design SHA-256 equals DESIGN_SHA; '
                        'the analysis script refuses to run unless its SHA-256 equals analysis_script_sha256 here and, outside its '
                        'test mode, reads only the worlds and acquisition files pinned in input_pins and the Wikipedia files pinned '
                        'in wikipedia_inputs; later changes to any file above are deviations reported with both versions. The '
                        'training bundle is built later, after the wind prediction archive manifest is registered.'))
    for rel, text in ((DESIGN, design_text), (RUNNER, runner_text), (PLAN, plan_text), (ANALYSIS, analysis_text),
                      (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text, encoding='utf-8', newline='\n')      # the bytes that were hashed, on every system
    require(sha(root / DESIGN) == design_sha and sha(root / PLAN) == plan_sha and sha(root / RUNNER) == record['runner_sha256']
            and sha(root / ANALYSIS) == record['analysis_script_sha256'], 'Written files differ from the recorded hashes')
    return record


def main():
    rec = freeze()
    print(json.dumps(dict(design_sha256=rec['design']['sha256'], plan_sha256=rec['plan_sha256'], worlds=rec['worlds'],
                          record_sha256=sha(ROOT / RECORD)), indent=1))


if __name__ == '__main__':
    main()
