"""Freeze the TPAMI main grid (Wikipedia) once, before any main-grid prediction exists.

Order (each step pins the previous one):
  1. protocol/tpami_main_wiki_design_v01.json: learning rates copied from the verified pilot result
     (evidence/TPAMI_LR_PILOT_RESULT_v01b.json, frozen selection rule), status frozen; its SHA-256 is written into
     scripts/run_tpami_main_wiki_v01.py (DESIGN_SHA).
  2. protocol/tpami_analysis_plan_v01.json: status frozen, scorer SHA-256 filled; the plan and scorer SHA-256 are
     written into scripts/analyze_tpami_main_wiki_v01.py (PLAN_SHA, SCORER_SHA).
  3. protocol/tpami_main_wiki_freeze_record_v01.json: SHA-256 of every frozen file (design, runner, execution core,
     adapters, plan, scorer, analysis script, builder, pilot result, input manifests) and the time.
A family whose pilot flag is no_admissible_learning_rate keeps learning rate null and is not run (design
learning_rate_source). Refuses to run if anything is already frozen or a pinned input differs.
Usage (project root): python3 scripts/freeze_tpami_main_wiki_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/tpami_main_wiki_design_v01.json'
PLAN = ROOT / 'protocol/tpami_analysis_plan_v01.json'
RUNNER = ROOT / 'scripts/run_tpami_main_wiki_v01.py'
ANALYSIS = ROOT / 'scripts/analyze_tpami_main_wiki_v01.py'
SCORER = ROOT / 'scripts/score_tpami_wiki_v01.py'
PILOT_RESULT = ROOT / 'evidence/TPAMI_LR_PILOT_RESULT_v01b.json'
PILOT_ANALYSIS = ROOT / 'scripts/analyze_tpami_lr_pilot_v01b.py'
PILOT_RUNNER = ROOT / 'scripts/run_tpami_lr_pilot_v01b.py'
RECORD = ROOT / 'protocol/tpami_main_wiki_freeze_record_v01.json'
OTHERS = ('scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py', 'scripts/real_exposure_scoring_v01.py',
          'scripts/tpami_policies_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/test_run_tpami_main_wiki_v01.py',
          'scripts/test_score_tpami_wiki_v01.py', 'scripts/test_analyze_tpami_main_wiki_v01.py',
          'scripts/verify_tpami_main_wiki_session_v01.py', 'scripts/test_verify_tpami_main_wiki_session_v01.py',
          'scripts/freeze_tpami_main_wiki_v01.py', 'scripts/analyze_tpami_lr_pilot_v01b.py',
          'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py',
          'protocol/wiki_batch2_design_v01.json', 'protocol/wiki_batch2_freeze_record_v01.json',
          'protocol/tpami_analysis_plan_v01_draft_at_batch2_freeze.json')
RUNNER_LINE = "DESIGN_SHA = None  # written when the design is frozen; the runner refuses to run real jobs without it\n"
PLAN_LINE = "PLAN_SHA = None      # written when the plan is frozen\n"
SCORER_LINE = "SCORER_SHA = None    # written when the plan is frozen\n"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def replaced(text, old, new, name):
    require(text.count(old) == 1, f'Expected exactly one occurrence in {name}: {old.strip()}')
    return text.replace(old, new)


def main():
    """Everything is computed in memory and checked first; files are written only at the end, the record last."""
    require(not RECORD.exists(), 'Already frozen: ' + str(RECORD))
    missing = [p for p in OTHERS if not (ROOT / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    batch2 = json.loads((ROOT / 'protocol/wiki_batch2_freeze_record_v01.json').read_text())
    require(sha(ROOT / 'protocol/tpami_analysis_plan_v01_draft_at_batch2_freeze.json') == batch2['files']['protocol/tpami_analysis_plan_v01.json'],
            'The saved plan draft is not the draft recorded at the batch-2 freeze')
    design, plan = json.loads(DESIGN.read_text()), json.loads(PLAN.read_text())
    require(design['status'] == 'draft_not_frozen' and plan['status'] == 'draft_not_frozen', 'Design or plan is not a draft')
    pilot = json.loads(PILOT_RESULT.read_text())
    require(pilot['status'] == 'pilot_analysis_complete' and pilot['analysis_sha256'] == sha(PILOT_ANALYSIS)
            and pilot['runner_sha256'] == sha(PILOT_RUNNER), 'Pilot result is not bound to the local pilot analysis and runner')
    utc = datetime.now(timezone.utc).isoformat()
    lrs, flags = dict(design['learning_rates']), {}
    require(lrs['chronos2'] == pilot['selection']['chronos2']['learning_rate'] == 1e-06, 'Chronos-2 learning rate differs')
    for family in ('timesfm25', 'moirai2', 'tirex'):
        sel = pilot['selection'][family]
        flags[family] = sel.get('flag')
        lr = sel['learning_rate']
        require((lr is None) == (flags[family] == 'no_admissible_learning_rate'), 'Unexpected pilot selection for ' + family)
        lrs[family] = None if lr is None else float(lr)
    design.update(status='frozen_before_main_grid_execution', frozen_utc=utc, learning_rates=lrs, learning_rate_flags=flags,
                  learning_rate_pilot_result=dict(path='evidence/TPAMI_LR_PILOT_RESULT_v01b.json', sha256=sha(PILOT_RESULT)),
                  families_not_run=[f for f, lr in lrs.items() if lr is None])
    design_text = json.dumps(design, indent=1) + '\n'
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    runner_text = replaced(RUNNER.read_text(), RUNNER_LINE,
                           f"DESIGN_SHA = '{design_sha}'  # frozen design (protocol/tpami_main_wiki_freeze_record_v01.json)\n", RUNNER.name)
    scorer_sha = sha(SCORER)
    plan.update(status='frozen_before_main_grid_predictions', frozen_utc=utc)
    plan['scorer']['sha256'] = scorer_sha
    plan_text = json.dumps(plan, indent=1) + '\n'
    plan_sha = hashlib.sha256(plan_text.encode()).hexdigest()
    analysis_text = replaced(ANALYSIS.read_text(), PLAN_LINE, f"PLAN_SHA = '{plan_sha}'  # frozen plan\n", ANALYSIS.name)
    analysis_text = replaced(analysis_text, SCORER_LINE, f"SCORER_SHA = '{scorer_sha}'  # frozen scorer\n", ANALYSIS.name)
    h = lambda text: hashlib.sha256(text.encode()).hexdigest()
    record = dict(record_id='tpami_main_wiki_freeze_record_v01', created_utc=utc,
                  design=dict(path='protocol/tpami_main_wiki_design_v01.json', sha256=design_sha),
                  learning_rates=lrs, learning_rate_flags=flags, families_not_run=design['families_not_run'],
                  runner_sha256=h(runner_text), plan_sha256=plan_sha, scorer_sha256=scorer_sha, analysis_script_sha256=h(analysis_text),
                  pilot_result_sha256=sha(PILOT_RESULT), input_manifests=design['input_manifests'],
                  files={p: sha(ROOT / p) for p in OTHERS},
                  note=('Frozen before any main-grid prediction. The analysis script refuses to run unless its SHA-256 equals '
                        'analysis_script_sha256 here; later changes to any file above are deviations reported with both versions.'))
    for path, text in ((DESIGN, design_text), (RUNNER, runner_text), (PLAN, plan_text), (ANALYSIS, analysis_text),
                       (RECORD, json.dumps(record, indent=1) + '\n')):
        path.write_text(text)
    require(sha(DESIGN) == design_sha and sha(PLAN) == plan_sha and sha(RUNNER) == record['runner_sha256']
            and sha(ANALYSIS) == record['analysis_script_sha256'], 'Written files differ from the recorded hashes')
    print(json.dumps(dict(design_sha256=design_sha, plan_sha256=plan_sha, learning_rates=lrs, flags=flags,
                          record_sha256=sha(RECORD)), indent=1))


if __name__ == '__main__':
    main()
