"""Freezes the from-scratch pretraining control before any treated arm is trained (draft of the freeze step; not run yet).

  1. protocol/pretrain_scratch_design_v01.json     status and frozen_utc
  2. scripts/run_pretrain_scratch_v01.py           DESIGN_SHA set
  3. protocol/pretrain_scratch_freeze_record_v01.json   the design, the scripts and tests, the corpus plan, the world pack, the
                                                   corpus digest, the Chinese design text and the state at the freeze
Refuses unless the design is a draft in the layout that the design script writes, the world pack and the corpus plan equal the
pins of the design, and nothing of the formal stages exists: the pilot choice, a registration record, formal bundles, verified
evidence sessions, pilot or analysis results. The rehearsals may exist and are recorded as not being evidence.
Usage: python3 scripts/freeze_pretrain_scratch_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN, RECORD, RUNNER = 'protocol/pretrain_scratch_design_v01.json', 'protocol/pretrain_scratch_freeze_record_v01.json', 'scripts/run_pretrain_scratch_v01.py'
RUNNER_LINE = "DESIGN_SHA = None                      # pinned by the freeze\n"
STATUS = 'frozen_before_any_formal_session'
TEXT = 'protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v07.md'
SCRIPTS = ('scripts/pretrain_scratch_v01.py', 'scripts/pretrain_scratch_corpus_v01.py', 'scripts/pretrain_scratch_data_v01.py', 'scripts/pretrain_scratch_job_v01.py',
           'scripts/pretrain_scratch_design_v01.py', 'scripts/prepare_pretrain_scratch_v01.py', 'scripts/build_pretrain_scratch_colab_v01.py',
           'scripts/verify_pretrain_scratch_session_v01.py', 'scripts/analyze_pretrain_scratch_v01.py', 'scripts/collect_pretrain_scratch_corpus_v01.py',
           'scripts/freeze_pretrain_scratch_v01.py', 'scripts/rehearse_pretrain_scratch_v01.py', 'scripts/pretrain_scratch_bootstrap_properties_v01.py')
TESTS = ('scripts/test_pretrain_scratch_v01.py', 'scripts/test_pretrain_scratch_corpus_v01.py', 'scripts/test_pretrain_scratch_data_v01.py', 'scripts/test_pretrain_scratch_job_v01.py',
         'scripts/test_run_pretrain_scratch_v01.py', 'scripts/test_build_pretrain_scratch_colab_v01.py', 'scripts/test_verify_pretrain_scratch_session_v01.py',
         'scripts/test_analyze_pretrain_scratch_v01.py', 'scripts/test_freeze_pretrain_scratch_v01.py')
BASE = ('scripts/score_tpami_wiki_v01.py', 'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
        'scripts/build_tpami_main_wiki_colab_v01.py', 'scripts/build_intensity_wiki_colab_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
        'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py') + tuple(
            f'evidence/tpami_main_wiki_v01/{f}/RECORDS.csv' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex'))
LATER = ('protocol/pretrain_scratch_pilot_choice_v01.json', 'protocol/pretrain_scratch_osf_registration_v01.json', 'evidence/pretrain_scratch_v01/pilot', 'evidence/pretrain_scratch_v01/analysis',
         'dist/pretrain_scratch_pilot_r10_bundle_manifest_v01.json', 'dist/pretrain_scratch_pilot_r100_bundle_manifest_v01.json', 'dist/pretrain_scratch_pilot_r1000_bundle_manifest_v01.json',
         'dist/pretrain_scratch_confirmatory_bundle_manifest_v01.json')
REHEARSAL = ('dist/pretrain_scratch_rehearsal_bundle_manifest_v01.json', 'evidence/pretrain_scratch_v01/sessions/rehearsal_verification.json',
             'dist/pretrain_scratch_rehearsal2_bundle_manifest_v01.json', 'evidence/pretrain_scratch_v01/sessions/rehearsal2_verification.json',
             'dist/pretrain_scratch_rehearsal3_bundle_manifest_v01.json', 'evidence/pretrain_scratch_v01/sessions/rehearsal3_verification.json',
             'evidence/pretrain_scratch_v01/BOOTSTRAP_PROPERTIES_v01.json', 'evidence/pretrain_scratch_v01/TESTS_BEFORE_FREEZE_v01.txt',
             'evidence/pretrain_scratch_v01/rehearsal_cpu_v02/RESULT.json')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(d):
    return json.dumps(d, indent=1) + '\n'


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, RUNNER, TEXT) + SCRIPTS + TESTS + BASE if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the stage records, the formal bundles and every result: ' + ', '.join(existing))
    sessions = root / 'evidence/pretrain_scratch_v01/sessions'
    formal = [p.name for p in sessions.glob('*_verification.json') if json.loads(p.read_text()).get('evidence') is not False] if sessions.exists() else []
    require(not formal, 'A verified session other than the rehearsal exists: ' + ', '.join(formal))
    text = (root / DESIGN).read_text(encoding='utf-8')
    d = json.loads(text)
    require(d['status'] == 'draft' and 'frozen_utc' not in d and dump(d) == text, 'Not a draft in the layout of the design script: ' + DESIGN)
    require(sha(root / d['corpus']['plan']) == d['corpus']['plan_sha256'], 'The corpus plan differs from the design')
    pack = json.loads((root / d['worlds']['pack'] / 'manifest.json').read_text())
    require(sha(root / d['worlds']['pack'] / 'worlds_v01.npz') == pack['worlds_sha256'] == d['worlds']['pack_sha256'], 'The world pack differs from the design')
    runner = (root / RUNNER).read_text(encoding='utf-8')
    require(runner.count(RUNNER_LINE) == 1, 'No line to pin in the runner')
    utc = now or datetime.now(timezone.utc).isoformat()
    d.update(status=STATUS, frozen_utc=utc)
    design_text = dump(d)
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    runner_text = runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{design_sha}'   # frozen design ({RECORD})\n")
    (root / DESIGN).write_text(design_text, encoding='utf-8', newline='\n')
    (root / RUNNER).write_text(runner_text, encoding='utf-8', newline='\n')
    record = dict(record_id='pretrain_scratch_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  runner=dict(path=RUNNER, sha256=hashlib.sha256(runner_text.encode()).hexdigest()), design_text=dict(path=TEXT, sha256=sha(root / TEXT)),
                  scripts={p: sha(root / p) for p in SCRIPTS}, tests={p: sha(root / p) for p in TESTS}, base_files={p: sha(root / p) for p in BASE},
                  corpus=dict(plan=d['corpus']['plan'], plan_sha256=d['corpus']['plan_sha256'], digest=d['corpus']['digest'], real=d['corpus']['real'], synthetic=d['corpus']['synthetic']),
                  world_pack=dict(path=d['worlds']['pack'], worlds_sha256=d['worlds']['pack_sha256'], manifest_sha256=sha(root / d['worlds']['pack'] / 'manifest.json')),
                  state_at_freeze=dict(
                      formal_sessions='none: no pilot session and no confirmatory session has run; no model was trained with the steps and the numbers of repeats of the design',
                      treated_arms=('engineering rehearsals and the self-test gate only (design text, section 6): (1) a CPU rehearsal with a micro model, not the study architecture, '
                                    'trained the arms C, Q and C2 on the material of world_01, world_02, world_09, world_10 and world_11 (300 steps, 3 repeats, reduced corpus) and '
                                    'recorded toy values of the pilot rule and of the readings on world_09 to world_11; an earlier run of it stopped before any result; (2) the '
                                    'self-test gate of the rehearsal sessions on a GPU trained arm Q of world_01 with the study architecture for 30 steps and kept hashes only'),
                      control_arm='on the GPU of rehearsal sessions: speed tests of 2,000 steps, a control of 3,000 steps with its repeat, and controls of the pilot worlds at the full number of steps',
                      numbers_read='listed in the design text, section 6',
                      rehearsal={p: sha(root / p) for p in REHEARSAL if (root / p).is_file()}),
                  note=('Frozen before the pilot and the confirmatory run. The runner refuses formal jobs unless the design equals DESIGN_SHA; the number of repeats is '
                        'written by scripts/analyze_pretrain_scratch_v01.py from verified pilot sessions by the rule of the design; the local tools of the formal stages refuse to run when '
                        'a frozen file differs from this record.'))
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == record['runner']['sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1)[:2500])
