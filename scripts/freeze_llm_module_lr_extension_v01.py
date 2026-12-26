"""Freeze the design of the learning-rate extension of the language-model pilot, before any training of the extension.

  1. protocol/llm_module_lr_extension_design_v01.json: status frozen_before_extension_training, frozen_utc
  2. scripts/run_llm_module_lr_extension_v01.py: DESIGN_SHA set
  3. protocol/llm_module_lr_extension_freeze_record_v01.json: design, runner, verifier and the other files below
Refuses unless the pins of the design equal the files of the frozen pilot (design, freeze record, runner, verifier, worlds
manifest and the two stage-A worlds), the three pilot sessions are verified and passed with the pinned records, their run
copies hold the three jobs that are compared across sessions, and G1 passed. Refuses when a bundle or a result of the
extension exists. Everything is checked first; the files are written at the end, the record last.
Usage: python3 scripts/freeze_llm_module_lr_extension_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/llm_module_lr_extension_design_v01.json'
RUNNER = 'scripts/run_llm_module_lr_extension_v01.py'
VERIFIER = 'scripts/verify_llm_module_lr_extension_v01.py'
RECORD = 'protocol/llm_module_lr_extension_freeze_record_v01.json'
OTHERS = ('scripts/build_llm_module_lr_extension_colab_v01.py', 'scripts/build_llm_module_pilot_colab_v01.py', 'scripts/build_tpami_lr_pilot_colab_v01.py',
          'scripts/build_scientific_colab_bundle_v01.py', 'scripts/build_controlled_colab_bundle_v02.py',
          'scripts/test_run_llm_module_lr_extension_v01.py', 'scripts/test_verify_llm_module_lr_extension_v01.py', 'scripts/test_build_llm_module_lr_extension_colab_v01.py',
          'scripts/freeze_llm_module_lr_extension_v01.py', 'scripts/test_freeze_llm_module_lr_extension_v01.py',
          'protocol/llm_module_pilot_worlds_design_v01.json', 'protocol/llm_module_pilot_worlds_freeze_record_v01.json')
RUNNER_LINE = "DESIGN_SHA = None      # written when the extension design is frozen\n"
LATER = ('dist/pretraining_exposure_llm_lr_extension_v01.zip', 'dist/llm_lr_extension_bundle_manifest_v01.json', 'evidence/llm_module_v01/lr_extension')
PILOT_COPIES = 'evidence/llm_module_v01/pilot/run_copies'
WORLD_FILES = ('world_metadata.json', 'arrays.npz')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pilot_state(root, x):
    """The frozen pilot and its verified sessions are the ones that the design pins; returns what the record keeps of them."""
    b = x['base']
    for key in ('pilot_design', 'pilot_freeze_record', 'pilot_runner', 'pilot_verifier', 'pilot_g1_result'):
        require((root / b[key]).is_file() and sha(root / b[key]) == b[key + '_sha256'], 'A file of the pilot differs from its pin in the design: ' + b[key])
    pfr, d = json.loads((root / b['pilot_freeze_record']).read_text()), json.loads((root / b['pilot_design']).read_text())
    require(pfr['design']['sha256'] == b['pilot_design_sha256'] and pfr['runner_sha256'] == b['pilot_runner_sha256'] and pfr['verifier_sha256'] == b['pilot_verifier_sha256']
            and pfr['worlds']['manifest_sha256'] == b['worlds_manifest_sha256'] == d['input_pins']['worlds_manifest_sha256'], 'The pins of the design are not those of the pilot freeze record')
    folder = root / d['worlds']['folder']
    require(sha(folder / 'manifest.json') == b['worlds_manifest_sha256'], 'The worlds manifest differs from its pin')
    man = json.loads((folder / 'manifest.json').read_text())
    for w in x['worlds']:
        for name in WORLD_FILES:
            require(sha(folder / w / name) == man['files'][f'{w}/{name}'], f'A world file differs from the worlds manifest: {w}/{name}')
    grid = d['learning_rate_rule']['grid']
    require(x['grid_union'] == x['grid_extension'] + grid and max(x['grid_extension']) < min(grid) and x['worlds'] == ['pilot_01', 'pilot_02'] and x['policies'] == ['C', 'Z'],
            'Grid, worlds or policies of the design are not an extension of stage A of the pilot')
    g1 = json.loads((root / b['pilot_g1_result']).read_text())
    require(g1['g1_passed'] is True and g1['design_sha256'] == b['pilot_design_sha256'], 'G1 of the pilot did not pass under the pinned pilot design')
    require(set(x['pilot_sessions']) == set(d['families']), 'The pilot sessions of the design are not the families of the pilot')
    kept = {}
    for family, pin in x['pilot_sessions'].items():
        path = root / pin['verification_record']
        require(path.is_file() and sha(path) == pin['verification_record_sha256'], 'A pilot verification record differs from its pin: ' + family)
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed' and rec['family'] == family and rec['run_id'] == pin['run_id'] and rec['design_sha256'] == b['pilot_design_sha256']
                and rec['selection']['selected_lr'] == pin['selected_lr'] and [r['lr'] for r in rec['selection']['table']] == grid, 'Not the passed pilot session of the pin: ' + family)
        for job in [f'f_eval_{family}_{w}' for w in x['worlds']] + [f"train_{family}_{x['worlds'][0]}_C_lr0"]:
            result = root / PILOT_COPIES / rec['run_id'] / 'out/jobs' / job / 'result.json'
            require(result.is_file() and sha(result) == rec['result_sha256'][job], 'A job of the verified pilot run copy is missing or changed: ' + job)
        kept[family] = dict(run_id=rec['run_id'], verification_record_sha256=pin['verification_record_sha256'], gpu=rec['gpu'])
    return kept


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    missing = [p for p in (DESIGN, RUNNER, VERIFIER) + OTHERS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [p for p in LATER if (root / p).exists()]
    require(not existing, 'The freeze precedes the bundle and every result of the extension: ' + ', '.join(existing))
    x = json.loads((root / DESIGN).read_text())
    require(x['status'] == 'draft_not_frozen' and x['frozen_utc'] is None, 'The extension design is not a draft')
    pilot = pilot_state(root, x)
    runner = (root / RUNNER).read_text()
    require(runner.count(RUNNER_LINE) == 1, 'No line to pin in the runner')
    utc = now or datetime.now(timezone.utc).isoformat()
    x.update(status='frozen_before_extension_training', frozen_utc=utc)
    design_text = json.dumps(x, indent=1, ensure_ascii=False) + '\n'
    design_sha = hashlib.sha256(design_text.encode()).hexdigest()
    runner_text = runner.replace(RUNNER_LINE, f"DESIGN_SHA = '{design_sha}'      # frozen extension design ({RECORD})\n")
    record = dict(record_id='llm_module_lr_extension_freeze_record_v01', created_utc=utc, design=dict(path=DESIGN, sha256=design_sha),
                  runner_sha256=hashlib.sha256(runner_text.encode()).hexdigest(), verifier_sha256=sha(root / VERIFIER), base=x['base'], pilot_sessions=pilot,
                  files={p: sha(root / p) for p in OTHERS},
                  note=('Frozen after the pilot sessions were verified and G1 was decided, before any training of the extension. The extension runner refuses real '
                        'jobs unless the design SHA-256 equals DESIGN_SHA and the pilot design, runner and worlds are the pinned ones; the verifier refuses to '
                        'run unless design, runner and verifier equal the values here.'))
    for rel, text in ((DESIGN, design_text), (RUNNER, runner_text), (RECORD, json.dumps(record, indent=1) + '\n')):
        (root / rel).write_text(text, encoding='utf-8', newline='\n')
    require(sha(root / DESIGN) == design_sha and sha(root / RUNNER) == record['runner_sha256'], 'Written files differ from the recorded hashes')
    return record


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
