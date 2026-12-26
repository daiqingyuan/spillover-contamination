"""Freeze the session verifier and the analysis script of the same-date control in every station world (E2; second freeze
record), before any export of a session is opened.

Requires the first freeze record with every file it pins unchanged, the formal session bundle built from the frozen design,
inputs and runner, and no export, run copy, verification record or result of a session. Runs the analysis script on the
bridge worlds (dry run, written once to evidence/station_same_date_v01/dry_run/analysis_dry_run_v01.json: the registered
sessions only; in every family and domain the per-world values must equal control_bridge of the registered results), runs the
tests of the verifier and of the analysis, and writes protocol/station_same_date_analysis_freeze_record_v01.json.
Usage: python3 scripts/freeze_station_same_date_analysis_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, platform, subprocess, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_station_same_date_v01 as F1

RECORD = 'protocol/station_same_date_analysis_freeze_record_v01.json'
ANALYSIS, VERIFIER = 'scripts/analyze_station_same_date_v01.py', 'scripts/verify_station_same_date_session_v01.py'
FILES = (VERIFIER, ANALYSIS, 'scripts/test_verify_station_same_date_session_v01.py', 'scripts/test_analyze_station_same_date_v01.py',
         'scripts/freeze_station_same_date_analysis_v01.py')
TESTS = FILES[2:4]
BUNDLE = 'dist/station_same_date_bundle_manifest_v01.json'
DRY_RUN = 'evidence/station_same_date_v01/dry_run/analysis_dry_run_v01.json'
RESULT_FOLDERS = ('exports', 'run_copies', 'sessions', 'analysis')
require, sha = F1.require, F1.sha


def bundle_state(root, rec1):
    """The formal session bundle: built from the frozen design, inputs, runner and builder; the ZIP and the notebooks as listed."""
    man = json.loads((root / BUNDLE).read_text())
    require(man['draft'] is False and man['design_frozen'] is True and man['design_sha256'] == rec1['design']['sha256']
            and man['inputs_manifest_sha256'] == rec1['inputs_manifest_sha256'] and man['builder_sha256'] == rec1['files'][F1.BUNDLER]
            and man['files'][F1.RUNNER] == rec1['files'][F1.RUNNER], 'The session bundle was not built from the frozen design, inputs, runner and builder')
    require(sha(root / 'dist' / man['zip_name']) == man['zip_sha256'], 'The session bundle differs from its manifest')
    changed = [n for n, h in man['notebooks'].items() if not (root / 'notebooks' / n).is_file() or sha(root / 'notebooks' / n) != h]
    require(not changed, 'Notebooks differ from the bundle manifest: ' + ', '.join(changed))
    return dict(zip=man['zip_name'], zip_sha256=man['zip_sha256'], zip_bytes=man['zip_bytes'], manifest=dict(path=BUNDLE, sha256=sha(root / BUNDLE)),
                files=len(man['files']), notebooks=man['notebooks'], sessions=man['sessions'])


def freeze(root=ROOT, now=None, tests=True):
    root = Path(root)
    require(not (root / RECORD).exists(), 'Already frozen: ' + RECORD)
    rec1 = json.loads((root / F1.RECORD).read_text())
    changed = [p for p, h in rec1['files'].items() if sha(root / p) != h]
    require(not changed and sha(root / F1.DESIGN) == rec1['design']['sha256'], 'Files of the first freeze record changed: ' + ', '.join(changed))
    for dom, h in rec1['inputs_manifest_sha256'].items():
        require(sha(root / rec1['inputs'][dom]['path'] / 'manifest.json') == h, 'The manifest of the same-date inputs changed: ' + dom)
    missing = [p for p in FILES if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    existing = [f for f in RESULT_FOLDERS if (root / 'evidence/station_same_date_v01' / f).exists()]
    require(not existing, 'An export, run copy, verification record or result of a session exists: ' + ', '.join(existing))
    bundle = bundle_state(root, rec1)
    require(not (root / DRY_RUN).exists(), 'The dry run exists already: ' + DRY_RUN)
    run = subprocess.run([sys.executable, '-B', str(root / ANALYSIS), '--dry-run'], capture_output=True, text=True)
    require(run.returncode == 0, 'The dry run stopped: ' + (run.stdout + run.stderr)[-1500:])
    dry = json.loads((root / DRY_RUN).read_text())
    cells = {k: v['largest_difference_from_registered_control_bridge'] for k, v in dry['cells'].items()}
    require(dry['analysis_script_sha256'] == sha(root / ANALYSIS) and dry['design_sha256'] == rec1['design']['sha256'] and len(cells) == 8
            and max(cells.values()) <= 1e-12, 'The dry run is not that of the frozen design and of this analysis script, or differs from the registered values')
    summary = None
    if tests:
        out = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *TESTS], cwd=root, capture_output=True, text=True)
        require(out.returncode == 0, 'The tests do not pass: ' + out.stdout[-1500:])
        summary = out.stdout.strip().splitlines()[-1]
    utc = now or datetime.now(timezone.utc).isoformat()
    record = dict(
        record_id='station_same_date_analysis_freeze_record_v01', created_utc=utc, first_freeze_record_sha256=sha(root / F1.RECORD),
        design_sha256=rec1['design']['sha256'], files={p: sha(root / p) for p in FILES}, session_bundle=bundle,
        state='no export of a session of the study had been opened: evidence/station_same_date_v01 held no folder ' + ', '.join(RESULT_FOLDERS) + ' when this record was written',
        dry_run=dict(file=DRY_RUN, sha256=sha(root / DRY_RUN), cells=len(cells), largest_difference_from_the_registered_control_bridge=max(cells.values()),
                     note='bridge worlds only, from the registered sessions; the per-world values were known; the pooled values with intervals over four worlds are not a result of the study'),
        registered_functions='records of the frozen scorer, pooling, world bootstrap, spatial bootstrap and distance bins are those of scripts/analyze_tpami_domain_v01.py, called unchanged',
        pairs='a world enters a paired difference of a family when its records under both controls are defined; otherwise it is left out of that pair on both sides and listed',
        draws='the registered draw matrices when a set is the registered set of worlds of the domain; otherwise SeedSequence([master_seed, 60, s]) for worlds and [master_seed, 61, s] for worlds and clusters (s: 0 primary, 1 new worlds, 2 sensitivity)',
        readings='the two readings of the design as written; a reading is not read when the world-bootstrap interval of a tau it divides by includes 0',
        registration_time='the session verifier takes the time at which the registration of the design took effect and requires that every job started after it',
        tests=summary, python=platform.python_version(), numpy=np.__version__)
    (root / RECORD).write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8', newline='\n')
    return record


if __name__ == '__main__':
    out = freeze()
    print(json.dumps({k: out[k] for k in ('record_id', 'created_utc', 'session_bundle', 'dry_run', 'tests')}, indent=1)[:2500])
