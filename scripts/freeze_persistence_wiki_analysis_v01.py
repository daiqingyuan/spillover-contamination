"""Second freeze of the persistence study: the session verifier and the analysis script (design, order).

Usage: python3 scripts/freeze_persistence_wiki_analysis_v01.py
Writes protocol/persistence_wiki_analysis_freeze_record_v01.json once. Conditions, checked here:
  - the first freeze record describes the design, the runner and the inputs that are here, and the design is frozen;
  - no export of a training session of the study has been opened: evidence/persistence_wiki_v01 holds no folder exports,
    run_copies, sessions or analysis (the rehearsal and the dry run have their own folders and are not evidence);
  - the dry run of the analysis script on the registered main grid (scripts/dry_run_persistence_analysis_v01.py) was made
    with the analysis script that is here and agreed;
  - the tests of the verifier and of the analysis script pass (they use synthetic predictions only).
The verifier and the analysis script refuse to run without this record and when a file of the record has changed.
The same steps as scripts/freeze_intensity_wiki_analysis_v01.py, with the files of this study.
"""
from datetime import datetime, timezone
from pathlib import Path
import json, platform, subprocess, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_persistence_wiki_v01 as F1
import run_persistence_wiki_v01 as R
import verify_persistence_wiki_session_v01 as V

DRY_RUN = 'evidence/persistence_wiki_v01/dry_run/analysis_dry_run_v01.json'
FILES = ('scripts/verify_persistence_wiki_session_v01.py', 'scripts/analyze_persistence_wiki_v01.py',
         'scripts/test_verify_persistence_wiki_session_v01.py', 'scripts/test_analyze_persistence_wiki_v01.py',
         'scripts/freeze_persistence_wiki_analysis_v01.py', 'scripts/test_freeze_persistence_wiki_analysis_v01.py',
         'scripts/dry_run_persistence_analysis_v01.py', DRY_RUN)
TESTS = FILES[2:4]
RESULT_FOLDERS = ('exports', 'run_copies', 'sessions', 'analysis')
require, file_sha = R.require, R.file_sha


def run_tests():
    done = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'] + [str(ROOT / t) for t in TESTS],
                          capture_output=True, text=True, cwd=ROOT / 'scripts')
    lines = [x for x in done.stdout.strip().splitlines() if x.strip()]
    require(done.returncode == 0, 'The tests do not pass:\n' + done.stdout[-2000:] + done.stderr[-2000:])
    return lines[-1]


def freeze(tests=True):
    record = V.ANALYSIS_FREEZE_RECORD
    require(not record.exists(), 'The second freeze record exists')
    first = json.loads(V.FREEZE_RECORD.read_text())
    require(first['design']['sha256'] == R.DESIGN_SHA == file_sha(R.DESIGN) and first['runner']['sha256'] == file_sha(Path(R.__file__))
            and first['inputs']['manifest_sha256'] == R.INPUTS_SHA == R.inputs_manifest()[1], 'Design, runner or inputs differ from the first freeze record')
    require(R.design()['status'] == F1.STATUS, 'The design is not frozen')
    opened = [name for name in RESULT_FOLDERS if (V.EVIDENCE / name).exists()]
    require(not opened, 'Results of training sessions are present: ' + ', '.join(opened))
    missing = [p for p in FILES if not (ROOT / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    dry = json.loads((ROOT / DRY_RUN).read_text())
    require(dry['analysis_sha256'] == file_sha(ROOT / FILES[1]) and dry['script_sha256'] == file_sha(ROOT / FILES[6]),
            'The dry run was made with another analysis script')
    summary = run_tests() if tests else None
    out = dict(
        record_id='persistence_wiki_analysis_freeze_record_v01', created_utc=datetime.now(timezone.utc).isoformat(),
        first_freeze_record_sha256=file_sha(V.FREEZE_RECORD), design_sha256=R.DESIGN_SHA,
        files={p: file_sha(ROOT / p) for p in FILES},
        state='no export of a training session of the study had been opened: evidence/persistence_wiki_v01 held no folder '
              + ', '.join(RESULT_FOLDERS) + ' when this record was written',
        readings='the analysis script applies the two criteria of the design as they are written, each on its own: changed (the interval of the '
                 'difference excludes 0) and stable (the interval lies inside the margin); an interval that meets both is reported as '
                 'changed_within_stable_margin; the readings at k384 are the primary readings, those at k128 and k256 the course',
        comparison_worlds='a checkpoint is compared with k000 on the worlds where both are defined (design: a checkpoint without its control and its '
                          'policy models in a world is undefined in that world)',
        nonfinite='a training job that ends as nonfinite in the background phase keeps the checkpoints evaluated before the failure; they are '
                  'used at their checkpoints, and the later checkpoints of that world are undefined',
        registration_time='the session verifier takes the time at which the registration of the design took effect and requires that the '
                          'run started after it',
        identity='for the two half-saturation policies pooled together the baseline term of the between-group comparison cancels (the exposed '
                 'units of Z are the unexposed units of Z_complement, with one control), so the pooled recovery_G equals 1 - lambda_X and the '
                 'difference of recovery_G equals minus the difference of lambda_X; the two readings of the design are therefore one '
                 'difference read against two margins (0.10 and 0.15); both are reported as the design states',
        pooling='the pooled quantities are those of Z and Z_complement together (design); the half_pooled values of the main grid also contain '
                'policy R, which this study does not train',
        dry_run=dict(file=DRY_RUN, sha256=file_sha(ROOT / DRY_RUN),
                     result={f: dict(values_compared=v['values_compared'], max_abs_difference=v['max_abs_difference'],
                                     max_abs_recovery_G_plus_lambda_X_minus_1=v['max_abs_recovery_G_plus_lambda_X_minus_1'])
                             for f, v in dry['families'].items()},
                     text='the main-grid predictions of F, C, Z and Z_complement were put in the place of every checkpoint; the pooled values at '
                          'k000 equal those formed from the registered main-grid results of Z and Z_complement, and every later checkpoint '
                          'compares as equal to k000; no prediction of this study existed'),
        tests=summary, python=platform.python_version(), numpy=np.__version__)
    record.write_text(json.dumps(out, indent=1) + '\n')
    return out


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
