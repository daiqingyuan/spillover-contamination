"""Second freeze of the exposure-intensity and dilution study: the session verifier and the analysis script (design, order).

Usage: python3 scripts/freeze_intensity_wiki_analysis_v01.py
Writes protocol/intensity_wiki_analysis_freeze_record_v01.json once. Conditions, checked here:
  - the first freeze record describes the design, the runner and the inputs that are here;
  - no export of a training session of the study has been opened: evidence/intensity_wiki_v01 holds no folder exports,
    run_copies, sessions or analysis (the rehearsal has its own folder and is not evidence);
  - the tests of the verifier and of the analysis script pass (they use synthetic predictions only).
The verifier and the analysis script refuse to run without this record and when a file of the record has changed.
"""
from datetime import datetime, timezone
from pathlib import Path
import json, platform, subprocess, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_intensity_wiki_v01 as R
import verify_intensity_wiki_session_v01 as V

FILES = ('scripts/verify_intensity_wiki_session_v01.py', 'scripts/analyze_intensity_wiki_v01.py',
         'scripts/test_verify_intensity_wiki_session_v01.py', 'scripts/test_analyze_intensity_wiki_v01.py',
         'scripts/freeze_intensity_wiki_analysis_v01.py', 'scripts/test_freeze_intensity_wiki_analysis_v01.py')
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
    require(R.design()['status'].startswith('frozen'), 'The design is not frozen')
    opened = [name for name in RESULT_FOLDERS if (V.EVIDENCE / name).exists()]
    require(not opened, 'Results of training sessions are present: ' + ', '.join(opened))
    summary = run_tests() if tests else None
    out = dict(
        record_id='intensity_wiki_analysis_freeze_record_v01', created_utc=datetime.now(timezone.utc).isoformat(),
        first_freeze_record_sha256=file_sha(V.FREEZE_RECORD), design_sha256=R.DESIGN_SHA,
        files={p: file_sha(ROOT / p) for p in FILES},
        state='no export of a training session of the study had been opened: evidence/intensity_wiki_v01 held no folder '
              + ', '.join(RESULT_FOLDERS) + ' when this record was written',
        readings='the analysis script applies the two criteria of the design as they are written, each on its own: changed (the interval of the '
                 'difference excludes 0) and stable (the interval lies inside the margin); an interval that meets both is reported as '
                 'changed_within_stable_margin and counted under both',
        comparison_worlds='a condition is compared with B on the worlds where both are defined (design: a condition without all its models in a '
                          'world is undefined in that world)',
        registration_time='the session verifier takes the time at which the registration of the design took effect and requires that the '
                          'run started after it',
        identity='for the two half-saturation policies pooled together the baseline term of the between-group comparison cancels (the exposed '
                 'units of Z are the unexposed units of Z_complement, with one control), so the pooled recovery_G equals 1 - lambda_X and the '
                 'difference of recovery_G equals minus the difference of lambda_X; the two readings of the design are therefore one '
                 'difference read against two margins (0.10 and 0.15); both are reported as the design states',
        dry_run='before this record the pooling of the analysis script was compared with the registered main-grid results by putting the '
                'main-grid predictions of C, Z and Z_complement in the place of condition B (the values agreed); no prediction of this '
                'study existed',
        tests=summary, python=platform.python_version(), numpy=np.__version__)
    record.write_text(json.dumps(out, indent=1) + '\n')
    return out


if __name__ == '__main__':
    print(json.dumps(freeze(), indent=1))
