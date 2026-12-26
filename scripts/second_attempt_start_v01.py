"""Start record of the second attempt of the station domains (protocol/station_second_attempt_v01.json): draft, not frozen.

Written once, exclusively, before any formal step of the second attempt, after these checks: the rules frozen and their
registration recorded, effective and remotely checked; the gate record of the first attempt as the rules name it; no
output of a later step (emulation, training, domain-run freeze). Later calls return the record after checking it.
Usage: python3 second_attempt_start_v01.py            # writes the record, or prints the existing one
"""
from datetime import datetime, timezone
from pathlib import Path
import json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA

require = SA.require


def start_record(root=ROOT, now=None):
    root = Path(root)
    path = root / SA.START_RECORD
    if path.exists():
        return SA.start_state(root)
    fr, reg = SA.rules_state(root)
    gate = SA.gate_of_first_attempt(root)
    later = SA.later_outputs(root)
    require(not later, 'Outputs of later steps exist; the second attempt cannot start: ' + ', '.join(later))
    t = now or datetime.now(timezone.utc)
    require(SA.utc(reg['remote_check']['verified_utc']) < t, 'The start is not later than the remote check of the registration')
    rec = dict(record_id=SA.START_ID, created_utc=t.isoformat(),
               registration=dict(path=SA.REGISTRATION, sha256=SA.file_sha(root / SA.REGISTRATION), url=reg['url'], effective_utc=reg['effective_utc'],
                                 verified_utc=reg['remote_check']['verified_utc']),
               rules_freeze_record_sha256=SA.file_sha(root / SA.FREEZE_RECORD), gate_record=dict(path=SA.GATE_RECORD, sha256=gate['sha256'], case=gate['case']),
               later_outputs_present=later, environment=SA.environment(),
               note='Written once, before any formal step of the second attempt of the station domains; never changed afterwards.')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:                 # written by a simultaneous first call
        return SA.start_state(root)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(rec, indent=1) + '\n')
    return rec


if __name__ == '__main__':
    print(json.dumps(start_record(ROOT), indent=1))
