"""Registration record of the second attempt of the station domains
(protocol/station_second_attempt_registration_v01.json), written once, after the OSF registration has become effective
and before the start record of the second attempt.

Inputs: the URL of the registration; the submission time OSF shows (registered_utc); the time at which the registration
was read back from OSF as approved, no approval pending (effective_utc); and a folder with the two files downloaded
from the archive of the registration: the addendum zip and README.md (osf_addendum_second_attempt_v01/). The registered
files are these two and, read from the zip, the rules of the second attempt with their freeze record and the evaluation
protocol of the auditor methods, version v03, with its freeze record. The record holds their local SHA-256 (files) and
those of the downloaded copies (remote_check, with the time of the check); they must be equal. Refuses when the start
record or the registration record exists, when a downloaded file differs, when the URL is not that of an OSF
registration, or when the order freeze of the rules < registered <= effective <= check fails; after writing,
scripts/station_second_attempt_v01.rules_state must accept the record.
Usage (project root): python3 scripts/record_station_second_attempt_registration_v01.py --url https://osf.io/<id>
       --registered-utc <...+00:00> --effective-utc <...+00:00> --downloaded <folder with the downloaded zip and README.md>
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA

require, file_sha = SA.require, SA.file_sha
RECORD_ID = 'station_second_attempt_registration_v01'
ADDENDUM = 'osf_addendum_second_attempt_v01'
ZIP_NAME = 'Station_second_attempt_v01.zip'
ZIP, README = f'{ADDENDUM}/{ZIP_NAME}', f'{ADDENDUM}/README.md'
AUDITOR = ('protocol/auditor_methods_evaluation_v03.json', 'protocol/auditor_methods_evaluation_freeze_record_v03.json')
IN_ZIP = (SA.RULES, SA.FREEZE_RECORD) + AUDITOR


def record(root, url, registered_utc, effective_utc, downloaded, now=None):
    root, downloaded = Path(root), Path(downloaded)
    require(not (root / SA.START_RECORD).exists(), 'The start record of the second attempt exists: the registration record must precede it')
    require(not (root / SA.REGISTRATION).exists(), SA.REGISTRATION + ' exists')
    require(isinstance(url, str) and SA.OSF_URL.match(url) is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    require((root / SA.FREEZE_RECORD).is_file(), 'The rules of the second attempt are not frozen')
    fr = json.loads((root / SA.FREEZE_RECORD).read_text())
    t = now or datetime.now(timezone.utc)
    order = [SA.utc(fr['created_utc']), SA.utc(registered_utc), SA.utc(effective_utc), t]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: freeze of the rules < registered <= effective <= now')
    missing = [p for p in IN_ZIP + (ZIP, README) if not (root / p).is_file()]
    require(not missing, 'Missing local files: ' + ', '.join(missing))
    local = {p: file_sha(root / p) for p in IN_ZIP + (ZIP, README)}
    require(local[SA.RULES] == fr['files'][SA.RULES], 'The rules differ from their freeze record')
    auditor = json.loads((root / AUDITOR[1]).read_text())
    require(auditor['protocol'] == dict(path=AUDITOR[0], sha256=local[AUDITOR[0]]), 'The evaluation protocol of the auditor methods differs from its freeze record')
    remote = {ZIP: file_sha(downloaded / ZIP_NAME), README: file_sha(downloaded / 'README.md')}
    with zipfile.ZipFile(downloaded / ZIP_NAME) as z:
        for p in IN_ZIP:
            remote[p] = hashlib.sha256(z.read(p)).hexdigest()
    differ = sorted(p for p in local if remote.get(p) != local[p])
    require(not differ, 'The files downloaded from OSF differ from the local files: ' + ', '.join(differ))
    rec = dict(record_id=RECORD_ID, url=url, registered_utc=registered_utc, effective_utc=effective_utc, files=local,
               remote_check=dict(verified_utc=t.isoformat(), files=remote,
                                 source=(f'{ZIP_NAME} and README.md downloaded from the archive of the OSF registration; the rules, their '
                                         'freeze record and the evaluation protocol of the auditor methods (v03) with its freeze record '
                                         'read from that zip')),
               note=('effective_utc is the time at which the registration was read back from OSF as approved, with no approval pending. '
                     'The start record of the second attempt names this record; scripts/station_second_attempt_v01.py checks it at '
                     'every use.'))
    with open(root / SA.REGISTRATION, 'x') as f:
        f.write(json.dumps(rec, indent=1) + '\n')
    SA.rules_state(root)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description='Registration record of the second attempt of the station domains')
    ap.add_argument('--url', required=True)
    ap.add_argument('--registered-utc', required=True)
    ap.add_argument('--effective-utc', required=True)
    ap.add_argument('--downloaded', type=Path, required=True)
    a = ap.parse_args(argv)
    rec = record(ROOT, a.url, a.registered_utc, a.effective_utc, a.downloaded)
    print(json.dumps(dict(record=SA.REGISTRATION, sha256=file_sha(ROOT / SA.REGISTRATION), url=rec['url'],
                          verified_utc=rec['remote_check']['verified_utc']), indent=1))


if __name__ == '__main__':
    main()
