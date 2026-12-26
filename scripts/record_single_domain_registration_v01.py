"""Registration record of the single-domain amendment (protocol/single_domain_amendment_registration_v01.json), written once,
after the OSF registration has become effective and before the launch record of the formal acquisitions.

Inputs: the URL of the registration; the submission time OSF shows (registered_utc); the time at which the registration
was read back from OSF as approved, no approval pending (effective_utc); and a folder with the files downloaded from the
archive of the registration: the addendum zip and README.md (osf_addendum_20261119/). The registered files are these two
and, read from the zip, the amendment and its freeze record. The record holds their local SHA-256 (files) and those of the
downloaded copies (remote_check, with the time of the check); they must be equal. Refuses when the launch record or the
registration record exists, when a downloaded file differs, when the URL is not that of an OSF registration, or when the
order amendment freeze < registered <= effective <= check fails; after writing, scripts/station_domain_set_v01.amendment_state
must accept the record.
Usage (project root): python3 scripts/record_single_domain_registration_v01.py --url https://osf.io/<id>
       --registered-utc <...+00:00> --effective-utc <...+00:00> --downloaded <folder with the downloaded zip and README.md>
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM

require = AM.require
ADDENDUM = 'osf_addendum_20261119'
ZIP_NAME = 'Single_domain_amendment_20261119.zip'
ZIP, README = f'{ADDENDUM}/{ZIP_NAME}', f'{ADDENDUM}/README.md'


def record(root, url, registered_utc, effective_utc, downloaded, now=None):
    root, downloaded = Path(root), Path(downloaded)
    require(not (root / AM.LAUNCH_RECORD).exists(), 'The launch record exists: the registration record must precede it')
    require(not (root / AM.REGISTRATION).exists(), AM.REGISTRATION + ' exists')
    require(isinstance(url, str) and AM.OSF_URL.match(url) is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    fr = json.loads((root / AM.AMENDMENT_RECORD).read_text())
    t = now or datetime.now(timezone.utc)
    order = [AM.utc(fr['created_utc']), AM.utc(registered_utc), AM.utc(effective_utc), t]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: amendment freeze < registered <= effective <= now')
    local = {p: AM.file_sha(root / p) for p in (AM.AMENDMENT, AM.AMENDMENT_RECORD, ZIP, README)}
    require(local[AM.AMENDMENT] == fr['files'][AM.AMENDMENT], 'The amendment differs from its freeze record')
    remote = {ZIP: AM.file_sha(downloaded / ZIP_NAME), README: AM.file_sha(downloaded / 'README.md')}
    with zipfile.ZipFile(downloaded / ZIP_NAME) as z:
        for p in (AM.AMENDMENT, AM.AMENDMENT_RECORD):
            remote[p] = hashlib.sha256(z.read(p)).hexdigest()
    differ = sorted(p for p in local if remote.get(p) != local[p])
    require(not differ, 'The files downloaded from OSF differ from the local files: ' + ', '.join(differ))
    rec = dict(record_id='single_domain_amendment_registration_v01', url=url, registered_utc=registered_utc, effective_utc=effective_utc,
               files=local, remote_check=dict(verified_utc=t.isoformat(), files=remote,
                                              source=(f'{ZIP_NAME} and README.md downloaded from the archive of the OSF registration; '
                                                      'the amendment and its freeze record read from that zip')),
               note=('effective_utc is the time at which the registration was read back from OSF as approved, with no approval '
                     'pending. The launch record of the formal acquisitions names this record; scripts/station_domain_set_v01.py '
                     'checks it at every use.'))
    (root / AM.REGISTRATION).write_text(json.dumps(rec, indent=1) + '\n')
    AM.amendment_state(root)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description='Registration record of the single-domain amendment')
    ap.add_argument('--url', required=True)
    ap.add_argument('--registered-utc', required=True)
    ap.add_argument('--effective-utc', required=True)
    ap.add_argument('--downloaded', type=Path, required=True)
    a = ap.parse_args(argv)
    rec = record(ROOT, a.url, a.registered_utc, a.effective_utc, a.downloaded)
    print(json.dumps(dict(record=AM.REGISTRATION, sha256=AM.file_sha(ROOT / AM.REGISTRATION), url=rec['url'],
                          verified_utc=rec['remote_check']['verified_utc']), indent=1))


if __name__ == '__main__':
    main()
