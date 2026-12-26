"""Registration record of the prevalence design (protocol/prevalence_registration_record_v01.json), written once, after the
OSF registration has become effective and before any corpus description, training record or benchmark list is opened.

Inputs: the URL of the registration; the submission time OSF shows (registered_utc); the time at which the registration
was read back from OSF as approved, no approval pending (effective_utc); the embargo end OSF shows; and a folder with the
two files downloaded from the archive of the registration (Prevalence_design_v01.zip and README.md). The registered files
are these two and, read from the zip, the freeze record, the design, the classification script and the Chinese text. The
record holds their local SHA-256 (files) and those computed from the downloaded copies (remote_check, with the time of the
check); they must be equal, and the frozen files must be those the freeze record pins. Refuses when the record exists, when
a list folder or output exists, when the freeze does not verify, when a downloaded file differs, when the URL is not that
of an OSF registration, or when the order freeze < registered <= effective <= check fails.
Usage (project root): python3 scripts/record_prevalence_registration_v01.py --url https://osf.io/<id>
       --registered-utc <...+00:00> --effective-utc <...+00:00> --embargo-end <YYYY-MM-DD>
       --downloaded osf_addendum_prevalence_v01/downloaded_from_osf
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, re, sys, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_prevalence_design_v01 as FZ

REGISTRATION = 'protocol/prevalence_registration_record_v01.json'
ADDENDUM = 'osf_addendum_prevalence_v01'
ZIP_NAME = 'Prevalence_design_v01.zip'
ZIP, README = f'{ADDENDUM}/{ZIP_NAME}', f'{ADDENDUM}/README.md'
FROZEN = (FZ.RECORD, FZ.DESIGN, FZ.SCRIPT, FZ.TEXT)
LISTS = ('data/prevalence_v01', 'evidence/prevalence_v01')
OSF_URL = re.compile(r'^https://osf\.io/[a-z0-9]{5}$')
SECOND_CODER = 'determined on 2026-11-18, before the registration; anonymous in the registration and in the public records'

require = FZ.require


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def utc(text):
    t = datetime.fromisoformat(text)
    require(t.tzinfo is not None, f'A time with its UTC offset is required: {text}')
    return t


def record(root, url, registered_utc, effective_utc, embargo_end, downloaded, now=None):
    root, downloaded = Path(root), Path(downloaded)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    opened = [p for p in LISTS if (root / p).exists()]
    require(not opened, 'Lists or outputs exist before the registration record: ' + ', '.join(opened))
    require(isinstance(url, str) and OSF_URL.match(url) is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    FZ.verify_frozen(root)
    fr = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))
    t = now or datetime.now(timezone.utc)
    order = [utc(fr['created_utc']), utc(registered_utc), utc(effective_utc), t]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: freeze < registered <= effective <= check')
    datetime.strptime(embargo_end, '%Y-%m-%d')
    local = {p: FZ.file_sha(root / p) for p in (ZIP, README) + FROZEN}
    require(local[FZ.DESIGN] == fr['design']['sha256'] and local[FZ.SCRIPT] == fr['script']['sha256']
            and local[FZ.TEXT] == fr['text']['sha256'], 'A frozen file differs from its freeze record')
    remote = {ZIP: FZ.file_sha(downloaded / ZIP_NAME), README: FZ.file_sha(downloaded / 'README.md')}
    with zipfile.ZipFile(downloaded / ZIP_NAME) as z:
        names = set(z.namelist())
        require(all(p in names for p in FROZEN), 'The downloaded archive lacks a frozen file')
        remote.update({p: sha_bytes(z.read(p)) for p in FROZEN})
    differ = [p for p in local if remote.get(p) != local[p]]
    require(not differ, 'The files downloaded from OSF differ from the local files: ' + ', '.join(differ))
    rec = dict(
        record_id='prevalence_registration_record_v01', url=url, registered_utc=order[1].isoformat(),
        effective_utc=order[2].isoformat(), embargo_end=embargo_end,
        freeze_record=dict(path=FZ.RECORD, sha256=local[FZ.RECORD], created_utc=fr['created_utc']),
        files=local,
        remote_check=dict(verified_utc=t.isoformat(), files=remote,
                          source=f'{ZIP_NAME} and README.md downloaded from the archive of the OSF registration; the freeze record, '
                                 'the design, the classification script and the Chinese text read from that zip'),
        second_coder=SECOND_CODER,
        lists=('Corpus descriptions, training records and benchmark lists may be opened from the time of this record on; '
               'none of ' + ', '.join(LISTS) + ' existed when it was written.'),
        note=('effective_utc is the time at which the registration was read back from OSF as approved, with no approval or '
              'withdrawal pending and archiving finished. The collection of lists checks this record and verify_frozen() '
              'before it starts.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record exists, the freeze verifies, and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'The prevalence design has no registration record')
    FZ.verify_frozen(root)
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in rec['files'].items() if FZ.file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    require(rec['freeze_record']['sha256'] == FZ.file_sha(root / FZ.RECORD), 'The freeze record changed')
    return dict(record=REGISTRATION, sha256=FZ.file_sha(root / REGISTRATION), url=rec['url'], effective_utc=rec['effective_utc'])


def main():
    ap = argparse.ArgumentParser(description='Registration record of the prevalence design')
    ap.add_argument('--url', required=True)
    ap.add_argument('--registered-utc', required=True)
    ap.add_argument('--effective-utc', required=True)
    ap.add_argument('--embargo-end', required=True)
    ap.add_argument('--downloaded', type=Path, required=True)
    a = ap.parse_args()
    rec = record(ROOT, a.url, a.registered_utc, a.effective_utc, a.embargo_end, ROOT / a.downloaded)
    print(json.dumps(dict(record=REGISTRATION, sha256=FZ.file_sha(ROOT / REGISTRATION), url=rec['url'],
                          registered_utc=rec['registered_utc'], effective_utc=rec['effective_utc'],
                          verified_utc=rec['remote_check']['verified_utc']), indent=1))


if __name__ == '__main__':
    main()
