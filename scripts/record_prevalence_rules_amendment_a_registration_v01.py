"""Registration record of amendment A of the implementation rules of the prevalence study
(protocol/prevalence_rules_amendment_a_registration_record_v01.json), written once, after the OSF registration of amendment A
(the twelfth addendum) has been read back as effective and before any identification, classification or similarity
computation on real data (scripts/prevalence_run_v01.py refuses to run without it).

Input: a JSON file with what was read back from the OSF API, in the form used for the registration of the rules
(scripts/record_prevalence_rules_registration_v01.py): the registration's URL, its registered time, the time of the read-back,
its state, the embargo end, the number of registrations in the project, the SHA-256 of the registered title, description and
summary, the SHA-256 that OSF reports for the two archived files with their sizes and revisions, the source of the read-back,
the statement on data access, the licence, subjects and tags. The script checks that amendment A verifies
(amend_prevalence_rules_v01.verify_amended()); that no output of the run exists; that the local package is the one built for
the amendment record; that the archived files have the SHA-256 of the local files and one revision each; that the registered
texts have the SHA-256 of the prepared form; that the registration is approved and embargoed with nothing pending, is not the
registration of the rules and is the thirteenth registration of the project (f8up7 and twelve addenda); and the order
amendment record < registered <= read-back <= record. Then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_prevalence_rules_amendment_a_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

REGISTRATION = 'protocol/prevalence_rules_amendment_a_registration_record_v01.json'
ADDENDUM = 'osf_addendum_prevalence_rules_amendment_a_v01'
ZIP_NAME = 'Prevalence_rules_amendment_a_v01.zip'
ARCHIVED = {ZIP_NAME: f'{ADDENDUM}/{ZIP_NAME}', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
REGISTRATIONS_IN_PROJECT = 13
require = FZ.require
utc = REG.utc


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def record(root, readback, now=None):
    root = Path(root)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    present = [p for p in AM.OUTPUTS if (root / p).exists()]
    require(not present, 'Outputs of the run exist before the registration record of amendment A: ' + ', '.join(present))
    amended = AM.verify_amended(root)
    arec = json.loads((root / AM.RECORD).read_text(encoding='utf-8'))
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    require(REG.OSF_URL.match(rb.get('url', '')) is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    rules_url = arec['amends']['registration_record']['url']
    require(rb['url'] != rules_url, 'The URL is that of the registration of the rules')
    t = now or datetime.now(timezone.utc)
    order = [utc(arec['created_utc']), utc(rb['registered_utc']), utc(rb['read_back_utc']), t]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: amendment record < registered <= read-back <= record')
    wrong = [k for k, v in REG.STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    require(rb['registrations_in_project'] == REGISTRATIONS_IN_PROJECT,
            f"{rb['registrations_in_project']} registrations in the project; {REGISTRATIONS_IN_PROJECT} expected (f8up7 and twelve addenda)")
    local = {p: FZ.file_sha(root / p) for p in LOCAL}
    manifest = json.loads((root / f'{ADDENDUM}/MANIFEST.json').read_text(encoding='utf-8'))
    require(manifest['zip']['sha256'] == local[ARCHIVED[ZIP_NAME]] and manifest['readme_sha256'] == local[ARCHIVED['README.md']]
            and manifest['amendment_record']['sha256'] == FZ.file_sha(root / AM.RECORD),
            'The local package is not the one built for the amendment record')
    differ = [n for n, p in ARCHIVED.items() if rb['files'][n]['sha256'] != local[p] or rb['files'][n]['versions'] != 1]
    require(not differ, 'Archived files differ from the local files or have more than one revision: ' + ', '.join(differ))
    sections = REG.text_sections(root / f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    differ = [k for k, s in sections.items() if rb['text'][k]['sha256'] != text_sha(s)]
    require(not differ, 'The registered texts differ from the prepared form: ' + ', '.join(differ))
    rec = dict(
        record_id='prevalence_rules_amendment_a_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='twelfth', amends=rules_url,
        implements='https://osf.io/suy6g', registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[1].isoformat(), read_back_utc=order[2].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=rb['registrations_in_project'],
        amendment_record=dict(path=AM.RECORD, sha256=FZ.file_sha(root / AM.RECORD), created_utc=arec['created_utc']),
        amended=amended['scripts'], files=local,
        remote_check=dict(files=rb['files'], text=rb['text'], source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, '
              'with no approval or withdrawal pending and archiving finished. The archived files were not downloaded: the '
              'comparison rests on the SHA-256 that OSF reports for them. scripts/prevalence_run_v01.py runs only with this '
              'record, the registration record of the rules and the files of the amendment record.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record of amendment A exists, the amendment verifies, and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'Amendment A has no registration record')
    AM.verify_amended(root)
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in list(rec['files'].items()) + list(rec['amended'].items()) if FZ.file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    require(rec['amendment_record']['sha256'] == FZ.file_sha(root / AM.RECORD), 'The amendment record changed')
    return dict(record=REGISTRATION, sha256=FZ.file_sha(root / REGISTRATION), url=rec['registration_url'],
                read_back_utc=rec['read_back_utc'])


if __name__ == '__main__':
    rec = record(ROOT, sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=FZ.file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
