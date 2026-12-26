"""Registration record of the same-date control in every station world (E2) (protocol/station_same_date_registration_record_v01.json),
written once, after the OSF registration of the design, readings and code (the nineteenth addendum to osf.io/f8up7) has been read
back as effective, and before any training session of the study. The steps of scripts/record_persistence_wiki_registration_v01.py,
with the files of this study; the helpers of scripts/record_gradpred_trainmode_registration_v01.py are used.

Input: a JSON file with what was read back from the OSF API, as for the earlier records. The script checks the local state with
the checks of the archive builder (scripts/build_osf_addendum_station_same_date_v01.checked); that the local package is the one
built from the two freeze records; that the archived files have the SHA-256 and size of the local files, one revision each, and
were uploaded after the second freeze; that the registered title, description and summary have the SHA-256 of the prepared form
(after deleting the punctuation marks that the read-back declares as missing, as the earlier records allow); that the
registration is approved and embargoed with nothing pending and is the twentieth and newest registration of the project (f8up7
and nineteen addenda); and the order second freeze < upload <= registered <= read-back <= record. The registered time is the
time the session verifier takes as --registered-utc. Then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_station_same_date_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_osf_addendum_station_same_date_v01 as B
import record_gradpred_trainmode_registration_v01 as RG

F1 = B.F1
REGISTRATION = 'protocol/station_same_date_registration_record_v01.json'
ADDENDUM = 'osf_addendum_station_same_date_v01'
ZIP_NAME = B.ZIP.name
ARCHIVED = {ZIP_NAME: f'{ADDENDUM}/{ZIP_NAME}', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
EARLIER = ('f8up7',) + tuple(B.EARLIER)
require, file_sha, text_sha, utc = RG.require, RG.file_sha, RG.text_sha, RG.utc


def record(readback, now=None):
    root = ROOT
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    rec1, rec2, d, bundle, dry = B.checked()
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    m = RG.OSF_URL.match(rb.get('url', ''))
    require(m is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    regs = list(rb['registrations'])
    require(regs == list(EARLIER) + [m.group(1)] and len(set(regs)) == len(regs),
            'The registration is not the twentieth and newest registration of the project (f8up7 and nineteen addenda)')
    wrong = [k for k, v in RG.STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    local = {p: file_sha(root / p) for p in LOCAL}
    manifest = json.loads((root / f'{ADDENDUM}/MANIFEST.json').read_text(encoding='utf-8'))
    require(manifest['zip']['sha256'] == local[ARCHIVED[ZIP_NAME]] and manifest['texts_sha256']['README.md'] == local[ARCHIVED['README.md']]
            and manifest['texts_sha256']['OSF_ADDENDUM_TEXT_en.md'] == local[f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md']
            and manifest['design_sha256'] == rec1['design']['sha256'] and manifest['first_freeze_record_sha256'] == file_sha(root / F1.RECORD)
            and manifest['second_freeze_record_sha256'] == file_sha(root / B.SECOND)
            and manifest['frozen_utc'] == dict(first=rec1['created_utc'], second=rec2['created_utc'])
            and manifest['this_addendum'] == len(EARLIER) and manifest['earlier_addenda'] == list(EARLIER[1:]),
            'The local package is not the one built from the two freeze records')
    differ = [n for n, p in ARCHIVED.items() if rb['files'][n]['sha256'] != local[p] or rb['files'][n]['versions'] != 1
              or rb['files'][n]['size'] != (root / p).stat().st_size]
    require(not differ, 'Archived files differ from the local files or have more than one revision: ' + ', '.join(differ))
    sections = RG.text_sections(root / f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    registered = {k: RG.without(s, rb['text'][k].get('deleted_from_prepared', [])) for k, s in sections.items()}
    differ = [k for k, s in registered.items() if rb['text'][k]['sha256'] != text_sha(s) or rb['text'][k]['chars'] != len(s)]
    require(not differ, 'The registered texts differ from the prepared form: ' + ', '.join(differ))
    require(text_sha(rb['data_access_statement']) == rb['data_access_statement_sha256'], 'The statement on data access is not the one read back')
    t = now or datetime.now(timezone.utc)
    uploads = [utc(f['uploaded_utc']) for f in rb['files'].values()]
    order = [utc(rec2['created_utc']), min(uploads), max(uploads), utc(rb['registered_utc']), utc(rb['read_back_utc']), t]
    require(order[0] < order[1] and all(a <= b for a, b in zip(order[2:], order[3:])) and order[2] <= order[3],
            'Order required: second freeze < upload <= registered <= read-back <= record')
    missing = [f"the '{x['char']}' after '{sections[k][max(0, x['index'] - 14):x['index']]}'"
               for k in sections for x in rb['text'][k].get('deleted_from_prepared', [])]
    texts = ('The registered title, description and summary are the prepared texts.' if not missing else
             'The registered texts are the prepared texts, except that they lack ' + ' and '.join(missing)
             + ' (remote_check.text, deleted_from_prepared); deleting these marks from the prepared texts gives the SHA-256 of the registered '
             'ones, so their wording is otherwise identical.')
    rec = dict(
        record_id='station_same_date_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='nineteenth',
        registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[3].isoformat(), read_back_utc=order[4].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=len(regs),
        freeze_records=dict(first=dict(path=F1.RECORD, sha256=file_sha(root / F1.RECORD), created_utc=rec1['created_utc'],
                                       design=rec1['design'], inputs_manifest_sha256=rec1['inputs_manifest_sha256']),
                            second=dict(path=B.SECOND, sha256=file_sha(root / B.SECOND), created_utc=rec2['created_utc'], files=len(rec2['files']))),
        session_bundle=dict(zip=bundle['zip'], sha256=bundle['zip_sha256'], notebooks=bundle['notebooks']),
        files=local, remote_check=dict(files=rb['files'], text=rb['text'], registrations=regs, source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        verifier_registered_utc=order[3].isoformat(),
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, with no approval or '
              'withdrawal pending and archiving finished. The archived files were not downloaded: the comparison rests on the SHA-256 that OSF '
              'reports for them. ' + texts + ' No export of a session of the study had been opened when this record was written; '
              'verifier_registered_utc is the time the session verifier takes as --registered-utc.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


if __name__ == '__main__':
    rec = record(sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
