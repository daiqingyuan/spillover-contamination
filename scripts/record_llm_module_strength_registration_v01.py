"""Registration record of E4, the language-model module with ten times the learning rates
(protocol/llm_module_strength_registration_record_v01.json), written once, after the OSF registration of its design, reading
rules and code (the fifteenth addendum to osf.io/f8up7) has been read back as effective, and before any session of E4.

Input: a JSON file with what was read back from the OSF API: the registration's URL, its registered time, the time of the
read-back, its state, the embargo end, the registrations of the project in order of registration, the SHA-256 that OSF reports
for the two archived files with their sizes, revisions and upload times, the SHA-256 and length of the registered title,
description and summary, the statement on data access with its SHA-256, the source of the read-back and the metadata.
The script checks that the freeze of E4 verifies (scripts/freeze_llm_module_strength_v01.py, verify_frozen); that no evidence of
E4 exists; that the local package is the one built for the freeze; that the archived files have the SHA-256 and size of the
local files, one revision each, and were uploaded after the freeze; that the registered title, description and summary have the
SHA-256 of the prepared form, after deleting the punctuation marks that the read-back declares as missing (each declared mark
must be one of . , ; : at that position of the prepared text); that the registration is approved and embargoed with nothing
pending and is the sixteenth and newest registration of the project (f8up7 and fifteen addenda); and the order
freeze < upload <= registered <= read-back <= record. Then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_llm_module_strength_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_llm_module_strength_v01 as FZ  # noqa: E402
import record_gradpred_intensity_registration_v01 as RG  # noqa: E402

REGISTRATION = 'protocol/llm_module_strength_registration_record_v01.json'
EVIDENCE = 'evidence/llm_strength_v01'
ADDENDUM = 'osf_addendum_llm_strength_v01'
ZIP_NAME = 'Llm_strength_addendum_v01.zip'
ARCHIVED = {ZIP_NAME: f'{ADDENDUM}/{ZIP_NAME}', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
EARLIER = RG.EARLIER + ('urhs2',)
require, file_sha, text_sha, utc, without, text_sections = RG.require, RG.file_sha, RG.text_sha, RG.utc, RG.without, RG.text_sections
STATE = RG.STATE


def record(root, readback, now=None):
    root = Path(root)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    require(not (root / EVIDENCE).exists(), EVIDENCE + ' exists: the record is written before any session of E4')
    fr = FZ.verify_frozen(root)
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    m = RG.OSF_URL.match(rb.get('url', ''))
    require(m is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    regs = list(rb['registrations'])
    require(regs == list(EARLIER) + [m.group(1)] and len(set(regs)) == len(regs),
            'The registration is not the sixteenth and newest registration of the project (f8up7 and fifteen addenda)')
    wrong = [k for k, v in STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    local = {p: file_sha(root / p) for p in LOCAL}
    manifest = json.loads((root / f'{ADDENDUM}/MANIFEST.json').read_text(encoding='utf-8'))
    require(manifest['zip']['sha256'] == local[ARCHIVED[ZIP_NAME]]
            and manifest['texts_sha256']['README.md'] == local[ARCHIVED['README.md']]
            and manifest['texts_sha256']['OSF_ADDENDUM_TEXT_en.md'] == local[f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md']
            and manifest['design_sha256'] == fr['design']['sha256'] and manifest['freeze_record_sha256'] == file_sha(root / FZ.RECORD)
            and manifest['frozen_utc'] == fr['created_utc'] and manifest['this_addendum'] == 15, 'The local package is not the one built for the freeze')
    differ = [n for n, p in ARCHIVED.items() if rb['files'][n]['sha256'] != local[p] or rb['files'][n]['versions'] != 1
              or rb['files'][n]['size'] != (root / p).stat().st_size]
    require(not differ, 'Archived files differ from the local files or have more than one revision: ' + ', '.join(differ))
    sections = text_sections(root / f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    registered = {k: without(s, rb['text'][k].get('deleted_from_prepared', [])) for k, s in sections.items()}
    differ = [k for k, s in registered.items() if rb['text'][k]['sha256'] != text_sha(s) or rb['text'][k]['chars'] != len(s)]
    require(not differ, 'The registered texts differ from the prepared form: ' + ', '.join(differ))
    require(text_sha(rb['data_access_statement']) == rb['data_access_statement_sha256'], 'The statement on data access is not the one read back')
    t = now or datetime.now(timezone.utc)
    uploads = [utc(f['uploaded_utc']) for f in rb['files'].values()]
    order = [utc(fr['created_utc']), min(uploads), max(uploads), utc(rb['registered_utc']), utc(rb['read_back_utc']), t]
    require(order[0] < order[1] and all(a <= b for a, b in zip(order[2:], order[3:])) and order[2] <= order[3],
            'Order required: freeze < upload <= registered <= read-back <= record')
    missing = [f"the '{d['char']}' after '{sections[k][max(0, d['index'] - 14):d['index']]}'"
               for k in sections for d in rb['text'][k].get('deleted_from_prepared', [])]
    texts = ('The registered title, description and summary are the prepared texts.' if not missing else
             'The registered texts are the prepared texts, except that they lack ' + ' and '.join(missing)
             + ' (remote_check.text, deleted_from_prepared); deleting these marks from the prepared texts gives the SHA-256 of the registered ones.')
    rec = dict(
        record_id='llm_module_strength_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='fifteenth',
        registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[3].isoformat(), read_back_utc=order[4].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=len(regs),
        freeze_record=dict(path=FZ.RECORD, sha256=file_sha(root / FZ.RECORD), created_utc=fr['created_utc'], design=fr['design']['path'],
                           design_sha256=fr['design']['sha256'], runner_sha256=fr['runner_sha256'], pinned_files=len(fr['files'])),
        emulation_bundle=dict(zip=manifest['bundle']['zip'], sha256=manifest['bundle']['sha256'], manifest_sha256=manifest['bundle']['manifest_sha256']),
        files=local, remote_check=dict(files=rb['files'], text=rb['text'], registrations=regs, source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, '
              'with no approval or withdrawal pending and archiving finished. The archived files were not downloaded: the '
              'comparison rests on the SHA-256 that OSF reports for them. ' + texts + ' No session of E4 had been run when this '
              'record was written; the emulation sessions start after it.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record exists, the freeze verifies, and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'E4 has no registration record')
    FZ.verify_frozen(root)
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in rec['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    require(rec['freeze_record']['sha256'] == file_sha(root / FZ.RECORD), 'The freeze record changed')
    return dict(record=REGISTRATION, sha256=file_sha(root / REGISTRATION), url=rec['registration_url'], read_back_utc=rec['read_back_utc'])


if __name__ == '__main__':
    rec = record(ROOT, sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
