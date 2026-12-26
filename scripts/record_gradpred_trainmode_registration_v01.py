"""Registration record of the training-mode emulation of Chronos-2 (diagnostic E1b)
(protocol/gradpred_trainmode_registration_record_v01.json), written once, after the OSF registration of the design, readings
and code (the seventeenth addendum to osf.io/f8up7) has been read back as effective, and before any session of the
diagnostic. The same steps as scripts/record_gradpred_intensity_registration_v01.py, with the files of the diagnostic.

Input: a JSON file with what was read back from the OSF API: the registration's URL, its registered time, the time of the
read-back, its state, the embargo end, the registrations of the project in order of registration, the SHA-256 that OSF reports
for the two archived files with their sizes, revisions and upload times, the SHA-256 and length of the registered title,
description and summary, the statement on data access with its SHA-256, the source of the read-back and the metadata.
The script checks that the freeze verifies (every file of the freeze record unchanged, the runner pinned to the frozen design);
that no session of the diagnostic exists; that the local package is the one built for the freeze; that the archived files have the
SHA-256 and size of the local files, one revision each, and were uploaded after the freeze; that the registered title, description
and summary have the SHA-256 of the prepared form, after deleting the punctuation marks that the read-back declares as missing
(each declared mark must be one of . , ; : at that position of the prepared text); that the registration is approved and
embargoed with nothing pending and is the eighteenth and newest registration of the project (f8up7 and seventeen addenda); and the
order freeze < upload <= registered <= read-back <= record. Then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_gradpred_trainmode_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = 'protocol/gradpred_trainmode_registration_record_v01.json'
FREEZE = 'protocol/gradpred_trainmode_freeze_record_v01.json'
RUNNER = 'scripts/run_gradpred_trainmode_v01.py'
EVIDENCE = 'evidence/gradpred_trainmode_v01'
ADDENDUM = 'osf_addendum_gradpred_trainmode_v01'
ZIP_NAME = 'Gradpred_trainmode_addendum_v01.zip'
ARCHIVED = {ZIP_NAME: f'{ADDENDUM}/{ZIP_NAME}', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
EARLIER = ('f8up7', 'dyg8e', 'hkcs6', 'gfn5z', 'twqfg', '2pk5x', 'fgmcu', 'suy6g', 'bm6k2', 'btqaw', '2eqj4', '9e4ng', 'y42m7',
           '5dcxg', 'urhs2', 'sqxjg', 'vsk3w')
OSF_URL = re.compile(r'^https://osf\.io/([a-z0-9]{5})$')
STATE = dict(revision_state='approved', reviews_state='embargo', embargoed=True, pending_registration_approval=False,
             pending_embargo_approval=False, pending_embargo_termination_approval=False, pending_withdrawal=False,
             withdrawn=False, archiving=False, public=False)
MARKS = '.,;:'


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def utc(text):
    t = datetime.fromisoformat(text)
    require(t.tzinfo is not None, f'A time with its UTC offset is required: {text}')
    return t


def text_sections(path):
    """Title, description and summary of the prepared OSF form."""
    t = Path(path).read_text(encoding='utf-8')

    def section(name):
        i = t.index(f'## {name}\n') + len(f'## {name}\n')
        return t[i:t.index('\n## ', i)].strip()
    return {k: section(n) for k, n in (('title', 'Registration title'), ('description', 'Registration description'),
                                        ('summary', 'Open-Ended Registration: Summary'))}


def without(text, deleted):
    """The prepared text with the declared single punctuation marks deleted (positions in the prepared text)."""
    out, last = [], 0
    for d in sorted(deleted, key=lambda d: d['index']):
        i = d['index']
        require(last <= i < len(text) and text[i] == d['char'] and d['char'] in MARKS,
                f'Declared deletion {d} is not a punctuation mark of the prepared text')
        out.append(text[last:i])
        last = i + 1
    return ''.join(out) + text[last:]


def verify_frozen(root=ROOT):
    root = Path(root)
    fr = json.loads((root / FREEZE).read_text(encoding='utf-8'))
    changed = [p for p, s in fr['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    require(fr['files'].get(fr['design']) == fr['design_sha256'] and RUNNER in fr['files'], 'The freeze record does not pin the design and runner')
    require(f"DESIGN_SHA = '{fr['design_sha256']}'" in (root / RUNNER).read_text(encoding='utf-8'), 'The runner is not pinned to the frozen design')
    d = json.loads((root / fr['design']).read_text(encoding='utf-8'))
    require(d['status'] == fr['status'] and d['frozen_utc'] == fr['created_utc'], 'The design is not the frozen design')
    return fr


def record(root, readback, now=None):
    root = Path(root)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    require(not (root / EVIDENCE).exists(), EVIDENCE + ' exists: the record is written before any session of the diagnostic')
    fr = verify_frozen(root)
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    m = OSF_URL.match(rb.get('url', ''))
    require(m is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    regs = list(rb['registrations'])
    require(regs == list(EARLIER) + [m.group(1)] and len(set(regs)) == len(regs),
            'The registration is not the eighteenth and newest registration of the project (f8up7 and seventeen addenda)')
    wrong = [k for k, v in STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    local = {p: file_sha(root / p) for p in LOCAL}
    manifest = json.loads((root / f'{ADDENDUM}/MANIFEST.json').read_text(encoding='utf-8'))
    require(manifest['zip']['sha256'] == local[ARCHIVED[ZIP_NAME]]
            and manifest['texts_sha256']['README.md'] == local[ARCHIVED['README.md']]
            and manifest['texts_sha256']['OSF_ADDENDUM_TEXT_en.md'] == local[f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md']
            and manifest['design_sha256'] == fr['design_sha256'] and manifest['freeze_record_sha256'] == file_sha(root / FREEZE)
            and manifest['frozen_utc'] == fr['created_utc'], 'The local package is not the one built for the freeze')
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
             'The registered texts are the prepared texts, except that the registered description lacks ' + ' and '.join(missing)
             + ' (remote_check.text.description.deleted_from_prepared); deleting these marks from the prepared description gives'
             ' the SHA-256 of the registered one, so its wording is otherwise identical.')
    rec = dict(
        record_id='gradpred_trainmode_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='seventeenth',
        registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[3].isoformat(), read_back_utc=order[4].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=len(regs),
        freeze_record=dict(path=FREEZE, sha256=file_sha(root / FREEZE), created_utc=fr['created_utc'], design=fr['design'],
                           design_sha256=fr['design_sha256'], frozen_files=len(fr['files'])),
        files=local, remote_check=dict(files=rb['files'], text=rb['text'], registrations=regs, source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, '
              'with no approval or withdrawal pending and archiving finished. The archived files were not downloaded: the '
              'comparison rests on the SHA-256 that OSF reports for them. ' + texts + ' No session of the diagnostic had '
              'been run when this record was written.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record exists, the freeze verifies, and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'The study has no registration record')
    verify_frozen(root)
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in rec['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    require(rec['freeze_record']['sha256'] == file_sha(root / FREEZE), 'The freeze record changed')
    return dict(record=REGISTRATION, sha256=file_sha(root / REGISTRATION), url=rec['registration_url'],
                read_back_utc=rec['read_back_utc'])


if __name__ == '__main__':
    rec = record(ROOT, sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
