"""Registration record of the implementation rules of the prevalence study (protocol/prevalence_rules_registration_record_v01.json),
written once, after the OSF registration has been read back as effective and before any identification or classification on
real data (scripts/prevalence_run_v01.py refuses to run without it).

Input: a JSON file with what was read back from the OSF API (the registration's URL, its registered time, the time of the
read-back, its state, the embargo end, the title, description and summary as compared with OSF_ADDENDUM_TEXT_en.md, the
SHA-256 that OSF reports for the two archived files, their sizes and revisions, the statement on data access, the licence,
subjects and tags). The script checks that the freeze verifies, that the archived files have the SHA-256 of the local files
and the freeze record those of the frozen files, that the registration is approved and embargoed with nothing pending, and
the order freeze < registered <= read-back <= record; then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_prevalence_rules_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402

REGISTRATION = 'protocol/prevalence_rules_registration_record_v01.json'
ADDENDUM = 'osf_addendum_prevalence_rules_v01'
ARCHIVED = {'Prevalence_rules_v01.zip': f'{ADDENDUM}/Prevalence_rules_v01.zip', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
OUTPUTS = ('evidence/prevalence_v01/classification_v01', FZ.FEV + '/benchmarks/fev_bench/results')
OSF_URL = re.compile(r'^https://osf\.io/[a-z0-9]{5}$')
STATE = dict(revision_state='approved', reviews_state='embargo', embargoed=True, pending_registration_approval=False,
             pending_embargo_approval=False, pending_withdrawal=False, withdrawn=False, archiving=False)
require = FZ.require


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


def record(root, readback, now=None):
    root = Path(root)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    present = [p for p in OUTPUTS if (root / p).exists()]
    require(not present, 'Outputs of the run or fev result files exist before the registration record: ' + ', '.join(present))
    fr = FZ.verify_frozen(root)
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    require(OSF_URL.match(rb.get('url', '')) is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    t = now or datetime.now(timezone.utc)
    order = [utc(fr['created_utc']), utc(rb['registered_utc']), utc(rb['read_back_utc']), t]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: freeze < registered <= read-back <= record')
    wrong = [k for k, v in STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    local = {p: FZ.file_sha(root / p) for p in LOCAL}
    differ = [n for n, p in ARCHIVED.items() if rb['files'][n]['sha256'] != local[p] or rb['files'][n]['versions'] != 1]
    require(not differ, 'Archived files differ from the local files or have more than one revision: ' + ', '.join(differ))
    sections = text_sections(root / f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    sha = lambda s: hashlib.sha256(s.encode('utf-8')).hexdigest()
    differ = [k for k, s in sections.items() if rb['text'][k]['sha256'] != sha(s)]
    require(not differ, 'The registered texts differ from the prepared form: ' + ', '.join(differ))
    rec = dict(
        record_id='prevalence_rules_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='eleventh',
        implements='https://osf.io/suy6g', registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[1].isoformat(), read_back_utc=order[2].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=rb['registrations_in_project'],
        freeze_record=dict(path=FZ.RECORD, sha256=FZ.file_sha(root / FZ.RECORD), created_utc=fr['created_utc']),
        frozen=dict({fr['text']['path']: fr['text']['sha256'], fr['text_en']['path']: fr['text_en']['sha256']}, **fr['scripts']),
        files=local,
        remote_check=dict(files=rb['files'], text=rb['text'], source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, '
              'with no approval or withdrawal pending and archiving finished. The archived files were not downloaded: the '
              'comparison rests on the SHA-256 that OSF reports for them. scripts/prevalence_run_v01.py runs only with this '
              'record and the frozen files.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record exists, the freeze verifies, and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'The prevalence rules have no registration record')
    FZ.verify_frozen(root)
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in list(rec['files'].items()) + list(rec['frozen'].items()) if FZ.file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    require(rec['freeze_record']['sha256'] == FZ.file_sha(root / FZ.RECORD), 'The freeze record changed')
    return dict(record=REGISTRATION, sha256=FZ.file_sha(root / REGISTRATION), url=rec['registration_url'],
                read_back_utc=rec['read_back_utc'])


if __name__ == '__main__':
    rec = record(ROOT, sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=FZ.file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
