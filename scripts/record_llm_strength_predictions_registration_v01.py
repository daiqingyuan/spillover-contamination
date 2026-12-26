"""Registration record of the sixteenth addendum to osf.io/f8up7: the predictions of E4 archived before any training session,
amendment A of E4 and the decision on the wind domain (protocol/llm_strength_predictions_registration_record_v01.json). Written
once, after the registration has been read back as effective, and before any training session of E4.

Input: a JSON file with what was read back from the OSF API, in the form of the read-back of the fifteenth addendum (see
scripts/record_llm_module_strength_registration_v01.py): the registration's URL, its registered time, the time of the read-back,
its state, the embargo end, the registrations of the project in order of registration, the SHA-256 that OSF reports for the two
archived files with their sizes, revisions and upload times, the SHA-256 and length of the registered title, description and
summary, the statement on data access with its SHA-256, the source of the read-back and the metadata.
The script checks: E4 is frozen and registered (verify_registered of the fifteenth addendum); amendment A is recorded with its
pinned files unchanged; no training record, training result or comparison of E4 exists; the local package is the one built
by scripts/build_osf_addendum_llm_strength_predictions_v01.py and every file it lists is unchanged (prediction archive,
training bundle, amendment A, decision on the wind domain); the archived files have the SHA-256 and size of the local files,
one revision each; the registered title, description and summary have the SHA-256 of the prepared form, after deleting the
punctuation marks that the read-back declares as missing; the registration is approved and embargoed with nothing pending and
is the seventeenth and newest registration of the project (f8up7 and sixteen addenda); and the order
archive < upload <= registered <= read-back <= record. Then it writes the record, created exclusively.
Usage (project root): python3 scripts/record_llm_strength_predictions_registration_v01.py READBACK.json
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import record_gradpred_intensity_registration_v01 as RG  # noqa: E402
import record_llm_module_strength_registration_v01 as R15  # noqa: E402
import build_llm_module_strength_colab_release_v01 as RL  # noqa: E402

REGISTRATION = 'protocol/llm_strength_predictions_registration_record_v01.json'
EV = 'evidence/llm_strength_v01'
ADDENDUM = 'osf_addendum_llm_strength_predictions_v01'
ZIP_NAME = 'Llm_strength_predictions_addendum_v01.zip'
ARCHIVED = {ZIP_NAME: f'{ADDENDUM}/{ZIP_NAME}', 'README.md': f'{ADDENDUM}/README.md'}
LOCAL = tuple(ARCHIVED.values()) + (f'{ADDENDUM}/MANIFEST.json', f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
EARLIER = R15.EARLIER + ('sqxjg',)
require, file_sha, text_sha, utc, without, text_sections = RG.require, RG.file_sha, RG.text_sha, RG.utc, RG.without, RG.text_sections
STATE = RG.STATE


def no_training(root):
    ev = Path(root) / EV
    require(not (ev / 'analysis' / 'train').exists() and not list((ev / 'sessions').glob('*_train_*'))
            and not list((ev / 'exports').glob('*_train_*')) and not (ev / 'predictions' / 'COMPARISON.json').exists(),
            'A training record, export, result or comparison of E4 exists')


def record(root, readback, now=None):
    root = Path(root)
    require(not (root / REGISTRATION).exists(), REGISTRATION + ' exists')
    no_training(root)
    R15.verify_registered(root)
    RL.check_amendment(root)
    rb = json.loads(Path(readback).read_text(encoding='utf-8')) if not isinstance(readback, dict) else readback
    m = RG.OSF_URL.match(rb.get('url', ''))
    require(m is not None, 'The URL of the OSF registration is required (https://osf.io/<id>)')
    regs = list(rb['registrations'])
    require(regs == list(EARLIER) + [m.group(1)] and len(set(regs)) == len(regs),
            'The registration is not the seventeenth and newest registration of the project (f8up7 and sixteen addenda)')
    wrong = [k for k, v in STATE.items() if rb['state'].get(k) != v]
    require(not wrong, 'The registration was not read back as approved and embargoed with nothing pending: ' + ', '.join(wrong))
    datetime.strptime(rb['embargo_end'], '%Y-%m-%d')
    local = {p: file_sha(root / p) for p in LOCAL}
    manifest = json.loads((root / f'{ADDENDUM}/MANIFEST.json').read_text(encoding='utf-8'))
    require(manifest['zip']['sha256'] == local[ARCHIVED[ZIP_NAME]] and manifest['this_addendum'] == 16
            and manifest['texts_sha256']['README.md'] == local[ARCHIVED['README.md']]
            and manifest['texts_sha256']['OSF_ADDENDUM_TEXT_en.md'] == local[f'{ADDENDUM}/OSF_ADDENDUM_TEXT_en.md'],
            'The local package is not the one built for this addendum')
    changed = [p for p, s in manifest['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Files of the package changed since it was built: ' + ', '.join(changed))
    train = json.loads((root / 'dist/llm_strength_training_bundle_manifest_v01.json').read_text(encoding='utf-8'))
    require(train['zip_sha256'] == manifest['training_bundle']['sha256'] and file_sha(root / 'dist' / train['zip_name']) == train['zip_sha256'],
            'The training bundle is not the one registered')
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
    order = [utc(manifest['archived_utc']), min(uploads), max(uploads), utc(rb['registered_utc']), utc(rb['read_back_utc']), t]
    require(order[0] < order[1] and all(a <= b for a, b in zip(order[2:], order[3:])) and order[2] <= order[3],
            'Order required: archive < upload <= registered <= read-back <= record')
    missing = [f"the '{d['char']}' after '{sections[k][max(0, d['index'] - 14):d['index']]}'"
               for k in sections for d in rb['text'][k].get('deleted_from_prepared', [])]
    texts = ('The registered title, description and summary are the prepared texts.' if not missing else
             'The registered texts are the prepared texts, except that they lack ' + ' and '.join(missing)
             + ' (remote_check.text, deleted_from_prepared); deleting these marks from the prepared texts gives the SHA-256 of the registered ones.')
    rec = dict(
        record_id='llm_strength_predictions_registration_record_v01', created_utc=t.isoformat(), registration_url=rb['url'],
        project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='sixteenth',
        registration_type=rb['registration_type'], title=sections['title'],
        registered_utc=order[3].isoformat(), read_back_utc=order[4].isoformat(), embargo_end=rb['embargo_end'],
        state_when_read=rb['state'], registrations_in_project=len(regs),
        prediction_archive=dict(path=f'{EV}/predictions/ARCHIVE_MANIFEST.json', sha256=manifest['archive_manifest_sha256'],
                                archived_utc=manifest['archived_utc'], predictions=manifest['predictions']),
        training_bundle=manifest['training_bundle'], amendment_a_sha256=manifest['amendment_a_sha256'],
        wind_decision_sha256=manifest['wind_decision_sha256'],
        files=local, remote_check=dict(files=rb['files'], text=rb['text'], registrations=regs, source=rb['source']),
        data_access_statement=rb['data_access_statement'], metadata=rb['metadata'],
        note=('read_back_utc is the time at which the registration was read back from the OSF API as approved and embargoed, '
              'with no approval or withdrawal pending and archiving finished. The archived files were not downloaded: the '
              'comparison rests on the SHA-256 that OSF reports for them. ' + texts + ' No training session of E4 had been run '
              'when this record was written; the training sessions (notebooks 130 to 135) start after it.'))
    with open(root / REGISTRATION, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return rec


def verify_registered(root=ROOT):
    """The registration record exists and the registered files are unchanged."""
    root = Path(root)
    require((root / REGISTRATION).is_file(), 'The predictions of E4 have no registration record')
    rec = json.loads((root / REGISTRATION).read_text(encoding='utf-8'))
    changed = [p for p, s in rec['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Registered files changed: ' + ', '.join(changed))
    return dict(record=REGISTRATION, sha256=file_sha(root / REGISTRATION), url=rec['registration_url'], read_back_utc=rec['read_back_utc'])


if __name__ == '__main__':
    rec = record(ROOT, sys.argv[1])
    print(json.dumps(dict(record=REGISTRATION, sha256=file_sha(ROOT / REGISTRATION), url=rec['registration_url'],
                          registered_utc=rec['registered_utc'], read_back_utc=rec['read_back_utc']), indent=1))
