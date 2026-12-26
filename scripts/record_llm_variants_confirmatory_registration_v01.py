"""Registration record of the confirmatory experiment of the language-model variants study (E9): written once, from the
values read back from OSF after the twenty-first addendum to osf.io/f8up7 was registered and approved.

--readback FILE: the values read from the OSF API (kept outside the project). The record is written only when the
registration is approved and under embargo with nothing pending and the archiving finished; the registered title, description
and summary equal the prepared texts of osf_addendum_llm_variants_confirmatory_v01/OSF_ADDENDUM_TEXT_en.md; the two archived
files equal the local archive and README by size and SHA-256; the archive holds the frozen design and the prediction record
that the project holds now; and the order freeze of the design < prediction record < upload <= registration <= read-back holds.
The builder of the training bundle and the analysis read design_sha256, prediction_record, registered_utc and registration_url.
Usage: python3 scripts/record_llm_variants_confirmatory_registration_v01.py --readback FILE
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = 'protocol/llm_variants_confirmatory_registration_record_v01.json'
DESIGN = 'protocol/llm_variants_confirmatory_design_v01.json'
RECORD = 'protocol/llm_variants_confirmatory_freeze_record_v01.json'
PREDICTIONS = 'protocol/llm_variants_confirmatory_predictions_v01.json'
FOLDER = 'osf_addendum_llm_variants_confirmatory_v01'
ZIP, README, TEXT, MANIFEST = (f'{FOLDER}/{n}' for n in ('Llm_variants_confirmatory_addendum_v01.zip', 'README.md', 'OSF_ADDENDUM_TEXT_en.md', 'MANIFEST.json'))
sha = lambda b: hashlib.sha256(b).hexdigest()
when = datetime.fromisoformat


def require(ok, msg):
    if not ok:
        raise SystemExit('STOP: ' + msg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--readback', type=Path, required=True)
    a = ap.parse_args(argv)
    out = ROOT / OUT
    require(not out.exists(), 'The registration record exists already')
    rb = json.loads(a.readback.read_text(encoding='utf-8'))
    raw = {p: (ROOT / p).read_bytes() for p in (DESIGN, RECORD, PREDICTIONS, ZIP, README, TEXT, MANIFEST)}
    design, freeze, pred, manifest = (json.loads(raw[p]) for p in (DESIGN, RECORD, PREDICTIONS, MANIFEST))
    require(freeze['design']['sha256'] == sha(raw[DESIGN]) == pred['design_sha256'] == manifest['design_sha256'] and design['frozen_utc'] == freeze['created_utc']
            and manifest['prediction_record']['sha256'] == sha(raw[PREDICTIONS]) and manifest['zip']['sha256'] == sha(raw[ZIP])
            and manifest['texts_sha256']['README.md'] == sha(raw[README]) and manifest['texts_sha256']['OSF_ADDENDUM_TEXT_en.md'] == sha(raw[TEXT]),
            'The local package does not carry this design and this prediction record')
    with zipfile.ZipFile(io.BytesIO(raw[ZIP])) as z:
        require(sha(z.read(DESIGN)) == sha(raw[DESIGN]) and sha(z.read(PREDICTIONS)) == sha(raw[PREDICTIONS]) and sha(z.read(RECORD)) == sha(raw[RECORD]),
                'The archive does not hold the design, its freeze record and the prediction record of the project')
    text = raw[TEXT].decode('utf-8')
    prepared = dict(title=text.split('## Registration title\n')[1].split('\n\n## ')[0], description=text.split('## Registration description\n')[1].split('\n\n## ')[0],
                    summary=text.split('## Open-Ended Registration: Summary\n')[1].split('\n\n## Metadata')[0])
    for k, v in prepared.items():
        require(rb[k] == dict(characters=len(v), sha256=sha(v.encode('utf-8'))), f'The registered {k} is not the prepared text')
    st = rb['state']
    require(st['revision_state'] == 'approved' and st['reviews_state'] == 'embargo' and st['embargoed'] is True and not any(st[k] for k in st if k.startswith('pending_'))
            and not st['withdrawn'] and not st['archiving'] and not st['public'] and rb['registration_supplement'] == 'Open-Ended Registration'
            and rb['registered_from'].rstrip('/').endswith('/b8yr7') and rb['embargo_end_date'].startswith('2028-11-30'), 'The registration is not approved and under embargo')
    local = {'Llm_variants_confirmatory_addendum_v01.zip': raw[ZIP], 'README.md': raw[README]}
    for where in ('storage_upload', 'archived_files'):
        got = rb[where]['files']
        require(set(got) == set(local) and all(got[n]['bytes'] == len(b) and got[n]['sha256'] == sha(b) and got[n]['version'] == 1 for n, b in local.items()),
                f'{where}: the files are not the local archive and README')
    registered = rb['date_registered'] + '+00:00'
    uploads = sorted(v['date_created'] for v in rb['storage_upload']['files'].values())
    require(when(freeze['created_utc']) < when(pred['created_utc']) < when(uploads[0]) <= when(uploads[-1]) <= when(registered) <= when(rb['read_back_utc']),
            'The order freeze, prediction record, upload, registration, read-back does not hold')
    require(rb['registrations_in_project'] == len(manifest['earlier_addenda']) + 2 and rb['newest_registrations'][0][0] == rb['registration_id']
            and rb['newest_registrations'][1][0] == manifest['earlier_addenda'][-1], 'The registrations of the project are not the expected ones')
    now = datetime.now(timezone.utc).isoformat()
    require(when(rb['read_back_utc']) <= when(now), 'The read-back lies in the future')
    record = dict(
        record_id='llm_variants_confirmatory_registration_record_v01', created_utc=now,
        registration_url='https://osf.io/' + rb['registration_id'], project_url='https://osf.io/b8yr7', addendum_to='https://osf.io/f8up7', addendum='twenty-first',
        registration_type=rb['registration_supplement'], title=prepared['title'], registered_utc=registered, read_back_utc=rb['read_back_utc'],
        embargo_end=rb['embargo_end_date'][:10], state_when_read=st, registrations_in_project=rb['registrations_in_project'],
        design_sha256=sha(raw[DESIGN]), design=dict(path=DESIGN, sha256=sha(raw[DESIGN]), frozen_utc=design['frozen_utc']),
        freeze_record=dict(path=RECORD, sha256=sha(raw[RECORD]), created_utc=freeze['created_utc']),
        prediction_record=dict(path=PREDICTIONS, sha256=sha(raw[PREDICTIONS]), created_utc=pred['created_utc']),
        order='freeze of the design < prediction record < upload <= registration <= read-back <= this record',
        uploaded_utc=uploads, registered_texts={k: rb[k] for k in ('title', 'description', 'summary')}, data_access_statement_begins=rb['data_access_statement_begins'],
        supplemental_files_attached=rb['supplemental_files_attached'], tags=rb['tags'],
        files={ZIP: sha(raw[ZIP]), README: sha(raw[README]), MANIFEST: sha(raw[MANIFEST]), TEXT: sha(raw[TEXT])},
        osf_storage=rb['storage_upload'], archived=rb['archived_files'],
        note='Values read from the OSF API after the approval. No training session of the design had been run and no training bundle had been built.')
    out.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(record=OUT, sha256=sha(out.read_bytes()), registration_url=record['registration_url'], registered_utc=registered,
                          prediction_record_created_utc=pred['created_utc']), indent=1))


if __name__ == '__main__':
    main()
