#!/usr/bin/env python3
"""Registration record of the twenty-second addendum (re-analysis of the public Hubble evaluation table).

Reads the values read back from OSF after the approval (a JSON file kept outside the project), checks them against the
local package and the freeze record, checks that the table has not been retrieved and that no result exists, and writes
protocol/hubble_table_reanalysis_registration_record_v01.json once.

Standard library only.   python3 scripts/record_hubble_table_reanalysis_registration_v01.py --readback FILE
"""
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = 'protocol/hubble_table_reanalysis_registration_record_v01.json'
RECORD, DESIGN = 'protocol/hubble_table_reanalysis_freeze_record_v01.json', 'protocol/hubble_table_reanalysis_design_v01.json'
MANIFEST = 'osf_addendum_hubble_table_reanalysis_v01/MANIFEST.json'
RESULT, DATA = 'evidence/hubble_table_reanalysis_v01/RESULT.json', 'data/hubble_table_reanalysis_v01'


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def utc(s):
    s = s.replace('Z', '+00:00')
    if '.' in s:
        head, frac = s.split('.', 1)
        tz = '+00:00' if '+' not in frac else '+' + frac.split('+', 1)[1]
        s = head + '.' + (frac.split('+', 1)[0] + '000000')[:6] + tz
    elif '+' not in s:
        s += '+00:00'
    return datetime.fromisoformat(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--readback', required=True)
    a = ap.parse_args()
    assert not (ROOT / OUT).exists(), f'{OUT} exists'
    rb = json.loads(Path(a.readback).read_text())
    man, rec = json.loads((ROOT / MANIFEST).read_text()), json.loads((ROOT / RECORD).read_text())
    checks = {
        'the frozen files are unchanged': rec['design_sha256'] == sha(DESIGN) and all(sha(rel) == h for rel, h in rec['files'].items()),
        'the package carries this design and this freeze record': man['design_sha256'] == sha(DESIGN) and man['freeze_record_sha256'] == sha(RECORD),
        'the local archive and README are those of the manifest': sha('osf_addendum_hubble_table_reanalysis_v01/' + man['zip']['name']) == man['zip']['sha256']
            and sha('osf_addendum_hubble_table_reanalysis_v01/README.md') == man['texts_sha256']['README.md'],
        'the archived files equal the local ones': {f['name']: (f['size'], f['sha256']) for f in rb['files']} == {
            man['zip']['name']: (man['zip']['bytes'], man['zip']['sha256']), 'README.md': ((ROOT / 'osf_addendum_hubble_table_reanalysis_v01/README.md').stat().st_size, man['texts_sha256']['README.md'])},
        'title, description and summary equal the prepared texts': (rb['title_sha256'], rb['description_sha256'], rb['summary_sha256']) == (
            man['text_sha256']['title'], man['text_sha256']['description'], man['text_sha256']['summary']),
        'approved, under embargo, nothing pending, not withdrawn, archived': rb['revision_state'] == 'approved' and rb['embargoed'] and not rb['pending_embargo_approval']
            and not rb['pending_registration_approval'] and not rb['pending_withdrawal'] and not rb['withdrawn'] and not rb['archiving'],
        'registered from the project, as its newest registration after p9rxs': rb['registered_from'] == 'b8yr7' and rb['newest'][:2] == [rb['id'], 'p9rxs'] and rb['project_registrations'] == 23,
        'the design was fixed before the registration': utc(rec['frozen_utc']) < utc(rb['date_registered']),
        'the table has not been retrieved into the project and no result exists': not (ROOT / DATA).exists() and not (ROOT / RESULT).exists(),
    }
    assert all(checks.values()), [k for k, v in checks.items() if not v]
    out = dict(id='hubble_table_reanalysis_registration_record_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               registration_url=f"https://osf.io/{rb['id']}", addendum='twenty-second addendum to https://osf.io/f8up7', registered_utc=utc(rb['date_registered']).isoformat(),
               embargo_end=rb['embargo_end_date'], read_back_utc=rb['read_utc'], state=dict(revision_state=rb['revision_state'], reviews_state=rb['reviews_state'], public=rb['public']),
               design=DESIGN, design_sha256=sha(DESIGN), freeze_record=RECORD, freeze_record_sha256=sha(RECORD), frozen_utc=rec['frozen_utc'], table=rec['table'],
               archived_files=rb['files'], archive_folder=rb['archive_folder'], texts=dict(title_sha256=rb['title_sha256'], description_sha256=rb['description_sha256'],
               summary_sha256=rb['summary_sha256'], data_statement=rb['data_statement'].strip()), checks=checks,
               note='Written before the table was retrieved; the analysis runs once after this record.')
    (ROOT / OUT).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(out['registration_url'], out['registered_utc'], 'record', sha(OUT)[:16], 'checks', sum(checks.values()), 'of', len(checks))


if __name__ == '__main__':
    main()
