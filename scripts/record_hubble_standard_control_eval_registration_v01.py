#!/usr/bin/env python3
"""Registration record of the twenty-third addendum (the public Hubble 1B/100B models evaluated item by item with their
standard control).

Reads the values read back from OSF after the approval and a listing of the Drive storage of the notebooks (one JSON file
kept outside the project). OSF gives the hashes of the archived files and the stored title, description and summary; in
the browser these were compared with the values of the package, and the file holds each result with the values compared
with. The script checks those values against the local package, the freeze manifest and the records of the self-check in
Colab, checks that no model has been evaluated, and writes protocol/hubble_standard_control_eval_registration_record_v01.json
once.

Standard library only.   python3 -I -B scripts/record_hubble_standard_control_eval_registration_v01.py --readback FILE
"""
import argparse, hashlib, json, re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = 'protocol/hubble_standard_control_eval_registration_record_v01.json'
PACKAGE = 'osf_addendum_hubble_standard_control_eval_v01'
MANIFEST, TEXT, README = PACKAGE + '/MANIFEST.json', PACKAGE + '/OSF_ADDENDUM_TEXT_en.md', PACKAGE + '/README.md'
COLAB = 'evidence/hubble_eval_v01_preparation/colab_self_check_v02'
PREVIOUS_RECORD = 'protocol/hubble_table_reanalysis_registration_record_v01.json'
PROJECT, PREVIOUS, REGISTRATIONS = 'b8yr7', 'c457r', 24
EVALUATION = re.compile(r'hubble_eval_evaluate_|hubble_eval_v02_results')  # an evaluation session and its export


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


def frozen_files(m):
    """Every file that the freeze manifest fixes by SHA-256, listed as by the package builder."""
    listed = {m[k]['path']: m[k]['sha256'] for k in ('design', 'design_reading_copy', 'lock_file', 'bundle', 'builder')}
    for k in ('bundle_files', 'notebooks', 'references', 'preparation_records'):
        listed.update(m[k])
    listed.update(m['data_generation']['files'])
    listed.update(m['superseded']['files'])
    return listed


def form_texts():
    """Title, description and summary as OSF_ADDENDUM_TEXT_en.md gives them for the form."""
    t = (ROOT / TEXT).read_text(encoding='utf-8')

    def part(head, after):
        return t.split(head + '\n', 1)[1].split('\n\n' + after, 1)[0]
    return dict(title=part('## Registration title', '## Registration description'),
                description=part('## Registration description', '## Open-Ended Registration: Summary'),
                summary=part('## Open-Ended Registration: Summary', '## Metadata'))


def evaluation_paths():
    """Files and folders of the project named like an evaluation session or its export."""
    return sorted(str(p.relative_to(ROOT)) for top in ('evidence', 'data', 'dist') for p in (ROOT / top).rglob('*')
                  if EVALUATION.search(p.name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--readback', required=True)
    a = ap.parse_args()
    assert not (ROOT / OUT).exists(), f'{OUT} exists'
    rb = json.loads(Path(a.readback).read_text(encoding='utf-8'))
    man = json.loads((ROOT / MANIFEST).read_text(encoding='utf-8'))
    freeze = man['freeze_manifest']['path']
    m = json.loads((ROOT / freeze).read_text(encoding='utf-8'))
    prev = json.loads((ROOT / PREVIOUS_RECORD).read_text(encoding='utf-8'))
    listed, texts, sc, bundle, drive = frozen_files(m), form_texts(), man['colab_self_check'], man['bundle_uploaded_beside'], rb['drive']
    report_path = Path(COLAB, 'sessions', sc['run'], 'SELF_CHECK_REPORT.json')
    marker_path = Path(COLAB, 'SELF_CHECK_PASSED_' + m['bundle']['sha256'][:16] + '.json')
    report = json.loads((ROOT / report_path).read_text(encoding='utf-8'))
    local = {man['zip']['name']: ((ROOT / PACKAGE / man['zip']['name']).stat().st_size, sha(PACKAGE + '/' + man['zip']['name'])),
             'README.md': ((ROOT / README).stat().st_size, sha(README)),
             Path(bundle['path']).name: ((ROOT / bundle['path']).stat().st_size, sha(bundle['path']))}
    s, stored, found = texts['summary'], rb['summary_stored'], evaluation_paths()
    checks = {
        'the freeze manifest is that of the package and every file it fixes is unchanged':
            sha(freeze) == man['freeze_manifest']['sha256'] and all(sha(rel) == h for rel, h in listed.items()),
        'the local archive, README and bundle are those of the package manifest, the bundle that of the freeze manifest':
            local[man['zip']['name']] == (man['zip']['bytes'], man['zip']['sha256']) and local['README.md'][1] == man['texts_sha256']['README.md']
            and local[Path(bundle['path']).name] == (bundle['bytes'], bundle['sha256'])
            and (bundle['path'], bundle['sha256']) == (m['bundle']['path'], m['bundle']['sha256']),
        'the self-check in Colab passed on this bundle, by the records that the package names':
            sha(marker_path) == sc['marker_sha256'] and sha(report_path) == sc['report_sha256'] and report['run_id'] == sc['run']
            and report['passed'] is True and report['hubble_models_evaluated'] is False and report['bundle_sha256'] == m['bundle']['sha256'],
        'OSF holds the three files with the SHA-256 values and sizes of the local ones':
            rb['files_compared_with'] == {n: v[1] for n, v in local.items()} and sorted(f['name'] for f in rb['files']) == sorted(local)
            and all(f['sha256_equals_local'] is True and f['size'] == local[f['name']][0] for f in rb['files']),
        'title, description and summary on OSF equal the prepared texts':
            {k: hashlib.sha256(v.encode('utf-8')).hexdigest() for k, v in texts.items()} == man['text_sha256'] == rb['texts_compared_with']
            and rb['texts_equal_local'] == dict(title=True, description=True, summary_after_restoring_entities=True),
        'the stored summary differs from the prepared one only by the entities of its signs < and >':
            (stored['lt_entities'], stored['gt_entities'], stored['amp_entities']) == (s.count('<'), s.count('>'), s.count('&'))
            and stored['length'] == len(s) + 3 * (s.count('<') + s.count('>')) + 4 * s.count('&'),
        'approved, under embargo to the end date of the twenty-second addendum, nothing pending, not withdrawn, archived':
            rb['revision_state'] == 'approved' and rb['reviews_state'] == 'embargo' and rb['embargoed'] is True and rb['public'] is False
            and rb['embargo_end_date'] == prev['embargo_end']
            and not any(rb[k] for k in ('pending_embargo_approval', 'pending_registration_approval', 'pending_withdrawal', 'withdrawn', 'archiving')),
        'the two reads agree': rb['same_on_both_reads'] is True and len(rb['read_utc']) == 2,
        'registered from the project, as its newest registration after c457r':
            rb['registered_from'] == PROJECT and rb['newest'] == [rb['id'], PREVIOUS] and rb['project_registrations'] == REGISTRATIONS
            and prev['registration_url'] == f'https://osf.io/{PREVIOUS}',
        'self-check, freeze and registration in this order': utc(report['finished_utc']) < utc(m['written_utc']) < utc(rb['date_registered']),
        'no model has been evaluated: no evaluation session or result in the project or on Drive':
            not found and drive['evaluation_names_found'] == [] and drive['sessions'] == sorted([sc['earlier_run'], sc['run']])
            and drive['self_checks'] == [sc['run']] and sorted(drive['base_children']) == sorted(['sessions', 'self_checks', marker_path.name]),
    }
    assert all(checks.values()), [k for k, v in checks.items() if not v]
    out = dict(
        id='hubble_standard_control_eval_registration_record_v01', created_utc=datetime.now(timezone.utc).isoformat(),
        registration_url=f"https://osf.io/{rb['id']}", addendum=f"{man['addendum']} addendum to https://osf.io/f8up7",
        registered_utc=utc(rb['date_registered']).isoformat(), embargo_end=rb['embargo_end_date'],
        state=dict(revision_state=rb['revision_state'], reviews_state=rb['reviews_state'], public=rb['public']),
        read_back=dict(utc=rb['read_utc'], source=rb['source']),
        form=dict(template=rb['schema'], licence=rb['license'], subjects=rb['subjects'], tags=rb['tags'], data_statement=rb['data_statement'].strip()),
        texts=dict(title_sha256=man['text_sha256']['title'], description_sha256=man['text_sha256']['description'],
                   summary_sha256=man['text_sha256']['summary'], characters=man['lengths'],
                   summary_as_stored=dict(characters=stored['length'], signs_stored_as_entities={'<': s.count('<'), '>': s.count('>')}),
                   note='OSF stores the signs < and > of the summary as HTML entities and shows them as signs; with the entities restored '
                        'the stored summary equals the prepared one.'),
        archive_folder=rb['archive_folder'], archived_files=[dict(name=n, size=local[n][0], sha256=local[n][1]) for n in sorted(local)],
        freeze_manifest=dict(path=freeze, sha256=sha(freeze), written_utc=m['written_utc'], files_fixed=len(listed)),
        design=dict(path=m['design']['path'], sha256=m['design']['sha256']),
        bundle=dict(path=bundle['path'], bytes=bundle['bytes'], sha256=bundle['sha256']), notebooks=m['notebooks'],
        colab_self_check=dict(run=sc['run'], finished_utc=report['finished_utc'], marker_sha256=sc['marker_sha256'], report_sha256=sc['report_sha256']),
        drive=dict(listed_before_utc=drive['listed_before_utc'], base=drive['base'], held=sorted(drive['base_children']), sessions=drive['sessions']),
        checks=checks,
        note='Written before any model was evaluated; the evaluation notebook runs once after this record, with the registration address above.')
    (ROOT / OUT).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(out['registration_url'], out['registered_utc'], 'record', sha(OUT)[:16], 'checks', sum(checks.values()), 'of', len(checks),
          'frozen files', len(listed))


if __name__ == '__main__':
    main()
