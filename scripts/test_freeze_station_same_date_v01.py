"""Tests of the two freeze scripts, the bundle build, the OSF package and the registration record of the same-date control (E2),
run once from start to end in a copy: scripts, protocol and the internal checks are copied to a temporary tree, data and the
registered evidence are linked. Nothing of the project is changed; the times of the freezes are made up."""
from pathlib import Path
import json, os, shutil, subprocess, sys, zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_station_same_date_v01 as F1
import freeze_station_same_date_analysis_v01 as F2

ROOT = F1.ROOT
T1, T2 = '2026-11-25T00:00:00+00:00', '2026-11-25T01:00:00+00:00'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
ENV.pop('TPAMI_PILOT_TEST', None)


def run(root, *args):
    out = subprocess.run([sys.executable, '-B', *args], cwd=root, env=ENV, capture_output=True, text=True)
    assert out.returncode == 0, (out.stdout + out.stderr)[-3000:]
    return out.stdout


@pytest.fixture(scope='module')
def chain(tmp_path_factory):
    root = tmp_path_factory.mktemp('freeze') / 'project'
    for name in ('scripts', 'protocol', 'release'):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns('__pycache__', 'BUILD_REPORT*', 'public', 'upload', 'variants'))
    (root / 'data/domains_v02').mkdir(parents=True)
    (root / 'notebooks').mkdir()
    for p in (ROOT / 'data').iterdir():
        if p.name != 'domains_v02':
            os.symlink(p, root / 'data' / p.name)
    for p in (ROOT / 'data/domains_v02').iterdir():
        if p.is_dir() and p.name in F1.DOMAINS:
            (root / 'data/domains_v02' / p.name).mkdir()
            for q in p.iterdir():
                if q.name != 'same_date_v01':
                    os.symlink(q, root / 'data/domains_v02' / p.name / q.name)
        else:
            os.symlink(p, root / 'data/domains_v02' / p.name)
    (root / 'evidence/station_same_date_v01').mkdir(parents=True)
    os.symlink(ROOT / 'evidence/tpami_domain_v01', root / 'evidence/tpami_domain_v01')
    os.symlink(ROOT / 'evidence/station_same_date_v01/feasibility', root / 'evidence/station_same_date_v01/feasibility')
    before = {p: F1.sha(ROOT / p) for p in (F1.DESIGN, F1.BUILDER, F1.RUNNER)}
    draft = json.loads((root / F1.DESIGN).read_text())
    if draft['status'] != 'draft_not_frozen':             # the project is frozen already: the copy starts from the drafts again
        draft.update(status='draft_not_frozen', frozen_utc=None)
        (root / F1.DESIGN).write_text(F1.dump(draft))
        for rel, lines in ((F1.BUILDER, (F1.BUILDER_LINE,)), (F1.RUNNER, F1.RUNNER_LINES)):
            text = (root / rel).read_text().splitlines(keepends=True)
            for line in lines:
                key = line.split(' = ')[0] + ' = '
                hits = [i for i, x in enumerate(text) if x.startswith(key)]
                assert len(hits) == 1
                text[hits[0]] = line
            (root / rel).write_text(''.join(text))
    rec1 = F1.freeze(root, now=T1, tests=False)
    bundle_out = run(root, 'scripts/build_station_same_date_colab_v01.py')
    rec2 = F2.freeze(root, now=T2, tests=False)
    osf_out = run(root, 'scripts/build_osf_addendum_station_same_date_v01.py')
    return dict(root=root, rec1=rec1, rec2=rec2, before=before, bundle=json.loads(bundle_out), osf=json.loads(osf_out))


def test_the_first_freeze_pins_design_inputs_and_runner(chain):
    root, rec1 = chain['root'], chain['rec1']
    d = json.loads((root / F1.DESIGN).read_text())
    assert d['status'] == F1.STATUS and d['frozen_utc'] == T1 == rec1['created_utc'] and F1.sha(root / F1.DESIGN) == rec1['design']['sha256']
    assert f"DESIGN_SHA = '{rec1['design']['sha256']}'" in (root / F1.BUILDER).read_text()
    runner = (root / F1.RUNNER).read_text()
    assert f"DESIGN_SHA = '{rec1['design']['sha256']}'" in runner and all(h in runner for h in rec1['inputs_manifest_sha256'].values())
    assert all(F1.sha(root / p) == h for p, h in rec1['files'].items()) and set(rec1['files']) >= {F1.BUILDER, F1.RUNNER, F1.BUNDLER, *F1.BASE, *F1.OTHERS}
    for dom in F1.DOMAINS:
        inp = rec1['inputs'][dom]
        man = json.loads((root / inp['path'] / 'manifest.json').read_text())
        assert inp['replaced_slots'] == d['domains'][dom]['replaced_slots_expected'] and inp['excluded_worlds'] == [] and man['design_frozen'] is True
        assert inp['world_keys'] == d['domains'][dom]['new_worlds'] and len(man['files']) == inp['files'] == 10 * len(inp['world_keys'])
    with pytest.raises(RuntimeError, match='Already frozen'):
        F1.freeze(root, now=T1, tests=False)


def test_the_project_is_not_touched(chain):
    assert {p: F1.sha(ROOT / p) for p in chain['before']} == chain['before']
    assert not (chain['root'] / 'data/domains_v02/usgs/same_date_v01').is_symlink()


def test_the_frozen_runner_lists_its_jobs_outside_the_test_mode(chain):
    jobs = json.loads(run(chain['root'], 'scripts/run_station_same_date_v01.py', '--session', 'chronos2_usgs_sd', '--list'))
    assert len(jobs) == 47 and jobs[-1]['id'].startswith('repeat_train_chronos2_usgs_world_05_C_sd')
    jobs = json.loads(run(chain['root'], 'scripts/run_station_same_date_v01.py', '--session', 'tirex_ghcn_sd', '--list'))
    assert len(jobs) == 36 and jobs[0]['kind'] == 'gate'


def test_the_formal_bundle_and_the_second_freeze(chain):
    root, rec1, rec2 = chain['root'], chain['rec1'], chain['rec2']
    man = json.loads((root / F2.BUNDLE).read_text())
    assert man['draft'] is False and man['design_frozen'] is True and man['design_sha256'] == rec1['design']['sha256'] and len(man['notebooks']) == 8
    assert rec2['session_bundle']['zip_sha256'] == man['zip_sha256'] == F1.sha(root / 'dist' / man['zip_name']) == chain['bundle']['zip_sha256']
    assert rec2['first_freeze_record_sha256'] == F1.sha(root / F1.RECORD) and rec2['created_utc'] == T2 and set(rec2['files']) == set(F2.FILES)
    dry = json.loads((root / F2.DRY_RUN).read_text())
    assert rec2['dry_run']['cells'] == len(dry['cells']) == 8 and rec2['dry_run']['largest_difference_from_the_registered_control_bridge'] == 0.0
    assert (root / 'dist/START_HERE_STATION_SAME_DATE_v01.txt').is_file()
    with pytest.raises(RuntimeError, match='Already frozen'):
        F2.freeze(root, now=T2, tests=False)


def test_the_osf_package_holds_no_operating_note_and_passes_the_word_check(chain):
    root = chain['root']
    folder = root / 'osf_addendum_station_same_date_v01'
    manifest = json.loads((folder / 'MANIFEST.json').read_text())
    z = zipfile.ZipFile(folder / 'Station_same_date_addendum_v01.zip')
    names = z.namelist()
    assert sorted(names) == sorted(manifest['files']) and manifest['zip']['members'] == len(names) and not [n for n in names if 'START_HERE' in n]
    assert {F1.DESIGN, F1.RECORD, F2.RECORD, F2.DRY_RUN, F2.BUNDLE, F1.RUNNER, F2.ANALYSIS, F2.VERIFIER} <= set(names)
    assert all(z.read(n) == (root / n).read_bytes() for n in names)
    assert manifest['this_addendum'] == 19 and manifest['earlier_addenda'][-2:] == ['ej7da', 'x5wv8']
    text = (folder / 'OSF_ADDENDUM_TEXT_en.md').read_text()
    assert 'Nineteenth addendum to registration https://osf.io/f8up7' in text and 'as the eighteenth, https://osf.io/x5wv8' in text
    readme = (folder / 'README.md').read_text()
    assert chain['rec1']['design']['sha256'] in readme and chain['rec2']['session_bundle']['zip_sha256'] in readme and '228 trained models' in readme
    run(root, 'release/check_registered_words_v02.py', *(str(folder / n) for n in ('README.md', 'OSF_ADDENDUM_TEXT_en.md', 'OSF_ADDENDUM_STEPS_zh.md')))


def test_the_registration_record_and_the_frozen_state_of_the_analysis(chain):
    root = chain['root']
    folder = root / 'osf_addendum_station_same_date_v01'
    sys.path.insert(0, str(ROOT / 'scripts'))
    import record_gradpred_trainmode_registration_v01 as RG
    import build_osf_addendum_station_same_date_v01 as B
    sections = RG.text_sections(folder / 'OSF_ADDENDUM_TEXT_en.md')
    statement = 'Authors have observed the data, but have not performed the proposed analyses.'
    files = {n: dict(sha256=F1.sha(folder / n), size=(folder / n).stat().st_size, versions=1, uploaded_utc='2026-11-25T02:00:00+00:00', path=n)
             for n in ('Station_same_date_addendum_v01.zip', 'README.md')}
    readback = dict(url='https://osf.io/abcde', registration_type='Open-Ended Registration', registered_utc='2026-11-25T03:00:00+00:00',
                    read_back_utc='2026-11-25T04:00:00+00:00', state=dict(RG.STATE), embargo_end='2028-11-30',
                    registrations=['f8up7', *B.EARLIER, 'abcde'], files=files,
                    text={k: dict(sha256=RG.text_sha(s), chars=len(s)) for k, s in sections.items()},
                    data_access_statement=statement, data_access_statement_sha256=RG.text_sha(statement), metadata={}, source='made up for the test')
    (root / 'readback.json').write_text(json.dumps(readback))
    out = json.loads(run(root, 'scripts/record_station_same_date_registration_v01.py', 'readback.json'))
    rec = json.loads((root / out['record']).read_text())
    assert rec['addendum'] == 'nineteenth' and rec['registrations_in_project'] == 20 and rec['verifier_registered_utc'] == '2026-11-25T03:00:00+00:00'
    assert rec['freeze_records']['second']['sha256'] == F1.sha(root / F2.RECORD)
    got = run(root, '-c', "import sys; sys.path.insert(0, 'scripts'); import analyze_station_same_date_v01 as AN; d, a, b, r = AN.frozen_state(); print(r['registration_url'])")
    assert got.strip() == 'https://osf.io/abcde'
