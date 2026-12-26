"""Later steps under the second attempt of the station domains, in a temporary project (no model): the domain set
(scripts/station_domains_v02.py), the freeze of the domain-run design with the domains admitted by then, the record of
input pins of a domain admitted later (scripts/second_attempt_input_pins_v01.py), and the runner's world list, session
groups and pins (scripts/run_tpami_domain_v01.py) when a world is left out.

The temporary project is the one of scripts/test_freeze_tpami_domain_runs_v01.py (formal-marked copies of the GHCN
rehearsal worlds standing in for both domains) with the records of a started second attempt written by the test: rules
marked frozen, freeze and registration records, the start record written by the start script, and admission records
written here in the form the admission script writes them. In the USGS stand-in world_06 is left out, as in the formal
USGS acquisition. None of these records is a record of the project.
After the independent review of 2026-11-20: the stand-in archive names its domain and admission record, the clock of the
training builder is set by the test, the files the freeze pins in addition (SECOND_OTHERS) are copied, and the
verification of a session against the bundle of its own domain is tested with a bundle that exists as a ZIP in
scripts/test_second_attempt_review_v01.py.
Run from the project root: python3 -m pytest -q scripts/test_second_attempt_later_steps_v01.py
"""
import hashlib, json, shutil, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_domain_runs_v01 as F
import run_tpami_domain_v01 as M
import second_attempt_input_pins_v01 as PINS
import second_attempt_start_v01 as START
import station_domains_v02 as DS
import station_second_attempt_v01 as SA
import test_freeze_tpami_domain_runs_v01 as TF

pytestmark = pytest.mark.skipif(not (TF.REHEARSAL / 'manifest.json').exists() or not (ROOT / SA.GATE_RECORD).exists()
                                or not TF.draft_state(), reason='needs the GHCN rehearsal worlds, the gate record of the first attempt and the drafts')
T0 = datetime(2026, 11, 21, 0, 0, tzinfo=timezone.utc)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
at = lambda hours: T0 + timedelta(hours=hours)
LEFT_OUT = 'world_06'


@pytest.fixture(autouse=True)
def no_selected_domain():
    DS.select(None)
    yield
    DS.select(None)


def leave_out(wdir, world=LEFT_OUT):
    """The worlds folder as the builder of the second attempt writes it when one world is left out."""
    shutil.rmtree(wdir / world)
    man = json.loads((wdir / 'manifest.json').read_text())
    keys = [f'world_{i:02d}' for i in range(1, man['worlds'] + 1) if f'world_{i:02d}' != world]
    man.update(attempt=2, worlds_constructed=man['worlds'], worlds=len(keys), world_keys=keys,
               excluded_worlds=[dict(world=int(world[-2:]), world_key=world, unexpected=8)],
               files={k: v for k, v in man['files'].items() if not k.startswith(world + '/')})
    (wdir / 'manifest.json').write_text(json.dumps(man))
    return keys


def started_project(tmp_path):
    """The temporary project with a started second attempt and no admission yet."""
    root = TF.project(tmp_path)
    for rel in set(SA.PINNED) | {SA.GATE_RECORD} | set(F.SECOND_OTHERS):
        if not (root / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, root / rel)
    rules = json.loads((ROOT / SA.RULES).read_text())
    rules['status'] = 'frozen_for_this_test'
    (root / SA.RULES).write_text(json.dumps(rules, indent=1) + '\n')
    freeze = dict(record_id='test', created_utc=T0.isoformat(), files={p: SA.file_sha(root / p) for p in SA.PINNED})
    (root / SA.FREEZE_RECORD).write_text(json.dumps(freeze) + '\n')
    files = {SA.RULES: freeze['files'][SA.RULES], SA.FREEZE_RECORD: SA.file_sha(root / SA.FREEZE_RECORD)}
    reg = dict(url='https://osf.io/abcde', registered_utc=at(1).isoformat(), effective_utc=at(2).isoformat(), files=files,
               remote_check=dict(verified_utc=at(3).isoformat(), files=files))
    (root / SA.REGISTRATION).write_text(json.dumps(reg) + '\n')
    START.start_record(root, now=at(4))
    return root


def admit(root, domain, when, left_out=None):
    """An admission record in the form scripts/second_attempt_admit_v01.py writes (the fields the later steps read)."""
    spec = SA.SPEC[domain]
    wdir = root / spec['worlds']
    if left_out:
        leave_out(wdir, left_out)
    man = json.loads((wdir / 'manifest.json').read_text())
    (root / spec['a_report']).parent.mkdir(parents=True, exist_ok=True)
    (root / spec['a_report']).write_text(json.dumps(dict(domain=domain, stand_in=True)))
    evidence = {p: sha(root / p) for p in (spec['worlds'] + '/manifest.json', spec['a_report'], spec['acquisition'] + '/candidates.json')}
    rec = dict(record_id=SA.ADMISSION_ID.format(domain=domain), domain=domain, world_keys=F.world_keys(man), worlds_left_out=[left_out] if left_out else [],
               created_utc=when.isoformat(), admit_script_sha256=sha(root / SA.ADMIT_SCRIPT), start_record_sha256=sha(root / SA.START_RECORD), evidence=evidence)
    (root / SA.ADMISSION.format(domain=domain)).write_text(json.dumps(rec, indent=1) + '\n')
    return SA.admission(domain, root)


def runner_in(root, monkeypatch, record):
    """The runner module reading the temporary project as its frozen copy does (DESIGN_SHA as the freeze wrote it)."""
    monkeypatch.setattr(M, 'ROOT', root)
    monkeypatch.setattr(M, 'DESIGN', root / F.DESIGN)
    monkeypatch.setattr(M, 'DESIGN_SHA', record['design']['sha256'])
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    assert f"DESIGN_SHA = '{record['design']['sha256']}'" in (root / F.RUNNER).read_text()


@pytest.fixture
def usgs_first(tmp_path):
    """USGS admitted with world_06 left out, the design frozen for it; GHCN not yet admitted."""
    root = started_project(tmp_path)
    admit(root, 'usgs', at(5), left_out=LEFT_OUT)
    record = F.freeze(root, now=at(6).isoformat())
    return root, record


def test_names_carry_the_selected_domain_only():
    assert DS.name('dist/gradpred_domain_bundle_manifest_v01.json') == 'dist/gradpred_domain_bundle_manifest_v01.json'
    DS.SELECTED['domain'] = 'ghcn'
    assert DS.name('dist/gradpred_domain_bundle_manifest_v01.json') == 'dist/gradpred_domain_bundle_manifest_ghcn_v01.json'
    assert DS.name('START_HERE_GRADPRED_DOMAIN_v01.txt') == 'START_HERE_GRADPRED_DOMAIN_ghcn_v01.txt'
    assert DS.name(Path('/a_v01/b/pretraining_exposure_tpami_domain_v01.zip')) == Path('/a_v01/b/pretraining_exposure_tpami_domain_ghcn_v01.zip')
    for bad in ('dist/no_version.json', 'dist/x_v01_y_v01.json'):
        with pytest.raises(RuntimeError, match='No single version'):
            DS.name(bad)


def test_before_the_start_record_the_first_attempt_rules_answer(tmp_path):
    root = TF.project(tmp_path)                                           # no launch record, no start record: the registered flow
    assert not DS.started(root) and DS.among(DS.DOMAINS, root) == DS.DOMAINS == DS.freeze_domains(DS.DOMAINS, root)
    assert DS.section(root) is None and DS.pinned(root) == [] and DS.section_key(root) == 'station_domain_amendment'
    assert DS.evaluation_domains(root) == (DS.DOMAINS, dict(in_force=False, continuing=list(DS.DOMAINS)))
    with pytest.raises(RuntimeError, match='second attempt only'):
        DS.select('usgs', root)
    assert DS.selected() is None


def test_no_step_without_an_admitted_and_selected_domain(tmp_path):
    root = started_project(tmp_path)
    assert DS.started(root) and DS.section_key(root) == 'station_second_attempt'
    with pytest.raises(RuntimeError, match='No station domain is admitted'):
        F.freeze(root, now=at(6).isoformat())
    with pytest.raises(RuntimeError, match='name it'):
        DS.among(DS.DOMAINS, root)
    with pytest.raises(RuntimeError, match='not admitted'):
        DS.select('usgs', root)
    with pytest.raises(RuntimeError, match='without an admission or a stop record: usgs, ghcn'):
        DS.evaluation_domains(root)
    assert not (root / F.RECORD).exists() and json.loads((root / F.DESIGN).read_text())['status'] == 'draft_not_frozen'


def test_the_freeze_pins_the_admitted_domain_and_its_listed_worlds(usgs_first, monkeypatch):
    root, record = usgs_first
    design = json.loads((root / F.DESIGN).read_text())
    keys = [f'world_{i:02d}' for i in range(1, 17) if i != 6]
    assert design['input_pins']['ghcn'] is None and list(design['input_pins']['usgs']['world_metadata_sha256']) == keys
    assert record['worlds'] == dict(usgs=15) and list(record['input_pins']) == ['usgs']
    section = design['station_second_attempt']
    assert section == record['station_second_attempt'] and section['case'] == 'second_attempt' and section['domains'] == ['usgs']
    assert section['admissions']['usgs']['world_keys'] == keys and section['admissions']['usgs']['worlds_left_out'] == [LEFT_OUT]
    assert section['input_pin_records'] == {} and 'station_domain_amendment' not in design
    for rel in (SA.RULES, SA.FREEZE_RECORD, SA.REGISTRATION, SA.START_RECORD, SA.GATE_RECORD, SA.ADMISSION.format(domain='usgs'),
                'scripts/station_domains_v02.py', 'scripts/station_second_attempt_v01.py', 'scripts/second_attempt_input_pins_v01.py'):
        assert record['files'][rel] == sha(root / rel)
    assert SA.ADMISSION.format(domain='ghcn') not in record['files']
    assert record['note'].startswith('Frozen under the second attempt of the station domains (protocol/station_second_attempt_v01.json) after the '
                                     'formal worlds of usgs were admitted and before any domain job; a station domain admitted later adds its record')
    runner_in(root, monkeypatch, record)
    wdir, man = M.open_domain('usgs')
    assert M.STATE['pins'] == design['input_pins']['usgs'] and M.world_names(man) == tuple(keys)
    assert M.group_worlds(man, 'a') == tuple(keys[:7]) and M.group_worlds(man, 'b') == tuple(keys[7:]) and keys[7] == 'world_09'
    jobs = M.job_list('moirai2_usgs_a')
    assert sorted({j['world'] for j in jobs if 'world' in j}) == keys[:7] and not any(LEFT_OUT in j['id'] for j in jobs)
    assert len(jobs) == 1 + 7 + 8 * 7 + 3 * 4 + 1                          # gate, base evaluations, policies, the four bridge worlds, the repeat
    assert sorted({j['world'] for j in M.job_list('tirex_usgs_b') if 'world' in j}) == keys[7:]
    with pytest.raises(RuntimeError, match='Unknown world'):
        M.world_meta(LEFT_OUT)
    DS.select('usgs', root)
    assert DS.among(DS.DOMAINS, root) == ('usgs',) and DS.input_pins('usgs', root) == (design['input_pins']['usgs'], F.DESIGN)
    assert DS.pinned(root)[-1] == SA.ADMISSION.format(domain='usgs') and DS.section(root)['domains'] == ['usgs']


def test_a_domain_admitted_later_needs_its_record_of_input_pins(usgs_first, monkeypatch):
    root, record = usgs_first
    runner_in(root, monkeypatch, record)
    with pytest.raises(RuntimeError, match='not pinned by the design'):   # before its admission and its record the runner refuses GHCN
        M.open_domain('ghcn')
    with pytest.raises(RuntimeError, match='not admitted'):
        PINS.check('ghcn', root)
    admit(root, 'ghcn', at(7))
    DS.select('ghcn', root)
    with pytest.raises(RuntimeError, match='has no record of input pins'):
        DS.among(DS.DOMAINS, root)
    with pytest.raises(RuntimeError, match='already pins the worlds of usgs'):
        PINS.check('usgs', root)
    with pytest.raises(RuntimeError, match='must follow the freeze of the design and the admission'):
        PINS.write('ghcn', root, now=at(6.5))
    assert not (root / DS.INPUT_PINS.format(domain='ghcn')).exists()
    found = PINS.check('ghcn', root)
    rec = PINS.write('ghcn', root, now=at(8))
    assert rec['input_pins'] == found['input_pins'] and rec['worlds'] == 16 and rec['design_sha256'] == record['design']['sha256']
    with pytest.raises(RuntimeError, match='stands'):
        PINS.write('ghcn', root, now=at(9))
    assert DS.among(DS.DOMAINS, root) == ('ghcn',) and DS.input_pins('ghcn', root) == (rec['input_pins'], DS.INPUT_PINS.format(domain='ghcn'))
    assert DS.pinned(root)[-2:] == [SA.ADMISSION.format(domain='ghcn'), DS.INPUT_PINS.format(domain='ghcn')]
    assert DS.section(root)['input_pin_records']['ghcn']['sha256'] == sha(root / DS.INPUT_PINS.format(domain='ghcn'))
    wdir, man = M.open_domain('ghcn')
    assert M.STATE['pins'] == rec['input_pins'] and len(M.world_names(man)) == 16 and len(M.job_list('chronos2_ghcn_b')) == 8 + 8 * 8 + 1
    design = json.loads((root / F.DESIGN).read_text())
    assert design['input_pins']['ghcn'] is None and sha(root / F.DESIGN) == record['design']['sha256']        # the frozen design is untouched
    assert DS.evaluation_domains(root)[0] == ('usgs', 'ghcn')


def test_changed_inputs_are_refused_by_the_runner_and_by_the_domain_set(usgs_first, monkeypatch):
    root, record = usgs_first
    runner_in(root, monkeypatch, record)
    admit(root, 'ghcn', at(7))
    PINS.write('ghcn', root, now=at(8))
    path = root / DS.INPUT_PINS.format(domain='ghcn')
    text = path.read_text()
    rec = json.loads(text)

    def with_record(changed, match, call):
        path.write_text(json.dumps(changed))
        with pytest.raises(RuntimeError, match=match):
            call()
        path.write_text(text)
    with_record(dict(rec, design_sha256='0' * 64), 'another design or freeze record', lambda: M.open_domain('ghcn'))
    with_record(dict(rec, domain='usgs'), 'Not the record of input pins of ghcn', lambda: M.open_domain('ghcn'))
    with_record(dict(rec, input_pins={k: v for k, v in rec['input_pins'].items() if k != 'candidates_sha256'}), 'malformed', lambda: M.open_domain('ghcn'))
    with_record(dict(rec, input_pins=dict(rec['input_pins'], manifest_sha256='0' * 64)), 'manifest changed', lambda: M.open_domain('ghcn'))
    with_record(dict(rec, script_sha256='0' * 64), 'not written by the pinned script', lambda: DS.input_pins('ghcn', root))
    with_record(dict(rec, admission=dict(rec['admission'], sha256='0' * 64)), 'another admission record', lambda: DS.input_pins('ghcn', root))
    with_record(dict(rec, input_pins=dict(rec['input_pins'], candidates_sha256='0' * 64)), 'not those its admission names', lambda: DS.input_pins('ghcn', root))
    M.open_domain('ghcn')
    man = root / SA.SPEC['ghcn']['worlds'] / 'manifest.json'               # worlds changed after the admission
    man_text = man.read_text()
    man.write_text(man_text + ' ')
    with pytest.raises(RuntimeError, match='manifest changed'):
        M.open_domain('ghcn')
    with pytest.raises(RuntimeError, match='Evidence of the admission record changed'):
        DS.select('ghcn', root)
    man.write_text(man_text)
    design_path = root / F.DESIGN                                          # a design that names other worlds than the rules fix
    design_text = design_path.read_text()
    design_path.write_text(design_text.replace(SA.SPEC['ghcn']['worlds'], 'data/elsewhere/ghcn/worlds'))
    with pytest.raises(RuntimeError, match='differs from its freeze record'):
        DS.input_pins('ghcn', root)
    design_path.write_text(design_text)
    assert DS.select('ghcn', root) == 'ghcn' and DS.among(('usgs', 'ghcn'), root) == ('ghcn',)


def test_both_domains_admitted_before_the_freeze_are_both_pinned_by_the_design(tmp_path):
    root = started_project(tmp_path)
    admit(root, 'usgs', at(5), left_out=LEFT_OUT)
    admit(root, 'ghcn', at(5.5))
    record = F.freeze(root, now=at(6).isoformat())
    assert record['worlds'] == dict(usgs=15, ghcn=16) and record['station_second_attempt']['domains'] == ['usgs', 'ghcn']
    assert ' usgs and ghcn were admitted' in record['note']
    with pytest.raises(RuntimeError, match='already pins the worlds of ghcn'):
        PINS.check('ghcn', root)
    for d in DS.DOMAINS:
        DS.select(d, root)
        assert DS.among(DS.DOMAINS, root) == (d,) and DS.input_pins(d, root)[1] == F.DESIGN


def test_the_freeze_refuses_a_design_with_other_paths_or_an_early_record_of_pins(tmp_path):
    root = started_project(tmp_path)
    admit(root, 'usgs', at(5), left_out=LEFT_OUT)
    (root / DS.INPUT_PINS.format(domain='ghcn')).write_text('{}')
    with pytest.raises(RuntimeError, match='exists before the freeze'):
        F.freeze(root, now=at(6).isoformat())
    (root / DS.INPUT_PINS.format(domain='ghcn')).unlink()
    design = json.loads((root / F.DESIGN).read_text())
    spec = SA.SPEC['usgs']
    shutil.copytree(root / spec['worlds'], root / 'data/other/worlds')
    design['domains']['usgs']['worlds'] = 'data/other/worlds'
    (root / F.DESIGN).write_text(json.dumps(design, indent=1))
    with pytest.raises(RuntimeError, match='names other worlds or another acquisition of usgs'):
        F.freeze(root, now=at(6).isoformat())
    assert not (root / F.RECORD).exists()


def test_a_manifest_with_malformed_world_keys_is_refused():
    base = dict(worlds=3)
    for keys in (['world_01', 'world_03'], ['world_02', 'world_01', 'world_03'], ['world_01', 'world_01', 'world_02'], ['world_1', 'world_02', 'world_03'],
                 ['world_01', 'world_02', 'world_17'], ['world_00', 'world_01', 'world_02']):
        with pytest.raises(RuntimeError, match='world keys'):
            M.world_names(dict(base, world_keys=keys))
    assert M.world_names(dict(base, world_keys=['world_02', 'world_05', 'world_16'])) == ('world_02', 'world_05', 'world_16')


def test_session_groups_go_by_world_number_and_eight_worlds_are_one_group():
    names = lambda numbers: [f'world_{i:02d}' for i in numbers]
    full = dict(worlds=16)
    assert M.group_worlds(full, 'a') == tuple(names(range(1, 9))) and M.group_worlds(full, 'b') == tuple(names(range(9, 17)))
    for w in range(1, 17):                                                 # worlds numbered 1..W: the first eight and the rest, as before
        man = dict(worlds=w)
        assert M.group_worlds(man, 'a') == M.world_names(man)[:8] and M.group_worlds(man, 'b') == M.world_names(man)[8:]
    eight = dict(worlds=8, world_keys=names([1, 2, 4, 5, 7, 8, 9, 12]))    # exactly eight remaining worlds: one group with all of them
    assert M.group_worlds(eight, 'a') == tuple(eight['world_keys']) and M.group_worlds(eight, 'b') == ()
    nine = dict(worlds=9, world_keys=names([1, 2, 4, 5, 7, 9, 12, 13, 16]))
    assert M.group_worlds(nine, 'a') == tuple(names([1, 2, 4, 5, 7])) and M.group_worlds(nine, 'b') == tuple(names([9, 12, 13, 16]))


# --- one bundle, one bundle freeze record and one archive registration per station domain ----------------------------

def later_domain(root):
    """GHCN admitted after the freeze of the design, with its record of input pins."""
    admit(root, 'ghcn', at(7))
    return PINS.write('ghcn', root, now=at(8))


def test_the_bundle_freeze_of_a_domain_pins_its_worlds_and_records(usgs_first, monkeypatch):
    import freeze_gradpred_domain_later_v01 as FZ
    import build_gradpred_domain_colab_v01 as BG
    root, record = usgs_first
    later_domain(root)
    monkeypatch.setattr(FZ, 'ROOT', root)
    monkeypatch.setattr(BG, 'ROOT', root)
    base = FZ.STATION['records']['bundle']
    assert FZ.record_path('bundle', FZ.STATION) == base and BG.bundle_files() == BG.FILES          # no domain selected: the names as they are
    with pytest.raises(RuntimeError, match='name it'):
        FZ.inputs('bundle', FZ.STATION)
    found = {}
    for domain in DS.DOMAINS:
        DS.select(domain, root)
        own = f'protocol/gradpred_domain_bundle_freeze_record_{domain}_v01.json'
        assert FZ.record_path('bundle', FZ.STATION) == own and FZ.record_path('scoring', FZ.STATION) == FZ.STATION['records']['scoring']
        assert FZ.record_path('bundle', FZ.WIND) == FZ.WIND['records']['bundle']                 # the wind chain keeps its names
        files = BG.bundle_files()
        assert own in files and base not in files and [f for f in files if f not in (own, DS.INPUT_PINS.format(domain=domain))] == [f for f in BG.FILES if f != base]
        found[domain] = FZ.inputs('bundle', FZ.STATION)
        assert own not in found[domain] and f"{SA.SPEC[domain]['worlds']}/manifest.json" in found[domain]
        assert set(DS.pinned(root)) <= set(found[domain]) and SA.ADMISSION.format(domain=domain) in found[domain]
    other = lambda d: 'ghcn' if d == 'usgs' else 'usgs'
    for domain in DS.DOMAINS:                                              # nothing of the other domain is an input
        assert not any(f'/{other(domain)}/' in f or f'_{other(domain)}_' in f for f in found[domain] if f not in BG.FILES)
    assert DS.INPUT_PINS.format(domain='ghcn') in found['ghcn'] and DS.INPUT_PINS.format(domain='usgs') not in found['usgs']


def test_the_wind_bundle_record_relies_on_the_station_bundle_records_that_exist(usgs_first, monkeypatch):
    import freeze_gradpred_domain_later_v01 as FZ
    root, record = usgs_first
    base = FZ.STATION['records']['bundle']
    assert FZ.station_records('bundle') == (base,) and FZ.station_records('scoring') == (FZ.STATION['records']['scoring'],)   # the project: not started
    monkeypatch.setattr(FZ, 'ROOT', root)
    names = [f'protocol/gradpred_domain_bundle_freeze_record_{d}_v01.json' for d in DS.DOMAINS]
    with pytest.raises(RuntimeError, match='No station domain has a frozen bundle builder'):
        FZ.earlier_records('bundle', FZ.WIND)
    (root / names[0]).write_text('{}')
    assert FZ.station_records('bundle') == (names[0],) and names[0] in FZ.earlier_records('bundle', FZ.WIND)
    assert FZ.station_records('scoring') == (FZ.STATION['records']['scoring'],)
    (root / names[1]).write_text('{}')                                     # a record written later does not change what an earlier wind record named
    assert FZ.station_records('bundle') == tuple(names) and FZ.station_records('bundle', recorded={names[0], 'x'}) == (names[0],)
    assert FZ.earlier_records('bundle', FZ.STATION) == tuple(FZ.STATION['earlier']) + (FZ.STATION['domain_freeze'],)
    with pytest.raises(RuntimeError, match='No station domain has a frozen bundle builder'):
        FZ.station_records('bundle', recorded={'protocol/other.json'})


def write_archive(root, domain, hour=20):
    out = root / 'evidence/gradpred_domain_v01' / domain
    out.mkdir(parents=True)
    adm = SA.ADMISSION.format(domain=domain)
    section = dict(case='second_attempt', domains=[domain], admissions={domain: dict(path=adm, sha256=sha(root / adm))})
    (out / 'ARCHIVE_MANIFEST.json').write_text(json.dumps(dict(domain=domain, created_utc=at(hour).isoformat(), files={}, station_second_attempt=section)))
    (out / 'PREDICTIONS.json').write_text(json.dumps(dict(domain=domain, predictions='stand-in')))
    (out / 'REFERENCES.json').write_text(json.dumps(dict(domain=domain, references='stand-in')))
    return {n: sha(out / n) for n in ('ARCHIVE_MANIFEST.json', 'PREDICTIONS.json', 'REFERENCES.json')}


def test_the_training_bundle_of_a_domain_needs_the_registration_of_its_own_archive(usgs_first, monkeypatch):
    import build_tpami_domain_colab_v01 as BT
    root, record = usgs_first
    monkeypatch.setattr(BT, 'ROOT', root)
    monkeypatch.setattr(BT, 'current_time', lambda: at(40))               # the build follows the registration (at(30))
    with pytest.raises(RuntimeError, match='name it'):
        BT.prediction_files(root)
    DS.select('usgs', root)
    assert BT.first_number() == 40 and BT.bundle_files() == BT.FILES
    with pytest.raises(RuntimeError, match='missing: evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json'):
        BT.prediction_files(root)
    files = write_archive(root, 'usgs')
    own = 'protocol/gradpred_osf_registration_usgs_v01.json'
    with pytest.raises(RuntimeError, match='gradpred_osf_registration_usgs_v01.json\\) is required before the training bundle'):
        BT.prediction_files(root)
    admission = dict(path=SA.ADMISSION.format(domain='usgs'), sha256=sha(root / SA.ADMISSION.format(domain='usgs')))
    reg = dict(url='https://osf.io/fghij', registered_utc=at(30).isoformat(), domains=dict(usgs=dict(files=files)), second_attempt_admission_record=admission)
    (root / BT.PREDICTION_REGISTRATION).write_text(json.dumps(reg))        # a record under the name without the domain is not read
    with pytest.raises(RuntimeError, match='is required before the training bundle'):
        BT.prediction_files(root)
    (root / BT.PREDICTION_REGISTRATION).unlink()
    (root / own).write_text(json.dumps(reg))
    assert BT.prediction_files(root) == ['evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json']
    for changed, message in ((dict(reg, second_attempt_admission_record=dict(admission, sha256='0' * 64)), 'with its current SHA-256'),
                             ({k: v for k, v in reg.items() if k != 'second_attempt_admission_record'}, 'station_second_attempt_admission_usgs_v01.json with its current'),
                             (dict(reg, single_domain_gate_record=admission, second_attempt_admission_record=None), 'with its current SHA-256'),
                             (dict(reg, domains=dict(usgs=dict(files=files), ghcn=dict(files={}))), 'must list that domain'),
                             (dict(reg, registered_utc=at(20).isoformat()), 'must follow its archive manifest'),
                             (dict(reg, domains=dict(usgs=dict(files=dict(files, **{'PREDICTIONS.json': '0' * 64})))), 'registered files must be')):
        (root / own).write_text(json.dumps(changed))
        with pytest.raises(RuntimeError, match=message):
            BT.prediction_files(root)
    (root / own).write_text(json.dumps(reg))
    later_domain(root)
    DS.select('ghcn', root)
    assert BT.first_number() == 48 and BT.bundle_files() == BT.FILES + [DS.INPUT_PINS.format(domain='ghcn')]
    with pytest.raises(RuntimeError, match='missing: evidence/gradpred_domain_v01/ghcn/ARCHIVE_MANIFEST.json'):
        BT.prediction_files(root)                                          # the archive and registration of USGS do not serve GHCN


def test_sessions_and_input_checks_of_the_emulation_with_a_world_left_out(usgs_first, monkeypatch):
    import build_gradpred_domain_colab_v01 as BG
    import run_gradpred_domain_v01 as GD
    root, record = usgs_first
    runner_in(root, monkeypatch, record)
    keys = [f'world_{i:02d}' for i in range(1, 17) if i != 6]
    jobs = BG.session_jobs(GD, ('usgs',))
    assert list(jobs) == ['fast3_usgs', 'tirex_usgs_a', 'tirex_usgs_b'] and [BG.NUMBERS[s] for s in jobs] == [32, 33, 34]
    worlds = lambda s: sorted({j['world'] for j in jobs[s] if j['kind'] == 'emulate'})
    assert worlds('fast3_usgs') == keys and worlds('tirex_usgs_a') == keys[:7] and worlds('tirex_usgs_b') == keys[7:]
    assert jobs['tirex_usgs_a'][1]['world'] == 'world_01' and len(jobs['fast3_usgs']) == 2 + 3 * 15            # two adapter gates, three families
    checks = GD.check_inputs('tirex_usgs_a')
    assert sorted(checks) == keys[:7] and all(set(v['exposed_units']) == set(GD.TREATED) for v in checks.values())
    DS.select('usgs', root)
    monkeypatch.setattr(BG, 'ROOT', root)
    assert BG.not_built(jobs, ('usgs',), dry_run=False) == [] and BG.not_built({'fast3_usgs': []}, ('usgs',), dry_run=False) == ['tirex_usgs_a', 'tirex_usgs_b']
    assert BG.not_built(jobs, ('usgs',), dry_run=True) == ['fast3_ghcn', 'tirex_ghcn_a', 'tirex_ghcn_b']


def test_training_sessions_and_notebook_numbers_per_domain(usgs_first, monkeypatch):
    import build_tpami_domain_colab_v01 as BT
    root, record = usgs_first
    runner_in(root, monkeypatch, record)
    assert BT.session_order(None, ('usgs',)) == [f'{f}_usgs_{g}' for f in BT.FAMILY_ORDER for g in ('a', 'b')]
    assert BT.first_number() == 40
    later_domain(root)
    DS.select('ghcn', root)
    assert BT.session_order(None, ('ghcn',)) == [f'{f}_ghcn_{g}' for f in BT.FAMILY_ORDER for g in ('a', 'b')] and BT.first_number() == 48


def test_scoring_runs_for_the_selected_admitted_domain_only(usgs_first, monkeypatch):
    import score_gradpred_domain_v01 as SC
    root, record = usgs_first
    assert SC.of_domain(SC.BUNDLE_MANIFEST) == SC.BUNDLE_MANIFEST and SC.second_attempt_fields('usgs') == {}
    monkeypatch.setattr(SC, 'ROOT', root)
    with pytest.raises(RuntimeError, match='scoring runs for the selected, admitted domain'):
        SC.archive('usgs', [])
    SC.select_domain('usgs')
    assert DS.selected() == 'usgs' and SC.of_domain(SC.BUNDLE_MANIFEST).name == 'gradpred_domain_bundle_manifest_usgs_v01.json'
    assert SC.of_domain(SC.BUNDLE_ZIP).name == 'pretraining_exposure_gradpred_domain_usgs_v01.zip'
    assert SC.of_domain(SC.BUNDLE_FREEZE).name == 'gradpred_domain_bundle_freeze_record_usgs_v01.json' and SC.of_domain(SC.BUNDLE_FREEZE).parent == SC.BUNDLE_FREEZE.parent
    fields = SC.second_attempt_fields('usgs')
    assert list(fields) == ['station_second_attempt'] and fields['station_second_attempt']['domains'] == ['usgs']
    assert fields['station_second_attempt']['admissions']['usgs']['sha256'] == sha(root / SA.ADMISSION.format(domain='usgs'))
    with pytest.raises(RuntimeError, match='not the domain scored'):
        SC.second_attempt_fields('ghcn')
    with pytest.raises(RuntimeError, match='scoring runs for the selected, admitted domain'):
        SC.archive('ghcn', [])
    with pytest.raises(RuntimeError, match='not admitted'):
        SC.select_domain('ghcn')
