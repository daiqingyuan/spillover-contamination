"""Tests of the four scripts that take the station domains from scripts/station_domain_set_v01.py (single-domain
amendment): the freeze of the domain runs, the inputs of the emulation bundle's freeze, the emulation sessions and the
training bundle's prediction files and sessions. End to end, the gate (scripts/single_domain_gate_v01.py) decides on
synthetic acquisitions in a project whose worlds pass the real checks of the domain-run freeze, writes its record, and the
real freeze follows: refusing in cases C and both_stopped and without a gate record while the amendment is in force,
freezing both domains in cases A and not_applicable, the continuing domain in case B, and both domains unchanged when the
amendment is not in force. Other tests write a case-B gate record directly, in the form the gate writes it, over an
amendment, registration and launch record that pass the checks of station_domain_set_v01. Run from the project root."""
import ast, json, re, shutil, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM
import formal_launch_v01 as FL
import freeze_tpami_domain_runs_v01 as F
import single_domain_gate_v01 as G
import test_freeze_tpami_domain_runs_v01 as TF
import test_single_domain_gate_v01 as TG

REHEARSAL = ROOT / 'data/domains_rehearsal_v01'
WHEN = '2026-11-21T00:00:00+00:00'


def open_single_path(root, q, continuing=None):
    """Amendment frozen, registered (effective, remotely checked), launch record and log, the A report of q and a case-B
    gate record that names q as the continuing domain (continuing overrides the name written, for refusals). Returns the
    stopped domain."""
    s = next(d for d in AM.DOMAINS if d != q)
    TG.amend(root)
    FL.launch(q, ['--mode', 'formal', '--out', 'x'], root, execv=lambda *a: None, now=TG.T(4))
    TG.write_a_report(root, q)
    pins = json.loads((root / AM.AMENDMENT_RECORD).read_text())['files']
    evidence = {p: AM.file_sha(root / p) for p in (AM.LAUNCH_RECORD, AM.LAUNCH_LOG, AM.A_REPORT.format(domain=q))}
    TG.write_json(root / AM.GATE_RECORD, dict(
        record_id=AM.GATE_ID, created_utc=TG.iso(10), case='B', reasons=[], continuing_domain=continuing or q, stopped_domain=s,
        stop_rule='fewer_than_8_worlds', stop_branch='candidates', gate_script_sha256=pins[AM.GATE_SCRIPT],
        amendment_freeze_record_sha256=AM.file_sha(root / AM.AMENDMENT_RECORD), registration_sha256=AM.file_sha(root / AM.REGISTRATION),
        launch_record_sha256=AM.file_sha(root / AM.LAUNCH_RECORD), evidence=evidence))
    return s


def draft_or_skip():
    if not TF.draft_state():
        pytest.skip('the domain runs are frozen: the freeze is tested before it')


# --- the gate followed by the real freeze (end to end) ---------------------------------------------------------------

def gate_project(tmp_path, name='a', in_force=True, built=AM.DOMAINS, a_reports=None, acq=None, amended=True):
    """A project of test_freeze_tpami_domain_runs_v01 (formal-marked rehearsal worlds of both domains, Wikipedia evidence)
    with the gate's inputs: per domain the pinned snapshot and a synthetic formal acquisition (acq overrides; a domain not
    in built has 200 passed pairs of 300 and its worlds removed) and the A report of every domain in a_reports (default:
    built). With amended, the amendment is frozen and the acquisitions launched, registered before the launch when in_force
    and after it otherwise (so that the launch record names no registration)."""
    root = TF.project(tmp_path / name)
    design = json.loads((root / F.DESIGN).read_text())
    if amended:
        TG.amend(root, register=(1, 2, 3) if in_force else None)
        TG.launch(root)
        if not in_force:
            TG.register_amendment(root, 5, 6, 7)
    for d in AM.DOMAINS:
        TG.seed_snapshot(root, d)
        TG.write_acquisition(root, d, **(acq or {}).get(d, {} if d in built else dict(candidates=300, passed=200)))
        if d not in built:
            shutil.rmtree(root / design['domains'][d]['worlds'])
    for d in (built if a_reports is None else a_reports):
        TG.write_a_report(root, d, 16)
    return root


def decide(root, replays=None):
    """The gate on the project (station freeze checks stood in, the real world checks of the domain-run freeze), its
    record written at hour 10."""
    res = G.assess(root, check_record=lambda d, r: None, replay_fn=lambda r, d: (replays or {})[d])
    G.write_record(res, root, now=TG.T(10))
    return res


def drafts(root):
    return {p: AM.file_sha(root / p) for p in (F.DESIGN, F.PLAN, F.RUNNER, F.ANALYSIS)}


def untimed_error_record(root, d):
    with open(root / f'data/domains_v01/{d}/acquisition/raw/errors.jsonl', 'a') as f:
        f.write(json.dumps(dict(url='https://example.org/x', error='HTTP 503', attempt=1)) + '\n')


@pytest.mark.parametrize('case', ['missing_a_report', 'missing_a_report_and_untimed_record', 'untimed_record',
                                  'order_failure_and_missing_a_report', 'leak_stop', 'both_stopped', 'no_gate_decision'])
def test_end_to_end_the_freeze_refuses_without_a_continuing_case(tmp_path, case):
    """In force: case C (both worlds manifests with one A report missing, alone, with a request-log record without a UTC
    time, or with a request recorded before the launch record; a record without a UTC time alone; a leak stop), case
    both_stopped, or no gate record: the freeze refuses before writing anything."""
    draft_or_skip()
    if case in ('missing_a_report', 'missing_a_report_and_untimed_record', 'untimed_record', 'order_failure_and_missing_a_report'):
        root = gate_project(tmp_path, a_reports=AM.DOMAINS if case == 'untimed_record' else ('usgs',),
                            acq=dict(usgs=dict(requests=(3.9, 5))) if case == 'order_failure_and_missing_a_report' else None)
        if case in ('missing_a_report_and_untimed_record', 'untimed_record'):
            untimed_error_record(root, 'usgs')
        assert decide(root)['case'] == 'C'
    elif case == 'leak_stop':
        root = gate_project(tmp_path, built=('usgs',))
        assert decide(root, dict(ghcn=TG.stopped('Leak check failed (Q_sd, world 3)')))['case'] == 'C'
    elif case == 'both_stopped':
        root = gate_project(tmp_path, built=())
        assert decide(root, dict(usgs=TG.stopped(), ghcn=TG.stopped()))['case'] == 'both_stopped'
    else:
        root = gate_project(tmp_path)
    before = drafts(root)
    message = {'both_stopped': 'The gate decided case both_stopped', 'no_gate_decision': 'the gate has not decided'}.get(case, 'The gate decided case C')
    with pytest.raises(RuntimeError, match=message):
        F.freeze(root, now=WHEN)
    assert not (root / F.RECORD).exists() and drafts(root) == before


@pytest.mark.parametrize('case', ['A', 'not_applicable'])
def test_end_to_end_cases_a_and_not_applicable_freeze_the_registered_flow(tmp_path, case):
    """Both domains, every check of the registered flow; compared with the same project without the amendment, only the
    amendment section and its five pins are added (the design text, and so the runner's DESIGN_SHA, carry the section)."""
    draft_or_skip()
    acq = dict(usgs=dict(requests=(3.9, 5))) if case == 'not_applicable' else None    # a request recorded before the launch
    root = gate_project(tmp_path, 'in_force', acq=acq)
    assert decide(root)['case'] == case
    plain = gate_project(tmp_path, 'plain', acq=acq, amended=False)
    rec, ref = F.freeze(root, now=WHEN), F.freeze(plain, now=WHEN)
    design, ref_design = (json.loads((r / F.DESIGN).read_text()) for r in (root, plain))
    assert set(rec['input_pins']) == set(AM.DOMAINS) and rec['worlds'] == {d: 16 for d in AM.DOMAINS}
    assert rec['station_domain_amendment'] == design['station_domain_amendment'] and design['station_domain_amendment']['case'] == case
    assert 'continuing_domain' not in rec['station_domain_amendment'] and rec['note'] == ref['note']
    design.pop('station_domain_amendment')
    assert design == ref_design and (root / F.PLAN).read_bytes() == (plain / F.PLAN).read_bytes()
    assert (root / F.ANALYSIS).read_bytes() == (plain / F.ANALYSIS).read_bytes()
    files, ref_files = rec.pop('files'), ref.pop('files')
    assert set(files) == set(ref_files) | set(AM.pinned(root)) and all(files[p] == h for p, h in ref_files.items())
    for r in (rec, ref):
        for key in ('design', 'runner_sha256', 'station_domain_amendment'):
            r.pop(key, None)
    assert rec == ref


def test_end_to_end_case_b_freezes_the_continuing_domain(tmp_path):
    draft_or_skip()
    root = gate_project(tmp_path, built=('usgs',))
    assert decide(root, dict(ghcn=TG.stopped()))['case'] == 'B'
    rec = F.freeze(root, now=WHEN)
    frozen = json.loads((root / F.DESIGN).read_text())
    assert set(rec['input_pins']) == {'usgs'} and frozen['input_pins']['ghcn'] is None
    assert rec['station_domain_amendment']['case'] == 'B' and rec['station_domain_amendment']['continuing_domain'] == 'usgs'
    assert rec['note'].startswith('Frozen under the single-domain amendment after the formal worlds of usgs were built')
    assert AM.continuing_domains(root) == ('usgs',)                     # the gate record is older than the freeze record


def test_end_to_end_not_in_force_is_the_registered_flow(tmp_path):
    """Launched before the registration: the launch record names none, the freeze equals the one without any amendment
    file, and a gate record that appears is refused."""
    draft_or_skip()
    root = gate_project(tmp_path, 'late', in_force=False, built=('usgs',))
    assert G.assess(root, check_record=lambda d, r: None)['case'] == 'not_in_force'
    with pytest.raises(RuntimeError, match='No formal worlds for ghcn'):
        F.freeze(root, now=WHEN)                                        # both domains stay required
    root = gate_project(tmp_path, 'late_both', in_force=False)
    plain = gate_project(tmp_path, 'plain', amended=False)
    TG.write_json(root / AM.GATE_RECORD, dict(record_id=AM.GATE_ID, case='B'))
    with pytest.raises(RuntimeError, match='not in force'):
        F.freeze(root, now=WHEN)
    (root / AM.GATE_RECORD).rename(root / 'stray_gate_record.json')
    rec, ref = F.freeze(root, now=WHEN), F.freeze(plain, now=WHEN)
    assert rec == ref and 'station_domain_amendment' not in rec and set(rec['files']) == set(F.OTHERS)
    assert all((root / p).read_bytes() == (plain / p).read_bytes() for p in (F.DESIGN, F.PLAN, F.RUNNER, F.ANALYSIS))


# --- the freeze with a case-B gate record written directly ------------------------------------------------------------

@pytest.mark.parametrize('q', ['usgs', 'ghcn'])
def test_freeze_pins_the_continuing_domain_only(tmp_path, q):
    draft_or_skip()
    root = TF.project(tmp_path)
    design = json.loads((root / F.DESIGN).read_text())
    s = open_single_path(root, q)
    shutil.rmtree(root / design['domains'][s]['worlds'])                 # the stopped domain wrote no worlds
    rec = F.freeze(root, now=WHEN)
    frozen = json.loads((root / F.DESIGN).read_text())
    assert set(rec['input_pins']) == {q} and rec['worlds'] == {q: 16}
    assert frozen['input_pins'][s] is None and frozen['input_pins'][q] == rec['input_pins'][q]
    assert rec['station_domain_amendment'] == frozen['station_domain_amendment'] == AM.section(root)
    assert rec['station_domain_amendment']['continuing_domain'] == q and rec['station_domain_amendment']['stopped_domain'] == s
    assert set(rec['files']) == set(F.OTHERS) | set(AM.pinned(root)) and AM.GATE_RECORD in rec['files']
    assert rec['note'].startswith(f'Frozen under the single-domain amendment after the formal worlds of {q} were built')


def test_freeze_needs_the_continuing_worlds(tmp_path):
    draft_or_skip()
    root = TF.project(tmp_path)
    design = json.loads((root / F.DESIGN).read_text())
    open_single_path(root, 'usgs')
    shutil.rmtree(root / design['domains']['usgs']['worlds'])
    with pytest.raises(RuntimeError, match='No formal worlds for usgs'):
        F.freeze(root)
    assert not (root / F.RECORD).exists()


def test_not_in_force_both_domains_stay_required(tmp_path):
    """Without a launch record that names the registration the registered flow applies: a missing domain stops the freeze."""
    draft_or_skip()
    root = TF.project(tmp_path)
    design = json.loads((root / F.DESIGN).read_text())
    shutil.rmtree(root / design['domains']['ghcn']['worlds'])
    with pytest.raises(RuntimeError, match='No formal worlds for ghcn'):
        F.freeze(root)
    assert not (root / F.RECORD).exists() and json.loads((root / F.DESIGN).read_text())['status'] == 'draft_not_frozen'


@pytest.mark.parametrize('tamper', ['launch_log', 'wind'])
def test_a_gate_record_failing_its_checks_stops_the_freeze_before_writing(tmp_path, tamper):
    draft_or_skip()
    root = TF.project(tmp_path)
    design = json.loads((root / F.DESIGN).read_text())
    if tamper == 'wind':
        open_single_path(root, 'usgs', continuing='wind')                 # wind is no station domain and takes no place
    else:
        open_single_path(root, 'usgs')
        FL.launch('ghcn', ['--mode', 'formal', '--out', 'y'], root, execv=lambda *a: None, now=TG.T(11))   # evidence changed
    shutil.rmtree(root / design['domains']['ghcn']['worlds'])
    before = drafts(root)
    with pytest.raises(RuntimeError):
        F.freeze(root)
    assert not (root / F.RECORD).exists() and drafts(root) == before


def test_the_runner_refuses_the_stopped_domain_even_with_worlds(tmp_path, monkeypatch):
    draft_or_skip()
    import run_tpami_domain_v01 as M
    root = TF.project(tmp_path)
    design = json.loads((root / F.DESIGN).read_text())
    keep = root.parent / 'ghcn_worlds_kept'
    shutil.move(str(root / design['domains']['ghcn']['worlds']), keep)
    open_single_path(root, 'usgs')
    F.freeze(root, now=WHEN)
    shutil.move(str(keep), root / design['domains']['ghcn']['worlds'])     # worlds of the stopped domain appear afterwards
    frozen = json.loads((root / F.DESIGN).read_text())
    monkeypatch.setattr(M, 'ROOT', root)
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='The ghcn worlds are not pinned by the design'):
        M.open_domain('ghcn', frozen)
    wdir, man = M.open_domain('usgs', frozen)
    assert man['domain'] == 'usgs' and man['worlds'] == 16


# --- emulation and training bundles -----------------------------------------------------------------------------------

@pytest.mark.parametrize('q', ['usgs', 'ghcn'])
def test_emulation_bundle_freeze_pins_the_continuing_worlds_and_the_amendment(tmp_path, monkeypatch, q):
    import freeze_gradpred_domain_later_v01 as FZ
    root = tmp_path / 'p'
    root.mkdir()
    s = open_single_path(root, q)
    both = FZ.inputs('bundle', FZ.STATION)                                 # the project itself: the amendment not in force
    monkeypatch.setattr(FZ, 'ROOT', root)
    one = FZ.inputs('bundle', FZ.STATION)
    d = json.loads((ROOT / 'protocol/tpami_domain_runs_design_v01.json').read_text())
    manifests = {dom: f"{d['domains'][dom]['worlds']}/manifest.json" for dom in AM.DOMAINS}
    assert set(manifests.values()) <= set(both)
    assert set(both) - set(one) == {manifests[s]} and set(one) - set(both) == set(AM.pinned(root))


@pytest.mark.parametrize('q, W, expected', [
    ('usgs', 16, ['fast3_usgs', 'tirex_usgs_a', 'tirex_usgs_b']), ('usgs', 8, ['fast3_usgs', 'tirex_usgs_a']),
    ('ghcn', 16, ['fast3_ghcn', 'tirex_ghcn_a', 'tirex_ghcn_b']), ('ghcn', 8, ['fast3_ghcn', 'tirex_ghcn_a'])])
def test_emulation_sessions_of_the_continuing_domain(tmp_path, q, W, expected):
    import build_gradpred_domain_colab_v01 as BG
    import run_gradpred_domain_v01 as GD
    worlds = tmp_path / 'worlds'
    man = json.loads((REHEARSAL / f'{q}_2020_worlds/manifest.json').read_text())
    TG.write_json(worlds / 'manifest.json', dict(man, worlds=W))
    saved = GD.P.TEST_MODE
    GD.P.TEST_MODE = True
    try:
        jobs = BG.session_jobs(GD, (q,), {q: str(worlds)})
    finally:
        GD.P.TEST_MODE = saved
    assert list(jobs) == expected and [BG.NUMBERS[s] for s in jobs] == [BG.NUMBERS[s] for s in expected]
    assert {j['domain'] for js in jobs.values() for j in js if j['kind'] == 'emulate'} == {q}


@pytest.mark.parametrize('q, W', [('usgs', 16), ('ghcn', 8)])
def test_training_sessions_of_the_continuing_domain(tmp_path, q, W):
    import build_tpami_domain_colab_v01 as BT
    worlds, source = tmp_path / 'worlds', REHEARSAL / f'{q}_2020_worlds'
    man = json.loads((source / 'manifest.json').read_text())
    TG.write_json(worlds / 'manifest.json', dict(man, worlds=W))
    for i in range(1, W + 1):                                              # the job lists read each world's metadata
        (worlds / f'world_{i:02d}').mkdir()
        shutil.copyfile(source / f'world_{i:02d}/world_metadata.json', worlds / f'world_{i:02d}/world_metadata.json')
    d = json.loads(BT.M.DESIGN.read_text())
    d['domains'][q]['worlds'] = str(worlds)
    d['input_pins'][q] = None
    saved = BT.M.P.TEST_MODE
    BT.M.P.TEST_MODE = True
    try:
        sessions = BT.session_order(d, (q,))
    finally:
        BT.M.P.TEST_MODE = saved
    groups = ('a', 'b') if W > 8 else ('a',)
    assert sessions == [f'{f}_{q}_{g}' for f in BT.FAMILY_ORDER for g in groups]


def write_archive(root, q, created=20):
    """A stand-in prediction archive of domain q (its manifest written at the given hour): the three registered files."""
    import build_tpami_domain_colab_v01 as BT
    out = root / BT.PREDICTION_ARCHIVE / q
    TG.write_json(out / 'ARCHIVE_MANIFEST.json', dict(domain=q, created_utc=TG.iso(created), files={}))
    TG.write_json(out / 'PREDICTIONS.json', dict(domain=q, predictions='stand-in'))
    TG.write_json(out / 'REFERENCES.json', dict(domain=q, references='stand-in'))
    return {n: AM.file_sha(out / n) for n in BT.REGISTERED}


def test_training_bundle_registered_flow_needs_both_manifests_only(tmp_path):
    import build_tpami_domain_colab_v01 as BT
    root = tmp_path / 'p'
    root.mkdir()
    for p in BT.PREDICTION_MANIFESTS:
        TG.write_json(root / p, dict(archive='stand-in'))
    assert BT.prediction_files(root) == BT.PREDICTION_MANIFESTS               # not in force: both, as before the amendment
    (root / BT.PREDICTION_MANIFESTS[1]).unlink()
    with pytest.raises(RuntimeError, match='missing'):
        BT.prediction_files(root)


def mutate(reg, files, gate, root, change):
    import build_tpami_domain_colab_v01 as BT
    usgs = dict(reg['domains']['usgs'])
    if change == 'files_empty':
        return dict(reg, domains=dict(usgs=dict(files={})))
    if change == 'files_missing_one':
        return dict(reg, domains=dict(usgs=dict(files={n: h for n, h in files.items() if n != 'REFERENCES.json'})))
    if change == 'files_extra':
        return dict(reg, domains=dict(usgs=dict(files=dict(files, **{'DRAWS.npz': '0' * 64}))))
    if change == 'sha_wrong':
        return dict(reg, domains=dict(usgs=dict(files=dict(files, **{'PREDICTIONS.json': '0' * 64}))))
    if change == 'archive_changed':
        p = root / BT.PREDICTION_ARCHIVE / 'usgs' / 'PREDICTIONS.json'
        p.write_text(p.read_text() + ' ')
        return reg
    if change == 'no_files_key':
        return dict(reg, domains=dict(usgs={}))
    if change == 'url':
        return dict(reg, url='https://osf.io/AB')
    if change == 'no_url':
        return {k: v for k, v in reg.items() if k != 'url'}
    if change == 'both_domains':
        return dict(reg, domains=dict(usgs=usgs, ghcn=dict(files={})))
    if change == 'other_domain':
        return dict(reg, domains=dict(ghcn=usgs))
    if change == 'registered_with_manifest':
        return dict(reg, registered_utc=TG.iso(20))
    if change == 'registered_before_manifest':
        return dict(reg, registered_utc=TG.iso(19))
    if change == 'registered_z':
        return dict(reg, registered_utc='2026-11-20T06:00:00Z')
    if change == 'gate_sha':
        return dict(reg, single_domain_gate_record=dict(gate, sha256='0' * 64))
    if change == 'gate_missing':
        return {k: v for k, v in reg.items() if k != 'single_domain_gate_record'}
    raise ValueError(change)


@pytest.mark.parametrize('change, message', [
    ('files_empty', 'registered files must be'), ('files_missing_one', 'registered files must be'),
    ('files_extra', 'registered files must be'), ('sha_wrong', 'registered files must be'), ('archive_changed', 'registered files must be'),
    ('no_files_key', 'registered files must be'), ('url', 'URL of the OSF registration'), ('no_url', 'URL of the OSF registration'),
    ('both_domains', 'must list that domain'), ('other_domain', 'must list that domain'),
    ('registered_with_manifest', 'must follow its archive manifest'), ('registered_before_manifest', 'must follow its archive manifest'),
    ('registered_z', 'Not a UTC time'), ('gate_sha', 'with its current SHA-256'), ('gate_missing', 'with its current SHA-256')])
def test_training_bundle_checks_the_registration_of_the_continuing_archive(tmp_path, change, message):
    import build_tpami_domain_colab_v01 as BT
    root = tmp_path / 'p'
    root.mkdir()
    open_single_path(root, 'usgs')
    files = write_archive(root, 'usgs')
    TG.write_json(root / BT.PREDICTION_MANIFESTS[1], dict(archive='stand-in'))    # the stopped domain's manifest is not needed
    with pytest.raises(RuntimeError, match='is required before the training bundle'):
        BT.prediction_files(root)                                           # no registration record of the archive yet
    gate = dict(path=AM.GATE_RECORD, sha256=AM.file_sha(root / AM.GATE_RECORD))
    reg = dict(url='https://osf.io/fghij', registered_utc=TG.iso(30), domains=dict(usgs=dict(files=files)), single_domain_gate_record=gate)
    TG.write_json(root / BT.PREDICTION_REGISTRATION, reg)
    assert BT.prediction_files(root) == [BT.PREDICTION_MANIFESTS[0]]
    TG.write_json(root / BT.PREDICTION_REGISTRATION, mutate(reg, files, gate, root, change))
    with pytest.raises(RuntimeError, match=message):
        BT.prediction_files(root)


def test_training_bundle_rules_equal_the_comparison_rules():
    """The registered files, the URL form and the archive folder checked before training are those the domain comparison
    (analyze_gradpred_domain_v01.order) and the scoring script use afterwards."""
    import build_tpami_domain_colab_v01 as BT
    def assigned(path, name):
        tree = ast.parse((ROOT / path).read_text())
        return next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == name for t in n.targets))
    registered = ast.literal_eval(assigned('scripts/analyze_gradpred_domain_v01.py', 'REGISTERED'))
    url = assigned('scripts/analyze_gradpred_domain_v01.py', 'OSF_URL').args[0].value
    out_root = assigned('scripts/score_gradpred_domain_v01.py', 'OUT_ROOT').right.value
    assert BT.REGISTERED == registered and AM.OSF_URL.pattern == url and BT.PREDICTION_ARCHIVE == out_root
    assert all(p == f'{BT.PREDICTION_ARCHIVE}/{p.split("/")[2]}/ARCHIVE_MANIFEST.json' for p in BT.PREDICTION_MANIFESTS)
