"""Acceptance tests of the changes made after the independent review of the later-step scripts of 2026-11-20
(protocol/STATION_SECOND_ATTEMPT_LATER_STEPS_REVIEW_v01.md, response in ..._REVIEW_RESPONSE_v01.md). Each counter-example
of the review must now be refused, in the temporary project of scripts/test_second_attempt_later_steps_v01.py (no model;
none of its records is a record of the project):
  freeze of the domain runs   a freeze dated before an admission, another path of the domain not yet admitted, input
                              pins of a domain not admitted, a worlds folder with a file its manifest does not list,
                              outputs of later steps, world keys outside world_01..world_16; the files pinned in addition
  import closure              every project module the runner, the training builder, the verifier and the domain analysis
                              import is pinned by the freeze record
  runner                      a record of input pins that names other metadata than the worlds manifest
  training builder            a registration dated after the build, an archive of another domain or admission, an archive
                              older than the admission; a file outside the manifest in the folder of a world left out or
                              of a listed world, a missing file, a changed file, a changed template builder; the bundle
                              holds the listed files only and the registration record
  verifier                    a bundle manifest that lists a file the ZIP does not hold, a changed ZIP, another
                              registration record; nothing is read or written for a domain that is not admitted
  comparison                  another registration file than the one the training bundle holds
Run from the project root: python3 -m pytest -q scripts/test_second_attempt_review_v01.py
"""
import ast, io, json, sys, tarfile, zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_domain_runs_v01 as F
import run_tpami_domain_v01 as M
import station_domains_v02 as DS
import station_second_attempt_v01 as SA
import test_build_tpami_domain_colab_v01 as TB
import test_second_attempt_later_steps_v01 as T2
import test_verify_tpami_domain_session_v01 as TV
import verify_tpami_domain_session_v01 as V

pytestmark = T2.pytestmark
at, sha, admit = T2.at, T2.sha, T2.admit
no_selected_domain, usgs_first = T2.no_selected_domain, T2.usgs_first     # fixtures of the temporary project
REGISTRATION = 'protocol/gradpred_osf_registration_{domain}_v01.json'


def registered(root, domain, made=20, when=30):
    """A stand-in prediction archive of the domain and the registration record of that archive."""
    files = T2.write_archive(root, domain, made)
    adm = SA.ADMISSION.format(domain=domain)
    reg = dict(url='https://osf.io/fghij', registered_utc=at(when).isoformat(), domains={domain: dict(files=files)},
               second_attempt_admission_record=dict(path=adm, sha256=sha(root / adm)))
    path = root / REGISTRATION.format(domain=domain)
    path.write_text(json.dumps(reg))
    return path, reg


def builder(root, monkeypatch, record=None, clock=40):
    """The training builder with unpatched templates, reading the temporary project, its clock after the registration."""
    BT = TB.fresh_modules()
    if record is not None:
        T2.runner_in(root, monkeypatch, record)
    for module in (BT, BT.B):
        monkeypatch.setattr(module, 'ROOT', root)
    monkeypatch.setattr(BT, 'current_time', lambda: at(clock))
    of_project = BT.prediction_files
    monkeypatch.setattr(BT, 'prediction_files', lambda root=root: of_project(root))   # build() reads the project of the module
    return BT


@pytest.fixture
def both_first(tmp_path):
    """Both domains admitted before the freeze of the design, as in the project: USGS with world_06 left out, GHCN whole."""
    root = T2.started_project(tmp_path)
    admit(root, 'usgs', at(5), left_out=T2.LEFT_OUT)
    admit(root, 'ghcn', at(5.5))
    return root, F.freeze(root, now=at(6).isoformat())


def test_the_freeze_refuses_what_a_later_step_would_refuse(tmp_path):
    root = T2.started_project(tmp_path)
    admit(root, 'usgs', at(5), left_out=T2.LEFT_OUT)
    draft = (root / F.DESIGN).read_text()
    wdir = root / SA.SPEC['usgs']['worlds']

    def refused(message, now=6, design=None):
        text = draft if design is None else json.dumps(design, indent=1, ensure_ascii=False) + '\n'
        (root / F.DESIGN).write_text(text)
        with pytest.raises(RuntimeError, match=message):
            F.freeze(root, now=at(now).isoformat())
        assert not (root / F.RECORD).exists() and (root / F.DESIGN).read_text() == text and F.RUNNER_LINE in (root / F.RUNNER).read_text()
        (root / F.DESIGN).write_text(draft)
    refused('must follow the admission of usgs', now=4.5)                    # a freeze dated before the admission it pins
    d = json.loads(draft)
    d['domains']['ghcn']['worlds'] = 'data/domains_v02/ghcn/other_worlds'    # the domain not admitted yet runs under this design as well
    refused('names other worlds or another acquisition of ghcn', design=d)
    d = json.loads(draft)
    d['input_pins']['ghcn'] = dict(manifest_sha256='0' * 64, world_metadata_sha256={}, candidates_sha256='0' * 64)
    refused('holds input pins of a domain that is not admitted: ghcn', design=d)
    for stray in (wdir / T2.LEFT_OUT / 'marker.txt', wdir / 'world_01' / 'marker.txt'):   # the folder of the world left out; a listed world
        stray.parent.mkdir(exist_ok=True)
        stray.write_text('not listed')
        refused('usgs worlds folder holds other files than its manifest lists: ' + stray.relative_to(wdir).as_posix())
        stray.unlink()
    (wdir / T2.LEFT_OUT).rmdir()
    for later in ('dist/pretraining_exposure_tpami_domain_usgs_v01.zip', 'dist/gradpred_domain_bundle_manifest_ghcn_v01.json',
                  'notebooks/40_colab_tpami_domain_chronos2_usgs_a_v01.ipynb', 'notebooks/32_colab_gradpred_domain_fast3_usgs_v01.ipynb',
                  'evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json'):
        (root / later).parent.mkdir(parents=True, exist_ok=True)
        (root / later).write_text('left by a later step')
        refused('Outputs of later steps exist before the freeze of the design')
        (root / later).unlink()
        if later.startswith('evidence'):
            (root / later).parent.rmdir()
    for name in ('40_colab_tpami_domain_rehearsal_chronos2_usgs_a_v01.ipynb', 'pretraining_exposure_tpami_domain_v01.zip',
                 'pretraining_exposure_tpami_wind_v01.zip', '28_colab_gradpred_wiki_fast3_v01.ipynb'):
        assert F.DELIVERABLE.match(name) is None                                # rehearsal, first-attempt, wind and Wikipedia names are not outputs of a station domain
    for keys in (['world_17'], ['world_00'], ['world_1'], ['World_01'], [1]):
        with pytest.raises(RuntimeError, match='not names world_01..world_16'):
            F.world_keys(dict(worlds=1, world_keys=keys))
    assert F.world_keys(dict(worlds=2, world_keys=['world_01', 'world_16'])) == ['world_01', 'world_16'] and F.world_keys(dict(worlds=2)) == ['world_01', 'world_02']
    record = F.freeze(root, now=at(6).isoformat())
    BT = TB.fresh_modules()
    assert set(F.SECOND_OTHERS) | set(BT.BUILDERS) <= set(record['files']) and list(record['worlds']) == ['usgs']


def test_every_imported_project_module_is_pinned_by_the_freeze():
    scripts = ROOT / 'scripts'

    def imports(module):
        found = set()
        for node in ast.walk(ast.parse((scripts / f'{module}.py').read_text())):
            if isinstance(node, ast.Import):
                found |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module.split('.')[0])
        return {m for m in found if (scripts / f'{m}.py').is_file()}
    pinned = {Path(p).stem for p in F.OTHERS + F.SECOND_OTHERS + (F.RUNNER, F.ANALYSIS) if p.startswith('scripts/')}
    for start in ('run_tpami_domain_v01', 'build_tpami_domain_colab_v01', 'verify_tpami_domain_session_v01', 'analyze_tpami_domain_v01',
                  'freeze_tpami_domain_runs_v01'):
        seen, todo = set(), [start]
        while todo:
            module = todo.pop()
            if module not in seen:
                seen.add(module)
                todo += sorted(imports(module))
        assert seen <= pinned, (start, sorted(seen - pinned))


def test_a_record_of_input_pins_cannot_name_other_metadata_than_the_manifest(usgs_first, monkeypatch):
    root, record = usgs_first
    T2.later_domain(root)                                                    # GHCN admitted after the freeze, with its record
    T2.runner_in(root, monkeypatch, record)
    meta_path = root / SA.SPEC['ghcn']['worlds'] / 'world_01/world_metadata.json'
    meta = json.loads(meta_path.read_text())
    meta['training_seed'] += 1
    meta_path.write_text(json.dumps(meta))                                   # the metadata and the record changed together, the manifest as admitted
    rec_path = root / DS.INPUT_PINS.format(domain='ghcn')
    rec = json.loads(rec_path.read_text())
    rec['input_pins']['world_metadata_sha256']['world_01'] = sha(meta_path)
    rec_path.write_text(json.dumps(rec, indent=1) + '\n')
    assert DS.input_pins('ghcn', root)[1] == DS.INPUT_PINS.format(domain='ghcn')   # the pinned local read compares the keys only
    with pytest.raises(RuntimeError, match='pins of the world metadata differ from the worlds manifest'):
        M.open_domain('ghcn', M.design())
    with pytest.raises(RuntimeError, match='pins of the world metadata differ from the worlds manifest'):
        M.job_list('chronos2_ghcn_a')
    assert M.job_list('chronos2_usgs_a')[0]['world'] == 'world_01'            # the other domain, pinned by the design, is not affected


def test_the_registration_fits_the_archive_the_admission_and_the_clock(usgs_first, monkeypatch):
    root, record = usgs_first
    BT = builder(root, monkeypatch)
    DS.select('usgs', root)
    path, reg = registered(root, 'usgs')
    own = REGISTRATION.format(domain='usgs')
    assert BT.single_domain_registration(root, 'usgs') == dict(path=own, sha256=sha(path), url=reg['url'], registered_utc=reg['registered_utc'])
    path.write_text(json.dumps(dict(reg, registered_utc='2099-01-01T00:00:00+00:00')))
    with pytest.raises(RuntimeError, match='dated after this build'):
        BT.prediction_files(root)
    assert BT.single_domain_registration(root, 'usgs', now=datetime(2100, 1, 1, tzinfo=timezone.utc))['registered_utc'].startswith('2099')
    man_path = root / 'evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json'
    man = json.loads(man_path.read_text())
    section = man['station_second_attempt']
    other = dict(path=SA.ADMISSION.format(domain='ghcn'), sha256='0' * 64)

    def with_archive(changed):
        man_path.write_text(json.dumps(changed))
        files = dict(reg['domains']['usgs']['files'], **{'ARCHIVE_MANIFEST.json': sha(man_path)})
        path.write_text(json.dumps(dict(reg, domains=dict(usgs=dict(files=files)))))
    for changed in (dict(man, domain='ghcn'), dict(man, station_second_attempt=dict(section, domains=['usgs', 'ghcn'])),
                    dict(man, station_second_attempt=dict(section, admissions=dict(usgs=other))),
                    dict(man, station_second_attempt=dict(section, admissions=dict(usgs=dict(section['admissions']['usgs'], sha256='0' * 64)))),
                    {k: v for k, v in man.items() if k != 'station_second_attempt'}):
        with_archive(changed)                                               # the registration lists the changed manifest correctly
        with pytest.raises(RuntimeError, match='is not the archive of usgs written under its admission record'):
            BT.prediction_files(root)
    with_archive(dict(man, created_utc=at(4.9).isoformat()))                 # an archive older than the admission (at(5))
    with pytest.raises(RuntimeError, match='must follow the admission of its domain'):
        BT.prediction_files(root)
    with_archive(man)
    assert BT.prediction_files(root) == ['evidence/gradpred_domain_v01/usgs/ARCHIVE_MANIFEST.json']


def repack(export, dest, **run):
    """The export with evidence/run.json changed (the bundle the session ran), as one part with its index."""
    idx, data = V.reassemble(export)
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as src, tarfile.open(fileobj=out, mode='w:xz') as dst:
        for member in src.getmembers():
            body = src.extractfile(member).read()
            if member.name == 'evidence/run.json':
                body = json.dumps(dict(json.loads(body), **run)).encode()
            info = tarfile.TarInfo(member.name)
            info.size = len(body)
            dst.addfile(info, io.BytesIO(body))
    data = out.getvalue()
    dest.mkdir()
    (dest / 'part00').write_bytes(data)
    (dest / 'export_index.json').write_text(json.dumps(dict(idx, parts=[dict(name='part00', bytes=len(data), sha256=V.sha_bytes(data))],
                                                           archive_bytes=len(data), archive_sha256=V.sha_bytes(data))))
    return dest


def test_the_training_bundle_holds_the_listed_files_and_is_read_by_the_verifier(both_first, monkeypatch, tmp_path):
    root, record = both_first
    BT = builder(root, monkeypatch, record)
    assert V.BUNDLE_PREFIX == BT.B.PREFIX and V.PREDICTION_REGISTRATION == BT.PREDICTION_REGISTRATION
    d = M.design()
    build = lambda: BT.build(d, domains=DS.among(M.DOMAINS, root))

    # ---- USGS (world_06 left out): what the builder refuses before it writes anything
    DS.select('usgs', root)
    registered(root, 'usgs')
    wdir = root / SA.SPEC['usgs']['worlds']
    listed = wdir / 'world_01/evaluation.npz'
    for stray in (wdir / T2.LEFT_OUT / 'marker.txt', wdir / 'world_01' / 'marker.txt'):
        stray.parent.mkdir(exist_ok=True)
        stray.write_text('not listed')
        with pytest.raises(RuntimeError, match='differs from its manifest: ' + stray.relative_to(wdir).as_posix()):
            build()
        stray.unlink()
    (wdir / T2.LEFT_OUT).rmdir()
    body = listed.read_bytes()
    listed.rename(wdir / 'world_01/evaluation.moved')
    with pytest.raises(RuntimeError, match='differs from its manifest: world_01/evaluation.moved, world_01/evaluation.npz'):
        build()
    (wdir / 'world_01/evaluation.moved').rename(listed)
    listed.write_bytes(body + b'\0')
    with pytest.raises(RuntimeError, match='differs from its manifest: world_01/evaluation.npz'):
        build()
    listed.write_bytes(body)
    template = root / 'scripts/build_controlled_colab_bundle_v02.py'
    text = template.read_text()
    template.write_text(text + '# one line more\n')                         # a builder whose template the training builder runs
    with pytest.raises(RuntimeError, match='Files differ from the freeze record of the domain runs: scripts/build_controlled_colab_bundle_v02.py'):
        build()
    template.write_text(text)

    # ---- GHCN: the bundle as written
    DS.select('ghcn', root)
    reg_path, reg = registered(root, 'ghcn')
    payload, manifest, notebooks = build()
    own_reg = REGISTRATION.format(domain='ghcn')
    rel = SA.SPEC['ghcn']['worlds']
    man = json.loads((root / rel / 'manifest.json').read_text())
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = set(z.namelist())
        assert sha_bytes(z.read(BT.B.PREFIX + own_reg)) == sha(reg_path)
    expected = set(BT.FILES) | {'evidence/gradpred_domain_v01/ghcn/ARCHIVE_MANIFEST.json', own_reg, f'{rel}/manifest.json'} | {f'{rel}/{f}' for f in man['files']}
    assert names == {BT.B.PREFIX + p for p in expected} | {BT.B.PREFIX + 'SOURCE_CHECKSUMS.json'} and set(manifest['files']) == expected
    assert manifest['prediction_registration'] == dict(path=own_reg, sha256=sha(reg_path), url=reg['url'], registered_utc=reg['registered_utc'])
    assert manifest['zip_name'] == 'pretraining_exposure_tpami_domain_ghcn_v01.zip' and len(notebooks) == 8 and min(notebooks).startswith('48_')
    assert not any('/usgs/' in n for n in names)

    # ---- the verifier reads the bundle itself, before the export
    dist = root / 'dist'
    dist.mkdir()
    own = dist / 'tpami_domain_bundle_manifest_ghcn_v01.json'
    own.write_text(json.dumps(manifest, indent=1) + '\n')
    (dist / manifest['zip_name']).write_bytes(payload)
    monkeypatch.setattr(V, 'ROOT', root)
    monkeypatch.setattr(V, 'MANIFEST', dist / 'tpami_domain_bundle_manifest_v01.json')
    monkeypatch.setattr(V, 'FREEZE_RECORD', root / F.RECORD)
    work = tmp_path / 'session'
    work.mkdir()
    export = repack(TV.make_export(work, d)[0], work / 'export_of_this_bundle', zip_name=manifest['zip_name'], zip_sha256=manifest['zip_sha256'])

    def verify(name, source=export):
        out = work / name
        V.main(['--session', TV.SESSION, '--export', str(source), '--dest', str(out / 'copies'), '--record', str(out / 'rec.json')])
        return json.loads((out / 'rec.json').read_text())
    rec = verify('a')
    assert rec['status'] == 'passed_session_export_verification' and rec['domain'] == 'ghcn' and rec['bundle_zip_sha256'] == manifest['zip_sha256']
    assert V.MANIFEST == dist / 'tpami_domain_bundle_manifest_v01.json' and DS.selected() == 'ghcn'
    missing = work / 'no_export_here'                                         # every refusal below comes before the export is read

    def refused(name, message):
        with pytest.raises(RuntimeError, match=message):
            verify(name, missing)
        assert not (work / name).exists()
    claimed = json.loads(own.read_text())
    claimed['files']['protocol/some_record_v01.json'] = '0' * 64            # the manifest says the bundle holds a file it does not hold
    own.write_text(json.dumps(claimed))
    refused('b', 'members of the training bundle differ from the files its manifest lists')
    own.write_text(json.dumps(manifest, indent=1) + '\n')
    (dist / manifest['zip_name']).write_bytes(payload + b'\0')
    refused('c', 'training bundle on disk differs from its manifest')
    (dist / manifest['zip_name']).write_bytes(payload)
    reg_path.write_text(json.dumps(dict(reg, url='https://osf.io/klmno')))  # another registration record than the bundle holds
    refused('d', 'Bundle holds another registration record of the prediction archive')
    reg_path.write_text(json.dumps(reg))
    admission = root / SA.ADMISSION.format(domain='ghcn')
    admission.rename(admission.with_suffix('.moved'))
    refused('e', 'not admitted')
    admission.with_suffix('.moved').rename(admission)
    assert verify('f')['jobs'] == rec['jobs']


def sha_bytes(data):
    return V.sha_bytes(data)


def test_the_comparison_takes_the_registration_the_training_bundle_holds(tmp_path, monkeypatch):
    import analyze_gradpred_domain_v01 as AG
    SC = AG.SC
    for module in (AG, SC):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(AG, 'PREDICTION_REGISTRATION', tmp_path / 'protocol/gradpred_osf_registration_v01.json')
    monkeypatch.setattr(AG, 'TRAINING_MANIFEST', tmp_path / 'dist/tpami_domain_bundle_manifest_v01.json')
    assert AG.registration_binding('usgs', tmp_path / 'any.json', {}) is None          # no selected domain: first attempt, wind variant
    monkeypatch.setitem(DS.SELECTED, 'domain', 'usgs')
    own = REGISTRATION.format(domain='usgs')
    for folder in ('protocol', 'dist', 'evidence'):
        (tmp_path / folder).mkdir()
    record = tmp_path / own
    record.write_text(json.dumps(dict(url='https://osf.io/fghij')))
    manifest_path = tmp_path / 'dist/tpami_domain_bundle_manifest_usgs_v01.json'
    manifest = dict(zip_sha256='ab' * 32, files={own: sha(record)}, prediction_registration=dict(path=own, sha256=sha(record)))
    manifest_path.write_text(json.dumps(manifest))
    (tmp_path / 'evidence/ver.json').write_text(json.dumps(dict(bundle_zip_sha256='ab' * 32)))
    results = dict(chronos2=dict(engineering=dict(chronos2_usgs_a=dict(verification_record=dict(path='evidence/ver.json')))))
    assert AG.registration_binding('usgs', record, results) == dict(manifest='dist/tpami_domain_bundle_manifest_usgs_v01.json',
                                                                    manifest_sha256=sha(manifest_path), zip_sha256='ab' * 32)
    copy = tmp_path / 'protocol/another_name.json'
    copy.write_bytes(record.read_bytes())                                    # the same content under another name
    with pytest.raises(RuntimeError, match='The registration record of this domain is ' + own):
        AG.registration_binding('usgs', copy, results)
    record.write_text(json.dumps(dict(url='https://osf.io/klmno')))          # another record than the bundle was built with
    with pytest.raises(RuntimeError, match='built with another registration record'):
        AG.registration_binding('usgs', record, results)
    record.write_text(json.dumps(dict(url='https://osf.io/fghij')))
    (tmp_path / 'evidence/ver.json').write_text(json.dumps(dict(bundle_zip_sha256='cd' * 32)))
    with pytest.raises(RuntimeError, match='did not run the training bundle that holds the registration record: chronos2_usgs_a'):
        AG.registration_binding('usgs', record, results)
