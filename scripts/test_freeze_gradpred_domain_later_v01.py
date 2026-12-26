"""Tests of the freeze records of the later scripts of the station-domain predictions
(scripts/freeze_gradpred_domain_later_v01.py): the import closure (flat modules only: relative imports, packages and links
refused), the pins of the earlier records, writing a record once, the check of a record (missing record, changed script,
other designs, changed earlier record, changed pinned file, fields, earlier records and their age, closure not pinned) and
the modules loaded in the process, matched by file identity (a folder reached through a link, a case alias, a link out of
the project or into the Python environment, a linked folder inside the project, a virtual environment inside the project,
a package, a test module outside a test, folder identities looked up afresh). The designs are stand-ins with fixed SHA-256; the records are
written to a temporary folder; the module files of the identity tests live in a temporary project."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import importlib, importlib.util, json, os, sys, uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_gradpred_domain_later_v01 as FZ

PRED, DOMAIN = 'a' * 64, 'b' * 64
OLD = '2026-11-11T00:00:00+00:00'


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """A chain whose records live in tmp_path; earlier records pin two real files with their current SHA-256."""
    GDs = SimpleNamespace(DESIGN_SHA=PRED)
    Ds = SimpleNamespace(DESIGN_SHA=DOMAIN, DOMAINS=('ghcn',),
                         design=lambda: dict(status='frozen_for_test', domains=dict(ghcn=dict(worlds='data/domains_rehearsal_v01/ghcn_2020_worlds'))))
    monkeypatch.setattr(FZ, 'designs', lambda config=None: (GDs, Ds))
    earlier = tmp_path / 'earlier.json'
    earlier.write_text(json.dumps(dict(created_utc=OLD, files={'scripts/run_gradpred_domain_v01.py': FZ.sha_file(ROOT / 'scripts/run_gradpred_domain_v01.py')})))
    dom = tmp_path / 'domain_freeze.json'
    dom.write_text(json.dumps(dict(created_utc=OLD, design=dict(path='protocol/tpami_domain_runs_design_v01.json', sha256=DOMAIN),
                                   runner_sha256=FZ.sha_file(ROOT / 'scripts/run_tpami_domain_v01.py'),
                                   analysis_script_sha256=FZ.sha_file(ROOT / 'scripts/analyze_tpami_domain_v01.py'), files={})))
    cfg = dict(FZ.STATION, records={k: str(tmp_path / f'{k}.json') for k in FZ.KINDS}, domain_freeze=str(dom), earlier=(str(earlier),),
               domain_fields=dict(runner_sha256='scripts/run_tpami_domain_v01.py', analysis_script_sha256='scripts/analyze_tpami_domain_v01.py'))
    return SimpleNamespace(cfg=cfg, GD=GDs, D=Ds, earlier=earlier, dom=dom, tmp=tmp_path)


def test_closure_follows_imports_inside_functions():
    c = FZ.closure(['scripts/score_gradpred_domain_v01.py'])
    assert {'scripts/analyze_tpami_domain_v01.py', 'scripts/freeze_gradpred_domain_later_v01.py', 'scripts/run_tpami_domain_v01.py'} <= set(c)
    assert 'scripts/gradpred_core_v01a.py' in c                         # imported inside run_emulation of the runner
    b = FZ.closure(['scripts/build_gradpred_domain_colab_v01.py'])
    assert {'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/build_gradpred_wiki_colab_v01.py',
            'scripts/build_gradpred_domain_colab_rehearsal_v01.py'} <= set(b)
    assert not any(Path(f).name.startswith('test_') for f in c + b)


def test_earlier_pins_refuse_two_pins_of_one_file(chain):
    pins = FZ.earlier_pins(chain.cfg)
    assert pins['scripts/run_tpami_domain_v01.py'][0] == FZ.sha_file(ROOT / 'scripts/run_tpami_domain_v01.py')
    assert pins['protocol/tpami_domain_runs_design_v01.json'] == (DOMAIN, chain.cfg['domain_freeze'])
    other = chain.tmp / 'other.json'
    other.write_text(json.dumps(dict(code_files={'scripts/run_gradpred_domain_v01.py': '0' * 64})))
    with pytest.raises(RuntimeError, match='pinned with different SHA-256'):
        FZ.earlier_pins(dict(chain.cfg, earlier=(str(chain.earlier), str(other))))
    other.write_text(json.dumps(dict(files={'scripts/run_gradpred_domain_v01.py': 'not a digest'})))
    with pytest.raises(RuntimeError, match='with a value that is not a SHA-256'):
        FZ.earlier_pins(dict(chain.cfg, earlier=(str(other),)))


def test_record_is_written_once_and_checked(chain):
    rec = FZ.write_record('scoring', chain.cfg)
    assert rec['script'] == dict(path='scripts/score_gradpred_domain_v01.py', sha256=FZ.sha_file(ROOT / 'scripts/score_gradpred_domain_v01.py'))
    assert rec['script_sha256'] == rec['script']['sha256'] and rec['prediction_design_sha256'] == PRED and rec['domain_run_design_sha256'] == DOMAIN
    assert set(rec['files']) == set(FZ.closure(['scripts/score_gradpred_domain_v01.py'])) - {'scripts/score_gradpred_domain_v01.py'}
    assert 'scripts/run_tpami_domain_v01.py' in rec['pinned_by_earlier_records'] and set(rec['earlier_records']) == {str(chain.earlier), str(chain.dom)}
    assert FZ.check('scoring', chain.cfg, loaded=False) == rec
    with pytest.raises(RuntimeError, match='frozen once'):
        FZ.write_record('scoring', chain.cfg)
    with pytest.raises(RuntimeError, match='comparison script is not frozen'):
        FZ.check('comparison', chain.cfg, loaded=False)


@pytest.mark.parametrize('change, message', [
    ('script', 'scoring script differs from its freeze record'),
    ('design', 'belongs to other designs'),
    ('earlier', 'Earlier freeze records changed'),
    ('file', 'Files pinned by the freeze record of the scoring script changed'),
])
def test_check_refuses_changes(chain, change, message):
    FZ.write_record('scoring', chain.cfg)
    path = Path(chain.cfg['records']['scoring'])
    rec = json.loads(path.read_text())
    if change == 'script':
        rec['script']['sha256'] = rec['script_sha256'] = '0' * 64
    elif change == 'design':
        chain.D.DESIGN_SHA = 'c' * 64
    elif change == 'earlier':
        chain.earlier.write_text(chain.earlier.read_text() + ' ')
    else:
        rec['files']['scripts/analyze_tpami_domain_v01.py'] = '0' * 64
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match=message):
        FZ.check('scoring', chain.cfg, loaded=False)


def test_write_refuses_files_that_differ_from_earlier_records(chain):
    chain.earlier.write_text(json.dumps(dict(files={'scripts/run_gradpred_domain_v01.py': '0' * 64})))
    with pytest.raises(RuntimeError, match='differ from the earlier freeze records: scripts/run_gradpred_domain_v01.py'):
        FZ.write_record('scoring', chain.cfg)
    chain.D.design = lambda: dict(status='draft')
    with pytest.raises(RuntimeError, match='must both be frozen'):
        FZ.write_record('comparison', chain.cfg)


@pytest.mark.parametrize('change, message', [
    ('field', 'lacks fields or holds them with another type: first_pinned_here'),
    ('digest', 'holds a value that is not a SHA-256'),
    ('missing earlier', 'names other earlier records than its kind relies on: missing'),
    ('extra earlier', 'names other earlier records than its kind relies on: missing ; extra'),
    ('newer earlier', 'is not older than the freeze record of the scoring script'),
    ('future', 'was created in the future'),
    ('time', 'Not a freeze time with a time zone'),
    ('kind', 'names another record, kind or chain'),
    ('lists', 'pinned_by_earlier_records and first_pinned_here differ from files'),
    ('closure', 'loads or reads are not pinned by its freeze record: scripts/analyze_tpami_domain_v01.py'),
])
def test_check_refuses_records_that_are_incomplete_or_out_of_order(chain, change, message):
    FZ.write_record('scoring', chain.cfg)
    path = Path(chain.cfg['records']['scoring'])
    rec = json.loads(path.read_text())
    if change == 'field':
        del rec['first_pinned_here']
    elif change == 'digest':
        rec['earlier_records'][str(chain.earlier)] = 'x' * 64
    elif change == 'missing earlier':
        del rec['earlier_records'][str(chain.earlier)]
    elif change == 'extra earlier':
        rec['earlier_records']['protocol/gradpred_domain_prediction_freeze_record_v01.json'] = 'c' * 64
    elif change == 'newer earlier':
        chain.earlier.write_text(json.dumps(dict(json.loads(chain.earlier.read_text()), created_utc=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())))
        rec['earlier_records'][str(chain.earlier)] = FZ.sha_file(chain.earlier)
    elif change == 'future':
        rec['created_utc'] = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    elif change == 'time':
        rec['created_utc'] = '2026-11-21T00:00:00'
    elif change == 'kind':
        rec['chain'] = 'wind'
    elif change == 'lists':
        rec['first_pinned_here'] = rec['first_pinned_here'][1:]
    else:                                                              # a file of the closure left out of the record
        f = 'scripts/analyze_tpami_domain_v01.py'
        del rec['files'][f]
        rec['pinned_by_earlier_records'] = [x for x in rec['pinned_by_earlier_records'] if x != f]
        rec['first_pinned_here'] = [x for x in rec['first_pinned_here'] if x != f]
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match=message.replace('missing ; extra', 'missing ; extra protocol/gradpred_domain_prediction_freeze_record_v01.json')):
        FZ.check('scoring', chain.cfg, loaded=False)


def test_write_refuses_earlier_records_without_an_earlier_time(chain):
    chain.earlier.write_text(json.dumps(dict(json.loads(chain.earlier.read_text()), created_utc=None)))
    with pytest.raises(RuntimeError, match='is not older than now'):
        FZ.write_record('scoring', chain.cfg)


# ---------------------------------------------------------------- closure and loaded modules in a temporary project

@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project root with scripts/, a package folder, a file outside the project and links; FZ reads it."""
    root = tmp_path / 'proj'
    (root / 'scripts').mkdir(parents=True)
    outside = tmp_path / 'outside'
    outside.mkdir()
    monkeypatch.setattr(FZ, 'ROOT', root)
    monkeypatch.setattr(FZ, 'SCRIPTS', root / 'scripts')
    tag = uuid.uuid4().hex[:8]

    def module(rel, text='X = 1\n'):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
        return root / rel

    def load(name, folder):
        """Import a module from a folder under a unique name (removed from sys.modules after the test)."""
        unique = f'{name}_{tag}'
        spec = importlib.util.spec_from_file_location(unique, Path(folder) / f'{name}.py')
        m = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, unique, m)
        spec.loader.exec_module(m)
        return m
    return SimpleNamespace(root=root, outside=outside, module=module, load=load, tmp=tmp_path)


def test_closure_refuses_relative_imports_packages_and_links(project):
    project.module('scripts/a.py', 'import b\n\ndef f():\n    import importlib\n    return importlib.import_module("c")\n')
    project.module('scripts/b.py', 'import numpy\n')
    project.module('scripts/c.py')
    assert FZ.closure(['scripts/a.py']) == ['scripts/a.py', 'scripts/b.py', 'scripts/c.py']        # literal dynamic import included
    project.module('scripts/d.py', 'from . import b\n')
    with pytest.raises(RuntimeError, match='relative import'):
        FZ.closure(['scripts/d.py'])
    project.module('scripts/pkg/__init__.py')
    project.module('scripts/e.py', 'import pkg.sub\n')
    with pytest.raises(RuntimeError, match='scripts/pkg is a folder'):
        FZ.closure(['scripts/e.py'])
    (project.outside / 'g.py').write_text('X = 2\n')
    os.symlink(project.outside / 'g.py', project.root / 'scripts' / 'g.py')
    project.module('scripts/h.py', 'import g\n')
    with pytest.raises(RuntimeError, match='scripts/g.py is a link'):
        FZ.closure(['scripts/h.py'])


def test_loaded_modules_are_found_by_file_identity(project, monkeypatch):
    project.module('scripts/main.py')
    project.module('scripts/extra.py')
    project.module('protocol/helper.py')                               # a module outside scripts/
    project.module('scripts/pkg/mod.py')                               # a module of a package folder
    (project.outside / 'linked.py').write_text('X = 3\n')
    os.symlink(project.outside / 'linked.py', project.root / 'scripts' / 'linked.py')
    os.symlink(project.root, project.tmp / 'alias')                    # the project reached through a link
    project.load('main', project.tmp / 'alias' / 'scripts')
    project.load('helper', project.root / 'protocol')
    project.load('mod', project.root / 'scripts' / 'pkg')
    project.load('linked', project.root / 'scripts')
    (project.outside / 'elsewhere.py').write_text('X = 5\n')
    project.load('elsewhere', project.outside)                          # a module outside the project: not a project file
    got = FZ.loaded_files()
    assert got == {'scripts/main.py', 'protocol/helper.py', 'scripts/pkg/mod.py', 'scripts/linked.py'}
    record = dict(kind='scoring', script=dict(path='scripts/main.py', sha256=FZ.sha_file(project.root / 'scripts/main.py')), files={})
    with pytest.raises(RuntimeError, match='not pinned by the freeze record of the scoring script, or changed: protocol/helper.py, scripts/linked.py, scripts/pkg/mod.py'):
        FZ.check_loaded(record)
    record['files'] = {f: FZ.sha_file(project.root / f) for f in ('protocol/helper.py', 'scripts/pkg/mod.py')}
    with pytest.raises(RuntimeError, match=r'or changed: scripts/linked.py$'):          # a link out of the project is never a pinned file
        FZ.check_loaded(record)
    record['files']['scripts/linked.py'] = FZ.sha_file(project.outside / 'linked.py')
    with pytest.raises(RuntimeError, match=r'or changed: scripts/linked.py$'):
        FZ.check_loaded(record)
    monkeypatch.delitem(sys.modules, next(k for k in sys.modules if k.startswith('linked_')))
    FZ.check_loaded(record)                                            # main.py, reached through the link, is the pinned file
    (project.root / 'scripts' / 'main.py').write_text('X = 4\n')
    with pytest.raises(RuntimeError, match='or changed: scripts/main.py'):
        FZ.check_loaded(record)


def test_test_modules_are_excepted_only_while_pytest_runs_a_test(project, monkeypatch):
    project.module('scripts/main.py')
    project.module('scripts/test_helper.py')
    project.load('main', project.root / 'scripts')
    project.load('test_helper', project.root / 'scripts')
    assert FZ.in_test_context() and FZ.loaded_files() == {'scripts/main.py'}
    monkeypatch.setattr(FZ, 'in_test_context', lambda: False)
    assert FZ.loaded_files() == {'scripts/main.py', 'scripts/test_helper.py'}
    record = dict(kind='bundle', script=dict(path='scripts/main.py', sha256=FZ.sha_file(project.root / 'scripts/main.py')), files={})
    with pytest.raises(RuntimeError, match='not pinned by the freeze record of the bundle builder, or changed: scripts/test_helper.py'):
        FZ.check_loaded(record)


def test_a_link_inside_the_project_is_refused_wherever_it_points(project, monkeypatch):
    """A module path inside the project with a link on it (the file, or a folder above it) is never a pinned file, also
    when the link points into the Python environment; modules of the environment itself are not project files."""
    env = project.tmp / 'env'
    (env / 'lib').mkdir(parents=True)
    (env / 'lib' / 'envmod.py').write_text('X = 6\n')
    (env / 'lib' / 'plain.py').write_text('X = 7\n')
    monkeypatch.setattr(FZ, 'environment_roots', lambda: [str(env)])
    project.module('scripts/main.py')
    os.symlink(env / 'lib' / 'envmod.py', project.root / 'scripts' / 'envlink.py')
    (project.outside / 'pkg').mkdir()
    (project.outside / 'pkg' / 'deep.py').write_text('X = 8\n')
    os.symlink(project.outside / 'pkg', project.root / 'linked_folder')
    project.load('main', project.root / 'scripts')
    project.load('envlink', project.root / 'scripts')
    project.load('plain', env / 'lib')                                  # a module of the environment: not a project file
    project.load('deep', project.root / 'linked_folder')
    assert FZ.loaded_files() == {'scripts/main.py', 'scripts/envlink.py', 'linked_folder/deep.py'}
    record = dict(kind='scoring', script=dict(path='scripts/main.py', sha256=FZ.sha_file(project.root / 'scripts/main.py')),
                  files={'scripts/envlink.py': FZ.sha_file(env / 'lib' / 'envmod.py'), 'linked_folder/deep.py': FZ.sha_file(project.outside / 'pkg' / 'deep.py')})
    with pytest.raises(RuntimeError, match=r'or changed: linked_folder/deep.py, scripts/envlink.py$'):      # pinned, still refused
        FZ.check_loaded(record)
    assert FZ.has_link('linked_folder/deep.py') and FZ.has_link('scripts/envlink.py') and not FZ.has_link('scripts/main.py')


def test_a_virtual_environment_inside_the_project_is_not_project_code(project, monkeypatch):
    venv = project.root / '.venv'
    (venv / 'lib' / 'site-packages').mkdir(parents=True)
    (venv / 'lib' / 'site-packages' / 'thirdparty.py').write_text('X = 9\n')
    monkeypatch.setattr(FZ, 'PREFIXES', {str(venv), str(project.tmp)})      # the second contains the project: dropped
    monkeypatch.setattr(FZ, 'site', SimpleNamespace(getsitepackages=lambda: [str(venv / 'lib' / 'site-packages')], getusersitepackages=lambda: None))
    roots = FZ.environment_roots()
    assert str(venv) in roots and str(project.tmp) not in roots and os.path.realpath(project.tmp) not in roots
    project.module('scripts/main.py')
    project.load('main', project.root / 'scripts')
    project.load('thirdparty', venv / 'lib' / 'site-packages')
    assert FZ.loaded_files() == {'scripts/main.py'}


def test_folder_identities_are_looked_up_afresh(project):
    project.module('scripts/main.py')
    alias = project.tmp / 'moving'
    os.symlink(project.outside, alias)                                  # first the alias leads outside the project
    assert FZ.project_path(str(alias / 'scripts' / 'main.py')) is None
    os.unlink(alias)
    os.symlink(project.root, alias)                                     # then to the project
    assert FZ.project_path(str(alias / 'scripts' / 'main.py')) == 'scripts/main.py'


def test_the_test_context_needs_pytest_loaded(monkeypatch):
    assert FZ.in_test_context()
    monkeypatch.setattr(FZ, 'sys', SimpleNamespace(modules={}))           # the variable alone is not a test context
    assert not FZ.in_test_context()


def test_a_case_alias_of_the_project_is_the_same_project(project):
    probe = project.tmp / 'CaseProbe'
    probe.write_text('')
    if not (project.tmp / 'caseprobe').exists():
        pytest.skip('the temporary folder is on a case-sensitive file system')
    project.module('scripts/main.py')
    alias = Path(str(project.root).replace('/proj', '/PROJ'))
    project.load('main', alias / 'scripts')
    assert 'scripts/main.py' in FZ.loaded_files()
    record = dict(kind='scoring', script=dict(path='scripts/main.py', sha256=FZ.sha_file(project.root / 'scripts/main.py')), files={})
    FZ.check_loaded(record)


def test_loaded_modules_must_be_pinned(chain, monkeypatch):
    rec = FZ.write_record('scoring', chain.cfg)
    real = FZ.loaded_files()
    assert 'scripts/freeze_gradpred_domain_later_v01.py' in real and not any('/test_' in f for f in real)
    monkeypatch.setattr(FZ, 'loaded_files', lambda: {'scripts/score_gradpred_domain_v01.py', 'scripts/analyze_tpami_domain_v01.py'})
    FZ.check_loaded(rec)
    monkeypatch.setattr(FZ, 'loaded_files', lambda: {'scripts/score_gradpred_domain_v01.py', 'scripts/acquire_wind_v01.py'})
    with pytest.raises(RuntimeError, match='not pinned by the freeze record of the scoring script.*acquire_wind_v01.py'):
        FZ.check_loaded(rec)


def test_bundle_inputs_hold_the_bundle_files_and_the_worlds_manifests(chain):
    import build_gradpred_domain_colab_v01 as G
    got = FZ.inputs('bundle', dict(chain.cfg, records=dict(chain.cfg['records'], bundle=G.BUNDLE_FREEZE)))
    assert G.BUNDLE_FREEZE not in got and set(got) == (set(G.FILES) - {G.BUNDLE_FREEZE}) | {'data/domains_rehearsal_v01/ghcn_2020_worlds/manifest.json'}
    assert FZ.inputs('scoring', chain.cfg) == [] and FZ.inputs('comparison', chain.cfg) == []


def test_the_wind_chain_relies_on_the_station_record_of_the_same_kind():
    for kind in FZ.KINDS:
        got = FZ.earlier_records(kind, FZ.WIND)
        assert got[-1] == FZ.WIND['domain_freeze'] and FZ.STATION['records'][kind] in got
        assert 'protocol/wind_freeze_record_v01.json' in got and FZ.STATION['domain_freeze'] in got
        assert not any(r in FZ.earlier_records(kind, FZ.STATION) for r in FZ.STATION['records'].values())
    assert FZ.WIND['other_fields'] == {FZ.STATION['domain_freeze']: FZ.STATION['domain_fields']}
    assert set(FZ.CHAINS) == {'station', 'wind'} and FZ.CONFIG is FZ.STATION


def test_a_later_record_pins_its_script_for_the_wind_variant(chain):
    station = chain.tmp / 'station_scoring.json'
    script = 'scripts/score_gradpred_domain_v01.py'
    station.write_text(json.dumps(dict(kind='scoring', script=dict(path=script, sha256=FZ.sha_file(ROOT / script)), files={})))
    cfg = dict(chain.cfg, earlier_by_kind=dict(scoring=(str(station),)))
    assert FZ.earlier_pins(cfg, 'scoring')[script] == (FZ.sha_file(ROOT / script), str(station))
    assert script not in FZ.earlier_pins(cfg, 'comparison')
    station.write_text(json.dumps(dict(kind='scoring', script=dict(path=script, sha256='0' * 64), files={})))
    wind = dict(cfg, scripts=dict(cfg['scripts'], scoring='scripts/score_gradpred_wind_v01.py'))
    with pytest.raises(RuntimeError, match='differ from the earlier freeze records: scripts/score_gradpred_domain_v01.py'):
        FZ.write_record('scoring', wind)
