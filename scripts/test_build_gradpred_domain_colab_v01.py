"""Tests of the formal bundle builder of the station-domain gradient predictions (dry run on the rehearsal worlds) and of
the release code at the start of its notebooks and of the station training notebooks (Colab and IPython replaced by
in-memory stand-ins; no model, no GPU, no Drive)."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib, io, json, sys, zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def fresh():
    import build_gradpred_domain_colab_v01 as G
    return importlib.reload(G)


@pytest.fixture(scope='module')
def dry():
    G = fresh()
    return G, G.build(dry_run=True)


def codes_of(data):
    nb = json.loads(data)
    return ([''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'],
            [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown'])


def test_dry_run_builds_six_numbered_sessions(dry):
    G, (payload, manifest, notebooks) = dry
    import run_gradpred_domain_v01 as GD
    assert sorted(notebooks) == sorted(f'{n}_colab_gradpred_domain_{s}_v01.ipynb' for s, n in G.NUMBERS.items())
    assert manifest['status'] == 'dry_run_not_for_colab' and manifest['allowed_gpus'] == list(GD.ALLOWED_GPUS)
    assert manifest['estimated_hours']['fast3_usgs'] == 1.25 and manifest['estimated_hours']['tirex_ghcn_a'] == 2.75
    names = zipfile.ZipFile(io.BytesIO(payload)).namelist()
    for f in ('scripts/run_gradpred_domain_v01.py', 'scripts/gradpred_core_v01a.py', 'scripts/run_tpami_domain_v01.py',
              'protocol/gradpred_domain_prediction_design_v01.json', 'protocol/gradpred_domain_prediction_freeze_record_v01.json',
              'protocol/tpami_domains_gpu_amendment_v01.json'):
        assert any(n.endswith(f) for n in names), f
    assert any(n.endswith('usgs_2020_worlds/manifest.json') for n in names) and any(n.endswith('ghcn_2020_worlds/manifest.json') for n in names)


def test_notebooks_are_formal_and_release_the_runtime(dry):
    G, (_, manifest, notebooks) = dry
    for name, data in notebooks.items():
        text = data.decode()
        codes, heads = codes_of(data)
        session = name.split('_colab_gradpred_domain_')[1].rsplit('_v01', 1)[0]
        first = codes[0]
        assert first.startswith(f"SESSION = {session!r}\nREPEAT = False") and G.RELEASE in first
        assert first.index(G.RELEASE) < first.index("drive.mount('/content/drive')")      # registered before the cell's own code
        assert codes[-1] == G.FINAL and sum('runtime.unassign()' in c for c in codes) == 1
        assert "RUN_PREFIX = 'gradpred_domain_' + SESSION + '_'" in text and 'scripts/run_gradpred_domain_v01.py' in text
        assert "print('Gradient predictor domain session completed:', SESSION, RUN_ID)" in text
        assert 'if previous and not REPEAT:' in text and 'do not rerun' not in text
        assert 'gradpred_wiki_' not in text and 'TPAMI_PILOT_TEST' not in text and 'WORLDS_ARG' not in text and '--worlds' not in text
        assert "ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')" in text
        gates = next(c for c in codes if c.startswith("RUNNER = PROJECT / 'scripts/run_gradpred_domain_v01.py'"))
        assert G.INPUT_CHECKS in gates and gates.index(G.INPUT_CHECKS) < gates.index("for job in [j for j in JOBS if j['kind'] == 'gate']")
        install = next(c for c in codes if 'UV_BOOTSTRAP_CODE' in c)
        assert "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n" in install
        assert heads[0].startswith('**检验用的空跑') and heads[-2].startswith('## 8. 释放运行时')
        assert '之前不打分' not in text and '存档的三个文件在 OSF 登记之后，才开始任何训练会话' in heads[-1]
        assert '回存没有成功，运行时会保持连接' in heads[0]
        export = next(i for i, c in enumerate(codes) if 'Gradient predictor domain session completed' in c)
        assert export == len(codes) - 2                                  # the release follows the export
        assert f'运行全部 {sum(1 for j in manifest["jobs"][session] if j.startswith("emu_"))} 个世界仿真' in text


def test_instructions_follow_the_status_and_the_order(dry):
    G, (_, manifest, _) = dry
    text = G.instructions(manifest)
    assert text.startswith('站点域梯度预测：检验用的空跑') and '不要上传，也不要运行' in text
    formal = G.instructions(dict(manifest, status='formal'))
    assert formal.startswith('站点域梯度预测（正式，32–37 号）') and 'evidence/input_checks.json' in formal
    assert '评分（评分脚本此前已冻结）并存档' in formal and '登记之后才开始任何训练会话' in formal and '之前不打分' not in formal


# ---------------------------------------------------------------- the release code, with stand-ins for Colab and IPython

class Events:
    def __init__(self):
        self.callbacks = {'post_run_cell': []}

    def register(self, event, f):
        self.callbacks[event].append(f)

    def unregister(self, event, f):
        self.callbacks[event].remove(f)


def colab(monkeypatch, calls, flush_error=False, mount_error=False, unassign_errors=0):
    google, c = ModuleType('google'), ModuleType('google.colab')
    failures = [unassign_errors]

    def flush():
        calls.append('flush')
        if flush_error:
            raise OSError('synthetic flush failure')

    def mount(*_a, **_k):
        calls.append('mount')
        if mount_error:
            raise OSError('synthetic mount failure')
    def unassign():
        calls.append('unassign')
        if failures[0]:
            failures[0] -= 1
            raise RuntimeError('synthetic unassign failure')
    c.drive = SimpleNamespace(mount=mount, flush_and_unmount=flush)
    c.runtime = SimpleNamespace(unassign=unassign)
    google.colab = c
    monkeypatch.setitem(sys.modules, 'google', google)
    monkeypatch.setitem(sys.modules, 'google.colab', c)


def namespace(G, events, **extra):
    ns = dict(get_ipython=lambda: SimpleNamespace(events=events), **extra)
    exec(compile(G.RELEASE, '<release>', 'exec'), ns)
    ns['_time'] = SimpleNamespace(sleep=lambda s: None)
    return ns


@pytest.mark.parametrize('case', ['mirrored', 'mirror_fails', 'no_records', 'flush_fails_with_records', 'flush_fails_without_records',
                                  'unassign_fails_once', 'unassign_fails'])
def test_release_only_when_the_records_are_on_drive(monkeypatch, capsys, case):
    G = fresh()
    calls, events = [], Events()
    colab(monkeypatch, calls, flush_error=case.startswith('flush_fails'), unassign_errors=dict(unassign_fails_once=1, unassign_fails=2).get(case, 0))

    def mirror():
        calls.append('mirror')
        if case == 'mirror_fails':
            raise OSError('synthetic Drive copy failure')
    extra = {} if case in ('no_records', 'flush_fails_without_records') else dict(DRIVE_RUN='run', mirror=mirror)
    ns = namespace(G, events, **extra)
    released = ns['release_runtime']('test')
    expected = dict(mirrored=(['mirror', 'flush', 'unassign'], True), mirror_fails=(['mirror'] * 3, False),
                    no_records=(['flush', 'unassign'], True), flush_fails_with_records=(['mirror', 'flush'], False),
                    flush_fails_without_records=(['flush', 'unassign'], True),
                    unassign_fails_once=(['mirror', 'flush', 'unassign', 'unassign'], True),
                    unassign_fails=(['mirror', 'flush', 'unassign', 'unassign'], False))[case]
    assert (calls, released) == expected
    out = capsys.readouterr().out
    log = dict(mirrored=['records mirrored to Drive and read back', 'Drive flushed\n', 'releasing the runtime: test'],
               mirror_fails=['记录没有完整回存到 Drive：运行时保持连接，没有自动断开'],
               no_records=['no records of this run yet', 'Drive flushed\n', 'releasing the runtime: test'],
               flush_fails_with_records=['records mirrored to Drive and read back', 'Drive flush failed', 'Drive 没有确认写完：运行时保持连接，没有自动断开'],
               flush_fails_without_records=['no records of this run yet', 'Drive flush failed', 'releasing the runtime: test'],
               unassign_fails_once=['runtime.unassign failed (attempt 1 of 2)'],
               unassign_fails=['runtime.unassign failed (attempt 2 of 2)', '运行时没有自动断开。请手动断开', '菜单“运行时”（有的界面叫“代码执行程序”）→“断开连接并删除运行时”',
                               'Runtime → Disconnect and delete runtime'])[case]
    assert all(line in out for line in log), out
    assert ('Drive flushed\n' in out) == (case not in ('mirror_fails', 'flush_fails_with_records', 'flush_fails_without_records'))


def test_a_failure_of_the_first_cell_releases_the_runtime(dry, monkeypatch):
    G, (_, _, notebooks) = dry
    calls, events = [], Events()
    colab(monkeypatch, calls, mount_error=True)
    first = codes_of(next(iter(notebooks.values())))[0][0]
    ns = dict(get_ipython=lambda: SimpleNamespace(events=events))
    with pytest.raises(OSError, match='synthetic mount failure'):
        exec(compile(first, '<first cell>', 'exec'), ns)
    assert calls == ['mount'] and [f.__name__ for f in events.callbacks['post_run_cell']] == ['_release_after_failure']
    events.callbacks['post_run_cell'][0](SimpleNamespace(error_in_exec=OSError('x'), error_before_exec=None))
    assert calls == ['mount', 'flush', 'unassign']                      # no run folder yet: nothing to mirror


def test_the_callback_is_registered_once_and_test_mode_variables_are_refused(monkeypatch):
    G = fresh()
    events = Events()
    namespace(G, events)
    namespace(G, events)
    assert len(events.callbacks['post_run_cell']) == 1
    monkeypatch.setenv('TPAMI_PILOT_TEST', '1')
    with pytest.raises(RuntimeError, match='Test-mode variables are set in this runtime: TPAMI_PILOT_TEST'):
        namespace(G, events)
    assert len(events.callbacks['post_run_cell']) == 1                   # registered before the refusal: the runtime is released


def test_training_notebooks_use_the_same_release():
    import build_tpami_domain_colab_v01 as T
    G = fresh()
    assert T.RELEASE == G.RELEASE and T.FINAL == G.FINAL


# ---------------------------------------------------------------- formal build: refusals, worlds, outputs

def test_formal_build_refuses_before_the_freezes(monkeypatch):
    G = fresh()
    import run_gradpred_domain_v01 as GD
    if GD.D.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='must both be frozen'):
            G.build(dry_run=False)
    monkeypatch.setattr(GD.D, 'DESIGN_SHA', 'f' * 64)
    monkeypatch.setattr(GD.D, 'design', lambda: dict(status='frozen_for_test', domains={}))
    monkeypatch.setattr(GD, 'DESIGN_SHA', GD.DESIGN_SHA or 'e' * 64)
    monkeypatch.setattr(GD, 'design', lambda: None)
    monkeypatch.setenv('TPAMI_PILOT_TEST', '1')
    with pytest.raises(RuntimeError, match='outside the test mode; set: TPAMI_PILOT_TEST'):
        G.require_frozen(GD)
    monkeypatch.delenv('TPAMI_PILOT_TEST')
    monkeypatch.setattr(G, 'BUNDLE_FREEZE', 'protocol/no_such_freeze_record.json')
    with pytest.raises(RuntimeError, match='Freeze this builder first'):
        G.require_frozen(GD)


def test_worlds_folders_must_equal_their_manifests(tmp_path):
    G = fresh()
    d = tmp_path / 'worlds'
    (d / 'world_01').mkdir(parents=True)
    (d / 'world_01' / 'a.npz').write_bytes(b'a')
    (d / 'manifest.json').write_text(json.dumps(dict(files={'world_01/a.npz': G.FZ.sha_file(d / 'world_01' / 'a.npz')})))
    G.check_worlds([str(d)])
    (d / '.DS_Store').write_bytes(b'x')
    with pytest.raises(RuntimeError, match='differs from its manifest: .DS_Store'):
        G.check_worlds([str(d)])
    (d / '.DS_Store').unlink()
    (d / 'world_01' / 'a.npz').write_bytes(b'b')
    with pytest.raises(RuntimeError, match='world_01/a.npz'):
        G.check_worlds([str(d)])


def test_outputs_are_checked_before_anything_is_written(tmp_path):
    G = fresh()
    a, b, c = tmp_path / 'dist' / 'a', tmp_path / 'nb' / 'b', tmp_path / 'nb' / 'c'
    b.parent.mkdir(); b.write_bytes(b'old')
    with pytest.raises(RuntimeError, match='Refusing to overwrite'):
        G.write_outputs([(a, b'1'), (b, b'2'), (c, b'3')])
    assert not a.exists() and not c.exists() and b.read_bytes() == b'old'
    G.write_outputs([(a, b'1'), (b, b'old'), (c, b'3')])
    assert a.read_bytes() == b'1' and b.read_bytes() == b'old' and c.read_bytes() == b'3'


def test_dry_run_is_not_written_into_the_project(tmp_path):
    G = fresh()
    with pytest.raises(RuntimeError, match='not written into the project'):
        G.main(['--dry-run', str(ROOT / 'dist' / 'gradpred_domain_dry')])
