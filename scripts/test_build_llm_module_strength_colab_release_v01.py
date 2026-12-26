"""Tests of scripts/build_llm_module_strength_colab_release_v01.py (amendment A of E4): on the synthetic worlds of the builder tests,
the zip is the frozen builder's byte for byte and every notebook is the frozen builder's with exactly the release added; the
release code mirrors, flushes Drive and releases the runtime in this order, after the export and after a failed cell only."""
import ast, json, os, sys, types

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import build_llm_module_strength_colab_release_v01 as W
from test_build_llm_module_strength_colab_v01 import GPU, archive, code_cells, env          # noqa: F401  (env is the fixture of the builder tests)

L, IB, B, X, Y = W.L, W.IB, W.B, W.L.X, W.L.Y


def cells_of(data):
    nb = json.loads(data)
    return nb['cells']


def check_released(frozen, released):
    """released = frozen + the release, nothing else."""
    a, b = cells_of(frozen), cells_of(released)
    assert len(b) == len(a) + 2 and [c['cell_type'] for c in b] == [c['cell_type'] for c in a[:-1]] + ['markdown', 'code', 'markdown']
    src = lambda c: ''.join(c['source'])
    assert src(b[0]) == src(a[0]) + '\n\n' + W.PARAGRAPH
    code_a = [i for i, c in enumerate(a) if c['cell_type'] == 'code']
    assert src(b[code_a[0]]) == src(a[code_a[0]]) + IB.RELEASE
    for i in range(1, len(a) - 1):
        if i != code_a[0]:
            assert src(b[i]) == src(a[i]) and b[i]['cell_type'] == a[i]['cell_type']
    assert src(b[-3]) == W.HEADING and src(b[-2]) == IB.FINAL and src(b[-1]) == src(a[-1])
    assert [c['id'] for c in b] == [f'llm-pilot-{i:02d}' for i in range(len(b))]
    for c in b:
        if c['cell_type'] == 'code':
            ast.parse(src(c).replace('get_ipython()', 'get_ipython_placeholder()'))
    assert json.loads(released)['metadata'] == json.loads(frozen)['metadata']


def test_training_bundle_and_notebooks(env, tmp_path):
    evidence, files = archive(env, tmp_path)
    kw = dict(require_frozen=False, worlds=env['worlds'], files=files, evidence=evidence)
    frozen = L.build('train', **kw)
    payload, notebooks, manifest, instructions = W.build_train(require_amendment=False, **kw)
    assert payload == frozen[0] and manifest['zip_sha256'] == frozen[2]['zip_sha256'] and list(notebooks) == list(frozen[1])
    for name in notebooks:
        check_released(frozen[1][name], notebooks[name])
    assert manifest['notebooks'] == {n: B.sha(b) for n, b in notebooks.items()} and manifest['notebooks_of_the_frozen_builder'] == frozen[2]['notebooks']
    assert {k: v for k, v in manifest.items() if k not in ('notebooks', 'notebooks_of_the_frozen_builder', 'release_amendment')} == {k: v for k, v in frozen[2].items() if k != 'notebooks'}
    assert instructions == frozen[3] + W.INSTRUCTION and manifest['release_amendment']['record'] == W.AMENDMENT
    with pytest.raises(RuntimeError, match='Not a notebook of the frozen builder'):
        W.with_release(notebooks[next(iter(notebooks))])                                         # applied once only


def test_continuation_notebook(env, tmp_path):
    session, evidence = 'granite4_1b_train_b', tmp_path / 'evidence'
    bundle = dict(mode='train', zip_name=L.NAMES['train']['zip'], zip_sha256='7' * 64, design_sha256=B.sha((L.ROOT / L.DESIGN).read_bytes()), worlds_manifest_sha256=env['pin']['worlds_manifest_sha256'])
    kw = dict(require_frozen=False, worlds=env['worlds'], files=env['files'], evidence=evidence, bundle=bundle)
    record = dict(status='passed', complete=False, bundle_zip_sha256='7' * 64, gpu=GPU, resume_point='train_granite4_1b_world_11_R', run_id='llm_strength_granite4_1b_train_b_v01_20261126T000000_000000Z')
    Y.record_path(session, None, evidence).parent.mkdir(parents=True)
    Y.record_path(session, None, evidence).write_text(json.dumps(record))
    name0, data0, rec0 = L.continuation(session, 1, **kw)
    name, data, rec = W.continuation(session, 1, require_amendment=False, **kw)
    assert name == name0 == '135_colab_llm_strength_granite4_1b_train_b_r1_v01.ipynb'
    check_released(data0, data)
    assert rec['notebook_sha256'] == B.sha(data) and rec['notebook_sha256_of_the_frozen_builder'] == rec0['notebook_sha256']
    assert {k: v for k, v in rec.items() if k not in ('notebook_sha256', 'notebook_sha256_of_the_frozen_builder', 'release_amendment')} == {k: v for k, v in rec0.items() if k != 'notebook_sha256'}


def test_release_order_and_hook(monkeypatch):
    calls = []
    google, colab = types.ModuleType('google'), types.ModuleType('google.colab')
    drive, runtime = types.ModuleType('google.colab.drive'), types.ModuleType('google.colab.runtime')
    drive.flush_and_unmount = lambda: calls.append('flush')
    runtime.unassign = lambda: calls.append('unassign')
    colab.drive, colab.runtime, google.colab = drive, runtime, colab
    for name, mod in (('google', google), ('google.colab', colab), ('google.colab.drive', drive), ('google.colab.runtime', runtime)):
        monkeypatch.setitem(sys.modules, name, mod)
    hooks = []
    shell = types.SimpleNamespace(events=types.SimpleNamespace(register=lambda event, fn: hooks.append((event, fn))))
    ns = dict(get_ipython=lambda: shell, mirror=lambda: calls.append('mirror'))
    exec(IB.RELEASE, ns)
    assert calls == [] and [e for e, _ in hooks] == ['post_run_cell']
    hook = hooks[0][1]
    hook(types.SimpleNamespace(error_in_exec=None, error_before_exec=None))                    # a cell that ran without error: nothing happens
    assert calls == []
    hook(types.SimpleNamespace(error_in_exec=RuntimeError('job failed'), error_before_exec=None))
    assert calls == ['mirror', 'flush', 'unassign']
    calls.clear()
    exec(IB.FINAL, ns)                                                                          # the last cell, after the export
    assert calls == ['mirror', 'flush', 'unassign']
    calls.clear()
    ns['mirror'] = lambda: (_ for _ in ()).throw(OSError('Drive gone'))                         # a failed mirror does not stop the release
    exec(IB.FINAL, ns)
    assert calls == ['flush', 'unassign']
