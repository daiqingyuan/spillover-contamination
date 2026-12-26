"""Tests of the notebooks that release the Colab runtime (scripts/build_llm_variants_precheck_colab_release_v01.py). They read
the frozen design, the worlds pin and the worlds of the project, as the frozen builder does; everything is built in memory."""
from pathlib import Path
import json, sys

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import build_llm_variants_precheck_colab_release_v01 as K

src = lambda cell: ''.join(cell['source'])


def test_the_zip_is_the_frozen_builders_and_every_notebook_is_the_frozen_one_plus_the_release():
    plain_payload, plain_notebooks, plain_manifest, plain_instructions = K.L.build()
    payload, notebooks, manifest, instructions = K.build(require_amendment=False)
    assert payload == plain_payload and manifest['zip_sha256'] == plain_manifest['zip_sha256'] and manifest['files'] == plain_manifest['files']
    assert manifest['sessions'] == plain_manifest['sessions'] and manifest['notebooks_of_the_frozen_builder'] == plain_manifest['notebooks']
    assert list(notebooks) == list(plain_notebooks) and instructions == plain_instructions + K.INSTRUCTION
    assert manifest['notebooks'] == {n: K.B.sha(b) for n, b in notebooks.items()} != plain_manifest['notebooks']
    for name, data in notebooks.items():
        new, old = json.loads(data), json.loads(plain_notebooks[name])
        nc, oc = new['cells'], old['cells']
        assert len(nc) == len(oc) + 2 and new['metadata'] == old['metadata'] and [c['id'] for c in nc] == [f'llm-pilot-{i:02d}' for i in range(len(nc))]
        assert src(nc[0]) == src(oc[0]) + '\n\n' + K.PARAGRAPH and src(nc[-1]) == src(oc[-1]) and src(nc[-3]) == K.HEADING
        code_new, code_old = [src(c) for c in nc if c['cell_type'] == 'code'], [src(c) for c in oc if c['cell_type'] == 'code']
        assert len(code_new) == 8 and code_new[0] == code_old[0] + K.IB.RELEASE and code_new[1:7] == code_old[1:] and code_new[7] == K.IB.FINAL
        assert [src(c) for c in nc[1:-3] if c['cell_type'] == 'markdown'] == [src(c) for c in oc[1:-1] if c['cell_type'] == 'markdown']


def test_the_release_mirrors_flushes_and_releases_after_the_export_or_a_failed_cell():
    r = K.IB.RELEASE
    assert r.index('mirror()') < r.index('flush_and_unmount()') < r.index('runtime.unassign()')
    assert "register('post_run_cell', _release_after_failure)" in r and 'error_in_exec is not None' in r
    assert K.IB.FINAL.startswith('release_runtime(')
