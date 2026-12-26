"""Notebooks of the calculation without training of the language-model variants study (E9) that release the Colab runtime when
the session ends (amendment A, protocol/llm_variants_precheck_amendment_a_v01.json). Calls the frozen builder
(scripts/build_llm_variants_precheck_colab_v01.py) unchanged and changes only its notebooks and instructions:
  - the release code of the notebooks of the exposure-intensity study (RELEASE of scripts/build_intensity_wiki_colab_v01.py) is
    appended to the first code cell: release_runtime() mirrors the records to Drive, flushes Drive and releases the runtime, and
    a hook does the same after any cell that fails
  - after the last code cell: a heading and a code cell that release the runtime once the export is written (FINAL of the same script)
  - one paragraph at the end of the introduction; one line at the end of the instructions; the cell ids renumbered in the
    scheme of the notebooks
The zip of the bundle is the frozen builder's, byte for byte, and so are the job lists and every other cell.
  record   writes the amendment record once, before any session (the files it pins, the freeze record, the bundle zip)
  build    the bundle, the notebooks with the release, the manifest and the instructions
Usage (project root): python3 scripts/build_llm_variants_precheck_colab_release_v01.py record | build
"""
from datetime import datetime, timezone
from pathlib import Path
import ast, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_intensity_wiki_colab_v01 as IB  # noqa: E402  (frozen with the exposure-intensity study: RELEASE, FINAL)
import build_llm_variants_precheck_colab_v01 as L  # noqa: E402  (frozen builder of the calculation)
import freeze_llm_variants_precheck_v01 as F  # noqa: E402

B = L.B
AMENDMENT = 'protocol/llm_variants_precheck_amendment_a_v01.json'
HEADING = '## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'
PARAGRAPH = '跑完并导出后，运行时会自动断开，不再消耗计算单元；任何一格出错时，先把已有的记录存回 Drive，再自动断开。'
INSTRUCTION = '6. 每个会话跑完并导出后，运行时会自动断开；任何一格出错时，记录存回 Drive 之后也会自动断开。\n'
PINNED = ('scripts/build_llm_variants_precheck_colab_release_v01.py', 'scripts/test_build_llm_variants_precheck_colab_release_v01.py',
          'scripts/build_intensity_wiki_colab_v01.py', 'scripts/build_llm_variants_precheck_colab_v01.py')
SESSIONS_EVIDENCE = 'evidence/llm_variants_v01/precheck'
require = L.require


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def with_release(data):
    """A notebook of the frozen builder with the release of the runtime (the changes listed above, nothing else)."""
    nb = json.loads(data)
    cells = nb['cells']
    code = [i for i, c in enumerate(cells) if c['cell_type'] == 'code']
    require(len(code) == 7 and cells[0]['cell_type'] == cells[-1]['cell_type'] == 'markdown' and code[-1] == len(cells) - 2,
            'Not a notebook of the frozen builder')
    first = cells[code[0]]
    first['source'] = (''.join(first['source']) + IB.RELEASE).splitlines(keepends=True)
    ast.parse(''.join(first['source']).replace('get_ipython()', 'get_ipython_placeholder()'))
    md = lambda s: dict(cell_type='markdown', metadata={}, source=s.splitlines(keepends=True))
    final = dict(cell_type='code', metadata={}, source=IB.FINAL.splitlines(keepends=True), execution_count=None, outputs=[])
    cells[code[-1] + 1:code[-1] + 1] = [md(HEADING), final]
    cells[0]['source'] = (''.join(cells[0]['source']) + '\n\n' + PARAGRAPH).splitlines(keepends=True)
    for i, c in enumerate(cells):
        c['id'] = f'llm-pilot-{i:02d}'
    return (json.dumps(nb, ensure_ascii=False, indent=1) + '\n').encode()


def record(root=ROOT):
    """Write the amendment record: before any session, with the calculation frozen and the bundle of the frozen builder."""
    root = Path(root)
    require(not (root / AMENDMENT).exists(), 'The amendment record exists')
    require(not (root / SESSIONS_EVIDENCE).exists(), 'The amendment precedes every session of the calculation')
    freeze = F.verify_frozen(root)
    payload, notebooks, manifest, _ = L.build()
    missing = [p for p in PINNED if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    rec = dict(record_id='llm_variants_precheck_amendment_a_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               decision='2026-11-27: the notebooks of the three sessions release the Colab runtime when the session ends: after the export is written, and after any cell that '
                        'fails, once the records are mirrored to Drive (the practice of the session notebooks of the project since 2026-11-25).',
               change='the notebooks and the operating note only: the release code of the exposure-intensity notebooks is added by '
                      'scripts/build_llm_variants_precheck_colab_release_v01.py, which calls the frozen builder unchanged',
               unchanged='the bundle zip (byte for byte), the design, the worlds, the runner, the job lists, every other cell, the verification and the analysis',
               freeze_record=dict(path=F.RECORD, sha256=sha(root / F.RECORD)), design_sha256=freeze['design']['sha256'],
               bundle_zip_sha256=manifest['zip_sha256'], notebooks_of_the_frozen_builder=manifest['notebooks'],
               notebooks_with_the_release={n: B.sha(with_release(b)) for n, b in notebooks.items()},
               files={p: sha(root / p) for p in PINNED},
               state=dict(sessions='none', note='the notebooks of the frozen builder were written on 2026-11-27 and were not run'))
    with open(root / AMENDMENT, 'x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(rec, indent=1, ensure_ascii=False) + '\n')
    return rec


def check_amendment(root=ROOT):
    """The amendment record exists, the files it pins are unchanged and the calculation is frozen."""
    root = Path(root)
    F.verify_frozen(root)
    path = root / AMENDMENT
    require(path.is_file(), 'Amendment A has no record; nothing is built')
    rec = json.loads(path.read_text(encoding='utf-8'))
    changed = [p for p, h in rec['files'].items() if sha(root / p) != h]
    require(not changed and set(PINNED) <= set(rec['files']), 'Files of amendment A changed: ' + ', '.join(changed))
    return dict(record=AMENDMENT, sha256=sha(path), script_sha256=sha(__file__)), rec


def build(require_amendment=True, **kw):
    """The bundle (the frozen builder's), its notebooks with the release, the manifest and the instructions. The keyword
    arguments go to the frozen builder (tests only)."""
    amendment, rec = check_amendment() if require_amendment else (dict(record=AMENDMENT, sha256=None, script_sha256=sha(__file__)), None)
    payload, notebooks, manifest, instructions = L.build(**kw)
    released = {n: with_release(b) for n, b in notebooks.items()}
    require(rec is None or (rec['bundle_zip_sha256'] == manifest['zip_sha256'] and rec['notebooks_with_the_release'] == {n: B.sha(b) for n, b in released.items()}),
            'The bundle or the notebooks differ from the amendment record')
    manifest = dict(manifest, notebooks={n: B.sha(b) for n, b in released.items()}, notebooks_of_the_frozen_builder=manifest['notebooks'], release_amendment=amendment)
    return payload, released, manifest, instructions + INSTRUCTION


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    require(args in (['record'], ['build']), 'Usage: record | build')
    if args == ['record']:
        rec = record()
        print(json.dumps({k: rec[k] for k in ('record_id', 'created_utc', 'bundle_zip_sha256', 'notebooks_with_the_release', 'files')}, indent=1))
        return
    payload, notebooks, manifest, instructions = build()
    dist, names = ROOT / 'dist', L.NAMES
    L.write([(dist / names['zip'], payload), (dist / names['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / names['instructions'], instructions.encode())]
            + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=names['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          sessions=manifest['sessions'], notebooks=list(notebooks), release_amendment=manifest['release_amendment']), indent=1))


if __name__ == '__main__':
    main()
