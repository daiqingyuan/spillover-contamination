"""Notebooks of E4 that release the Colab runtime when the session ends (amendment A of E4,
protocol/llm_module_strength_amendment_a_v01.json). Calls the frozen builder of E4 (scripts/build_llm_module_strength_colab_v01.py)
unchanged and changes only its notebooks and instructions:
  - the release code of the notebooks of the exposure-intensity study (RELEASE of scripts/build_intensity_wiki_colab_v01.py) is
    appended to the first code cell: release_runtime() mirrors the records to Drive, flushes Drive and releases the runtime, and
    a hook does the same after any cell that fails
  - after the last code cell: a heading and a code cell that release the runtime once the export is written (FINAL of the same script)
  - one paragraph at the end of the introduction; one line at the end of the instructions; the cell ids renumbered in the
    scheme of the notebooks
The zip of the bundle is the frozen builder's, byte for byte, and so are the job lists and every other cell.
Usage (project root): python3 scripts/build_llm_module_strength_colab_release_v01.py train | continuation --session S --part K
"""
from pathlib import Path
import argparse, ast, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_intensity_wiki_colab_v01 as IB  # noqa: E402  (frozen with the exposure-intensity study: RELEASE, FINAL)
import build_llm_module_strength_colab_v01 as L  # noqa: E402  (frozen builder of E4)

B = L.B
AMENDMENT = 'protocol/llm_module_strength_amendment_a_v01.json'
HEADING = '## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）'
PARAGRAPH = '跑完并导出后，运行时会自动断开，不再消耗计算单元；任何一格出错时，先把已有的记录存回 Drive，再自动断开。'
INSTRUCTION = '5. 每个会话跑完并导出后，运行时会自动断开；任何一格出错时，记录存回 Drive 之后也会自动断开。\n'
PINNED = ('scripts/build_llm_module_strength_colab_release_v01.py', 'scripts/test_build_llm_module_strength_colab_release_v01.py',
          'scripts/build_intensity_wiki_colab_v01.py', 'scripts/build_llm_module_strength_colab_v01.py')
require = L.require


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_amendment(root=ROOT):
    """The amendment record exists and the files it pins are unchanged; E4 is frozen and registered."""
    import record_llm_module_strength_registration_v01 as RG
    RG.verify_registered(root)
    path = Path(root) / AMENDMENT
    require(path.is_file(), 'Amendment A of E4 has no record; nothing is built')
    rec = json.loads(path.read_text(encoding='utf-8'))
    changed = [p for p, h in rec['files'].items() if sha(Path(root) / p) != h]
    require(not changed and set(PINNED) <= set(rec['files']), 'Files of amendment A changed: ' + ', '.join(changed))
    return dict(record=AMENDMENT, sha256=sha(path), script_sha256=sha(__file__))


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


def build_train(require_amendment=True, **kw):
    """The training bundle (the frozen builder's), its notebooks with the release, the manifest and the instructions.
    The keyword arguments go to the frozen builder (tests only)."""
    amendment = check_amendment() if require_amendment else dict(record=AMENDMENT, sha256=None, script_sha256=sha(__file__))
    payload, notebooks, manifest, instructions = L.build('train', **kw)
    released = {n: with_release(b) for n, b in notebooks.items()}
    manifest = dict(manifest, notebooks={n: B.sha(b) for n, b in released.items()}, notebooks_of_the_frozen_builder=manifest['notebooks'],
                    release_amendment=amendment)
    return payload, released, manifest, instructions + INSTRUCTION


def continuation(session, part, require_amendment=True, **kw):
    """The continuation notebook (the frozen builder's) with the release, and its record."""
    amendment = check_amendment() if require_amendment else dict(record=AMENDMENT, sha256=None, script_sha256=sha(__file__))
    file_name, data, record = L.continuation(session, part, **kw)
    released = with_release(data)
    record = dict(record, notebook_sha256=B.sha(released), notebook_sha256_of_the_frozen_builder=record['notebook_sha256'], release_amendment=amendment)
    return file_name, released, record


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('train', 'continuation'))
    ap.add_argument('--session')
    ap.add_argument('--part', type=int)
    a = ap.parse_args(argv)
    dist = ROOT / 'dist'
    if a.command == 'continuation':
        file_name, data, record = continuation(a.session, a.part)
        L.write([(ROOT / 'notebooks' / file_name, data), (dist / f"llm_strength_continuation_{record['run']}_v01.json", (json.dumps(record, indent=1) + '\n').encode())])
        print(json.dumps(record, indent=1))
        return
    require(a.session is None and a.part is None, '--session and --part belong to the continuation')
    payload, notebooks, manifest, instructions = build_train()
    names = L.NAMES['train']
    L.write([(dist / names['zip'], payload), (dist / names['manifest'], (json.dumps(manifest, indent=1) + '\n').encode()), (dist / names['instructions'], instructions.encode())]
            + [(ROOT / 'notebooks' / n, b) for n, b in notebooks.items()])
    print(json.dumps(dict(mode=manifest['mode'], zip=names['zip'], zip_sha256=manifest['zip_sha256'], zip_bytes=manifest['zip_bytes'], files=len(manifest['files']),
                          notebooks=list(notebooks)), indent=1))


if __name__ == '__main__':
    main()
