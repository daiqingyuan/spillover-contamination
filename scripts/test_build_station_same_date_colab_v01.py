"""Tests of scripts/build_station_same_date_colab_v01.py (bundle and notebooks of the same-date control, E2). A draft build reads a
temporary tree: links to the folders of the project and a draft build of the same-date inputs. Nothing is written into the project."""
from pathlib import Path
import ast, io, json, os, subprocess, sys, zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_station_same_date_colab_v01 as BS
import prepare_station_same_date_v01 as E

R, B = BS.R, BS.B
ROOT = BS.ROOT
JOBS = dict(usgs=1 + 11 + 1 + 33 + 1, ghcn=1 + 8 + 1 + 24 + 1)      # F of world_01 and the new worlds, reproduction, training, repeat


@pytest.fixture(scope='module')
def tree(tmp_path_factory):
    base = tmp_path_factory.mktemp('tree')
    root = base / 'project'
    (root / 'data/domains_v02').mkdir(parents=True)
    for name in ('protocol', 'scripts'):
        os.symlink(ROOT / name, root / name)
    d = json.loads(R.DESIGN.read_text())
    for domain in R.DOMAINS:
        blobs, man = E.build(domain)
        E.write(base / 'inputs' / domain, blobs, man)
        (root / d['domains'][domain]['inputs']).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ROOT / d['domains'][domain]['formal_worlds']['path'], root / d['domains'][domain]['formal_worlds']['path'])
        os.symlink(base / 'inputs' / domain, root / d['domains'][domain]['inputs'])
    return root


@pytest.fixture(scope='module')
def built(tree):
    saved = R.P.TEST_MODE
    R.P.TEST_MODE = True
    try:
        outputs, manifest = BS.build(tree, draft=True)
    finally:
        R.P.TEST_MODE = saved
    assert B.ROOT == ROOT
    return dict(outputs=dict((str(p), b) for p, b in outputs), manifest=manifest, tree=tree)


def test_the_bundle_holds_what_the_sessions_read_and_nothing_else_of_the_worlds(built):
    man, d = built['manifest'], json.loads(R.DESIGN.read_text())
    z = zipfile.ZipFile(io.BytesIO(built['outputs']['dist/' + BS.ZIP_NAME]))
    prefix = B.PREFIX
    names = {n[len(prefix):] for n in z.namelist()}
    assert names == set(man['files']) | {'SOURCE_CHECKSUMS.json'} and man['draft'] is True and man['design_frozen'] is (R.DESIGN_SHA is not None)
    assert set(BS.BD.FILES + BS.OWN) <= names
    for domain in R.DOMAINS:
        spec = d['domains'][domain]
        inputs = json.loads((built['tree'] / spec['inputs'] / 'manifest.json').read_text())
        assert {f"{spec['inputs']}/{f}" for f in inputs['files']} | {f"{spec['inputs']}/manifest.json"} == {n for n in names if n.startswith(spec['inputs'] + '/')}
        formal = {n[len(spec['formal_worlds']['path']) + 1:] for n in names if n.startswith(spec['formal_worlds']['path'] + '/')}
        assert formal == {'manifest.json'} | {f'world_01/{f}' for f in BS.FORMAL_OF_WORLD}
        assert man['inputs_manifest_sha256'][domain] == BS.sha((built['tree'] / spec['inputs'] / 'manifest.json').read_bytes())
    for n in sorted(names - {'SOURCE_CHECKSUMS.json'}):
        assert z.read(prefix + n) == (built['tree'] / n).read_bytes(), n
    assert json.loads(z.read(prefix + 'SOURCE_CHECKSUMS.json')) == man['files']


def test_sessions_and_notebooks(built):
    man = built['manifest']
    order = [f'{f}_{dom}_sd' for dom in ('usgs', 'ghcn') for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex')]
    assert list(man['sessions']) == order
    assert man['sessions'] == {s: JOBS[s.split('_')[1]] + (0 if s.startswith('chronos2') else 1) for s in order}
    names = [f'{BS.FIRST + k}_colab_station_same_date_{s}_v01.ipynb' for k, s in enumerate(order)]
    assert sorted(man['notebooks']) == sorted(names) and BS.FIRST == 143
    for name, session in zip(names, order):
        data = built['outputs']['notebooks/' + name]
        assert BS.sha(data) == man['notebooks'][name]
        nb = json.loads(data)
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        text = '\n'.join(code)
        assert code[0].startswith(f'SESSION = {session!r}\n') and 'def release_runtime' in code[0] and nb['metadata']['colab']['name'] == name
        for src in code:
            ast.parse(src.replace('get_ipython()', 'get_ipython_placeholder()'))
        assert "scripts/run_station_same_date_v01.py" in text and "RUN_PREFIX = 'station_same_date_' + SESSION + '_'" in text
        assert 'tpami_domain' not in text and 'run_tpami_main' not in text and man['zip_sha256'] in text and BS.ZIP_NAME in text
        assert 'Same-date session completed' in text and 'TPAMI_PILOT_' in text
        headings = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        runs = man['sessions'][session] - (0 if session.startswith('chronos2') else 1)
        assert f'## 6. 运行全部 {runs} 个作业（每完成一个就回存 Drive）' in headings
        assert len({c['id'] for c in nb['cells']}) == len(nb['cells'])


def test_the_operating_note_and_the_builder_carry_no_listed_phrase(built):
    import importlib.util
    spec = importlib.util.spec_from_file_location('check_registered_words_v02', ROOT / 'release/check_registered_words_v02.py')
    words = importlib.util.module_from_spec(spec); spec.loader.exec_module(words)
    note = built['outputs']['dist/' + BS.INSTRUCTIONS].decode()
    assert words.first_hit(note) is None and all(n in note for n in built['manifest']['notebooks'])
    for name in ('build_station_same_date_colab_v01.py', 'run_station_same_date_v01.py', 'prepare_station_same_date_v01.py'):
        assert words.first_hit((ROOT / 'scripts' / name).read_text()) is None, name


def test_the_extracted_bundle_lists_its_jobs_and_reads_its_inputs(built, tmp_path):
    zipfile.ZipFile(io.BytesIO(built['outputs']['dist/' + BS.ZIP_NAME])).extractall(tmp_path)
    project = tmp_path / B.PREFIX.rstrip('/')
    d = json.loads(R.DESIGN.read_text())
    probe = (
        "import json, sys\n"
        "import run_station_same_date_v01 as M\n"
        "domain = sys.argv[1]\n"
        "jobs = M.job_list('tirex_' + domain + '_sd', inputs_dir=sys.argv[2])\n"
        "meta, contexts = M.load_world('world_01')\n"
        "shapes = [M.load_policy('world_01', meta, 'C_sd')[0].shape]\n"
        "for w in M.new_worlds():\n"
        "    meta, contexts = M.load_world(w)\n"
        "    shapes += [M.load_policy(w, meta, p)[0].shape for p in M.SAME_DATE]\n"
        "print(json.dumps(dict(jobs=len(jobs), arrays=len(shapes), ok=all(tuple(s) == (256, 144) for s in shapes), root=str(M.ROOT))))\n")
    for domain in R.DOMAINS:
        env = dict(os.environ, TPAMI_PILOT_TEST='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(project / 'scripts'))
        out = subprocess.run([sys.executable, '-c', probe, domain, str(project / d['domains'][domain]['inputs'])], cwd=tmp_path, env=env,
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        got = json.loads(out.stdout.strip().splitlines()[-1])
        assert got == dict(jobs=JOBS[domain] + 1, arrays=1 + 3 * (11 if domain == 'usgs' else 8), ok=True, root=str(project))


def test_refusals(tree, monkeypatch):
    if R.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='Freeze the design'):
            BS.build()
    monkeypatch.setattr(R.P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='test mode'):
        BS.build(tree, draft=True)
    monkeypatch.setattr(R.P, 'TEST_MODE', True)
    with pytest.raises(RuntimeError, match='another root'):
        BS.build(ROOT, draft=True)
