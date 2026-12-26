"""Tests of scripts/llm_module_formal_inputs_v01.py: the formal designs, the calls of the frozen pilot scripts, the pins.
The worlds are built from a synthetic acquisition with the token stand-ins of the world-builder tests; no page is requested."""
import hashlib, json

import numpy as np
import pytest

import acquire_llm_module_pilot_v01 as A
import llm_module_formal_inputs_v01 as F
import prepare_llm_module_worlds_v01 as W
from test_prepare_llm_module_worlds_v01 import TOKS, acquisition, similarity_file

ROOT = F.ROOT
load = lambda rel: json.loads((ROOT / rel).read_text())


def test_formal_designs_keep_the_rules_of_the_pilot():
    a, w = load('protocol/llm_module_formal_acquisition_design_v01.json'), load('protocol/llm_module_formal_worlds_design_v01.json')
    pa, pw = load('protocol/llm_module_pilot_acquisition_design_v01.json'), load('protocol/llm_module_pilot_worlds_design_v01.json')
    seed = int(hashlib.sha256(a['master_seed_string'].encode()).hexdigest()[:8], 16)
    assert a['master_seed'] == w['master_seed'] == seed == 719953049 != pa['master_seed'] and w['master_seed_string'] == a['master_seed_string']
    assert a['window'] == ['2026-01-01T00:00:00Z', '2026-11-10T11:09:00Z'] and a['stop'] == dict(pa['stop'], pairs=1024, background_per_language=1536)
    changed = {'design_id', 'status', 'created_date_perth', 'purpose', 'decision', 'pilot_design', 'master_seed_string', 'master_seed', 'window', 'stop', 'outputs', 'freeze', 'frozen_utc', 'text'}
    assert all(a[k] == pa[k] for k in set(pa) - changed) and {k: v for k, v in a['text'].items() if k != 'formal_note'} == pa['text'] and a['outputs']['files'] == pa['outputs']['files']
    changed = {'design_id', 'status', 'created_date_perth', 'purpose', 'pilot_design', 'master_seed_string', 'master_seed', 'acquisition', 'worlds_from_pairs', 'similarity', 'worlds',
               'outputs', 'freeze', 'frozen_utc', 'dry_run'}
    assert all(w[k] == pw[k] for k in set(pw) - changed) and {k: v for k, v in w['similarity'].items() if k != 'fixed_bins'} == pw['similarity']
    assert {k: v for k, v in w['worlds'].items() if k not in ('count', 'keys')} == {k: v for k, v in pw['worlds'].items() if k not in ('count', 'keys')}
    assert w['similarity']['fixed_bins']['edges'] == [0.5, 0.6, 0.7, 0.8] and w['families'] == pw['families'] == a['families'] and w['acquisition']['design'].endswith('formal_acquisition_design_v01.json')
    population = load('evidence/llm_module_v01/feasibility_count_v01.json')['population']
    assert a['window'] == [population['start'], population['end']]
    pilot_sim = load('data/llm_module_v01/pilot/similarity_v01.json') if (ROOT / 'data/llm_module_v01/pilot/similarity_v01.json').is_file() else None
    if pilot_sim is not None:                                # the basis of the fixed bins
        cover = [p['target_coverage'] for p in pilot_sim['pairs']]
        assert np.histogram(cover, bins=[0, 0.5, 0.6, 0.7, 0.8, 1.01])[0].tolist() == [110, 122, 135, 84, 61]
    for d in (a, w):
        base = d['base']
        assert all(F.file_sha(ROOT / base[k]) == base[k + '_sha256'] for k in base if k + '_sha256' in base)


def test_acquire_runs_the_frozen_script_with_the_formal_design(monkeypatch, tmp_path):
    monkeypatch.setattr(F, 'ACQ_DESIGN_SHA', None)
    seen, before = {}, (A.DESIGN, A.DESIGN_SHA, A.OUT, A.RAW, A.main)
    monkeypatch.setattr(A, 'main', lambda argv: seen.update(argv=argv, design=A.DESIGN, sha=A.DESIGN_SHA, out=A.OUT, raw=A.RAW, window=A.design()['window'], stop=A.design()['stop']))
    F.acquire(['--state', '/x', '--test'])
    assert seen['argv'] == ['--state', '/x', '--test'] and seen['design'] == F.ACQ_DESIGN and seen['sha'] is None and seen['out'] == F.FORMAL / 'acquisition' and seen['raw'] == F.FORMAL / 'raw'
    assert seen['window'][0] == '2026-01-01T00:00:00Z' and seen['stop']['pairs'] == 1024 and (A.DESIGN, A.DESIGN_SHA, A.OUT, A.RAW) == before[:4]
    with pytest.raises(RuntimeError, match='is not frozen'):
        F.acquire(['--state', '/x'])
    monkeypatch.setattr(F, 'ACQ_DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='differs from the frozen design'):
        F.acquire(['--state', '/x', '--test'])
    monkeypatch.setattr(F, 'ACQ_DESIGN_SHA', None)

    def boom(argv):
        raise ValueError('inside the frozen script')
    monkeypatch.setattr(A, 'main', boom)
    with pytest.raises(ValueError):
        F.acquire(['--test'])
    assert (A.DESIGN, A.DESIGN_SHA, A.OUT, A.RAW) == before[:4]                    # put back after an error as well
    d = json.loads(F.ACQ_DESIGN.read_text())
    d['base']['acquisition_script_sha256'] = '1' * 64
    (tmp_path / 'd.json').write_text(json.dumps(d))
    monkeypatch.setattr(F, 'ACQ_DESIGN', tmp_path / 'd.json')
    with pytest.raises(RuntimeError, match='is not the file pinned'):
        F.acquire(['--test'])


def test_log_requests_of_the_formal_window():
    d = load('protocol/llm_module_formal_acquisition_design_v01.json')
    slices = A.log_slices(d)
    de = {k: v for k, v in slices.items() if v['wiki'] == 'de'}
    en = {k: v for k, v in slices.items() if v['wiki'] == 'en'}
    assert sorted(de) == [f'de_2026{m:02d}' for m in range(1, 12)] and de['de_202601']['start'] == d['window'][0] and de['de_202611'] == dict(wiki='de', start='2026-11-01T00:00:00Z', end=d['window'][1], chain=True)
    assert de['de_202602'] == dict(wiki='de', start='2026-02-01T00:00:00Z', end='2026-02-28T23:59:59Z', chain=True)
    assert 300 <= len(en) <= 314 and all(d['window'][0] <= v['start'] <= d['window'][1] and v['end'] == d['window'][1] and not v['chain'] for v in en.values())


@pytest.fixture(scope='module')
def formal(tmp_path_factory):
    """A synthetic acquisition made 'with the frozen formal designs', its pin, the similarity file, the worlds and their pin."""
    tmp = tmp_path_factory.mktemp('llm_formal_inputs')
    a = json.loads(F.ACQ_DESIGN.read_text())
    (tmp / 'acq_design.json').write_text(json.dumps(dict(a, status='frozen')))
    acq_sha = F.file_sha(tmp / 'acq_design.json')
    w = json.loads(F.WORLDS_DESIGN.read_text())
    w['acquisition']['design_sha256'] = acq_sha
    (tmp / 'worlds_design.json').write_text(json.dumps(dict(w, status='frozen')))
    saved = {k: getattr(F, k) for k in ('ACQ_DESIGN', 'WORLDS_DESIGN', 'ACQ_DESIGN_SHA', 'WORLDS_DESIGN_SHA', 'FORMAL', 'ACQ_PIN', 'WORLDS_PIN')}
    F.ACQ_DESIGN, F.WORLDS_DESIGN, F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA = tmp / 'acq_design.json', tmp / 'worlds_design.json', acq_sha, F.file_sha(tmp / 'worlds_design.json')
    F.FORMAL, F.ACQ_PIN, F.WORLDS_PIN = tmp / 'formal', tmp / 'acq_pin.json', tmp / 'worlds_pin.json'
    folder = acquisition(F.FORMAL / 'acquisition', n_pairs=1100, n_background=1600)
    (folder / 'report.json').write_text(json.dumps(dict(design_frozen=True, test=False, master_seed=a['master_seed'], design_sha256=acq_sha)))
    (folder / 'manifest.json').write_text(json.dumps(dict(design_sha256=acq_sha, files={n: dict(sha256=W.file_sha(folder / n)) for n in W.INPUT_FILES})))
    try:
        pin = F.pin_acquisition()
        sim = similarity_file(folder)
        sim.rename(F.FORMAL / 'similarity_v01.json')
        man = F.build_worlds(folder, F.FORMAL / 'similarity_v01.json', F.FORMAL / 'worlds', TOKS, dict(test='environment'))
        yield dict(tmp=tmp, folder=folder, pin=pin, manifest=man, seed=a['master_seed'])
    finally:
        for k, v in saved.items():
            setattr(F, k, v)


def test_sixteen_formal_worlds_from_the_frozen_builder(formal):
    man, tmp = formal['manifest'], formal['tmp']
    out = tmp / 'formal/worlds'
    keys = [f'world_{k:02d}' for k in range(1, 17)]
    assert man['worlds'] == 16 and man['world_keys'] == keys and man['mode'] == 'formal' and man['status'] == 'built' and man['design_frozen'] is True and man['master_seed'] == formal['seed']
    assert man['acquisition']['pairs_used'] == 1024 and man['acquisition']['accepted_pairs'] == 1100 and len(man['similarity']['pairs']) == 512
    assert man['acquisition']['manifest_sha256'] == formal['pin']['manifest_sha256'] and formal['pin']['worlds'] == 16 and formal['pin']['accepted_pairs'] == 1100
    assert json.loads((out / 'manifest.json').read_text()) == json.loads(json.dumps(man)) and sorted(p.name for p in out.iterdir()) == ['manifest.json'] + keys
    assert sorted(man['files']) == sorted(f'{k}/{n}' for k in keys for n in ('arrays.npz', 'texts.json', 'world_metadata.json'))
    assert all(W.file_sha(out / rel) == digest for rel, digest in man['files'].items()) and man['built_by']['sha256'] == F.file_sha(F.__file__)
    with F.patched(W, DESIGN=F.WORLDS_DESIGN, DESIGN_SHA=None, MAX_WORLDS=16, MIN_WORLDS=8):       # the frozen builder itself with the limits of the formal run
        ref = W.build(formal['folder'], tmp / 'formal/similarity_v01.json', tmp / 'ref', TOKS, {}, test=True)
    assert ref['world_keys'] == [f'pilot_{k:02d}' for k in range(1, 17)] and ref['similarity']['strata_cut'] == man['similarity']['strata_cut']
    pages = set()
    for k in range(1, 17):
        a, b = out / f'world_{k:02d}', tmp / 'ref' / f'pilot_{k:02d}'
        assert (a / 'arrays.npz').read_bytes() == (b / 'arrays.npz').read_bytes() and (a / 'texts.json').read_bytes() == (b / 'texts.json').read_bytes()
        ma, mb = json.loads((a / 'world_metadata.json').read_text()), json.loads((b / 'world_metadata.json').read_text())
        assert ma['world_key'] == f'world_{k:02d}' and mb['world_key'] == f'pilot_{k:02d}' and {x: v for x, v in ma.items() if x != 'world_key'} == {x: v for x, v in mb.items() if x != 'world_key'}
        assert ma['local_index'] == k - 1 and len(ma['units']) == 64 and len(ma['reserve']) == 64 and len(ma['background']) == 192
        new = {(r['lang'], r['pageid']) for r in ma['units'] + ma['reserve'] + ma['background']}
        assert len(new) == 320 and pages.isdisjoint(new)
        pages |= new
    with np.load(out / 'world_16/arrays.npz') as z:
        assert all(f'mask_{p}' in z.files for p in ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')) and z['schedule'].shape == (96, 8)
        assert [int(z[f'mask_{p}'].sum()) for p in ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')] == [0, 32, 32, 32, 16, 8, 4, 2]


def test_limits_of_the_number_of_worlds(formal):
    acq = lambda n: dict(pairs=[0] * n, background=dict(en=[0] * 1600, de=[0] * 1600))
    assert W.world_count(acq(1100)) == 8                     # the limit of the pilot when the frozen builder is called directly
    with F.patched(W, MAX_WORLDS=F.MAX_WORLDS, MIN_WORLDS=F.MIN_WORLDS):
        assert [W.world_count(acq(n)) for n in (1100, 1024, 1023, 600, 512)] == [16, 16, 15, 9, 8]
        with pytest.raises(RuntimeError, match='fewer than 8 worlds'):
            W.world_count(acq(511))
    assert (W.MAX_WORLDS, W.MIN_WORLDS) == (8, 4)


def test_pins_and_refusals(formal, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='The acquisition pin exists'):
        F.pin_acquisition()
    pin = F.pin_worlds()
    assert pin['worlds'] == 16 and pin['worlds_manifest_sha256'] == F.file_sha(F.FORMAL / 'worlds/manifest.json') and pin['acquisition_manifest_sha256'] == formal['pin']['manifest_sha256']
    assert json.loads(F.WORLDS_PIN.read_text()) == pin and pin['world_keys'][-1] == 'world_16'
    with pytest.raises(RuntimeError, match='The worlds pin exists'):
        F.pin_worlds()
    with pytest.raises(RuntimeError, match='output folder is not empty'):
        F.build_worlds(formal['folder'], F.FORMAL / 'similarity_v01.json', F.FORMAL / 'worlds', TOKS, {})
    other = dict(json.loads(F.ACQ_PIN.read_text()), acquisition_design_sha256='2' * 64)
    (tmp_path / 'pin.json').write_text(json.dumps(other))
    monkeypatch.setattr(F, 'ACQ_PIN', tmp_path / 'pin.json')
    with pytest.raises(RuntimeError, match='belongs to other designs'):
        F.build_worlds(formal['folder'], F.FORMAL / 'similarity_v01.json', tmp_path / 'w', TOKS, {})
    monkeypatch.setattr(F, 'WORLDS_DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='is not frozen'):
        F.build_worlds(formal['folder'], F.FORMAL / 'similarity_v01.json', tmp_path / 'w2', TOKS, {})
    with pytest.raises(RuntimeError, match='Usage'):
        F.main(['other'])
