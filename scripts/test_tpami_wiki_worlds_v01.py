"""Tests for the TPAMI Wikipedia world construction (run from the project root on the machine that holds the frozen
Block-1 inputs and cache: python3 -m pytest -q scripts/test_tpami_wiki_worlds_v01.py). No network, no model."""
import json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
B1 = ROOT / 'data/controlled/real_exposure_v01'
pytestmark = pytest.mark.skipif(not (B1 / 'manifest.json').exists() or not (ROOT / 'data/raw/real_exposure_v01').exists(),
                                reason='Block-1 inputs or cache not present')


@pytest.fixture(scope='module')
def block1():
    import tpami_wiki_worlds_v01 as WW
    b1 = WW.b1
    d1 = json.loads(b1.DESIGN.read_text())
    log = json.loads((b1.ACQ / 'screening_log.json').read_text())
    passing = [r for r in log if r['passed']][:512]
    return d1, passing, (lambda project, title: b1.load(project, title)[0])


def frozen_design(tmp_path, status='frozen_test'):
    d = json.loads((ROOT / 'protocol/wiki_batch2_design_v01.json').read_text())
    d['status'] = status
    p = tmp_path / 'design.json'; p.write_text(json.dumps(d))
    import hashlib
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_block1_extension_rebuilds_block1_exactly_and_writes_qst(tmp_path, monkeypatch):
    import prepare_wiki_block1_extension_v01 as X
    import tpami_policies_v01 as P
    design, digest = frozen_design(tmp_path)
    monkeypatch.setattr(X, 'DESIGN', design)
    monkeypatch.setattr(X, 'OUT', tmp_path / 'ext')
    X.main(['--expected-design-sha256', digest])
    man = json.loads((tmp_path / 'ext/manifest.json').read_text())
    assert man['status'] == 'prepared_block1_extension_inputs_no_model_results' and len(man['worlds']) == 8
    for w in range(8):
        wd = tmp_path / 'ext' / f'world_{w + 1:02d}'
        meta = json.loads((wd / 'world_metadata.json').read_text())
        assert meta['t_strata'] == list(P.t_strata(w)) and sorted(meta['policy_inputs']) == sorted(P.POLICIES)
        with np.load(wd / 'assignments_tpami.npz') as z:
            masks = {k: z[k] for k in z.files}
        with np.load(B1 / f'world_{w + 1:02d}' / 'C/train.npz') as z:
            control = z['fragments']
        for pol in ('Q', 'S', 'T'):
            with np.load(wd / pol / 'train.npz') as z:
                frag = z['fragments']
            diff = np.flatnonzero((frag != control).any(axis=1))
            assert set(diff) <= set(192 + np.flatnonzero(masks[pol])) and len(diff) == int(masks[pol].sum())
            sched = json.loads((wd / pol / 'schedule.json').read_text())
            assert sched['policy'] == pol and sched['world'] == w + 1 and sched['probe_slot_exposed'] == masks[pol].tolist()
        for pol in ('C', 'Z', 'Z_complement', 'R', 'L'):
            rec = meta['policy_inputs'][pol]['train.npz']
            assert rec['path'] == f'data/controlled/real_exposure_v01/world_{w + 1:02d}/{pol}/train.npz'
    with pytest.raises(RuntimeError):  # never overwrite
        X.main(['--expected-design-sha256', digest])


def test_extension_refuses_unfrozen_design(tmp_path, monkeypatch):
    import prepare_wiki_block1_extension_v01 as X
    design, digest = frozen_design(tmp_path, status='draft_not_frozen')
    monkeypatch.setattr(X, 'DESIGN', design); monkeypatch.setattr(X, 'OUT', tmp_path / 'ext')
    with pytest.raises(RuntimeError):
        X.main(['--expected-design-sha256', digest])
    assert not (tmp_path / 'ext').exists()


def test_batch2_build_rehearsal_on_block1_pairs(tmp_path, block1):
    """The batch-2 construction run end to end on the Block-1 pairs with the batch-2 seed (rehearsal only)."""
    import prepare_wiki_batch2_v01 as B2
    import tpami_policies_v01 as P
    d1, passing, load = block1
    passing = [dict(r) for r in passing]
    records, cut, ranked = B2.build(2420474105, passing, load, d1['windows'], tmp_path / 'b2')
    assert [r['world'] for r in records] == list(range(9, 17)) and len(cut) == 3
    for w in range(8):
        wd = tmp_path / 'b2' / f'world_{w + 9:02d}'
        meta = json.loads((wd / 'world_metadata.json').read_text())
        expected = set(P.POLICIES) | ({'C_py', 'Z_py', 'Q_py'} if w < 4 else set())
        assert set(meta['policies']) == expected and meta['t_strata'] == list(P.t_strata(w))
        with np.load(wd / 'C/train.npz') as z:
            c = z['fragments']
        if w < 4:
            import tpami_wiki_worlds_v01 as WW
            b1 = WW.b1
            frag = {}
            for pol in ('C_py', 'Z_py', 'Q_py'):
                with np.load(wd / pol / 'train.npz') as z:
                    frag[pol] = z['fragments']
            with np.load(wd / 'assignments.npz') as z:
                masks = {k: z[k] for k in z.files}
            with np.load(wd / 'evaluation.npz') as z:
                probe_true = np.concatenate([z['pre_context'], z['pre_target']], axis=1)
            assert np.array_equal(frag['C_py'][:192], c[:192])
            for i, rp in enumerate(meta['reserve_pages']):   # value check of every previous-year probe fragment
                x = load(rp['language'] + '.wikipedia', rp['title'])
                expected_row = b1.window(x, ['2024-12-24', '2025-04-30'], ['2025-05-01', '2025-05-16']).astype(np.float32)
                assert np.array_equal(frag['C_py'][192 + i], expected_row)
            for pol, main in (('Z_py', 'Z'), ('Q_py', 'Q')):
                exposed = np.flatnonzero(masks[main])
                assert np.array_equal(frag[pol][192 + exposed], probe_true[exposed])
                changed = np.flatnonzero((frag[pol] != frag['C_py']).any(axis=1))
                assert set(changed) == set(192 + exposed)
            assert meta['bridge']['policies'] == {'C_py': 'C', 'Z_py': 'Z', 'Q_py': 'Q'}
        assert meta['policies']['T']['exposed'] == 2 and meta['policies']['S']['exposed'] == 4 and meta['policies']['Q']['exposed'] == 16


def test_batch2_build_refuses_block1_pages(tmp_path, block1):
    import prepare_wiki_batch2_v01 as B2
    d1, passing, load = block1
    with pytest.raises(RuntimeError):
        B2.build(2420474105, [dict(r) for r in passing], load, d1['windows'], tmp_path / 'b2', B2.block1_exclusion(json.loads((ROOT / 'protocol/wiki_batch2_design_v01.json').read_text())))
    assert not (tmp_path / 'b2').exists()
