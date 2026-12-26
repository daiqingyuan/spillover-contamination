"""Tests of scripts/prepare_intensity_wiki_v01.py: the builder is run once on the pinned main-grid files and its output is
checked without using the builder's own check function."""
import json, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_intensity_wiki_v01 as P

ROOT = P.ROOT
WORLDS = P.WORLDS


def base_dir(world):
    return ROOT / ('data/controlled/real_exposure_v01' if int(world[-2:]) <= 8 else 'data/controlled/wiki_batch2_v01') / world


def load(directory):
    with np.load(directory / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments']
    sched = json.loads((directory / 'schedule.json').read_text())
    return frag, sched


def presented(directory):
    """Per step the array that is presented (8 x 144), and the round of the step."""
    frag, sched = load(directory)
    return [frag[b['fragment_ids']] for b in sched['batches']], [b['round'] for b in sched['batches']], frag, sched


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp('intensity') / 'inputs'
    P.main(['--out', str(out)])
    return out


def test_design_matches_builder():
    d, _ = P.read_design()
    assert d['status'] in ('draft_not_frozen',) or d['status'].startswith('frozen')
    assert d['master_seed'] == 1022794289
    assert {c['input_set'] for c in d['conditions'].values()} == set(P.SETS)
    assert sum(len(c['trained']) for c in d['conditions'].values()) == 19
    for name, c in d['conditions'].items():
        assert set(c['trained']) <= set(P.SETS[c['input_set']]), name
        assert c['control'].split('/')[1] == 'C'


def test_exact_hits():
    rng = np.random.default_rng(0)
    frag = rng.normal(size=(5, 144)).astype(np.float32)
    targets = np.stack([frag[3, 128:144], frag[1, 7:23], rng.normal(size=16).astype(np.float32)])
    assert sorted(P.exact_hits(frag, targets)) == [(1, 7, 1), (3, 128, 0)]


def test_refuses_to_overwrite(built):
    with pytest.raises(SystemExit):
        P.main(['--out', str(built)])


def test_manifest_lists_every_file(built):
    man = json.loads((built / 'manifest.json').read_text())
    on_disk = {str(p.relative_to(built)): P.file_sha(p) for p in built.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    assert man['files'] == on_disk and man['model_predictions_exist'] is False
    assert len(on_disk) == 16 * (2 * 13 + 1)  # 13 policy folders per world (3 + 2 + 3 + 3 + 2), two files each, and inputs.json
    assert man['source_manifests'] == {'block1': '543e7286203f2b9e4a1049cc42086c9a33d044950b383e2aedfc0130df575fc3',
                                       'batch2': '88925498748c73b9e734ef04bd6dd836285fb2f8c17796af42312fa12d0c1ebd'}


@pytest.mark.parametrize('world', WORLDS)
def test_baseline_is_a_copy(built, world):
    for pol in P.POLICIES:
        for fn in ('train.npz', 'schedule.json'):
            assert (built / world / 'B' / pol / fn).read_bytes() == (base_dir(world) / pol / fn).read_bytes()
    assert not (built / world / 'A1' / 'C').exists() and not (built / world / 'D1' / 'C').exists()


@pytest.mark.parametrize('world', WORLDS)
def test_once_presents_the_policy_in_round_1_and_the_control_otherwise(built, world):
    for name, ref in (('A1', 'B'), ('D1', 'D')):
        control, rounds, _, _ = presented(built / world / ref / 'C')
        for pol in ('Z', 'Z_complement'):
            full, _, _, _ = presented(built / world / ref / pol)
            got, got_rounds, frag, sched = presented(built / world / name / pol)
            assert got_rounds == rounds and len(got) == P.STEPS[name]
            differs = 0
            for step, r in enumerate(rounds):
                want = full[step] if r == 1 else control[step]
                assert np.array_equal(got[step], want), (name, pol, step)
                differs += int(not np.array_equal(full[step], control[step]))
            assert differs > 0  # the policy and its control are different trainings
            exposed = np.flatnonzero(np.array(sched['probe_slot_exposed']))
            count = np.bincount(np.concatenate([b['fragment_ids'] for b in sched['batches']]), minlength=len(frag))
            assert len(exposed) == 32 and (count[192 + exposed] == 1).all()


@pytest.mark.parametrize('world', WORLDS)
def test_nine_presentations(built, world):
    for pol in P.POLICIES:
        frag, sched = load(built / world / 'A9' / pol)
        base, _ = load(base_dir(world) / pol)
        assert np.array_equal(frag, base) and len(sched['batches']) == 144
        count = np.bincount(np.concatenate([b['fragment_ids'] for b in sched['batches']]), minlength=256)
        assert (count[:192] == 3).all() and (count[192:] == 9).all()
        for r in range(3):
            for j in range(3):
                ids = [i for b in sched['batches'] if b['round'] == r and b['sub_round'] == j for i in b['fragment_ids']]
                assert len(ids) == len(set(ids)) == 128 and set(range(192, 256)) <= set(ids)
        assert all(len(set(b['fragment_ids'])) == 8 for b in sched['batches'])
    assert load(built / world / 'A9' / 'C')[1]['batches'] == load(built / world / 'A9' / 'Z')[1]['batches']


@pytest.mark.parametrize('world', WORLDS)
def test_dilution(built, world):
    index = WORLDS.index(world)
    sources = [WORLDS[(index + k) % 16] for k in range(1, 13)]
    info = json.loads((built / world / 'inputs.json').read_text())
    assert info['dilution_sources'] == sources and world not in sources
    extra = np.concatenate([load(base_dir(w) / 'C')[0][:64] for w in sources])
    for pol in P.POLICIES:
        frag, sched = load(built / world / 'D' / pol)
        base, _ = load(base_dir(world) / pol)
        assert frag.shape == (1024, 144) and np.array_equal(frag[:256], base) and np.array_equal(frag[256:], extra)
        assert len(sched['batches']) == 384 and sched['fragment_kinds'][256:] == ['extra_background'] * 768
        for r in range(3):
            ids = [i for b in sched['batches'] if b['round'] == r for i in b['fragment_ids']]
            assert sorted(ids) == list(range(1024))
        assert info['input_sets']['D'][pol]['probe_slot_share'] == 0.0625
    assert load(built / world / 'D' / 'C')[1]['batches'] == load(built / world / 'D' / 'Z_complement')[1]['batches']


def test_no_target_in_the_dilution_material(built):
    for world in WORLDS[::5]:
        frag, _ = load(built / world / 'D' / 'C')
        with np.load(base_dir(world) / 'evaluation.npz') as z:
            targets = np.concatenate([z['pre_target'], z['post_near_target'], z['post_far_target']])
        keys = {t.tobytes() for t in targets}
        assert not any(frag[f, s:s + 16].tobytes() in keys for f in range(len(frag)) for s in range(0, 129))


def test_schedules_are_reproducible():
    d, _ = P.read_design()
    assert P.schedule_a9(d['master_seed'], 3) == P.schedule_a9(d['master_seed'], 3)
    assert P.schedule_d(d['master_seed'], 3) == P.schedule_d(d['master_seed'], 3)
    assert P.schedule_d(d['master_seed'], 3) != P.schedule_d(d['master_seed'], 4)
