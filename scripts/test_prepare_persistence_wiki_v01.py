"""Tests of the input builder of the persistence study (pinned main-grid files; no model).
Run from the project root: python3 -m pytest -q scripts/test_prepare_persistence_wiki_v01.py"""
import json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_persistence_wiki_v01 as G


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp('p') / 'inputs'
    G.main(['--out', str(out)])
    return out


def test_manifest_and_files(built):
    man = json.loads((built / 'manifest.json').read_text())
    assert man['status'] == 'prepared_persistence_inputs_no_model_results' and man['model_predictions_exist'] is False
    assert sorted(man['worlds']) == list(G.WORLDS) and man['steps'] == dict(B=96, P=384)
    for rel, digest in man['files'].items():
        assert G.file_sha(built / rel) == digest


def test_b_is_the_main_grid_and_p_is_background_only(built):
    d, _ = G.read_design()
    src = G.G0.read_sources(d)
    background = np.concatenate([src[w]['frag']['C'][:64] for w in G.WORLDS])
    for world in ('world_01', 'world_09'):
        for pol in G.POLICIES:
            for fn in ('train.npz', 'schedule.json'):
                assert G.file_sha(built / world / 'B' / pol / fn) == src[world]['files'][(pol, fn)][1]
        with np.load(built / world / 'P' / 'background' / 'train.npz') as z:
            assert np.array_equal(z['fragments'], background)
        sched = json.loads((built / world / 'P' / 'background' / 'schedule.json').read_text())
        ids = [b['fragment_ids'] for b in sched['batches']]
        assert len(ids) == 384 and np.bincount(np.concatenate(ids), minlength=1024).tolist() == [3] * 1024
        assert [b['round'] for b in sched['batches']] == [r for r in range(3) for _ in range(128)]
        assert G.exact_hits(background, G.all_targets(src)) == []


def test_schedules_differ_between_worlds_and_follow_the_key(built):
    d, _ = G.read_design()
    a = json.loads((built / 'world_01' / 'P' / 'background' / 'schedule.json').read_text())['batches']
    b = json.loads((built / 'world_02' / 'P' / 'background' / 'schedule.json').read_text())['batches']
    assert [x['fragment_ids'] for x in a] != [x['fragment_ids'] for x in b]
    assert [x['fragment_ids'] for x in a] == [x['fragment_ids'] for x in G.schedule_p(d['master_seed'], 0)]


def test_never_overwrites(built):
    with pytest.raises(SystemExit):
        G.main(['--out', str(built)])


def test_a_planted_target_window_is_refused():
    d, _ = G.read_design()
    src = G.G0.read_sources(d)
    frag = G.background_fragments(src).copy()
    targets = G.all_targets(src)
    frag[5, 20:36] = targets[100]
    with pytest.raises(SystemExit):
        G.check_p('test', frag, G.schedule_p(d['master_seed'], 0), targets)
