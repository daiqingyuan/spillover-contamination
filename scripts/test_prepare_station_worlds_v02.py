"""Tests of the world builder of the second attempt (prepare_station_worlds_v02) on synthetic stations, offline.
The fixtures are those of the frozen builder's tests."""
import inspect, json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import tpami_policies_v01 as TP
import prepare_station_worlds_v01 as P
import prepare_station_worlds_v02 as V
from test_prepare_station_worlds_v01 import synthetic, DESIGN


def planted(monkeypatch, plant):
    """V.construct followed by plant(built): the worlds as constructed, with a change planted before the checks."""
    real = V.construct

    def construct(*args, **kwargs):
        built = real(*args, **kwargs)
        plant(built)
        return built
    monkeypatch.setattr(V, 'construct', construct)


def duplicate(built, series, w, pair=0):
    """An exact copy of the early-history label of a unit in its own post_near target (the frozen test's leak)."""
    W = built['windows']
    p = built['worlds'][w][pair]
    unit = p['pair'][0]
    early = C.values_in(series[unit], *W['train_early_history_eval']['label'])
    for d, v in zip(C.dates(*W['post_near_target']), early):
        p['series'][unit][d] = v
    return unit


def test_construct_is_the_frozen_function_without_the_mode_line(tmp_path):
    a, b = inspect.getsource(P.construct), inspect.getsource(V.construct)
    a = a.replace("def construct(design, mode, acq_dir, client, domain='usgs'):", "def construct(design, shift, acq_dir, client, domain='usgs'):")
    a = a.replace("    shift = C.REHEARSAL_SHIFT_DAYS if mode == 'rehearsal' else 0\n", '')
    assert a == b
    acq, client, _ = synthetic(tmp_path)
    old, new = P.construct(DESIGN, 'formal', acq, client), V.construct(DESIGN, 0, acq, client)
    for k in ('W', 'history', 'cuts', 'main', 'bridge', 'windows', 'master', 'domain'):
        assert old[k] == new[k], k
    assert [[p['pair'] for p in w] for w in old['worlds']] == [[p['pair'] for p in w] for w in new['worlds']]


def test_without_a_hit_every_world_is_the_frozen_world(tmp_path):
    acq, client, _ = synthetic(tmp_path)
    built, kept, excluded = V.build(DESIGN, 0, acq, client, 'usgs')
    assert excluded == {} and sorted(kept) == list(range(built['W'])) and built['W'] == 9
    frozen = P.construct(DESIGN, 'formal', acq, client)
    for w in (0, 4, 8):
        assert kept[w] == P.world_blobs(frozen, w)
    found = V.leak_findings(built, 3)
    assert found['policies'] == {} and found['unexpected'] == 0 and not found['incomplete_exposure']


def test_a_duplicate_leaves_out_that_world_only(tmp_path, monkeypatch):
    acq, client, series = synthetic(tmp_path)
    frozen = P.construct(DESIGN, 'formal', acq, client)
    units = {}
    planted(monkeypatch, lambda built: units.update(u=duplicate(built, series, 5)))
    built, kept, excluded = V.build(DESIGN, 0, acq, client, 'usgs')
    assert sorted(excluded) == [5] and sorted(kept) == [0, 1, 2, 3, 4, 6, 7, 8]
    for w in kept:                                           # the other worlds are the files of the frozen functions
        assert kept[w] == P.world_blobs(frozen, w)
    found = excluded[5]
    assert found['world'] == 6 and found['world_key'] == 'world_06' and not found['incomplete_exposure']
    assert list(found['policies']) == list(TP.POLICIES)      # the control fragments are shared by every policy
    W = built['windows']
    for pol, f in found['policies'].items():
        assert f['unexpected_pre_hits'] == [] and f['planned_exposures_not_found'] == []
        (h,) = f['unexpected_post_hits']
        assert h['fragment_block'] == 'early_history_eval' and h['target_period'] == 'post_near'
        assert h['fragment_station'] == h['target_station'] == units['u'] and h['target_unit'] == h['fragment_slot'] == 0
        assert h['fragment_dates'] == list(W['train_early_history_eval']['label']) and h['target_dates'] == list(W['post_near_target'])
        assert h['distinct_values'] >= 4
    man = V.write(tmp_path / 'out', built, kept, excluded, P.ADAPTERS['usgs'].design_path, 'replay', 0)
    assert man['worlds'] == 8 and man['worlds_constructed'] == 9 and 'world_06' not in man['world_keys']
    assert man['world_keys'] == [f'world_{i:02d}' for i in (1, 2, 3, 4, 5, 7, 8, 9)] and man['bridge_worlds'] == [0, 1, 2, 3]
    assert not (tmp_path / 'out' / 'world_06').exists() and (tmp_path / 'out' / 'world_07' / 'world_metadata.json').is_file()
    meta = json.loads((tmp_path / 'out' / 'world_07' / 'world_metadata.json').read_text())
    assert meta['local_index'] == 6 and meta['t_strata'] == list(TP.t_strata(6))      # the number is the original one
    assert all(k.split('/')[0] in man['world_keys'] for k in man['files']) and man['excluded_worlds'] == [found]
    assert len(found['pairs']) == 32 and set(found['pairs'][0]) == {'order', 'pair', 'stratum', 'similarity', 'distance_km'}
    with pytest.raises(RuntimeError, match='Output exists'):
        V.write(tmp_path / 'out', built, kept, excluded, P.ADAPTERS['usgs'].design_path, 'replay', 0)


def test_a_duplicate_in_a_bridge_world_takes_it_out_of_the_bridge_list(tmp_path, monkeypatch):
    acq, client, series = synthetic(tmp_path)
    planted(monkeypatch, lambda built: duplicate(built, series, 1))
    built, kept, excluded = V.build(DESIGN, 0, acq, client, 'usgs')
    assert sorted(excluded) == [1]
    assert list(excluded[1]['policies']) == list(TP.POLICIES) + ['C_sd', 'Z_sd', 'Q_sd']
    man = V.manifest(built, kept, excluded, {}, P.ADAPTERS['usgs'].design_path, 'replay', 0)
    assert man['bridge_worlds'] == [0, 2, 3]


def test_fewer_than_eight_remaining_worlds_stop_the_domain(tmp_path, monkeypatch):
    acq, client, series = synthetic(tmp_path)

    def plant(built):
        duplicate(built, series, 2); duplicate(built, series, 7)
    planted(monkeypatch, plant)
    with pytest.raises(RuntimeError, match='Fewer than 8 worlds remain'):
        V.build(DESIGN, 0, acq, client, 'usgs')


def test_an_incomplete_planned_exposure_stops_the_domain(tmp_path, monkeypatch):
    acq, client, _ = synthetic(tmp_path)
    monkeypatch.setattr(P.WW, 'policy_fragments', lambda base, probe_true, mask: base)      # no exposure is written
    with pytest.raises(RuntimeError, match='planned exposure is not complete'):
        V.build(DESIGN, 0, acq, client, 'usgs')


def test_another_failure_of_a_world_is_not_turned_into_an_exclusion(tmp_path, monkeypatch):
    acq, client, _ = synthetic(tmp_path)

    def plant(built):                                        # a constant pre context: the fixed scale is zero
        p = built['worlds'][4][0]
        for d in C.dates(*built['windows']['pre_context']):
            p['series'][p['pair'][0]][d] = 5.0
    planted(monkeypatch, plant)
    with pytest.raises(RuntimeError, match='Invalid fixed scale'):
        V.build(DESIGN, 0, acq, client, 'usgs')


def test_the_command_line_refuses_the_formal_mode_and_the_data_folder(tmp_path):
    acq, _, _ = synthetic(tmp_path)
    base = ['--domain', 'usgs', '--acq', str(acq)]
    with pytest.raises(RuntimeError, match='takes the acquisition, the shift and the output from the rules'):
        V.main(['--domain', 'usgs', '--mode', 'formal', '--shift', '0'])
    with pytest.raises(RuntimeError, match='not frozen|is missing'):          # no start record of the second attempt
        V.main(['--domain', 'usgs', '--mode', 'formal'])
    with pytest.raises(RuntimeError, match='rehearsal shift'):
        V.main(base + ['--mode', 'rehearsal', '--shift', '0', '--out', str(tmp_path / 'o2')])
    with pytest.raises(RuntimeError, match='outside the data folder'):
        V.main(base + ['--mode', 'replay', '--shift', '0', '--out', str(V.ROOT / 'data' / 'domains_v02' / 'x')])


def test_a_request_outside_the_cache_stops_the_build(tmp_path):
    (tmp_path / 'raw').mkdir()
    client = V.cache_client(tmp_path / 'raw')
    with pytest.raises(V.NetworkBlocked):
        client.get('https://example.invalid/not-cached')
    assert sorted(p.name for p in (tmp_path / 'raw').iterdir()) == []
