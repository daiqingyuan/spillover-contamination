"""Tests of scripts/make_prevalence_projection_scenarios_v01.py on fictitious results: one scenario per policy and batch, the
signed 95% interval per stratum, an undefined ratio without coefficient, wrong status or bins refused."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_prevalence_projection_scenarios_v01 as M  # noqa: E402


def cell(lo, hi, point=0.1):
    return dict(lambda_sib=dict(point=point, interval=[lo, hi], draws_dropped=0))


def result(status, bins=M.BINS):
    return dict(status=status, family=None, bins={M.METRIC: {
        'Z': {'all': dict(bins={b: cell(-0.1 * k, 0.2 * k) for k, b in enumerate(bins)})},
        'T': {'all': dict(bins={bins[0]: cell(0.0, 0.1), bins[1]: dict(lambda_sib=dict(point=None, interval=None)),
                                bins[2]: cell(0.3, 0.5)})}}, 'mae': {}})


def write(root, rel, r):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r), encoding='utf-8')


SOURCES = (('wikipedia', 'w/{family}/RESULT.json', 'ok_w'), ('usgs', 'u/{family}/RESULT.json', 'ok_u'))


def test_scenarios(tmp_path):
    for fam in ('a', 'b'):
        write(tmp_path, f'w/{fam}/RESULT.json', result('ok_w'))
        write(tmp_path, f'u/{fam}/RESULT.json', result('ok_u'))
    sc, files = M.scenarios(tmp_path, SOURCES, ('a', 'b'))
    assert len(sc) == 8 and len(files) == 4
    z = sc[0]
    assert (z['domain'], z['family'], z['policy'], z['batch']) == ('wikipedia', 'a', 'Z', 'all')
    assert z['lambda_sib'] == {'0': [0.0, 0.0], '1': [-0.1, 0.2], '2': [-0.2, 0.4]}
    assert sc[1]['lambda_sib'] == {'0': [0.0, 0.1], '1': None, '2': [0.3, 0.5]}


def test_refusals(tmp_path):
    write(tmp_path, 'w/a/RESULT.json', result('other'))
    with pytest.raises(M.ScenarioError, match='status'):
        M.scenarios(tmp_path, SOURCES[:1], ('a',))
    write(tmp_path, 'w/a/RESULT.json', result('ok_w', bins=('x', 'y', 'z')))
    with pytest.raises(M.ScenarioError, match='bins'):
        M.scenarios(tmp_path, SOURCES[:1], ('a',))
