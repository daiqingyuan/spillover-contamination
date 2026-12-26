# E4 copy of scripts/test_compare_llm_module_formal_predictions_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_compare_llm_module_formal_predictions_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/compare_llm_module_strength_predictions_v01.py: synthetic measured and predicted losses through the frozen
criteria functions, the references, the archive, and the binding of emulation and training sessions of the CPU test mode."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import compare_llm_module_strength_predictions_v01 as C
import test_analyze_llm_module_strength_v01 as T
from test_verify_llm_module_strength_session_v01 import FAMILY, check, env, produce          # noqa: F401

A, K, R, X, Y = C.A, C.K, C.R, C.X, C.Y
FAM = ['a', 'b', 'c']
LAM = ((0.02, 0.04, 0.06, 0.12), (0.03, 0.05, 0.09, 0.14), (0.01, 0.03, 0.05, 0.10))


def measured():
    return {f: T.synthetic(seed=10 + i, lam=l) for i, (f, l) in enumerate(zip(FAM, LAM))}


def perturbed(inputs, scale=2e-4, seed=99):
    out = {}
    for f, (keys, masks, losses, cov, strata) in inputs.items():
        rng = np.random.default_rng(seed)
        out[f] = (keys, masks, {w: {m: {k: v + rng.normal(0, scale, 64) for k, v in L.items()} for m, L in losses[w].items()} for w in keys}, cov, strata)
    return out


REFS = C.references(FAM, {f: [0.02, 0.04, 0.05, 0.12] for f in FAM}, [0.44, 0.56, 0.66, 0.81], [0.45, 0.55, 0.65, 0.80])


def test_references():
    assert REFS['R1']['b'] == [0.02, 0.04, 0.05, 0.12] and np.allclose(REFS['R2']['c'], [0.02, 0.04, 0.05, 0.12]) and list(REFS) == ['R1', 'R2', 'R3', 'pilot_stratum_coverage', 'formal_stratum_coverage']
    slope, intercept = np.polyfit([0.44, 0.56, 0.66, 0.81], [0.02, 0.04, 0.05, 0.12], 1)
    assert np.allclose(REFS['R3']['a'], [intercept + slope * c for c in (0.45, 0.55, 0.65, 0.80)]) and set(K.FIXED_REFERENCES) == {'R1', 'R2', 'R3'}
    line = C.references(['a'], dict(a=[0.1, 0.2, 0.3, 0.4]), [1, 2, 3, 4], [1, 2, 3, 4])
    assert np.allclose(line['R3']['a'], [0.1, 0.2, 0.3, 0.4])               # values on a line are returned by their line


def test_a_close_prediction_and_a_wrong_one():
    tr = measured()
    archived = {f: [0.5, 0.5, 0.5, 0.5] for f in FAM}
    res = C.compare_from_inputs(FAM, tr, perturbed(tr), T.MASTER, REFS, archived)
    s = res['statement']
    assert s['statement'] == 'close_agreement' and s['evaluable'] and s['cells_used'] == 12 and s['rho'] > 0.95 and s['within_factor_2'] == s['informative_cells'] == 12
    assert [(c['family'], c['stratum']) for c in res['cells']] == [(f, k) for f in FAM for k in range(4)] and all(c['archived_prediction'] == 0.5 for c in res['cells'])
    assert all(abs(c['measured'] - l) < 0.01 and abs(c['predicted'] - c['measured']) < 0.005 for c, l in zip(res['cells'], [x for lam in LAM for x in lam]))
    assert res['emulated_records_left_out'] == {f: [] for f in FAM} and set(res['references']) == {'R1', 'R2', 'R3'} and res['beyond_references']['differences']['R1']['claim'] is True
    assert res['paired_rho']['median'] > 0.9 and res['family_assignments'] is not None
    wrong = {}
    for f, (keys, masks, losses, cov, strata) in tr.items():                 # predicted spillover in the reverse order of the strata
        rev = T.synthetic(seed=20, lam=tuple(reversed(LAM[FAM.index(f)])))
        wrong[f] = (keys, rev[1], rev[2], cov, strata)
    bad = C.compare_from_inputs(FAM, tr, wrong, T.MASTER, REFS, None)['statement']
    assert bad['statement'] == 'not_confirmed' and bad['rho'] < 0


def test_an_undefined_training_record_removes_the_emulated_record():
    tr = measured()
    em = perturbed(tr)
    tr['b'][2]['world_04']['R'] = None
    res = C.compare_from_inputs(FAM, tr, em, T.MASTER, REFS, None)
    assert res['emulated_records_left_out'] == dict(a=[], b=['world_04:R'], c=[]) and res['statement']['statement'] == 'close_agreement'
    same = C.compare_from_inputs(FAM, tr, {f: (v if f != 'b' else (v[0], v[1], {w: (dict(L, R=None) if w == 'world_04' else L) for w, L in v[2].items()}, v[3], v[4])) for f, v in em.items()}, T.MASTER, REFS, None)
    assert [c['predicted'] for c in same['cells']] == [c['predicted'] for c in res['cells']]


def test_archive_and_binding_with_sessions(env, monkeypatch, tmp_path):
    d, man = env['d'], env['man']
    for half in 'ab':
        check(env, f'{FAMILY}_emu_{half}', None, env[f'emu_{half}'])
    result, rows = A.analyze(FAMILY, 'emu', env['evidence'], env['copies'], env['worlds'])
    root = tmp_path / 'analysis'
    for f in d['families']:                                   # the two other families: the same result under their names (the archive reads files only)
        A.write_family(dict(result, family=f), rows, root)
    manifest = C.archive(d, man, tmp_path / 'predictions', root, env['evidence'])
    assert set(manifest['predictions']) == set(d['families']) and len(manifest['predictions'][FAMILY]) == 4 and manifest['no_training_result_exists'] is True
    assert sorted(manifest['files']) == sorted([f'analysis/emu/{f}/{n}' for f in d['families'] for n in ('RESULT.json', 'RECORDS.csv')] + [f'sessions/{FAMILY}_emu_{h}_verification.json' for h in 'ab'])
    refs = json.loads((tmp_path / 'predictions/REFERENCES.json').read_text())
    assert manifest['references_sha256'] == R.file_sha(tmp_path / 'predictions/REFERENCES.json') and set(refs['R1']) == set(d['families']) and len(refs['formal_stratum_coverage']) == 4
    assert refs['formal_stratum_coverage'] == sorted(refs['formal_stratum_coverage']) and refs['pilot_stratum_coverage'] == sorted(refs['pilot_stratum_coverage'])
    assert manifest['scripts']['scripts/gradpred_domain_criteria_v01.py'] == R.file_sha(K.__file__) and json.loads((tmp_path / 'predictions/ARCHIVE_MANIFEST.json').read_text()) == manifest
    with pytest.raises(RuntimeError, match='The prediction archive exists'):
        C.archive(d, man, tmp_path / 'predictions', root, env['evidence'])
    session = f'{FAMILY}_train_a'                             # the training sessions: part a interrupted and continued, part b whole
    check(env, session, None, env['train_a0'])
    check(env, session, 1, env['train_a1'])
    saved = X.DESIGN_SHA
    X.DESIGN_SHA = None
    try:
        folder_b, _ = produce(env, f'{FAMILY}_train_b', '20261123T000000_000000Z')
    finally:
        X.DESIGN_SHA = saved
    check(env, f'{FAMILY}_train_b', None, folder_b)
    with pytest.raises(RuntimeError, match='archived before any training session'):
        C.archive(d, man, tmp_path / 'late', root, env['evidence'])
    bind = C.binding(FAMILY, d, man, env['evidence'], env['copies'])
    assert bind == dict(f_evaluation_relative_l2_max=0.0, f_evaluation_identical=True)
    monkeypatch.setattr(C, 'F_TOLERANCE', -1.0)
    with pytest.raises(RuntimeError, match='F evaluations of the emulation and training sessions'):
        C.binding(FAMILY, d, man, env['evidence'], env['copies'])
    inputs = {kind: {FAMILY: (man['world_keys'],) + A.family_inputs(FAMILY, kind, d, man, env['evidence'], env['copies'])[:4]} for kind in ('train', 'emu')}
    one = C.compare_from_inputs([FAMILY], inputs['train'], inputs['emu'], d['master_seed'], dict(R1={FAMILY: [0.0] * 4}, R2={FAMILY: [0.0] * 4}, R3={FAMILY: [0.0] * 4}), None)
    assert one['statement']['statement'] == 'not_evaluable' and len(one['cells']) == 4 and one['beyond_references'] is None          # one family only: fewer than three complete families
