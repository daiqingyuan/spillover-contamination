# E4 copy of scripts/test_analyze_llm_module_formal_sessions_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_analyze_llm_module_formal_sessions_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""The formal analysis on a family whose sessions come from the CPU test mode (the runs of the verifier tests)."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import analyze_llm_module_strength_v01 as A
from test_verify_llm_module_strength_session_v01 import FAMILY, check, env          # noqa: F401  (env is the fixture of the verifier tests)

R, S = A.R, A.S


def test_a_family_from_its_verified_sessions(env):
    with pytest.raises(RuntimeError, match='No verification record'):
        A.analyze(FAMILY, 'emu', env['evidence'], env['copies'], env['worlds'])
    for half in 'ab':
        check(env, f'{FAMILY}_emu_{half}', None, env[f'emu_{half}'])
    result, rows = A.analyze(FAMILY, 'emu', env['evidence'], env['copies'], env['worlds'])
    assert result['kind'] == 'emu' and result['role'].startswith('predicted') and result['worlds'] == [f'world_{k:02d}' for k in range(1, 17)]
    assert sorted(result['sessions']) == [f'{FAMILY}_emu_a', f'{FAMILY}_emu_b'] and result['sessions'][f'{FAMILY}_emu_b'][0]['repeats']['across_sessions']['identical'] is True
    q = result['pooled']['loss_target']['Q']['overall']
    assert q['n_worlds'] == 16 and q['records_excluded_nonfinite'] == [] and q['quantities']['tau']['point'] is not None and result['learning_rate'] == 1e-06
    assert result['analysis_sha256'] == R.file_sha(A.__file__) and result['main_analysis_sha256'] == R.file_sha(A.MA.__file__) and result['max_identity_residual'] < 1e-9
    world, w = 'world_11', 10                                  # one record from the evaluation files with the scorer called directly
    meta, arrays = R.load_world(world)
    read = lambda job: np.load(env['emu_b'] / 'out/jobs' / job / 'evaluation.npz')['loss_target'].astype(np.float64)
    three = lambda v: np.stack([v, v, v])
    rec = S.record({'L': three(read(f'emu_{FAMILY}_{world}_L')), 'C': three(read(f'emu_{FAMILY}_{world}_C')), 'F': three(read(f'f_eval_{FAMILY}_{world}'))}, 'L', 'C',
                   arrays['mask_L'].astype(np.int64), w, 'stratum_2')
    row = next(r for r in rows if (r['world'], r['metric'], r['policy'], r['scope']) == (world, 'loss_target', 'L', 'stratum_2'))
    assert row['defined'] and (row['tau'], row['sigma_sib'], row['Ghat']) == (rec['tau'], rec['sigma_sib'], rec['Ghat'])
    assert len(rows) == 16 * 3 * (6 * 5 + 3) and len({r['world'] for r in rows}) == 16
    folder = A.write_family(result, rows, env['tmp'] / 'analysis')
    saved = json.loads((folder / 'RESULT.json').read_text())
    assert folder == env['tmp'] / 'analysis/emu' / FAMILY and saved['reading_rules'].keys() == {'loss_target', 'loss_all', 'loss_target_per_char'} and saved['similarity_bins']['edges'] == [0.5, 0.6, 0.7, 0.8]
    second = saved['similarity_bins_target_cosine']          # the same bins with the cosine between the two targets
    assert second['measure'] == 'target_cosine' and second['edges'] == [0.5, 0.6, 0.7, 0.8] and second['groups'].keys() == saved['similarity_bins']['groups'].keys()
    assert sum(second['groups']['Q']['bins'][b]['units']['tau'] for b in A.BINS) == sum(saved['similarity_bins']['groups']['Q']['bins'][b]['units']['tau'] for b in A.BINS)
    with pytest.raises(RuntimeError, match='No verification record'):          # part b of the training sessions was not run
        A.analyze(FAMILY, 'train', env['evidence'], env['copies'], env['worlds'])
