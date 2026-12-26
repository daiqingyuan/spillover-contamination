"""Tests of scripts/compute_llm_module_similarity_v01.py (no model: the embedding function is replaced)."""
import json

import numpy as np
import pytest

import compute_llm_module_similarity_v01 as S
from test_prepare_llm_module_worlds_v01 import acquisition, design_for, page


def test_pair_values():
    chunks, pairs = {}, [dict(pair=0, en=dict(pageid=1), de=dict(pageid=2))]
    for lang, pid in (('en', 1), ('de', 2)):
        chunks[(lang, pid)] = page(lang, pid)[1]
    e = np.eye(4)
    vectors = np.stack([e[0], e[0] * 0.6 + e[1] * 0.8, e[1], e[1] * 0.28 + e[2] * 0.96])   # en context, en target, de context, de target
    row = S.pair_values(pairs, chunks, lambda texts: vectors)[0]
    # English target: German context 0.8, German target 0.224; German target: English context 0, English target 0.224
    assert row['cosines'] == pytest.approx(dict(en_target_de_context=0.8, en_target_de_target=0.224, de_target_en_context=0.0))
    assert row['target_coverage'] == pytest.approx((0.8 + 0.224) / 2) and row['target_cosine'] == pytest.approx(0.224)
    assert (row['pair'], row['en'], row['de']) == (0, 1, 2)
    texts = []
    S.pair_values(pairs, chunks, lambda t: (texts.extend(t), vectors)[1])
    en, de = chunks[('en', 1)], chunks[('de', 2)]
    assert texts == [en['chunk'][:en['bounds'][0]], en['chunk'][en['bounds'][0] + 1:], de['chunk'][:de['bounds'][0]], de['chunk'][de['bounds'][0] + 1:]]
    with pytest.raises(RuntimeError, match='unit vectors'):
        S.pair_values(pairs, chunks, lambda t: vectors * 2)


def test_compute_and_refusals(tmp_path, monkeypatch):
    acq = acquisition(tmp_path / 'acq', n_pairs=6, n_background=2)

    def embed(texts):
        v = np.array([[len(t), 1.0 + sum(map(ord, t)) % 7] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    result = S.compute(acq, embed, dict(repo='r', revision='v', files_sha256={}), dict(test='environment'), test=True)
    assert [r['pair'] for r in result['pairs']] == list(range(6)) and result['test'] is True and result['design_frozen'] is (S.DESIGN_SHA is not None)
    assert result['acquisition_manifest_sha256'] == S.file_sha(acq / 'manifest.json') and result['model']['max_pieces'] == 128
    assert result['model']['spec'] == json.loads(S.DESIGN.read_text())['similarity']['model'] and S.model_spec(S.design())[1] == 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
    assert all(-1 <= r['target_coverage'] <= 1 for r in result['pairs'])
    with design_for(acq, module=S):                        # the design that pins this acquisition
        assert S.compute(acq, embed, dict(repo='r'), {})['test'] is False
    with pytest.raises(RuntimeError, match='differs from the pin of the worlds design'):
        S.compute(acq, embed, dict(repo='r'), {})
    (acq / 'pairs.json').write_text((acq / 'pairs.json').read_text() + ' ')
    with pytest.raises(RuntimeError, match='differs from the acquisition manifest'):
        S.compute(acq, embed, {}, {})
    monkeypatch.setattr(S, 'DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen'):
        S.main(['--out', str(tmp_path / 'x.json')])
    monkeypatch.setattr(S, 'embedder', lambda d: embed)
    monkeypatch.setattr(S, 'model_files', lambda d: dict(repo='r'))
    monkeypatch.setattr(S, 'environment_of', lambda: {})
    other = acquisition(tmp_path / 'acq2', n_pairs=3, n_background=1)
    S.main(['--test', '--acquisition', str(other), '--out', str(tmp_path / 'sim.json')])
    assert len(json.loads((tmp_path / 'sim.json').read_text())['pairs']) == 3
    with pytest.raises(RuntimeError, match='result file exists'):
        S.main(['--test', '--acquisition', str(other), '--out', str(tmp_path / 'sim.json')])
