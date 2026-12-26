"""Analytic fixtures and outcome-free assignment/support diagnostics."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {}


def read(path, npz=False):
    path = ROOT / path
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if npz:
        with np.load(path, allow_pickle=False) as archive:
            return {k: archive[k].copy() for k in archive.files}
    return json.loads(path.read_text())


def q(a, b, z):
    return float(np.mean((2*z-1)*(a-b)))


def fixture_tests():
    z = np.array([1., 0.])
    assert q(np.ones(2), np.ones(2), z) == 0
    a, b = np.array([.9, 1.]), np.array([1., .9])
    pre = q(a, b, z)
    assert np.isclose(pre, -.1)
    assert np.isclose(q(b, a, 1-z), pre)
    completions = []
    for c in (1., .8):
        direct, cross = .9-c, 1.-c
        assert np.isclose(pre-direct, -cross)
        completions.append(dict(C_loss=c, finite_own_reference=direct, cross_spillover=cross))
    assert completions[0]['finite_own_reference'] < 0 < completions[1]['finite_own_reference']
    temporal = q(np.array([1., 1.]), np.array([1., .8]), z)
    assert np.isclose(temporal, -.1)
    assert np.isclose((pre-temporal)+temporal, pre)
    # Temporal removal is not a monotone risk improvement: post can cancel cross.
    cross, post = -.2, .2
    old_bias, corrected_bias = -cross-post, -cross
    assert old_bias == 0 and corrected_bias == .2
    return dict(passed=['null', 'direct_only', 'complement_label_swap',
                        'same_observables_opposite_reference', 'temporal_cancellation',
                        'bias_cancellation_failure'],
                counterexample=dict(observed_E_original=a.tolist(), observed_E_complement=b.tolist(),
                                    assignment=z.tolist(), pre_only=pre, C_completions=completions))


def matrix(masks, include_global=False):
    z = np.asarray(masks, dtype=np.float64)
    neighbor = z[:, np.arange(z.shape[1]) ^ 1]
    columns = [np.ones(z.size), z.ravel(), neighbor.ravel(), (z*neighbor).ravel()]
    if include_global:
        columns.append(np.repeat(z.mean(axis=1), z.shape[1]))
    return np.column_stack(columns)


def match_accuracy(context, lag):
    x = context.astype(np.float64)
    if lag:
        x = x[:, lag:] - x[:, :-lag]
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    similarity = x @ x.T
    np.fill_diagonal(similarity, -np.inf)
    neighbor = similarity.argmax(axis=1)
    true = np.arange(64) ^ 1
    order = np.argsort(similarity, axis=1)
    margin = similarity[np.arange(64), order[:, -1]] - similarity[np.arange(64), order[:, -2]]
    # Greedy disjoint matching, deterministic tie breaking; no outcomes/family labels.
    edges = sorted((-similarity[i, j], i, j) for i in range(64) for j in range(i+1, 64))
    used, matched = set(), []
    for _, i, j in edges:
        if i not in used and j not in used:
            used.update((i, j)); matched.append((i, j))
    return dict(lag=lag, top1_twin_correct=int(np.sum(neighbor == true)), denominator=64,
                greedy_true_pairs=sum((i ^ 1) == j for i, j in matched), pair_denominator=32,
                median_margin=float(np.median(margin)),
                scope='Pre-context only; known twin identity used to score retrieval, not to construct similarities.')


def main():
    design = read('protocol/spillover_design_v01.json')
    rows = []
    for world in design['worlds']:
        data = world['dataset_dir']
        assignments = read(data + '/assignments.npz', npz=True)
        masks = np.stack([assignments[k] for k in ('original_Z','E_complement','E_random')])
        assert np.all(masks.reshape(3, 32, 2).sum(axis=2) == 1)
        x = matrix(masks)
        assert np.linalg.matrix_rank(x) == 2
        ev = read(data + '/evaluation.npz', npz=True)
        rows.append(dict(base_world=world['base_world'], G=world['group_level'],
                         current_exposure_matrix_rank=int(np.linalg.matrix_rank(x)),
                         columns=['intercept','own','twin','own_times_twin'],
                         observed_pair_states=[[0,1],[1,0]],
                         context_similarity=[match_accuracy(ev['pre_context'], lag) for lag in (0,7)]))
    # Algebraic assignment fixture only. No future world, data, seed or GPU release.
    states = np.array([[0,0],[0,1],[1,0],[1,1]])
    masks4 = np.stack([np.tile(states[(np.arange(8)+shift)%4].reshape(-1),4) for shift in range(4)])
    assert masks4.shape == (4,64)
    assert np.all(masks4.reshape(4,4,16).sum(axis=2) == 8)
    for pair in range(32):
        assert {tuple(m[pair*2:pair*2+2]) for m in masks4} == {tuple(s) for s in states}
    ranks = {'four_state_local': int(np.linalg.matrix_rank(matrix(masks4))),
             'four_state_with_global_column': int(np.linalg.matrix_rank(matrix(masks4, True))),
             'with_zero_and_full_saturation_anchors': int(np.linalg.matrix_rank(matrix(np.vstack([masks4,np.zeros(64),np.ones(64)]), True)))}
    assert ranks == {'four_state_local':4,'four_state_with_global_column':4,'with_zero_and_full_saturation_anchors':5}
    out = dict(status='passed_math_and_outcome_free_support_diagnostics',
               created_utc=datetime.now(timezone.utc).isoformat(), fixtures=fixture_tests(),
               existing_worlds=rows, illustrative_four_state_masks=masks4.tolist(), rank_checks=ranks,
               limitations=['Rank is only linear design support, not proof of neural-model identification.',
                            'Global saturation fixed at one-half leaves common effects unidentified.',
                            'Pre-context similarity is not a validated map of training interference.',
                            'Every shared-model outcome can depend on all 64 assignments.'],
               input_sha256=INPUTS, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               prediction_or_reference_files_read=False, new_model_execution=False)
    with (ROOT/'evidence/SPILLOVER_CORRECTION_DESIGN_CHECK_v01.json').open('x') as handle:
        json.dump(out,handle,indent=2);handle.write('\n')
    summary=[]
    for g in (0,1):
        for lag in (0,7):
            selected=[d for row in rows if row['G']==g for d in row['context_similarity'] if d['lag']==lag]
            summary.append(dict(G=g,lag=lag,top1_correct=sum(d['top1_twin_correct'] for d in selected),
                                top1_total=512,greedy_true_pairs=sum(d['greedy_true_pairs'] for d in selected),greedy_total=256))
    print(json.dumps(dict(status=out['status'],rank_checks=ranks,similarity=summary)))


if __name__=='__main__':
    main()
