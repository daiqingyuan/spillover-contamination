"""Pure scoring for actually trained paired exposure policies.

The observable layer has no C argument and performs no file or model I/O.
The reference layer uses a common saved C only to measure policy-specific
effects and the error decomposition. Artificial fixture tests are separate.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DESIGN_SHA256 = '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
CELL_KEYS = ('own_pre', 'cross_pre', 'own_post', 'cross_post')


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _loss(value: Any, label: str) -> np.ndarray:
    _require(value is not None, f'Missing {label}; incomplete model results cannot be scored')
    array = np.asarray(value)
    _require(array.dtype == np.float64 and array.shape == (2, 64),
             f'{label} must be a float64 loss array with shape (2, 64)')
    _require(np.isfinite(array).all() and (array >= 0).all(), f'{label} must contain finite nonnegative losses')
    return array


def _design(Z: Any, second_mask: Any, families: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _require(Z is not None and second_mask is not None and families is not None, 'Missing assignment/family information')
    labels = np.asarray(families)
    _require(labels.shape == (64,) and set(labels.tolist()) == set(FAMILIES), 'Expected exactly four known families over 64 units')
    masks = []
    for name, value in [('Z', Z), ('second_mask', second_mask)]:
        mask = np.asarray(value)
        _require(mask.shape == (64,) and mask.dtype.kind in 'biu', f'{name} must be an integer/bool vector of length 64')
        _require(np.isin(mask, [0, 1]).all(), f'{name} must be binary')
        for family in FAMILIES:
            ids = labels == family
            _require(int(np.count_nonzero(ids)) == 16 and int(np.sum(mask[ids])) == 8,
                     f'{name}: each family must have 16 units and 8 exposed units')
        masks.append(mask.astype(bool, copy=False))
    return masks[0], masks[1], labels


def _finite(value: float, label: str) -> float:
    _require(math.isfinite(float(value)), f'Non-finite arithmetic in {label}')
    return float(value)


def _difference(a: np.ndarray, b: np.ndarray, label: str) -> np.ndarray:
    with np.errstate(over='raise', invalid='raise'):
        try:
            result = a-b
        except FloatingPointError as error:
            raise ValueError(f'Non-finite arithmetic in {label}') from error
    _require(np.isfinite(result).all(), f'Non-finite arithmetic in {label}')
    return result


def _mean(values: np.ndarray, label: str) -> float:
    try:
        result = math.fsum(float(x) for x in values)/len(values)
    except (OverflowError, ValueError) as error:
        raise ValueError(f'Non-finite arithmetic in {label}') from error
    return _finite(result, label)


def _cells(values: np.ndarray, mask: np.ndarray, families: np.ndarray) -> dict[str, float]:
    result = {}
    for t, period in enumerate(('pre', 'post')):
        for group, selected in [('own', mask), ('cross', ~mask)]:
            per_family = [_mean(values[t, (families == family) & selected], f'{group}_{period}/{family}')
                          for family in FAMILIES]
            result[f'{group}_{period}'] = _finite(math.fsum(per_family)/4, f'{group}_{period}')
    return result


def _contrast(cells: dict[str, float]) -> float:
    return _finite(math.fsum([cells['own_pre'], -cells['cross_pre'], -cells['own_post'], cells['cross_post']]), 'contrast')


def _identity(left: float, right: float, label: str) -> float:
    residual = _finite(left-right, label)
    _require(abs(residual) <= 1e-12*max(1., abs(left), abs(right)), f'{label} identity failed')
    return residual


def native_loss_metrics(predictions: Any, targets: Any, frozen_scale: Any) -> dict[str, np.ndarray]:
    """Score native saved float32 arrays, casting *before* all loss arithmetic.

    No scale re-estimation, imputation, dtype conversion at input validation,
    clipping, model inference, or missing-arm fallback is performed.
    """
    _require(predictions is not None and targets is not None and frozen_scale is not None,
             'Missing native prediction, target, or frozen scale')
    prediction = np.asarray(predictions)
    target = np.asarray(targets)
    scale = np.asarray(frozen_scale)
    for name, array in [('predictions', prediction), ('targets', target)]:
        _require(array.dtype == np.float32 and array.shape == (2, 64, 16),
                 f'Native {name} must have float32 shape (2, 64, 16)')
        _require(np.isfinite(array).all(), f'Native {name} must be finite')
    _require(scale.dtype == np.float32 and scale.shape == (64,), 'Frozen scale must have float32 shape (64,)')
    _require(np.isfinite(scale).all() and (scale > 0).all(), 'Frozen scale must be finite and strictly positive')
    difference = prediction.astype(np.float64)-target.astype(np.float64)
    mae = np.mean(np.abs(difference), axis=2, dtype=np.float64)
    scaled = mae/scale.astype(np.float64)[None, :]
    _require(np.isfinite(mae).all() and np.isfinite(scaled).all(), 'Non-finite loss arithmetic')
    return {'mae': mae, 'scaled_mae': scaled}


def observable_pair(loss_E_original: Any, loss_second: Any, loss_F: Any,
                    Z: Any, second_mask: Any, families: Any) -> dict[str, Any]:
    """Pair two actual policy audit values, orienting each by its own mask.

    This function cannot measure an effect relative to C: C is not an input.
    A second mask that happens to equal Z or its complement is valid and is
    retained. The caller's policy label is not inferred from that coincidence.
    """
    original = _loss(loss_E_original, 'loss_E_original')
    second = _loss(loss_second, 'loss_second')
    frozen = _loss(loss_F, 'loss_F')
    z, other, labels = _design(Z, second_mask, families)
    policies = {}
    for name, loss, mask in [('original', original, z), ('second', second, other)]:
        cells = _cells(loss, mask, labels)
        frozen_cells = _cells(frozen, mask, labels)
        gap_cells = _cells(_difference(loss, frozen, name+' minus F'), mask, labels)
        policies[name] = {'loss_cells': cells, 'F_loss_cells': frozen_cells,
                          'gap_cells': gap_cells, 'audit': _contrast(gap_cells)}
    pair_estimate = _finite((policies['original']['audit']+policies['second']['audit'])/2, 'pair estimate')
    complements = bool(np.array_equal(other, ~z))
    result = {
        'estimand_label': 'mean_of_two_policy_oriented_audits_not_zero_exposure_effect',
        'prediction_policy_count': 2,
        'C_used': False,
        'masks_are_complements': complements,
        'masks_are_equal': bool(np.array_equal(other, z)),
        'overlap_by_family': {family: int(np.count_nonzero(z & other & (labels == family))) for family in FAMILIES},
        'policies': policies,
        'pair_estimate': pair_estimate,
        'complement_reduced_form': None,
        'complement_identity_residual': None,
        'complement_kappa_pre': None,
        'complement_kappa_post': None,
        'complement_all_unit_signed_pre_identity_residual': None,
        'complement_all_unit_signed_post_identity_residual': None,
        'unoriented_all_unit_pre_policy_difference': _mean(_difference(original, second, 'original minus second')[0], 'all-unit pre difference'),
    }
    if complements:
        difference = _difference(original, second, 'complement difference')
        cells = _cells(difference, z, labels)
        kappa_pre = (cells['own_pre']-cells['cross_pre'])/2
        kappa_post = (cells['own_post']-cells['cross_post'])/2
        reduced = _finite(kappa_pre-kappa_post, 'complement reduced form')
        signs = np.where(z, 1., -1.)
        result.update(
            complement_reduced_form=reduced,
            complement_identity_residual=_identity(pair_estimate, reduced, 'F-free complement'),
            complement_kappa_pre=kappa_pre,
            complement_kappa_post=kappa_post,
            complement_all_unit_signed_pre_identity_residual=_identity(kappa_pre, _mean(signs*difference[0], 'signed all-unit pre'), 'signed pre'),
            complement_all_unit_signed_post_identity_residual=_identity(kappa_post, _mean(signs*difference[1], 'signed all-unit post'), 'signed post'),
        )
    return result


def reference_pair(loss_E_original: Any, loss_second: Any, loss_F: Any, loss_C: Any,
                   Z: Any, second_mask: Any, families: Any) -> dict[str, Any]:
    """Compare saved policy outputs with a common C, without altering audits.

    The reference is own_exposed_policy_average_effect for this specific pair.
    Different second policies generally produce different finite-pair targets.
    """
    observed = observable_pair(loss_E_original, loss_second, loss_F, Z, second_mask, families)
    original = _loss(loss_E_original, 'loss_E_original')
    second = _loss(loss_second, 'loss_second')
    frozen = _loss(loss_F, 'loss_F')
    control = _loss(loss_C, 'loss_C')
    z, other, labels = _design(Z, second_mask, families)
    records = {}
    for name, loss, mask in [('original', original, z), ('second', second, other)]:
        effects = _cells(_difference(loss, control, name+' minus C'), mask, labels)
        theta_C = _contrast(_cells(_difference(control, frozen, 'C minus F'), mask, labels))
        remainder = math.fsum([-effects['cross_pre'], -effects['own_post'], effects['cross_post']])
        audit = observed['policies'][name]['audit']
        bias = audit-effects['own_pre']
        records[name] = {
            'policy_effect_cells': effects,
            'own_pre_effect': effects['own_pre'],
            'cross_pre_effect': effects['cross_pre'],
            'own_post_effect': effects['own_post'],
            'cross_post_effect': effects['cross_post'],
            'theta_C': theta_C,
            'r': remainder,
            'audit': audit,
            'audit_minus_own_pre_effect': bias,
            'decomposition_identity_residual': _identity(bias, theta_C+remainder, name+' bias'),
        }
    first, last = records['original'], records['second']
    own = (first['own_pre_effect']+last['own_pre_effect'])/2
    cross = (first['cross_pre_effect']+last['cross_pre_effect'])/2
    post = math.fsum([first['own_post_effect'], -first['cross_post_effect'],
                      last['own_post_effect'], -last['cross_post_effect']])/2
    common_C = (first['theta_C']+last['theta_C'])/2
    mean_r = (first['r']+last['r'])/2
    bias = observed['pair_estimate']-own
    all_unit = math.fsum([_mean(_difference(original, control, 'all original minus C')[0], 'all original pre'),
                         _mean(_difference(second, control, 'all second minus C')[0], 'all second pre')])/2
    original_bias = first['audit_minus_own_pre_effect']
    second_bias = last['audit_minus_own_pre_effect']
    average_squared_bias = (original_bias**2+second_bias**2)/2
    squared_pair_bias = bias**2
    jensen_gap = average_squared_bias-squared_pair_bias
    quarter_squared_difference = (original_bias-second_bias)**2/4
    result = {
        'reference_estimand': 'own_exposed_policy_average_effect',
        'reference_scope': 'This pair of joint training policies; not isolated direct effects or original pretraining contamination',
        'observable': observed,
        'policies': records,
        'pair': {
            'own_exposed_policy_average_effect': own,
            'audit_estimate': observed['pair_estimate'],
            'audit_bias': bias,
            'common_C_component': common_C,
            'mean_r': mean_r,
            'cross_pre_policy_average_effect': cross,
            'directed_post_effect': post,
            'all_unit_pre_policy_average_effect_vs_C': all_unit,
            'bias_decomposition_identity_residual': _identity(bias, common_C+mean_r, 'paired bias'),
            'r_decomposition_identity_residual': _identity(mean_r, -cross-post, 'paired r'),
            'all_unit_effect_identity_residual': _identity(all_unit, (own+cross)/2, 'all-unit effect'),
            'complement_C_cancellation_residual': _identity(common_C, 0., 'complement C cancellation') if observed['masks_are_complements'] else None,
            'complement_bias_equals_mean_r_residual': _identity(bias, mean_r, 'complement remainder') if observed['masks_are_complements'] else None,
        },
        'averaging_identity_not_performance_evidence': {
            'mean_squared_policy_bias': average_squared_bias,
            'squared_pair_bias': squared_pair_bias,
            'jensen_gap': jensen_gap,
            'quarter_squared_bias_difference': quarter_squared_difference,
            'identity_residual': _identity(jensen_gap, quarter_squared_difference, 'Jensen'),
        },
    }
    return result
