"""Scores and contrasts for controlled additional-window exposure validation.

These functions do not train or predict. The same fixed pre-context scale is
used for every model and both periods. A treatment assignment is not an effect.
"""
import numpy as np

CELLS=('target_pre','sentinel_pre','target_post','sentinel_post')


def score_predictions(predictions, evaluation, scaled=True):
    target=np.stack([evaluation['pre_target'],evaluation['post_target']])
    z=np.asarray(evaluation['assigned_target'])
    scale=np.asarray(evaluation['scale_lag7_fixed_pre_context'])
    n=target.shape[1]
    if set(predictions)!= {'C','E','F'} or target.ndim!=3 or z.shape!=(n,) or scale.shape!=(n,):
        raise ValueError('C/E/F and correctly aligned evaluation arrays required')
    if set(np.unique(z))!={0,1} or not np.isfinite(target).all() or not np.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Both groups, finite values and positive fixed scales required')
    losses={};cells={}
    for arm,prediction in predictions.items():
        prediction=np.asarray(prediction)
        if prediction.shape!=target.shape or not np.isfinite(prediction).all():
            raise ValueError('Prediction shape/non-finite mismatch')
        loss=np.abs(prediction-target).mean(axis=-1)
        if scaled: loss=loss/scale[None,:]
        losses[arm]=loss
        cells[arm]={f'{label}_{period}':float(loss[t,z==assigned].mean())
                    for t,period in enumerate(['pre','post']) for label,assigned in [('target',1),('sentinel',0)]}
    return dict(metric='MAE/fixed_pre_context_lag7_scale' if scaled else 'MAE',
                cell_losses=cells,per_unit_losses={a:l.tolist() for a,l in losses.items()},
                independent_training_replicates_not_inferred_from_unit_count=True)


def difference_in_differences(cells):
    return cells['target_pre']-cells['sentinel_pre']-cells['target_post']+cells['sentinel_post']


def decomposition(cells):
    if set(cells)!= {'C','E','F'} or any(set(cells[a])!=set(CELLS) for a in cells):
        raise ValueError('All four cells for all three models required')
    if not all(np.isfinite(v) for a in cells.values() for v in a.values()):
        raise ValueError('Non-finite cell score')
    gaps={a:{k:cells[a][k]-cells['F'][k] for k in CELLS} for a in ['C','E']}
    theta={a:difference_in_differences(gaps[a]) for a in gaps}
    delta={k:cells['E'][k]-cells['C'][k] for k in CELLS}
    contrast=difference_in_differences(delta)
    components=dict(clean_comparison=theta['C'],sentinel_pre=-delta['sentinel_pre'],
                    target_post=-delta['target_post'],sentinel_post=delta['sentinel_post'])
    error=theta['E']-delta['target_pre']
    return dict(theta_C=theta['C'],theta_E=theta['E'],paired_training_policy_effects=delta,
                target_pre_policy_effect=delta['target_pre'],audit_minus_target_pre_effect=error,
                deviation_components=components,
                contrast_identity_residual=theta['E']-theta['C']-contrast,
                deviation_identity_residual=error-sum(components.values()),
                sign='Negative loss change indicates improvement',
                scope='Finite paired-training-policy contrast; interference may affect all cells. Identities are bookkeeping, not independent evidence of audit validity.')
