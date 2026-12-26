"""Posthoc finite-population assignment-noise moments from saved C/F outputs.

No model libraries, new data, permutations, p-values or confidence intervals.
The E-dependent residual is observed bookkeeping, never a relabeled counterfactual.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'protocol/assignment_noise_diagnostic_v01.json'
CONFIG_SHA = '950e1d8fea2ac80327383c9ce41ab597b50c02906624020d26662948d3e8e518'
OUTPUT = ROOT/'evidence/ASSIGNMENT_NOISE_DIAGNOSTIC_v01.json'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def close(a, b, label):
    require(math.isfinite(float(a)) and math.isfinite(float(b)) and abs(a-b) <= 1e-12,
            'Numeric mismatch: '+label)


def family_moments(g_pre, g_post, assignment, weight):
    """Analytic moments for a fixed finite population; no independent-unit model."""
    pre = np.asarray(g_pre, dtype=np.float64)
    post = np.asarray(g_post, dtype=np.float64)
    z = np.asarray(assignment)
    require(pre.ndim == post.ndim == z.ndim == 1 and pre.shape == post.shape == z.shape,
            'Family arrays must be matching vectors')
    n = len(pre)
    require(n >= 2 and np.isfinite(pre).all() and np.isfinite(post).all(), 'Invalid finite family')
    require(np.isin(z,[0,1]).all() and 0 < np.sum(z) < n, 'Both binary assignment groups required')
    require(math.isfinite(weight) and weight > 0, 'Invalid fixed family weight')
    nt = int(np.sum(z)); ns = n-nt; x = pre-post
    pc = pre-pre.mean(); qc = post-post.mean()
    var_pre = float(pc@pc/(n-1)); var_post = float(qc@qc/(n-1))
    cov = float(pc@qc/(n-1))
    xc = x-x.mean(); var_x = float(xc@xc/(n-1))
    contrast = float(x[z==1].mean()-x[z==0].mean())
    variance = weight**2*(1/nt+1/ns)*var_x
    # The identity need not be well-conditioned for arbitrary huge values, but
    # the actual finite saved gaps are modest; require a scaled tolerance here.
    residual = var_x-(var_pre+var_post-2*cov)
    require(abs(residual) <= 1e-12*max(1,var_x,var_pre,var_post), 'Pre/post variance identity failed')
    return dict(n=n,n_target=nt,n_sentinel=ns,weight=weight,
        sample_var_x=var_x,sample_var_g_pre=var_pre,sample_var_g_post=var_post,
        sample_cov_pre_post=cov,observed_family_contrast=contrast,
        weighted_observed_contrast=weight*contrast,variance_contribution=variance,
        weighted_pre_variance_contribution=weight**2*(1/nt+1/ns)*var_pre,
        weighted_post_variance_contribution=weight**2*(1/nt+1/ns)*var_post,
        weighted_negative_twice_covariance_contribution=-2*weight**2*(1/nt+1/ns)*cov,
        variance_decomposition_residual=residual)


def conditional_record(loss_c, loss_f, z, families, family_order, prior):
    require(loss_c.shape == loss_f.shape == (2,64), 'Loss dimensions changed')
    pre = loss_c[0]-loss_f[0]; post = loss_c[1]-loss_f[1]; x = pre-post
    blocks = {}
    for family in family_order:
        ids = families == family
        require(np.count_nonzero(ids)==16 and int(np.sum(z[ids]))==8, 'Frozen 16/8 family balance changed')
        blocks[family] = family_moments(pre[ids],post[ids],z[ids],.25)
    observed = math.fsum(b['weighted_observed_contrast'] for b in blocks.values())
    variance = math.fsum(b['variance_contribution'] for b in blocks.values())
    require(variance >= 0 and math.isfinite(variance), 'Invalid conditional variance')
    sd = math.sqrt(variance)
    for block in blocks.values():
        block['variance_share'] = block['variance_contribution']/variance if variance > 0 else None
    close(observed,float(x[z==1].mean()-x[z==0].mean()),'family and global theta_C')
    close(observed,prior['decomposition']['theta_C'],'saved theta_C')
    bias = prior['decomposition']['audit_minus_target_pre_effect']; residual = bias-observed
    delta = prior['decomposition']['paired_training_policy_effects']
    close(residual,-delta['sentinel_pre']-delta['target_post']+delta['sentinel_post'],'observed r bookkeeping')
    return dict(observed_theta_C=observed,conditional_mean=0.,conditional_variance=variance,
        conditional_sd=sd,standardized_observed_theta_C=observed/sd if sd > 0 else None,
        observed_audit_deviation_b=bias,observed_other_terms_r=residual,families=blocks,
        unit_gaps=dict(g_pre=pre.tolist(),g_post=post.tolist(),x=x.tolist(),
                       assignment=z.tolist(),family=families.tolist()))


def summarize(records, family_order):
    require(len(records)==8,'All eight worlds required')
    theta = np.array([r['observed_theta_C'] for r in records], dtype=np.float64)
    variance = np.array([r['conditional_variance'] for r in records], dtype=np.float64)
    bias = np.array([r['observed_audit_deviation_b'] for r in records], dtype=np.float64)
    residual = bias-theta
    vmean = float(np.mean(variance)); theta2 = float(np.mean(theta**2))
    bias2 = float(np.mean(bias**2)); residual2 = float(np.mean(residual**2))
    cross = float(2*np.mean(theta*residual)); identity = bias2-theta2-residual2-cross
    require(abs(identity)<=1e-12,'Observed square decomposition failed')
    contributions = {family:math.fsum(r['families'][family]['variance_contribution'] for r in records)
                     for family in family_order}
    total = math.fsum(contributions.values())
    return dict(world_count=8,mean_conditional_variance=vmean,
        conditional_rms_scale=math.sqrt(vmean),observed_theta_C_rms=math.sqrt(theta2),
        observed_theta_C_sample_sd=float(np.std(theta,ddof=1)),
        observed_mean_square_over_mean_conditional_variance=theta2/vmean if vmean > 0 else None,
        conditional_variance_world_mean=vmean/8,conditional_sd_world_mean=math.sqrt(vmean/8),
        family_variance_shares={f:contributions[f]/total if total > 0 else None for f in family_order},
        family_summed_variance_contributions=contributions,
        mean_pre_variance_contribution=math.fsum(r['families'][f]['weighted_pre_variance_contribution']
            for r in records for f in family_order)/8,
        mean_post_variance_contribution=math.fsum(r['families'][f]['weighted_post_variance_contribution']
            for r in records for f in family_order)/8,
        mean_negative_twice_covariance_contribution=math.fsum(r['families'][f]['weighted_negative_twice_covariance_contribution']
            for r in records for f in family_order)/8,
        observed_algebra=dict(b_mean=float(np.mean(bias)),b_rms=math.sqrt(bias2),
            theta_C_mean=float(np.mean(theta)),theta_C_rms=math.sqrt(theta2),
            r_mean=float(np.mean(residual)),r_rms=math.sqrt(residual2),mean_b_squared=bias2,
            mean_theta_C_squared=theta2,mean_r_squared=residual2,twice_mean_theta_C_times_r=cross,
            identity_residual=identity))


def calculate():
    require(sha(CONFIG)==CONFIG_SHA,'Diagnostic configuration changed')
    config = load(CONFIG)
    for relative,digest in config['input_sha256'].items():
        require(sha(ROOT/relative)==digest,'Frozen diagnostic input changed: '+relative)
    batch = load(ROOT/'protocol/controlled_replication_v01.json')
    old = load(ROOT/'evidence/REPLICATION_EFFECT_RECOMPUTATION_v01.json')
    require(old['status']=='passed_independent_eight_world_saved_prediction_recomputation'
            and old['run_id']==config['source_run_id'] and not old['original_development_world_included'],
            'Prior verified comparison provenance changed')
    backup = load(ROOT/'evidence/colab_replication_completed_v01/backup_manifest.json')
    require(backup['run_id']==config['source_run_id'] and backup['final_full_readback_passed'], 'Wrong source run')
    rows = {w['world_key']:w for w in batch['worlds']}; prior = {w['world_key']:w for w in old['worlds']}
    worlds = []
    for key in config['world_keys']:
        row = rows[key]; data = ROOT/row['dataset_dir']
        schedule = load(data/'schedule.json'); manifest = load(data/'manifest.json')
        require(manifest['config']['scenario']=='balanced_drift','Assignment-invariance scope changed')
        with np.load(data/'evaluation.npz',allow_pickle=False) as archive:
            ev={k:archive[k].copy() for k in archive.files}
        z=ev['assigned_target'];families=np.array([u['family'] for u in schedule['units']])
        require(np.array_equal(z,[u['assigned_target'] for u in schedule['units']])
                and np.array_equal([u['unit_id'] for u in schedule['units']],np.arange(64)),
                'Unit assignment identity changed')
        scale=ev['scale_lag7_fixed_pre_context']
        require(scale.dtype==np.float32 and np.isfinite(scale).all() and (scale>0).all(), 'Invalid frozen scale')
        check=np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
        require(np.array_equal(scale,check),'Frozen scale differs from original construction')
        targets=np.stack([ev['pre_target'],ev['post_target']]).astype(np.float64)
        require(targets.shape==(2,64,16) and np.isfinite(targets).all(),'Invalid targets')
        losses={}
        for model in ['C','F']:
            relative='scientific/'+key+'/evaluation/'+model+'_predictions.npz'
            path=ROOT/'evidence/colab_replication_completed_v01'/relative
            require(sha(path)==backup['files'][relative]['sha256'],'Prediction backup fingerprint differs')
            with np.load(path,allow_pickle=False) as archive:
                require(set(archive.files)=={'median'},'Unexpected prediction fields');p=archive['median'].copy()
            require(p.shape==(2,64,16) and p.dtype==np.float32 and np.isfinite(p).all(),'Invalid native predictions')
            losses[model]=np.mean(np.abs(p.astype(np.float64)-targets),axis=2,dtype=np.float64)
        metrics={}
        for metric in config['metrics']:
            current={m:(losses[m]/scale.astype(np.float64)[None,:] if metric=='scaled_mae' else losses[m])
                     for m in ['C','F']}
            metrics[metric]=conditional_record(current['C'],current['F'],z,families,config['families'],prior[key]['overall'][metric])
        worlds.append(dict(world_key=key,world_id=row['world_id'],metrics=metrics))
    return dict(status='completed_posthoc_analytic_assignment_noise_diagnostic',
        created_utc=datetime.now(timezone.utc).isoformat(),diagnostic_config_sha256=CONFIG_SHA,
        diagnostic_script_sha256=sha(__file__),source_run_id=config['source_run_id'],world_count=8,
        posthoc=True,independent_confirmation=False,original_development_world_included=False,
        new_data_generated=False,new_model_execution=False,random_resampling=False,
        p_values=None,confidence_intervals=None,worlds=worlds,
        aggregate={metric:summarize([w['metrics'][metric] for w in worlds],config['families']) for metric in config['metrics']},
        input_sha256=config['input_sha256'],
        interpretation='Conditional design-scale diagnostic of theta_C only. Fixed full PRNG seed makes realized assignment deterministic; the moment reference is uniform stratified allocations with C/F outcomes held fixed. No E relabeling, causal explained fraction, deployable correction or population test.')


def main():
    require(not OUTPUT.exists(),'Refusing to overwrite an existing diagnostic')
    result=calculate();payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    OUTPUT.write_text(payload)
    print(json.dumps(dict(status=result['status'],aggregate=result['aggregate']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
