"""Independent covariance-matrix check of the post-hoc assignment diagnosis.

Uses fixed C/F saved predictions and analytic sampling-without-replacement
covariances. No project analysis import, model, random sampling, p value or CI.
"""
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def covariance_moment(values, assigned, weight):
    values = np.asarray(values, dtype=np.float64)
    assigned = np.asarray(assigned)
    if values.ndim != 1 or assigned.shape != values.shape or not np.isfinite(values).all():
        raise ValueError('Invalid fixed population or assignment')
    if not np.isin(assigned, [0, 1]).all():
        raise ValueError('Assignment must be binary')
    size = len(values); nt = int(assigned.sum()); ns = size - nt
    if min(nt, ns) <= 0 or size < 2:
        raise ValueError('Both groups required')
    probability = nt / size
    # Cov(Z): p(1-p) on the diagonal, -p(1-p)/(N-1) off diagonal.
    cov = (np.eye(size) - np.ones((size, size)) / size) * (
        probability * (1 - probability) * size / (size - 1))
    centered = values - math.fsum(values) / size
    coefficient = weight * (1 / nt + 1 / ns)
    variance = float(coefficient ** 2 * (centered @ cov @ centered))
    unweighted = (math.fsum(values[assigned == 1]) / nt -
                  math.fsum(values[assigned == 0]) / ns)
    return dict(population_n=size, target_n=nt, sentinel_n=ns, weight=weight,
                observed_unweighted_contrast=unweighted,
                observed_weighted_contrast=weight * unweighted,
                expected_contrast=0.0, variance_contribution=variance,
                family_contrast_variance=variance / weight ** 2,
                sample_variance_x=math.fsum(float(x * x) for x in centered) / (size - 1))


def fixture_checks():
    # Exhaustive enumeration is confined to tiny, nonresearch numerical fixtures.
    for values, target_n in [(np.array([1., 2., 3., 4.]), 2),
                             (np.array([-3., 0., 1., 7., 11.]), 2),
                             (np.array([10., 10., 10., 10.]), 2)]:
        contrasts = []; variances = []
        for subset in combinations(range(len(values)), target_n):
            assigned = np.zeros(len(values), dtype=int); assigned[list(subset)] = 1
            result = covariance_moment(values, assigned, .25)
            contrasts.append(result['observed_weighted_contrast'])
            variances.append(result['variance_contribution'])
        expected = math.fsum(contrasts) / len(contrasts)
        empirical = math.fsum((x - expected) ** 2 for x in contrasts) / len(contrasts)
        assert abs(expected) < 1e-12
        assert max(abs(x - empirical) for x in variances) < 1e-12
    x = np.array([-2., 1., 3., 6.]); z = np.array([1, 0, 1, 0])
    base = covariance_moment(x, z, .25)
    shifted = covariance_moment(x + 10000, z, .25)
    assert abs(base['variance_contribution'] - shifted['variance_contribution']) < 1e-12
    assert abs(base['observed_weighted_contrast'] - shifted['observed_weighted_contrast']) < 1e-12
    changed = covariance_moment(3*x, z, .25)
    assert abs(changed['variance_contribution'] - 9*base['variance_contribution']) < 1e-12
    return dict(exhaustive_fixture_populations_checked=3, shift_invariance_checked=True,
                quadratic_scale_rule_checked=True, research_assignments_resampled=False)


def mean(values):
    return math.fsum(values) / len(values)


def sample_covariance(left, right):
    a = np.asarray(left, dtype=np.float64) - mean(left)
    b = np.asarray(right, dtype=np.float64) - mean(right)
    return math.fsum(float(x*y) for x, y in zip(a, b)) / (len(a)-1)


def covariance_cross_moment(left, right, assigned, weight):
    size=len(assigned); nt=int(sum(assigned)); ns=size-nt; probability=nt/size
    cov=(np.eye(size)-np.ones((size,size))/size)*probability*(1-probability)*size/(size-1)
    a=np.asarray(left,dtype=np.float64)-mean(left)
    b=np.asarray(right,dtype=np.float64)-mean(right)
    return float((weight*(1/nt+1/ns))**2*(a@cov@b))


class Checks:
    def __init__(self):
        self.count = 0
        self.maximum = 0.
        self.maximum_path = None

    def number(self, actual, expected, path):
        if actual is None or expected is None:
            assert actual is expected, path
            return
        assert math.isfinite(actual) and math.isfinite(expected), path
        difference = abs(float(actual)-float(expected))
        self.count += 1
        if difference > self.maximum:
            self.maximum = difference
            self.maximum_path = path
        assert difference <= 1e-12, (
            path, actual, expected, difference)

    def tree(self, actual, expected, path):
        # All keys calculated independently must exist and agree in the primary.
        if isinstance(actual, dict):
            for key in actual:
                self.tree(actual[key], expected[key], path+'/'+str(key))
        elif isinstance(actual, list):
            assert len(actual) == len(expected), path
            for index, (a, e) in enumerate(zip(actual, expected)):
                self.tree(a, e, path+'/'+str(index))
        elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
            self.number(actual, expected, path)
        else:
            assert actual == expected, (path, actual, expected)

    def result(self):
        return dict(numeric_values_checked=self.count,
                    maximum_absolute_difference=self.maximum,
                    maximum_difference_path=self.maximum_path)


def verify_hashes(pins):
    for name, expected in pins.items():
        actual = digest(ROOT/name)
        assert actual == expected, ('SHA256 changed', name, expected, actual)
    return len(pins)


def compute_world(config, key, previous, checks):
    world_config=read(ROOT/'protocol/replication_worlds_v01'/f'{key}.json')
    data_config_name=f'protocol/replication_worlds_v01/data_{key}.json'
    assert digest(ROOT/data_config_name) == world_config['frozen_files'][data_config_name]['sha256']
    assert read(ROOT/data_config_name)['scenario'] == 'balanced_drift'
    data_dir = ROOT/'data/controlled/replication_v01'/key
    schedule = read(data_dir/'schedule.json')
    units = sorted(schedule['units'], key=lambda row: row['unit_id'])
    assert [row['unit_id'] for row in units] == list(range(64))
    families = np.array([row['family'] for row in units])
    assert set(families) == set(config['families'])
    with np.load(data_dir/'evaluation.npz', allow_pickle=False) as evaluation:
        target = np.stack([evaluation['pre_target'], evaluation['post_target']]).astype(np.float64)
        z = evaluation['assigned_target'].copy()
        fixed_scale = evaluation['scale_lag7_fixed_pre_context'].astype(np.float64)
    assert target.shape == (2,64,16)
    assert np.isfinite(target).all() and np.isfinite(fixed_scale).all()
    assert fixed_scale.shape == (64,) and (fixed_scale > 0).all()
    assert np.array_equal(z, np.array([row['assigned_target'] for row in units]))
    losses = {}
    for arm in ('C','F'):
        filename = ROOT/'evidence/colab_replication_completed_v01/scientific'/key/'evaluation'/f'{arm}_predictions.npz'
        with np.load(filename, allow_pickle=False) as archive:
            native = archive['median']
            assert native.dtype == np.float32 and native.shape == target.shape
            predictions = native.astype(np.float64)
        assert np.isfinite(predictions).all()
        # Independent scalar summation of the 16 forecast errors per period/unit.
        losses[arm] = np.array([[math.fsum(abs(float(predictions[t,i,h]-target[t,i,h]))
                             for h in range(16))/16 for i in range(64)] for t in range(2)])
    result = dict(world_key=key, metrics={})
    for metric in config['metrics']:
        gap = losses['C']-losses['F']
        if metric == 'scaled_mae':
            # Divide each arm before differencing, matching the metric definition.
            gap = losses['C']/fixed_scale-losses['F']/fixed_scale
        elif metric != 'mae':
            raise ValueError(metric)
        g_pre, g_post = gap
        x = g_pre-g_post
        family_results = {}
        for family in config['families']:
            select = families == family
            z_f = z[select]
            assert select.sum() == 16 and z_f.sum() == 8
            moment = covariance_moment(x[select], z_f, .25)
            var_pre = sample_covariance(g_pre[select], g_pre[select])
            var_post = sample_covariance(g_post[select], g_post[select])
            cov = sample_covariance(g_pre[select], g_post[select])
            checks.number(moment['variance_contribution'],
                          (var_pre+var_post-2*cov)/64,
                          f'{key}/{metric}/{family}/pre_post_covariance_identity')
            checks.number(moment['variance_contribution'],moment['sample_variance_x']/64,
                          f'{key}/{metric}/{family}/sample_variance_formula')
            weighted_pre=covariance_cross_moment(g_pre[select],g_pre[select],z_f,.25)
            weighted_post=covariance_cross_moment(g_post[select],g_post[select],z_f,.25)
            weighted_cov=-2*covariance_cross_moment(g_pre[select],g_post[select],z_f,.25)
            family_results[family] = dict(n=16, n_target=8, n_sentinel=8, weight=.25,
                sample_var_x=moment['sample_variance_x'], sample_var_g_pre=var_pre,
                sample_var_g_post=var_post,sample_cov_pre_post=cov,
                observed_family_contrast=moment['observed_unweighted_contrast'],
                weighted_observed_contrast=moment['observed_weighted_contrast'],
                variance_contribution=moment['variance_contribution'],
                weighted_pre_variance_contribution=weighted_pre,
                weighted_post_variance_contribution=weighted_post,
                weighted_negative_twice_covariance_contribution=weighted_cov,
                variance_decomposition_residual=moment['variance_contribution']-weighted_pre-weighted_post-weighted_cov)
        total_variance = math.fsum(v['variance_contribution'] for v in family_results.values())
        theta = math.fsum(v['weighted_observed_contrast'] for v in family_results.values())
        direct = math.fsum(x[z == 1])/32-math.fsum(x[z == 0])/32
        checks.number(theta,direct,f'{key}/{metric}/equal_family_vs_pooled')
        checks.number(theta,previous[key]['overall'][metric]['decomposition']['theta_C'],
                      f'{key}/{metric}/previous_verified_theta_C')
        b = previous[key]['overall'][metric]['decomposition']['audit_minus_target_pre_effect']
        sd = math.sqrt(total_variance)
        for v in family_results.values():
            v['variance_share'] = v['variance_contribution']/total_variance if total_variance else None
        result['metrics'][metric] = dict(observed_theta_C=theta,conditional_mean=0.,
            conditional_variance=total_variance,conditional_sd=sd,
            standardized_observed_theta_C=theta/sd if sd else None,
            observed_audit_deviation_b=b,observed_other_terms_r=b-theta,
            families=family_results,
            unit_gaps=dict(g_pre=g_pre.tolist(),g_post=g_post.tolist(),x=x.tolist(),
                           assignment=z.tolist(),family=families.tolist()))
    return result


def aggregate_worlds(config, worlds, checks):
    result = {}
    for metric in config['metrics']:
        rows = [world['metrics'][metric] for world in worlds]
        theta = [r['observed_theta_C'] for r in rows]
        variance = [r['conditional_variance'] for r in rows]
        b = [r['observed_audit_deviation_b'] for r in rows]
        residual = [r['observed_other_terms_r'] for r in rows]
        theta2=mean([x*x for x in theta]); b2=mean([x*x for x in b])
        r2=mean([x*x for x in residual]); cross=2*mean([x*y for x,y in zip(theta,residual)])
        checks.number(b2,theta2+r2+cross,f'{metric}/observed_cross_term_identity')
        algebra=dict(b_mean=mean(b),b_rms=math.sqrt(b2),theta_C_mean=mean(theta),
            theta_C_rms=math.sqrt(theta2),r_mean=mean(residual),r_rms=math.sqrt(r2),
            mean_b_squared=b2,mean_theta_C_squared=theta2,mean_r_squared=r2,
            twice_mean_theta_C_times_r=cross,identity_residual=b2-theta2-r2-cross)
        result[metric]=dict(world_count=len(rows),mean_conditional_variance=mean(variance),
            conditional_rms_scale=math.sqrt(mean(variance)),
            observed_theta_C_rms=math.sqrt(theta2),
            observed_theta_C_sample_sd=math.sqrt(sample_covariance(theta,theta)),
            observed_mean_square_over_mean_conditional_variance=theta2/mean(variance),
            conditional_variance_world_mean=math.fsum(variance)/len(rows)**2,
            conditional_sd_world_mean=math.sqrt(math.fsum(variance))/len(rows),
            family_variance_shares={family:math.fsum(r['families'][family]['variance_contribution']
                                  for r in rows)/math.fsum(variance) for family in config['families']},
            family_summed_variance_contributions={family:math.fsum(r['families'][family]['variance_contribution']
                                  for r in rows) for family in config['families']},
            mean_pre_variance_contribution=mean([math.fsum(f['weighted_pre_variance_contribution']
                                                       for f in r['families'].values()) for r in rows]),
            mean_post_variance_contribution=mean([math.fsum(f['weighted_post_variance_contribution']
                                                       for f in r['families'].values()) for r in rows]),
            mean_negative_twice_covariance_contribution=mean([math.fsum(f['weighted_negative_twice_covariance_contribution']
                                                       for f in r['families'].values()) for r in rows]),
            observed_algebra=algebra)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--primary',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'evidence/ASSIGNMENT_NOISE_INDEPENDENT_v01.json')
    args=parser.parse_args()
    config_path=ROOT/'protocol/assignment_noise_diagnostic_v01.json'
    config_sha=digest(config_path)
    assert config_sha == '950e1d8fea2ac80327383c9ce41ab597b50c02906624020d26662948d3e8e518'
    config=read(config_path)
    baseline_path=ROOT/'evidence/ASSIGNMENT_DIAGNOSTIC_BASELINE_v01.json'
    baseline=read(baseline_path)
    baseline_n=verify_hashes(baseline['sha256'])
    input_n=verify_hashes(config['input_sha256'])
    fixtures=fixture_checks()
    previous={row['world_key']:row for row in read(ROOT/'evidence/REPLICATION_EFFECT_RECOMPUTATION_v01.json')['worlds']}
    assert set(previous) == set(config['world_keys'])
    internal=Checks()
    worlds=[compute_world(config,key,previous,internal) for key in config['world_keys']]
    aggregate=aggregate_worlds(config,worlds,internal)
    # The independently computed results exist before reading the primary result.
    primary_check=None
    if args.primary:
        primary=read(args.primary)
        comparison=Checks()
        primary_worlds={row['world_key']:row for row in primary['worlds']}
        for world in worlds:
            comparison.tree(world,primary_worlds[world['world_key']],world['world_key'])
        comparison.tree(aggregate,primary['aggregate'],'aggregate')
        primary_check=dict(path=str(args.primary.resolve()),sha256=digest(args.primary),**comparison.result())
    verify_hashes(baseline['sha256'])
    result=dict(status='PASS' if args.primary else 'INDEPENDENT_COMPUTATION_READY_FOR_COMPARISON',
        created_utc=datetime.now(timezone.utc).isoformat(),
        diagnostic_type=config['analysis_type'],method='Assignment indicator covariance matrix quadratic form',
        formula='Cov(Z)=N/(N-1)*p*(1-p)*(I-11T/N); weighted contrast coefficient=1/16; family variance=coefficient^2*x_centeredT*Cov(Z)*x_centered',
        config_sha256=config_sha,input_hashes_verified=input_n,old_baseline_files_verified=baseline_n,
        baseline_sha256=digest(baseline_path),verifier_sha256=digest(__file__),
        fixture_checks=fixtures,internal_checks=internal.result(),primary_comparison=primary_check,
        execution=dict(project_analysis_imports=[],prediction_arms_read=['C','F'],new_models_loaded=False,
            inference=False,training=False,new_data_generated=False,research_assignments_resampled=False,
            p_values=False,confidence_intervals=False,E_counterfactual_relabeling=False),
        worlds=worlds,aggregate=aggregate,
        interpretation='Post-hoc descriptive conditional assignment variability only. Standardized contrasts are not tests. Mean-square ratio is not a causal fraction explained. Observed residual is bookkeeping using available synthetic C, not a deployable correction. No original pretraining contamination conclusion.')
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ['status','input_hashes_verified','old_baseline_files_verified','internal_checks','primary_comparison','aggregate']},indent=2))


if __name__ == '__main__':
    main()
