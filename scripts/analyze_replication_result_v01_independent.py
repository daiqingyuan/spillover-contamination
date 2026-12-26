"""Independent, model-free numerical audit of eight saved replication worlds.

Imports no project scorer, runner or aggregator. Reads original float32 outputs,
computes float64 errors and world-level summaries, and checks the saved report.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/colab_replication_completed_v01'
OUT = ROOT / 'evidence/REPLICATION_EFFECT_RECOMPUTATION_v01.json'
EXPECTED_BATCH_SHA = '3f64ad969a74b8cab971af60cf9ad1abf5bf3bebe74fecff5f187ca2589515e2'
MODELS = ('F', 'C', 'E')
CELLS = ('target_pre', 'sentinel_pre', 'target_post', 'sentinel_post')
METRICS = ('scaled_mae', 'mae')
DIFFS = []
HASHES = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8*1024*1024), b''): h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def record(path, expected=None):
    path = Path(path)
    digest = sha(path)
    if expected is not None:
        assert digest == expected['sha256'], str(path)
        assert path.stat().st_size == expected['bytes'], str(path)
    HASHES[str(path.relative_to(ROOT))] = digest
    return digest


def compare(actual, saved, name):
    if isinstance(actual, dict):
        assert set(actual) <= set(saved), (name, set(actual)-set(saved))
        for key in actual: compare(actual[key], saved[key], name+'/'+key)
    elif isinstance(actual, list):
        assert len(actual) == len(saved), name
        for i, (a, s) in enumerate(zip(actual, saved)): compare(a, s, name+'/'+str(i))
    elif isinstance(actual, bool) or actual is None or isinstance(actual, str):
        assert actual == saved, (name, actual, saved)
    elif isinstance(actual, (int, float, np.number)):
        assert math.isfinite(float(actual)) and math.isfinite(float(saved)), name
        error = abs(float(actual)-float(saved))
        assert error <= 1e-12, (name, actual, saved, error)
        DIFFS.append(error)
    else: raise TypeError((name, type(actual)))


def contrast(cells):
    return cells['target_pre'] - cells['sentinel_pre'] - cells['target_post'] + cells['sentinel_post']


def decomposition(cells):
    delta = {k: cells['E'][k]-cells['C'][k] for k in CELLS}
    theta = {m: contrast({k: cells[m][k]-cells['F'][k] for k in CELLS}) for m in ('C','E')}
    bias = theta['E']-delta['target_pre']
    parts = dict(clean_comparison=theta['C'], sentinel_pre=-delta['sentinel_pre'],
                 target_post=-delta['target_post'], sentinel_post=delta['sentinel_post'])
    return dict(theta_C=theta['C'], theta_E=theta['E'], paired_training_policy_effects=delta,
                target_pre_policy_effect=delta['target_pre'], audit_minus_target_pre_effect=bias,
                deviation_components=parts, contrast_identity_residual=theta['E']-theta['C']-contrast(delta),
                deviation_identity_residual=bias-sum(parts.values()))


def metric_record(losses, assigned, families, subset):
    cells = {m: {} for m in MODELS}; heterogeneity = {}
    for period, t in [('pre',0), ('post',1)]:
        for label, z in [('target',1), ('sentinel',0)]:
            key = label+'_'+period
            ids = np.flatnonzero(subset & (assigned == z))
            assert len(ids)>0
            for m in MODELS: cells[m][key] = float(np.mean(losses[m][t, ids], dtype=np.float64))
            values = losses['E'][t,ids]-losses['C'][t,ids]
            heterogeneity[key] = dict(n_units=len(ids), improved_count=int(sum(values<0)),
                worsened_count=int(sum(values>0)), exact_tie_count=int(sum(values==0)),
                minimum=float(min(values)), maximum=float(max(values)), median=float(np.median(values)),
                unit_effects=[dict(unit_id=int(i), family=str(families[i]), E_minus_C=float(v)) for i,v in zip(ids,values)])
    assert cells['C']['target_pre']>0
    return dict(cell_losses=cells, decomposition=decomposition(cells),
        target_pre_relative_improvement_percent=100*(cells['C']['target_pre']-cells['E']['target_pre'])/cells['C']['target_pre'],
        unit_heterogeneity=heterogeneity)


def describe(values):
    assert len(values)==8 and all(math.isfinite(float(x)) for x in values)
    mean=math.fsum(values)/8
    sd=math.sqrt(math.fsum((x-mean)**2 for x in values)/7)
    return dict(n_worlds=8, mean=mean, sample_standard_deviation=sd,
                minimum=float(min(values)), maximum=float(max(values)), descriptive_mcse=sd/math.sqrt(8))


def summarize(worlds):
    assert len(worlds)==8
    cells={m:{k:describe([w['cell_losses'][m][k] for w in worlds]) for k in CELLS} for m in MODELS}
    ds=[w['decomposition'] for w in worlds]
    quantities=['theta_C','theta_E','target_pre_policy_effect','audit_minus_target_pre_effect']
    contrasts={k:describe([w[k] for w in ds]) for k in quantities}
    effects={k:describe([w['paired_training_policy_effects'][k] for w in ds]) for k in CELLS}
    components={k:describe([w['deviation_components'][k] for w in ds]) for k in ds[0]['deviation_components']}
    ref=[w['target_pre_policy_effect'] for w in ds]; audit=[w['theta_E'] for w in ds]
    bias=[w['audit_minus_target_pre_effect'] for w in ds]
    return dict(cell_losses=cells, contrasts=contrasts, paired_training_policy_effects=effects,
        deviation_components=components, mean_absolute_audit_deviation=math.fsum(abs(x) for x in bias)/8,
        root_mean_squared_audit_deviation=math.sqrt(math.fsum(x*x for x in bias)/8),
        target_pre_world_relative_improvement_percent=describe([w['target_pre_relative_improvement_percent'] for w in worlds]),
        target_pre_pooled_cell_relative_improvement_percent=100*(cells['C']['target_pre']['mean']-cells['E']['target_pre']['mean'])/cells['C']['target_pre']['mean'],
        reference_negative_worlds=sum(x<0 for x in ref), reference_positive_worlds=sum(x>0 for x in ref),
        reference_exact_zero_worlds=sum(x==0 for x in ref),
        strict_opposite_point_sign_worlds=sum((r<0<a) or (a<0<r) for r,a in zip(ref,audit)),
        either_reference_or_audit_exact_zero_worlds=sum(r==0 or a==0 for r,a in zip(ref,audit)))


def main():
    assert __debug__
    batch_path=ROOT/'protocol/controlled_replication_v01.json'; assert record(batch_path)==EXPECTED_BATCH_SHA
    batch=read(batch_path); backup=read(RUN/'backup_manifest.json')
    saved_path=RUN/'scientific/batch_result.json';record(saved_path,backup['files']['scientific/batch_result.json'])
    saved=read(saved_path)
    assert saved['status']=='passed' and saved['world_count']==saved['completed_worlds']==8
    assert saved['world_order']==batch['world_order'] and not saved['original_development_world_included']
    assert saved['development_only'] and not saved['independent_confirmation']
    assert saved['confidence_intervals'] is saved['p_values'] is None
    assert saved['batch_config_sha256']==EXPECTED_BATCH_SHA
    assert saved['aggregator_sha256']==record(ROOT/'scripts/aggregate_controlled_replication_v01.py')
    assert [w['world_key'] for w in saved['worlds']]==batch['world_order']
    expected={w['world_key']:w for w in batch['worlds']}; stored={w['world_key']:w for w in saved['worlds']}
    assert len(expected)==len(stored)==8
    computed=[]; per_world_check_counts={}
    for key in batch['world_order']:
        before=len(DIFFS);row=expected[key];config_path=ROOT/row['configuration'];c=read(config_path)
        assert record(config_path)==stored[key]['config_sha256']
        assert c['world_id']==row['world_id'] and c['training']['seed']==row['training_seed']
        assert c['arm_order']==row['arm_order'] and c['dataset_dir']==row['dataset_dir']
        for relative,entry in c['frozen_files'].items():record(ROOT/relative,entry)
        data=ROOT/row['dataset_dir'];schedule=read(data/'schedule.json');manifest=read(data/'manifest.json')
        assert manifest['config']['seed']==row['data_seed']
        folder=RUN/'scientific'/key
        for name in ['result.json','evaluation/scores.json','evaluation/predictions.npz']+[f'evaluation/{m}_predictions.npz' for m in MODELS]:
            record(folder/name,backup['files']['scientific/'+key+'/'+name])
        result=read(folder/'result.json')
        assert result['world_id']==row['world_id'] and result['status']=='passed'
        assert result['actual_optimizer_updates_per_arm']=={'C':96,'E':96}
        assert result['config_sha256']==sha(config_path)
        assert result['runner_sha256']==record(ROOT/'scripts/run_controlled_replication_world_v01.py')
        scores=read(folder/'evaluation/scores.json')
        assert scores['scoring_dtype']=='float64' and scores['confidence_intervals'] is scores['p_values'] is None
        with np.load(data/'evaluation.npz',allow_pickle=False) as f:ev={k:f[k].copy() for k in f.files}
        z=ev['assigned_target'];families=np.array([u['family'] for u in schedule['units']])
        assert np.array_equal(z,[u['assigned_target'] for u in schedule['units']]) and int(z.sum())==32
        assert np.array_equal([u['unit_id'] for u in schedule['units']],np.arange(64))
        scale=ev['scale_lag7_fixed_pre_context'];assert scale.dtype==np.float32 and np.isfinite(scale).all() and (scale>0).all()
        assert np.array_equal(np.mean(abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32),scale)
        target=np.stack([ev['pre_target'],ev['post_target']]).astype(np.float64)
        with np.load(folder/'evaluation/predictions.npz',allow_pickle=False) as f:
            assert set(f.files)==set(MODELS);pred={m:f[m].copy() for m in MODELS}
        losses={}
        for m,p in pred.items():
            assert p.dtype==np.float32 and p.shape==(2,64,16) and np.isfinite(p).all()
            with np.load(folder/f'evaluation/{m}_predictions.npz',allow_pickle=False) as f:
                assert set(f.files)=={'median'} and np.array_equal(p,f['median'])
            losses[m]=np.mean(abs(p.astype(np.float64)-target),axis=2,dtype=np.float64)
        world=dict(world_key=key,world_id=row['world_id'],data_seed=row['data_seed'],training_seed=row['training_seed'],arm_order=row['arm_order'],overall={},family_descriptive={})
        for metric in METRICS:
            l={m:a/scale.astype(np.float64)[None,:] for m,a in losses.items()} if metric=='scaled_mae' else losses
            rec=metric_record(l,z,families,np.ones(64,dtype=bool));world['overall'][metric]=rec
            compare(rec['cell_losses'],scores['overall'][metric]['cell_losses'],key+'/'+metric+'/scores/cells')
            compare(rec['decomposition'],scores['overall'][metric]['decomposition'],key+'/'+metric+'/scores/decomposition')
            compare({m:a.tolist() for m,a in l.items()},scores['overall'][metric]['per_unit_losses'],key+'/'+metric+'/scores/per_unit')
            for family in batch['world_template']['families']:
                assert int(sum((families==family)&(z==1)))==int(sum((families==family)&(z==0)))==8
                rec=metric_record(l,z,families,families==family);world['family_descriptive'].setdefault(family,{})[metric]=rec
                compare(rec['cell_losses'],scores['family_descriptive'][family][metric]['cell_losses'],key+'/'+family+'/'+metric+'/scores/cells')
                compare(rec['decomposition'],scores['family_descriptive'][family][metric]['decomposition'],key+'/'+family+'/'+metric+'/scores/decomposition')
        compare(world,stored[key],key+'/saved_batch_world')
        computed.append(world);per_world_check_counts[key]=len(DIFFS)-before
    overall={m:summarize([w['overall'][m] for w in computed]) for m in METRICS}
    by_family={f:{m:summarize([w['family_descriptive'][f][m] for w in computed]) for m in METRICS} for f in batch['world_template']['families']}
    compare(overall,saved['overall'],'saved_batch/overall');compare(by_family,saved['family_descriptive'],'saved_batch/family')
    output=dict(status='passed_independent_eight_world_saved_prediction_recomputation',created_utc=datetime.now(timezone.utc).isoformat(),
        run_id=backup['run_id'],development_only=True,independent_worlds=8,original_development_world_included=False,
        imported_project_modules=[],new_model_execution=False,new_data_generated=False,confidence_intervals=None,p_values=None,
        numeric_values_checked=len(DIFFS),maximum_absolute_difference=max(DIFFS),per_world_numeric_checks=per_world_check_counts,
        world_order=batch['world_order'],worlds=computed,overall=overall,family_descriptive=by_family,
        input_hashes=HASHES,analyzer_sha256=sha(__file__),
        audit_scope='Raw saved predictions, fixed data and scores; final weight bytes and training integrity belong to a separate audit. No model re-execution.',
        interpretation='Exploratory paired label-replacement results conditional on one DGP/model; no original-pretraining contamination or confirmatory inference.')
    OUT.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=output['status'],numeric_values_checked=len(DIFFS),maximum_absolute_difference=max(DIFFS),
        overall_scaled={k:v for k,v in overall['scaled_mae'].items() if k not in ['cell_losses','deviation_components']},
        per_world=[dict(world=w['world_key'],**{k:w['overall']['scaled_mae']['decomposition'][k] for k in ['target_pre_policy_effect','theta_E','theta_C','audit_minus_target_pre_effect']},relative_improvement=w['overall']['scaled_mae']['target_pre_relative_improvement_percent']) for w in computed]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
