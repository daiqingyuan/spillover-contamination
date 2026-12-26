# Public copy (2026-12-23); the original, SHA-256 97e40a8bca515f3a5f3cafe63544ccfd787e8fe60aa53ecf067410a0ad7e9963, is not part of this release.
# A remark on publication is removed; only such text is changed.
"""Independent NumPy reconstruction of actual 06 policy predictions and scores.

Does not import the shipped scorer, aggregator, runner, Torch, or model code.
All eight development worlds and four families remain visible.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'evidence/colab_complement_completed_v01'
RUN_ID = 'complement_policy_v01_20261105T004310_480827Z'
POLICIES = ('E_original','E_complement','E_random')
MODELS = ('C','F')+POLICIES
FAMILIES = ('ar1','weekly','level_shift','variance_shift')
METRICS = ('scaled_mae','mae')
CELL_KEYS = ('own_pre','cross_pre','own_post','cross_post')
DESIGN_SHA = '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
CONFIG_SHA = 'a11af910ef60ecccfeadd571727d1b5d05cff4e28723408672aa498e72621a8f'
CHECKS = dict(numeric_values=0,boolean_or_identity_values=0,maximum_absolute_difference=0.0)
INPUTS = {}


def require(condition, message):
    if not condition: raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    path=Path(path)
    INPUTS[str(path.relative_to(ROOT))]=digest(path)
    return json.loads(path.read_text())


def npz(path):
    path=Path(path)
    INPUTS[str(path.relative_to(ROOT))]=digest(path)
    with np.load(path,allow_pickle=False) as archive:
        return {key:archive[key].copy() for key in archive.files}


def near(a,b,location):
    require(math.isfinite(float(a)) and math.isfinite(float(b)), 'Nonfinite '+location)
    difference=abs(float(a)-float(b))
    require(difference <= 2e-12*max(1.,abs(float(a)),abs(float(b))), 'Reconstruction mismatch: '+location)
    CHECKS['numeric_values']+=1
    CHECKS['maximum_absolute_difference']=max(CHECKS['maximum_absolute_difference'],difference)


def compare(computed,saved,location):
    if isinstance(computed,dict):
        for key,value in computed.items():
            require(key in saved,'Missing saved score: '+location+'/'+key)
            compare(value,saved[key],location+'/'+key)
    elif isinstance(computed,list):
        require(isinstance(saved,list) and len(computed)==len(saved),'Score array shape differs: '+location)
        for i,value in enumerate(computed):compare(value,saved[i],location+'/'+str(i))
    elif isinstance(computed,bool) or isinstance(computed,str) or computed is None:
        require(type(computed)==type(saved) and computed==saved,'Boolean/identity differs: '+location)
        CHECKS['boolean_or_identity_values']+=1
    elif isinstance(computed,(float,int,np.floating,np.integer)):
        near(computed,saved,location)
    else:raise TypeError(type(computed))


def selected_cells(array,mask,indices):
    """Direct unit selection; each family contains 8/8, overall 32/32."""
    own=indices[mask[indices]==1]
    cross=indices[mask[indices]==0]
    require(len(own)==len(cross)==len(indices)//2,'Unbalanced selected exposure policy')
    return dict(own_pre=float(array[0,own].mean()),cross_pre=float(array[0,cross].mean()),
                own_post=float(array[1,own].mean()),cross_post=float(array[1,cross].mean()))


def audit_weight(mask,indices):
    weights=np.zeros((2,64),dtype=np.float64)
    weights[0,indices]=(2*mask[indices].astype(np.float64)-1)/(len(indices)/2)
    weights[1]=-weights[0]
    return weights


def score(losses,masks,indices):
    indices=np.asarray(indices,dtype=np.int64)
    require(len(indices) in (16,64),'Incomplete analysis subset')
    singles={}
    for policy in POLICIES:
        mask=masks[policy]
        weight=audit_weight(mask,indices)
        difference=losses[policy]-losses['C']
        effect=selected_cells(difference,mask,indices)
        estimate=float(np.sum(weight*(losses[policy]-losses['F'])))
        common=float(np.sum(weight*(losses['C']-losses['F'])))
        remainder=-effect['cross_pre']-effect['own_post']+effect['cross_post']
        error=estimate-effect['own_pre']
        require(abs(error-common-remainder)<2e-12,'Independent single-policy decomposition failed')
        singles[policy]=dict(cell_losses={model:selected_cells(losses[model],mask,indices) for model in (policy,'C','F')},
            policy_effect_cells=effect,audit=estimate,own_pre_effect=effect['own_pre'],cross_pre_effect=effect['cross_pre'],
            own_post_effect=effect['own_post'],cross_post_effect=effect['cross_post'],theta_C=common,r=remainder,
            audit_minus_own_pre_effect=error,decomposition_identity_residual=error-common-remainder)
    pairs={}
    for method,second in [('complement','E_complement'),('random','E_random')]:
        a,b=singles['E_original'],singles[second]
        estimate=np.mean([a['audit'],b['audit']]).item()
        target=np.mean([a['own_pre_effect'],b['own_pre_effect']]).item()
        error=estimate-target
        common=np.mean([a['theta_C'],b['theta_C']]).item()
        remainder=np.mean([a['r'],b['r']]).item()
        cross=np.mean([a['cross_pre_effect'],b['cross_pre_effect']]).item()
        post=(a['own_post_effect']+b['own_post_effect']-a['cross_post_effect']-b['cross_post_effect'])/2
        require(abs(error-common-remainder)<2e-12 and abs(remainder+cross+post)<2e-12,'Pair decomposition failed')
        if method=='complement':
            require(abs(common)<2e-12,'Complement did not cancel common C contrast')
            free=float(np.sum(audit_weight(masks['E_original'],indices)*(losses['E_original']-losses[second]))/2)
            require(abs(estimate-free)<2e-12,'Complement F-free identity failed')
        mean_square=(a['audit_minus_own_pre_effect']**2+b['audit_minus_own_pre_effect']**2)/2
        gap=(a['audit_minus_own_pre_effect']-b['audit_minus_own_pre_effect'])**2/4
        require(abs(mean_square-error**2-gap)<2e-12,'Jensen identity failed')
        pairs[method]=dict(second_policy=second,audit_estimate=estimate,own_exposed_policy_average_effect=target,
            audit_bias=error,absolute_error=abs(error),squared_error=error**2,common_C_component=common,mean_r=remainder,
            cross_pre_policy_average_effect=cross,directed_post_effect=post,
            strict_opposite_point_sign=bool((estimate<0<target) or (target<0<estimate)),
            either_audit_or_reference_exact_zero=bool(estimate==0 or target==0),
            bias_decomposition_identity_residual=error-common-remainder,
            averaging_identity_not_performance_evidence=dict(mean_squared_single_policy_bias=mean_square,
                squared_pair_bias=error**2,jensen_gap=mean_square-error**2,quarter_squared_bias_difference=gap))
    return dict(unit_count=len(indices),family_count=len(indices)//16,
        independent_training_replicates_inferred_from_units=False,policies=singles,pairs=pairs,
        comparison=dict(squared_error_difference_complement_minus_random=pairs['complement']['squared_error']-pairs['random']['squared_error'],
            absolute_error_difference_complement_minus_random=pairs['complement']['absolute_error']-pairs['random']['absolute_error'],
            finite_reference_difference_complement_minus_random=pairs['complement']['own_exposed_policy_average_effect']-pairs['random']['own_exposed_policy_average_effect']))


def describe(values):
    x=np.asarray(values,dtype=np.float64)
    require(x.shape==(8,) and np.isfinite(x).all(),'Exactly eight worlds required')
    return dict(n_worlds=8,mean=float(x.mean()),sample_standard_deviation=float(x.std(ddof=1)),minimum=float(x.min()),maximum=float(x.max()))


def summarize(records):
    singles={}
    for policy in POLICIES:
        singles[policy]={key:describe([r['policies'][policy][key] for r in records]) for key in
            ('audit','own_pre_effect','cross_pre_effect','own_post_effect','cross_post_effect','theta_C','r','audit_minus_own_pre_effect')}
        singles[policy]['cell_losses']={model:{cell:describe([r['policies'][policy]['cell_losses'][model][cell] for r in records])
            for cell in CELL_KEYS} for model in (policy,'C','F')}
        errors=np.array([r['policies'][policy]['audit_minus_own_pre_effect'] for r in records])
        singles[policy].update(mean_absolute_error=float(np.abs(errors).mean()),root_mean_squared_error=float(np.sqrt(np.square(errors).mean())))
    pairs={}
    for method in ('complement','random'):
        parts=[r['pairs'][method] for r in records]
        pairs[method]={key:describe([p[key] for p in parts]) for key in
            ('audit_estimate','own_exposed_policy_average_effect','audit_bias','common_C_component','mean_r','cross_pre_policy_average_effect','directed_post_effect')}
        errors=np.array([p['audit_bias'] for p in parts])
        pairs[method].update(mean_absolute_error=float(np.abs(errors).mean()),root_mean_squared_error=float(np.sqrt(np.square(errors).mean())),
            strict_opposite_point_sign_worlds=sum(p['strict_opposite_point_sign'] for p in parts),
            either_audit_or_reference_exact_zero_worlds=sum(p['either_audit_or_reference_exact_zero'] for p in parts))
    return dict(policies=singles,pairs=pairs,comparison={key:describe([r['comparison'][key] for r in records]) for key in records[0]['comparison']},equal_world_weight=True)


def sanity_checks():
    z=np.tile(np.r_[np.zeros(8,dtype=np.int64),np.ones(8,dtype=np.int64)],4)
    masks={'E_original':z,'E_complement':1-z,'E_random':np.roll(z,3)}
    losses={m:np.ones((2,64),dtype=np.float64) for m in MODELS}
    no=score(losses,masks,np.arange(64))
    require(all(no['pairs'][m]['audit_bias']==0 for m in ('complement','random')),'Null fixture failed')
    for p in POLICIES:losses[p][0,masks[p]==1]-=.125
    direct=score(losses,masks,np.arange(64))
    require(all(direct['policies'][p]['own_pre_effect']==-.125 and direct['policies'][p]['audit']==-.125 for p in POLICIES),'Direct-only fixture failed')
    for p in POLICIES:losses[p][1,masks[p]==1]-=.125
    persistent=score(losses,masks,np.arange(64))
    require(all(persistent['policies'][p]['audit']==0 and persistent['policies'][p]['audit_minus_own_pre_effect']==.125 for p in POLICIES),'Persistent-effect fixture failed')
    require(all(persistent['pairs'][m]['either_audit_or_reference_exact_zero'] for m in ('complement','random')),'Exact-zero classification failed')
    require(not any(persistent['pairs'][m]['strict_opposite_point_sign'] for m in ('complement','random')),'Zero incorrectly classified as opposite')
    return 4


def reconstruct_world(world,backup):
    key=world['world_key'];data=ROOT/world['dataset_dir'];new=RUN/'scientific'/key
    evaluation=npz(data/'evaluation.npz')
    schedule=load(data/'schedule.json')
    families=np.asarray([unit['family'] for unit in schedule['units']])
    require(families.shape==(64,) and all(np.count_nonzero(families==f)==16 for f in FAMILIES),'Family membership mismatch')
    assignments=npz(ROOT/'data/controlled/complement_policy_v01'/key/'assignments.npz')
    masks={'E_original':assignments['original_Z'],**{p:assignments[p] for p in POLICIES[1:]}}
    require(np.array_equal(masks['E_original'],evaluation['assigned_target']) and np.array_equal(masks['E_complement'],1-masks['E_original']),'Policy assignment mismatch')
    for p,mask in masks.items():
        require(mask.shape==(64,) and np.isin(mask,[0,1]).all(),'Invalid assignment '+p)
        require(all(mask[families==family].sum()==8 for family in FAMILIES),'Family balance mismatch')
    target=np.stack([evaluation['pre_target'],evaluation['post_target']])
    scale=evaluation['scale_lag7_fixed_pre_context']
    require(target.dtype==np.float32 and target.shape==(2,64,16) and np.isfinite(target).all(),'Invalid target')
    require(scale.dtype==np.float32 and scale.shape==(64,) and (scale>0).all() and np.isfinite(scale).all(),'Invalid scale')
    computed_scale=np.abs(evaluation['pre_context'][:,7:]-evaluation['pre_context'][:,:-7]).mean(axis=1).astype(np.float32)
    require(np.array_equal(scale,computed_scale),'Frozen scale construction differs')
    predictions={}
    for model,old in [('C','C'),('F','F'),('E_original','E')]:
        path=ROOT/'evidence/colab_replication_completed_v01/scientific'/key/'evaluation'/(old+'_predictions.npz')
        saved=npz(path);require(set(saved)=={'median'},'Old prediction fields differ');predictions[model]=saved['median']
    for policy in POLICIES[1:]:
        path=new/'evaluation'/policy/'predictions.npz'
        require(digest(path)==backup['files'][str(path.relative_to(RUN))]['sha256'],'New prediction differs from final readback')
        saved=npz(path);require(set(saved)=={'median'},'New prediction fields differ');predictions[policy]=saved['median']
    losses={}
    for model,prediction in predictions.items():
        require(prediction.dtype==np.float32 and prediction.shape==(2,64,16) and np.isfinite(prediction).all(),'Invalid native prediction '+model)
        raw=np.abs(prediction.astype(np.float64)-target.astype(np.float64)).mean(axis=-1)
        losses[model]={'mae':raw,'scaled_mae':raw/scale.astype(np.float64)[None,:]}
    computed=dict(world_key=key,overall={},family_descriptive={f:{} for f in FAMILIES})
    for metric in METRICS:
        arrays={model:losses[model][metric] for model in MODELS}
        record=score(arrays,masks,np.arange(64));record['per_unit_losses']={model:arrays[model].tolist() for model in MODELS}
        computed['overall'][metric]=record
        for family in FAMILIES:computed['family_descriptive'][family][metric]=score(arrays,masks,np.flatnonzero(families==family))
    saved=load(new/'result.json')
    require(saved['batch_run_id']==RUN_ID and saved['status']=='passed','Wrong world result identity')
    compare(computed,saved,key)
    return computed,saved


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test-only',action='store_true');args=parser.parse_args()
    sanity=sanity_checks()
    if args.self_test_only:print(json.dumps({'independent_math_cases_passed':sanity}));return
    design=load(ROOT/'protocol/complement_policy_design_v01.json');config=load(ROOT/'protocol/complement_policy_execution_v01.json')
    require(digest(ROOT/'protocol/complement_policy_design_v01.json')==DESIGN_SHA and digest(ROOT/'protocol/complement_policy_execution_v01.json')==CONFIG_SHA,'Frozen design/execution changed')
    for name,entry in config['frozen_files'].items():require(digest(ROOT/name)==entry['sha256'] and (ROOT/name).stat().st_size==entry['bytes'],'Frozen input changed '+name)
    backup=load(RUN/'backup_manifest.json')
    require(backup['run_id']==RUN_ID and backup['final_full_readback_passed'] is True,'Final completed readback missing')
    batch=load(RUN/'scientific/batch_result.json')
    require(batch['batch_run_id']==RUN_ID and batch['completed_worlds']==8 and batch['status']=='passed','Incomplete batch')
    rows={w['world_key']:w for w in design['worlds']}
    require(len(rows)==8 and set(rows)==set(config['world_order']),'Eight-world membership differs')
    worlds=[]
    for key in config['world_order']:
        computed,saved=reconstruct_world(rows[key],backup);worlds.append(computed)
        embedded=next(w for w in batch['worlds'] if w['world_key']==key)
        require(embedded==saved,'Embedded batch world differs from actual world file')
    world_value_checks=dict(CHECKS)
    overall={metric:summarize([w['overall'][metric] for w in worlds]) for metric in METRICS}
    families={family:{metric:summarize([w['family_descriptive'][family][metric] for w in worlds]) for metric in METRICS} for family in FAMILIES}
    compare(overall,batch['overall'],'batch/overall');compare(families,batch['family_descriptive'],'batch/family_descriptive')
    findings={}
    for metric in METRICS:
        records=[w['overall'][metric] for w in worlds]
        summary=overall[metric]
        comp=summary['pairs']['complement'];random=summary['pairs']['random'];original=summary['policies']['E_original']
        findings[metric]=dict(original_single_policy_rmse=original['root_mean_squared_error'],
            complement_rmse=comp['root_mean_squared_error'],random_rmse=random['root_mean_squared_error'],
            rmse_reduction_fraction_vs_random=1-comp['root_mean_squared_error']/random['root_mean_squared_error'],
            complement_mae=comp['mean_absolute_error'],random_mae=random['mean_absolute_error'],
            smaller_absolute_error_worlds=[w['world_key'] for w in worlds if w['overall'][metric]['pairs']['complement']['absolute_error']<w['overall'][metric]['pairs']['random']['absolute_error']],
            larger_absolute_error_worlds=[w['world_key'] for w in worlds if w['overall'][metric]['pairs']['complement']['absolute_error']>w['overall'][metric]['pairs']['random']['absolute_error']],
            equal_absolute_error_worlds=[w['world_key'] for w in worlds if w['overall'][metric]['pairs']['complement']['absolute_error']==w['overall'][metric]['pairs']['random']['absolute_error']],
            complement_opposite_point_sign_worlds=[w['world_key'] for w in worlds if w['overall'][metric]['pairs']['complement']['strict_opposite_point_sign']],
            random_opposite_point_sign_worlds=[w['world_key'] for w in worlds if w['overall'][metric]['pairs']['random']['strict_opposite_point_sign']],
            complement_mean_finite_reference=comp['own_exposed_policy_average_effect']['mean'],random_mean_finite_reference=random['own_exposed_policy_average_effect']['mean'],
            complement_mean_audit=comp['audit_estimate']['mean'],random_mean_audit=random['audit_estimate']['mean'],
            complement_mean_bias=comp['audit_bias']['mean'],random_mean_bias=random['audit_bias']['mean'],
            mean_squared_error_difference=summary['comparison']['squared_error_difference_complement_minus_random']['mean'],
            complement_background_rms=float(np.sqrt(np.mean([r['pairs']['complement']['common_C_component']**2 for r in records]))),
            random_background_rms=float(np.sqrt(np.mean([r['pairs']['random']['common_C_component']**2 for r in records]))),
            complement_remainder_rms=float(np.sqrt(np.mean([r['pairs']['complement']['mean_r']**2 for r in records]))),
            random_remainder_rms=float(np.sqrt(np.mean([r['pairs']['random']['mean_r']**2 for r in records]))))
        findings[metric]['own_pre_policy_description']={policy:dict(
            improved_worlds=sum(r['policies'][policy]['own_pre_effect']<0 for r in records),
            mean_own_pre_effect=float(np.mean([r['policies'][policy]['own_pre_effect'] for r in records])),
            mean_world_relative_improvement_percent=float(np.mean([-r['policies'][policy]['own_pre_effect']/r['policies'][policy]['cell_losses']['C']['own_pre']*100 for r in records])))
            for policy in POLICIES}
    result=dict(status='passed_independent_prediction_and_score_reconstruction',created_utc=datetime.now(timezone.utc).isoformat(),
        source_run_id=RUN_ID,world_count=8,policies=POLICIES,metrics=METRICS,families=FAMILIES,
        independent_math_cases_passed=sanity,comparison_counts=CHECKS,world_score_comparison_counts=world_value_checks,
        numeric_comparison_scope='Every stored numeric world score, per-unit loss and all full/family batch summaries; embedded world records checked byte-derived JSON equality separately',
        actual_prediction_files=40,actual_prediction_scalars=81920,input_sha256=INPUTS,
        scientific_training_executed_by_auditor=False,model_inference_executed_by_auditor=False,
        shipped_scoring_modules_imported=False,independent_confirmation=False,confidence_intervals=None,p_values=None,power=None,
        findings=findings,overall=overall,family_descriptive=families,worlds=worlds,
        interpretation='Each pair has its own finite own-exposed policy-average reference. Eight previously viewed development worlds, shared historical E, genuinely trained second policies. Common-background cancellation and Jensen identity alone are not evidence of superior error.',
        auditor_sha256=digest(__file__))
    out=ROOT/'evidence/COMPLEMENT_EFFECT_AUDIT_v01.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['# 06号互补政策独立数值复算','',f'运行 `{RUN_ID}`。保存预测、冻结目标和原始尺度独立重算；没有调用发布评分器、聚合器、运行器或任何模型代码。',
        '',f"全部 {CHECKS['numeric_values']:,} 个数值比较通过，最大绝对差 {CHECKS['maximum_absolute_difference']:.3g}。40份真实原生float32预测共81,920个标量；损失计算先提升float64。8个世界、4个类别和2个指标全部保留。",'',
        '| 指标 | 原E单政策RMSE | 互补配对RMSE | 随机配对RMSE | 互补配对MAE | 随机配对MAE | 互补误差更小世界数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for metric in METRICS:
        x=findings[metric];lines.append(f"| {metric} | {x['original_single_policy_rmse']:.8f} | {x['complement_rmse']:.8f} | {x['random_rmse']:.8f} | {x['complement_mae']:.8f} | {x['random_mae']:.8f} | {len(x['smaller_absolute_error_worlds'])}/8 |")
    lines+=['','RMSE/MAE均衡量各方法审计值相对其自身有限政策参考的偏离；表内的原E和两种配对不共享同一个参考目标。没有置信区间、p值、功效或重复抽样。',
        '',f"在这8个已见开发世界中，互补配对相对等算力随机第二分配的偏离RMSE降低{findings['scaled_mae']['rmse_reduction_fraction_vs_random']*100:.2f}%（缩放MAE）和{findings['mae']['rmse_reduction_fraction_vs_random']*100:.2f}%（原始MAE）。两指标均7/8世界偏离更小，例外均为world_08；所有四类的RMSE也更低。互补配对没有审计/参考点符号反向，随机配对主指标world_05、world_06反向，原始MAE仅world_06反向。",
        '',f"新增E_complement与E_random各自在8/8世界都降低了自己实际曝光组的pre损失；缩放MAE的世界平均相对改善分别为{findings['scaled_mae']['own_pre_policy_description']['E_complement']['mean_world_relative_improvement_percent']:.4f}%和{findings['scaled_mae']['own_pre_policy_description']['E_random']['mean_world_relative_improvement_percent']:.4f}%。它们针对不同曝光组，不能据此比较同一组样本的训练收益。",
        '',f"主指标中随机配对的公共背景项RMS为{findings['scaled_mae']['random_background_rms']:.8f}，互补配对精确为0。两者剩余政策项RMS分别为{findings['scaled_mae']['random_remainder_rms']:.8f}和{findings['scaled_mae']['complement_remainder_rms']:.8f}，没有显示互补政策本身的剩余项更小。这里观察到的改进与背景项抵消机制一致；不将分解项的大小称为因果解释比例。",
        '', 'world_08保留为反例：原始MAE下，随机配对公共项约+0.010817与剩余项约−0.010035相抵，最终偏离约+0.000782；互补配对消去公共项后仍有约−0.009280的剩余偏离。因此公共项抵消不保证每个世界的总偏离都更小。',
        '', '## 所有世界的实际配对值','','| 世界 | 指标 | 互补审计 | 互补参考 | 互补偏离 | 随机审计 | 随机参考 | 随机偏离 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for w in sorted(worlds,key=lambda w:w['world_key']):
        for metric in METRICS:
            a=w['overall'][metric]['pairs']['complement'];b=w['overall'][metric]['pairs']['random']
            lines.append(f"| {w['world_key']} | {metric} | {a['audit_estimate']:.7f} | {a['own_exposed_policy_average_effect']:.7f} | {a['audit_bias']:.7f} | {b['audit_estimate']:.7f} | {b['own_exposed_policy_average_effect']:.7f} | {b['audit_bias']:.7f} |")
    lines+=['','## 全部类别','','类别只是同一训练世界内部的测量，不是额外独立训练重复。','','| 类别 | 指标 | 互补RMSE | 随机RMSE | 互补MAE | 随机MAE |','|---|---|---:|---:|---:|---:|']
    for family in FAMILIES:
        for metric in METRICS:
            p=families[family][metric]['pairs'];lines.append(f"| {family} | {metric} | {p['complement']['root_mean_squared_error']:.8f} | {p['random']['root_mean_squared_error']:.8f} | {p['complement']['mean_absolute_error']:.8f} | {p['random']['mean_absolute_error']:.8f} |")
    lines+=['','## 解释边界','','- 两种配对保留各自的有限政策平均参考，不能把不同参考的RMSE差解释成对同一个固定因果量的准确度比较。',
        '- 互补公共C/F背景项的抵消和两个单政策偏离平均的Jensen关系均独立核对；剩余跨单位/pre/post效应仍在。',
        '- 原8世界及原E/C/F结果在设计新政策之前已经看过，本轮属于机制开发；旧E同时参与两种配对，不是额外独立重复。',
        '- 已有新政策训练访问，不属于仅凭现成黑盒E/F输出恢复预训练效应；也没有验证真实Wikipedia预训练污染，也不是独立确认。',
        '- 本核验负责预测字节及数值重算。实际训练事件链、权重保存/重载和远端备份完整性由另一份独立完整性报告核查；不把JSON中的权重记录冒充本地张量验证。','']
    (ROOT/'evidence/COMPLEMENT_EFFECT_AUDIT_v01.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status=result['status'],comparison_counts=CHECKS,findings=findings),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
