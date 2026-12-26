"""Independent four-base native-prediction reconstruction and gate audit.

Imports only the prior independent arithmetic helper, never a released scorer.
All eight G cells and eighty prediction archives are mandatory. T is never
counted twice for the pre-period correction target. No model execution.
"""
import csv
from datetime import datetime,timezone
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
import audit_spillover_correction_part1_effects_v01 as independent

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_INDEPENDENT_AUDIT_v01.json'
SAVED=ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_RESULT_v01.json'
METRICS=independent.METRICS;SCOPES=('all',)+independent.FAMILIES
PERIODS=independent.PERIODS;MODELS=independent.MODELS;ALLOWED=independent.ALLOWED
require=independent.require;read=independent.read;arrays=independent.arrays;compare=independent.compare

def rms(values):
    require(len(values)==4 and all(math.isfinite(float(x)) for x in values),'Exactly four finite base-world values required')
    return math.sqrt(math.fsum(float(x)*float(x) for x in values)/4)

def summarize(worlds):
    roster={(w['base_world'],w['group_level']) for w in worlds}
    require(len(worlds)==8 and roster=={(f'base_{b:02d}',g) for b in range(1,5) for g in (0,1)},'Incomplete or duplicate four-base panel')
    grid={};mapping={}
    for g in (0,1):
        rows=sorted((w for w in worlds if w['group_level']==g),key=lambda w:w['base_world'])
        grid[str(g)]={};mapping[str(g)]={}
        for metric in METRICS:
            grid[str(g)][metric]={};mapping[str(g)][metric]={}
            for scope in SCOPES:
                s=[w['scores'][metric][scope] for w in rows]
                pre=[x['pre_only_bias'] for x in s];corrected=[x['local00_bias'] for x in s]
                pr=rms(pre);cr=rms(corrected)
                did={t:dict(rmse=rms([x['original_did'][t]['bias'] for x in s]),
                    mean_bias=math.fsum(x['original_did'][t]['bias'] for x in s)/4) for t in ('low_T','high_T')}
                grid[str(g)][metric][scope]=dict(pre_only_rmse=pr,local00_rmse=cr,
                    relative_rmse_reduction=None if pr==0 else (pr-cr)/pr,
                    improved_bases=sum(abs(c)<abs(p) for p,c in zip(pre,corrected)),
                    ties=sum(abs(c)==abs(p) for p,c in zip(pre,corrected)),
                    pre_only_mean_bias=math.fsum(pre)/4,local00_mean_bias=math.fsum(corrected)/4,
                    mean_reference=math.fsum(x['reference'] for x in s)/4,original_did=did)
                mapping[str(g)][metric][scope]={period:rms([w['same_state_mapping'][metric][scope][period]['rms'] for w in rows]) for period in PERIODS}
    high=grid['1']['scaled_mae']['all'];raw=grid['1']['mae']['all']
    worsening=[]
    for g in (0,1):
        for family in independent.FAMILIES:
            value=grid[str(g)]['scaled_mae'][family]
            if value['local00_rmse']>value['pre_only_rmse']*1.10:worsening.append(dict(G=g,family=family))
    max_mapping=max(mapping[str(g)]['scaled_mae'][scope]['pre'] for g in (0,1) for scope in SCOPES)
    checks={
        'high_G_relative_rmse_reduction_at_least_half':high['relative_rmse_reduction'] is not None and high['relative_rmse_reduction']>=.5,
        'high_G_corrected_rmse_at_most_005':high['local00_rmse']<=.005,
        'high_G_at_least_three_improved_bases':high['improved_bases']>=3,
        'high_G_raw_mae_rmse_improves':raw['local00_rmse']<raw['pre_only_rmse'],
        'no_scaled_family_worsening_over_ten_percent':not worsening,
        'pre_same_state_mapping_rms_at_most_005':max_mapping<=.005}
    return dict(grid=grid,pooled_same_state_mapping=mapping,family_worsening=worsening,
        max_primary_mapping_rms=max_mapping,gate_checks=checks,development_gate_passed=all(checks.values()))

def fixture_worlds(pre=.02,corrected=.004,mapping=.003):
    worlds=[]
    for b in range(1,5):
        for g in (0,1):
            scores={};maps={}
            for metric in METRICS:
                scores[metric]={};maps[metric]={}
                for scope in SCOPES:
                    scores[metric][scope]=dict(pre_only_bias=pre,local00_bias=corrected,reference=-.03,
                        original_did={t:dict(bias=.025) for t in ('low_T','high_T')})
                    maps[metric][scope]={p:dict(rms=mapping) for p in PERIODS}
            worlds.append(dict(base_world=f'base_{b:02d}',group_level=g,scores=scores,same_state_mapping=maps))
    return worlds

def self_tests():
    passed=independent.self_tests()
    good=summarize(fixture_worlds());require(good['development_gate_passed'],'Passing gate fixture');passed.append('all_frozen_gates_pass')
    zero=summarize(fixture_worlds(pre=0.,corrected=0.));require(zero['grid']['1']['scaled_mae']['all']['relative_rmse_reduction'] is None and not zero['development_gate_passed'],'Zero baseline/tie');passed.append('zero_baseline_and_ties')
    w=fixture_worlds();w[0]['scores']['scaled_mae']['ar1']['local00_bias']=.2
    require(not summarize(w)['gate_checks']['no_scaled_family_worsening_over_ten_percent'],'Low-G family worsening guard');passed.append('either_G_family_guard')
    require(summarize(fixture_worlds(mapping=.005))['gate_checks']['pre_same_state_mapping_rms_at_most_005'] and not summarize(fixture_worlds(mapping=.005001))['gate_checks']['pre_same_state_mapping_rms_at_most_005'],'Mapping threshold');passed.append('mapping_boundary')
    w=fixture_worlds();w[1]['scores']['scaled_mae']['all']['local00_bias']=.03
    require(summarize(w)['gate_checks']['high_G_at_least_three_improved_bases'],'Three improved bases')
    w[3]['scores']['scaled_mae']['all']['local00_bias']=.03
    require(not summarize(w)['gate_checks']['high_G_at_least_three_improved_bases'],'Two improved bases');passed.append('strict_three_of_four')
    try:summarize(fixture_worlds()[:-1])
    except RuntimeError:passed.append('partial_panel_rejected')
    else:raise RuntimeError('Partial panel fixture failed')
    return passed

def write_csv(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    require(not OUT.exists(),'Preserve prior independent audit')
    fixtures=self_tests();saved=read(SAVED)
    for part in (1,2):
        integrity=read(ROOT/f'evidence/SPILLOVER_CORRECTION_PART{part}_RESULT_INTEGRITY_v01.json')
        audit=read(ROOT/f'evidence/SPILLOVER_CORRECTION_PART{part}_EFFECT_AUDIT_v01.json')
        require(integrity['status']=='passed_independent_local_nonweight_and_runtime_evidence_integrity' and 'passed_independent_part' in audit['status'],'Both prior part audits required')
    worlds=[];prediction_scalars=0;effect_rows=[];mapping_rows=[]
    for part in (1,2):
        run=ROOT/f'evidence/colab_spillover_correction_part{part}_completed_v01'
        config=read(ROOT/f'protocol/spillover_correction_execution_v01_part{part}.json')
        batch=read(run/'scientific/batch_result.json')
        require(batch['part_id']==part and batch['new_policy_count']==36 and batch['actual_total_optimizer_updates']==3456,'Part result denominator')
        for world in config['worlds']:
            key=world['world_key'];folder=run/'scientific'/key;data=ROOT/world['dataset_dir']
            cell=read(folder/'result.json');sealed=read(folder/'candidate.json')
            ev=arrays(data/'evaluation.npz');assignment=arrays(data/'assignments.npz')
            masks={('E_original' if k=='original_Z' else k):v for k,v in assignment.items()}
            target=np.stack([ev[p+'_target'] for p in PERIODS]).astype(np.float64);scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64)
            losses={}
            def add_model(model):
                nonlocal prediction_scalars
                archive=arrays(folder/'evaluation'/model/'predictions.npz');require(set(archive)=={'median'},'Prediction fields differ')
                pred=archive['median'];require(pred.dtype==np.float32 and pred.shape==(3,64,16) and np.isfinite(pred).all(),'Prediction native shape/dtype')
                prediction_scalars+=pred.size
                raw=np.sum(np.abs(target-pred.astype(np.float64)),axis=2)/16
                losses[model]=dict(mae=raw,scaled_mae=raw/scale[None,:])
            for model in ALLOWED:add_model(model)
            candidate={metric:independent.candidate({m:losses[m][metric] for m in ALLOWED},masks) for metric in METRICS}
            compare(candidate,sealed['values'],key+'/six_E_candidate')
            for model in MODELS:
                if model not in losses:add_model(model)
            computed=dict(scores={},same_state_mapping={},absolute_losses={})
            for metric in METRICS:
                s,mapping,absolute=independent.reference(candidate[metric],{m:losses[m][metric] for m in MODELS},masks)
                computed['scores'][metric]=s;computed['same_state_mapping'][metric]=mapping;computed['absolute_losses'][metric]=absolute
                for scope,value in s.items():
                    for method,estimate,bias in [('pre_only',value['pre_only'],value['pre_only_bias']),('local00',value['local00'],value['local00_bias'])]:
                        effect_rows.append(dict(world_key=key,base_world=world['base_world'],G=world['group_level'],T='shared_pre',metric=metric,scope=scope,method=method,estimate=estimate,reference=value['reference'],bias=bias))
                    for t,value_did in value['original_did'].items():effect_rows.append(dict(world_key=key,base_world=world['base_world'],G=world['group_level'],T=t,metric=metric,scope=scope,method='original_did',estimate=value_did['estimate'],reference=value['reference'],bias=value_did['bias']))
                for scope in SCOPES:
                    for period in PERIODS:mapping_rows.append(dict(world_key=key,base_world=world['base_world'],G=world['group_level'],metric=metric,scope=scope,period=period,**mapping[scope][period]))
            for name in computed:compare(computed[name],cell[name],key+'/'+name)
            final_world=next(w for w in saved['worlds'] if w['world_key']==key)
            compare({k:computed[k] for k in computed},{k:final_world[k] for k in computed},key+'/final_embedded_scores')
            worlds.append(dict(world_key=key,base_world=world['base_world'],group_level=world['group_level'],**computed))
    result=summarize(worlds)
    for name,value in result.items():compare(value,saved[name],'combined/'+name)
    require(prediction_scalars==245760 and len(effect_rows)==320 and len(mapping_rows)==240,'Complete denominator mismatch')
    require(saved['independent_base_worlds']==4 and saved['training_cells']==8 and saved['actual_total_optimizer_updates']==6912
        and saved['T_not_counted_as_independent'] is True and saved['statistical_confirmation_claimed'] is False,'Final scope mismatch')
    require('torch' not in sys.modules,'Model runtime imported')
    grid_rows=[]
    for g in (0,1):
        for metric in METRICS:
            for scope in SCOPES:
                v=result['grid'][str(g)][metric][scope]
                grid_rows.append(dict(G=g,metric=metric,scope=scope,**{k:value for k,value in v.items() if k!='original_did'},
                    original_did_low_T_rmse=v['original_did']['low_T']['rmse'],original_did_high_T_rmse=v['original_did']['high_T']['rmse']))
    write_csv(ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_INDEPENDENT_GRID_v01.csv',grid_rows)
    write_csv(ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_INDEPENDENT_WORLDS_v01.csv',effect_rows)
    write_csv(ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_INDEPENDENT_MAPPING_v01.csv',mapping_rows)
    report=dict(status='passed_independent_four_base_native_prediction_and_gate_reconstruction',verified_utc=datetime.now(timezone.utc).isoformat(),
        independent_base_worlds=4,dependent_training_cells=8,native_prediction_arrays=80,native_prediction_scalars=prediction_scalars,
        checks=independent.CHECKS,analytic_fixtures_passed=fixtures,grid_rows=len(grid_rows),effect_rows=len(effect_rows),mapping_rows=len(mapping_rows),
        exact_gate_decisions_match_saved=True,T_not_duplicated_for_pre_effect=True,new_model_execution=False,
        interpretation='Oracle known-twin four-base development gate only; same-state stability cannot exclude common global interference.',
        independent_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/audit_spillover_correction_part1_effects_v01.py']},
        result=result,input_sha256=independent.INPUTS)
    with OUT.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['input_sha256','result']},indent=2))

if __name__=='__main__':main()
