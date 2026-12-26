"""Post-hoc saved-prediction decomposition of family degradation.

No model imports, fits, new inference, exclusion-adjusted score, or gate changes.
All eight cells, families, periods and both metrics remain in the output tables.
"""
from datetime import datetime,timezone
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/CORRECTION_FAMILY_DIAGNOSTIC_v01.json'
MODELS=('F','C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')
PERIODS=('pre','post','repeat');METRICS=('mae','scaled_mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
INPUTS={}

def require(ok,message):
    if not ok:raise RuntimeError(message)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    INPUTS[str(path.relative_to(ROOT))]=digest(path);return json.loads(path.read_text())
def archive(path):
    INPUTS[str(path.relative_to(ROOT))]=digest(path)
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def table(path,rows):
    with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def l1_parts(control,other,target):
    rc=control-target;ro=other-target;shift=other-control
    direct=np.abs(rc)-np.abs(ro)
    above=(rc>=0)&(ro>=0);below=(rc<=0)&(ro<=0)&~above
    crossing=~above&~below
    parts={
        'above':np.where(above,-shift,0.),
        'below':np.where(below,shift,0.),
        'crossing':np.where(crossing,direct,0.)}
    require(np.allclose(sum(parts.values()),direct,rtol=1e-12,atol=1e-12),'L1 crossing decomposition')
    return direct,parts,dict(above=above,below=below,crossing=crossing),shift,rc,ro

def summaries(values,indices,scope,scales):
    out={}
    for metric in METRICS:
        denominator=np.ones(len(indices)) if metric=='mae' else scales[indices]
        sub={name:a[indices]/denominator[:,None] for name,a in values.items()}
        unit={name:a.mean(axis=1) for name,a in sub.items()}
        means={name:float(a.mean()) for name,a in sub.items()}
        require(abs(means['local_bias']-means['pre_bias']-means['adjustment'])<1e-11,'Bias change identity')
        out[metric]=(sub,unit,means)
    return out

def self_tests():
    c=np.array([[3.,-3.,-3.,3.,0.,0.]]);m=np.array([[4.,-4.,2.,-2.,1.,-1.]]);y=np.zeros_like(c)
    direct,parts,classes,*_=l1_parts(c,m,y)
    require(np.array_equal(direct,np.array([[-1.,-1.,1.,1.,-1.,-1.]])),'L1 fixture truth')
    require(sum(int(x.sum()) for x in classes.values())==6,'Partition fixture')
    C=np.array([[2.,2.],[2.,2.]]);V=np.array([[1.,1.],[3.,3.]]);M=np.array([[3.,3.],[1.,1.]])
    b=C-V;new=C-M;adjust=V-M
    require(np.array_equal(new-b,adjust),'Unit-horizon identity fixture')
    vals={'pre_bias':b,'local_bias':new,'adjustment':adjust}
    s=summaries(vals,np.arange(2),'all',np.array([1.,4.]))
    require(abs(s['mae'][2]['pre_bias'])<1e-15 and s['scaled_mae'][2]['pre_bias']>.3,'Scale reweighting fixture')
    for metric in METRICS:
        pixels,units,mean=s[metric]
        for name in vals:require(abs(float(units[name].mean())-mean[name])<1e-12 and abs(float(pixels[name].mean(axis=0).mean())-mean[name])<1e-12,'Aggregation fixture')
    return ['l1_above_below_crossing_boundaries','unit_horizon_bias_identity','fixed_scale_reweighting','unit_horizon_aggregation']

def main():
    require(not OUT.exists(),'Do not overwrite diagnostic')
    fixtures=self_tests();design=read(ROOT/'protocol/spillover_correction_design_v01.json')
    combined=read(ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_RESULT_v01.json')
    baseline=read(ROOT/'evidence/SPILLOVER_CORRECTION_DIAGNOSTIC_BASELINE_v01.json')['sha256']
    for name,h in baseline.items():require(digest(ROOT/name)==h,'Prior artifact changed: '+name)
    unit_rows=[];horizon_rows=[];family_rows=[];pixel_rows=[];cell_arrays={};prediction_count=0
    scopes={'all':np.arange(64),**{f:np.arange(j*16,(j+1)*16) for j,f in enumerate(FAMILIES)}}
    numeric_reconstructions=0;max_error=0.
    for world in design['worlds']:
        key=world['world_key'];data=ROOT/world['dataset_dir'];run=ROOT/f"evidence/colab_spillover_correction_part{world['part_id']}_completed_v01/scientific"/key
        ev=archive(data/'evaluation.npz');masks=archive(data/'assignments.npz');masks['E_original']=masks.pop('original_Z')
        y=np.stack([ev[p+'_target'] for p in PERIODS]).astype(np.float64);scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64)
        pred={}
        for model in MODELS:
            a=archive(run/'evaluation'/model/'predictions.npz');require(set(a)=={'median'},'Prediction archive fields')
            p=a['median'];require(p.shape==(3,64,16) and p.dtype==np.float32 and np.isfinite(p).all(),'Native prediction differs')
            pred[model]=p.astype(np.float64);prediction_count+=1
        selected=[];vselected=[]
        for unit in range(64):
            candidates=[f'E_P{k}' for k in range(4) if masks[f'E_P{k}'][unit]==masks[f'E_P{k}'][unit^1]==0]
            require(len(candidates)==1,'Unique M00 source')
            selected.append(candidates[0]);vselected.append('E_complement' if masks['E_original'][unit] else 'E_original')
        M=np.stack([pred[selected[i]][:,i,:] for i in range(64)],axis=1)
        V=np.stack([pred[vselected[i]][:,i,:] for i in range(64)],axis=1)
        C=pred['C'];F=pred['F'];base=dict(world_key=key,base_world=world['base_world'],G=world['group_level'])
        cell_arrays[key]=dict(base=base,scale=scale,selected=selected,vselected=vselected,periods={})
        saved=next(w for w in combined['worlds'] if w['world_key']==key)
        for t,period in enumerate(PERIODS):
            bnew,parts,classes,shift,rc,rm=l1_parts(C[t],M[t],y[t])
            bpre=np.abs(C[t]-y[t])-np.abs(V[t]-y[t])
            values=dict(pre_bias=bpre,local_bias=bnew,adjustment=np.abs(V[t]-y[t])-np.abs(M[t]-y[t]),
                C_loss=np.abs(C[t]-y[t]),M00_loss=np.abs(M[t]-y[t]),V_loss=np.abs(V[t]-y[t]),F_loss=np.abs(F[t]-y[t]),
                C_minus_F=np.abs(C[t]-y[t])-np.abs(F[t]-y[t]),M00_minus_F=np.abs(M[t]-y[t])-np.abs(F[t]-y[t]),
                V_minus_F=np.abs(V[t]-y[t])-np.abs(F[t]-y[t]),**{'l1_'+k:v for k,v in parts.items()})
            cell_arrays[key]['periods'][period]=values
            for scope,indices in scopes.items():
                for metric,(pixels,units,means) in summaries(values,indices,scope,scale).items():
                    fixed={**base,'period':period,'scope':scope,'metric':metric}
                    row=dict(**fixed,**means,scale_min=float(scale[indices].min()),scale_max=float(scale[indices].max()),scale_mean=float(scale[indices].mean()),
                        pred_M00_minus_C_mean=float(shift[indices].mean()),pred_M00_minus_C_rms=float(np.sqrt(np.mean(shift[indices]**2))),
                        above_fraction=float(classes['above'][indices].mean()),below_fraction=float(classes['below'][indices].mean()),crossing_fraction=float(classes['crossing'][indices].mean()),
                        C_signed_error_mean=float(rc[indices].mean()),M00_signed_error_mean=float(rm[indices].mean()),
                        unit_local_abs_sum=float(np.abs(units['local_bias']).sum()),unit_local_signed_sum=float(units['local_bias'].sum()),
                        max_abs_unit_local=float(np.abs(units['local_bias']).max()))
                    family_rows.append(row)
                    for h in range(16):horizon_rows.append(dict(**fixed,horizon=h+1,**{k:float(v[:,h].mean()) for k,v in pixels.items()}))
                    if period=='pre':
                        for name,saved_name in [('pre_bias','pre_only_bias'),('local_bias','local00_bias')]:
                            err=abs(means[name]-saved['scores'][metric][scope][saved_name]);require(err<1e-11,'Original score reconstruction');max_error=max(max_error,err);numeric_reconstructions+=1
                if scope!='all':continue
                for metric,(pixels,units,means) in summaries(values,indices,scope,scale).items():
                    for i in range(64):
                        unit_rows.append(dict(**base,period=period,metric=metric,unit=i,pair=i//2,family=FAMILIES[i//16],M00_policy=selected[i],V_policy=vselected[i],scale=float(scale[i]),
                            **{name:float(v[i]) for name,v in units.items()},
                            pred_M00_minus_C_mean=float(shift[i].mean()),pred_M00_minus_C_rms=float(np.sqrt(np.mean(shift[i]**2))),
                            C_signed_error_mean=float(rc[i].mean()),M00_signed_error_mean=float(rm[i].mean()),crossing_count=int(classes['crossing'][i].sum())))
                    focus=(world['base_world']=='base_02' and world['group_level']==0) or world['group_level']==1
                    if focus and period=='pre':
                        wanted=range(16,32) if world['group_level']==0 else range(16)
                        for i in wanted:
                            for h in range(16):pixel_rows.append(dict(**base,period=period,metric=metric,unit=i,pair=i//2,family=FAMILIES[i//16],horizon=h+1,M00_policy=selected[i],V_policy=vselected[i],scale=float(scale[i]),
                                target=float(y[t,i,h]),pred_C=float(C[t,i,h]),pred_M00=float(M[t,i,h]),pred_V=float(V[t,i,h]),
                                **{name:float(v[i,h]) for name,v in pixels.items()},crosses_target=bool(classes['crossing'][i,h])))
    # Exact influence/normalization attribution. These are diagnostic summaries,
    # never exclusion-adjusted replacement results or independent sample counts.
    focus_report={}
    for key,scope in [('world_03','weekly'),('world_02','ar1'),('world_04','ar1'),('world_06','ar1'),('world_08','ar1')]:
        d=cell_arrays[key];indices=scopes[scope];values=d['periods']['pre'];report={}
        for metric,(pixels,unit,means) in summaries(values,indices,scope,d['scale']).items():
            absorder=np.argsort(-np.abs(unit['local_bias']));changeorder=np.argsort(-np.abs(unit['adjustment']))
            total_abs=float(np.abs(unit['local_bias']).sum())
            top=[]
            for rank in range(4):
                j=int(absorder[rank]);i=int(indices[j]);top.append(dict(unit=i,pair=i//2,scale=float(d['scale'][i]),M00_policy=d['selected'][i],V_policy=d['vselected'][i],pre_bias=float(unit['pre_bias'][j]),local_bias=float(unit['local_bias'][j]),adjustment=float(unit['adjustment'][j]),mean_contribution=float(unit['local_bias'][j]/len(indices)),abs_mass_share=0. if total_abs==0 else float(abs(unit['local_bias'][j])/total_abs)))
            pairrows=[]
            for pair in sorted(set(int(i//2) for i in indices)):
                pos=[j for j,i in enumerate(indices) if i//2==pair]
                pairrows.append(dict(pair=pair,pre_contribution=float(unit['pre_bias'][pos].sum()/len(indices)),local_contribution=float(unit['local_bias'][pos].sum()/len(indices)),adjustment_contribution=float(unit['adjustment'][pos].sum()/len(indices))))
            loo_local=[float((unit['local_bias'].sum()-unit['local_bias'][j])/(len(indices)-1)) for j in range(len(indices))]
            loo_pre=[float((unit['pre_bias'].sum()-unit['pre_bias'][j])/(len(indices)-1)) for j in range(len(indices))]
            report[metric]=dict(means=means,top_four_abs_local_units=top,
                top_four_abs_mass_fraction=0. if total_abs==0 else float(np.abs(unit['local_bias'][absorder[:4]]).sum()/total_abs),
                largest_adjustment_unit=int(indices[int(changeorder[0])]),pairs=pairrows,
                leave_one_unit_out_diagnostic=dict(local_bias_min=min(loo_local),local_bias_max=max(loo_local),pre_bias_min=min(loo_pre),pre_bias_max=max(loo_pre),all_local_same_sign=all(x>0 for x in loo_local) or all(x<0 for x in loo_local),scope='Descriptive influence only; no repaired/excluded score'),
                local_bias_by_horizon=pixels['local_bias'].mean(axis=0).tolist(),pre_bias_by_horizon=pixels['pre_bias'].mean(axis=0).tolist(),
                local_bias_by_M00_policy={p:float(unit['local_bias'][[j for j,i in enumerate(indices) if d['selected'][i]==p]].sum()/len(indices)) for p in ['E_P0','E_P1','E_P2','E_P3']})
        rawmean=report['mae']['means']['local_bias'];scaledmean=report['scaled_mae']['means']['local_bias']
        rawunit=values['local_bias'][indices].mean(axis=1);weights=1/d['scale'][indices]
        scale_cov=float(np.mean((rawunit-rawunit.mean())*(weights-weights.mean())))
        require(abs(scaledmean-rawmean*weights.mean()-scale_cov)<1e-12,'Scale covariance identity')
        report['scale_attribution']=dict(raw_bias_mean=rawmean,mean_inverse_scale=float(weights.mean()),raw_times_mean_weight=float(rawmean*weights.mean()),covariance_term=scale_cov,scaled_bias_mean=scaledmean,
            scale_min=float(d['scale'][indices].min()),scale_max=float(d['scale'][indices].max()))
        focus_report[key+'/'+scope]=report
    table(ROOT/'evidence/CORRECTION_FAMILY_UNITS_v01.csv',unit_rows)
    table(ROOT/'evidence/CORRECTION_FAMILY_HORIZONS_v01.csv',horizon_rows)
    table(ROOT/'evidence/CORRECTION_FAMILY_SUMMARY_v01.csv',family_rows)
    table(ROOT/'evidence/CORRECTION_FAMILY_FOCUS_PIXELS_v01.csv',pixel_rows)
    require(prediction_count==80 and len(unit_rows)==3072 and len(horizon_rows)==3840 and len(family_rows)==240 and len(pixel_rows)==2560,'Diagnostic output dimensions')
    require('torch' not in sys.modules,'No model runtime allowed')
    for name,h in baseline.items():require(digest(ROOT/name)==h,'Prior artifact changed after diagnostic: '+name)
    result=dict(status='completed_posthoc_family_degradation_diagnostic',created_utc=datetime.now(timezone.utc).isoformat(),
        role='Post-hoc mechanism localization; no causal identification or repair claim',prior_frozen_files_preserved=len(baseline),native_prediction_arrays=80,
        all_worlds=8,independent_base_worlds=4,periods=list(PERIODS),metrics=list(METRICS),scopes=['all',*FAMILIES],
        row_counts=dict(units=len(unit_rows),horizons=len(horizon_rows),summary=len(family_rows),focus_pixels=len(pixel_rows)),
        original_pre_bias_reconstructions=numeric_reconstructions,maximum_reconstruction_error=max_error,fixtures_passed=fixtures,
        exact_identities=['local_bias = mean(abs(C-y)-abs(M00-y))','pre_bias = mean(abs(C-y)-abs(V-y))','local_bias-pre_bias = mean(abs(V-y)-abs(M00-y))','scaled_mean = raw_mean*mean(1/scale)+cov(raw_unit_bias,1/scale)'],
        focus=focus_report,new_model_execution=False,old_gate_changed=False,excluded_units=0,confidence_intervals=None,p_values=None,
        inputs_sha256=INPUTS,script_sha256=digest(Path(__file__)))
    write(OUT,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['focus','inputs_sha256']},indent=2))

if __name__=='__main__':main()
