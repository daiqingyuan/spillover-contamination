"""Post-hoc same-state diagnostics from saved predictions only.

No model runtime, refitting, hypothesis tests, correction fitting or outcome
selection. Exact structural counts and variance identities are checked; remote
regime associations are descriptive and cannot isolate causal channels.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FAMILIES=('ar1','weekly','level_shift','variance_shift')
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
E=('E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')
INPUTS={}

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    INPUTS[str(path.relative_to(ROOT))]=sha(path)
    return json.loads(path.read_text())

def archive(path):
    INPUTS[str(path.relative_to(ROOT))]=sha(path)
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}

def write(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def write_csv(path,rows):
    with path.open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def stats(values):
    x=np.asarray(values,dtype=np.float64).reshape(-1)
    require(x.size and np.isfinite(x).all(),'Invalid diagnostic values')
    mean=float(x.mean());ms=float(np.mean(x*x));variance=float(np.mean((x-mean)**2))
    require(np.isclose(ms,mean*mean+variance,atol=1e-15,rtol=1e-12),'Mean/residual variance identity')
    return dict(n=int(x.size),mean=mean,rms=float(np.sqrt(ms)),mean_square=ms,
        centered_rms=float(np.sqrt(variance)),signed_mean_energy_fraction=None if ms==0 else mean*mean/ms,
        positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),zero=int(np.sum(x==0)),max_abs=float(np.max(np.abs(x))))

def regime(mask):
    pair=mask.reshape(32,2);codes=2*pair[:,0]+pair[:,1];counts=np.bincount(codes,minlength=4)
    return dict(pair_state_counts=counts.tolist(),exposed_units=int(mask.sum()),doubly_exposed_pairs=int(counts[3]),
        unique_exposed_pairs=int(np.sum(pair.sum(1)>0)),unexposed_pairs=int(counts[0]))

def simple_tests():
    require(stats([.2,.2])['signed_mean_energy_fraction']==1,'Constant-shift fixture')
    require(stats([-.2,.2])['signed_mean_energy_fraction']==0,'Heterogeneous fixture')
    require(stats([0.,0.])['signed_mean_energy_fraction'] is None,'Zero fixture')
    # Equal absolute loss despite different predictions at a target kink.
    y=0.;p=-1.;q=1.;require(abs(q-y)-abs(p-y)==0 and q-p==2,'MAE kink fixture')
    for n11 in [0,8,16]:
        # 32 exposed labels spread over two members of 32 pairs.
        n00=n11;single=32-2*n11
        require(n00+single+n11==32 and single+2*n11==32 and single+n11==32-n11,'Coverage identity fixture')
    return ['constant_mean_component','heterogeneity_component','zero_values','mae_kink_equal_loss_different_prediction','pair_coverage_identity']

def main():
    out=ROOT/'evidence/CORRECTION_MAPPING_DIAGNOSTIC_v01.json'
    require(not out.exists(),'Never overwrite prior diagnostic')
    fixtures=simple_tests();baseline=read(ROOT/'evidence/SPILLOVER_CORRECTION_DIAGNOSTIC_BASELINE_v01.json')['sha256']
    for p,h in baseline.items():require(sha(ROOT/p)==h,'Protected baseline changed '+p)
    design=read(ROOT/'protocol/spillover_correction_design_v01.json')
    combined=read(ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_RESULT_v01.json')
    rows=[];units=[];regimes=[];residuals=[];cache=[];mapping_checks=0;loaded=0
    for w in design['worlds']:
        key=w['world_key'];data=ROOT/w['dataset_dir'];run=ROOT/f"evidence/colab_spillover_correction_part{w['part_id']}_completed_v01"/'scientific'/key
        ev=archive(data/'evaluation.npz');assignment=archive(data/'assignments.npz')
        masks={('E_original' if k=='original_Z' else k):v for k,v in assignment.items()}
        masks['C']=np.zeros(64,dtype=np.int8)
        target=np.stack([ev[p+'_target'] for p in PERIODS]).astype(np.float64)
        scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64)
        pred={}
        for m in ('C',)+E:
            a=archive(run/'evaluation'/m/'predictions.npz')['median'];loaded+=1
            require(a.shape==(3,64,16) and a.dtype==np.float32 and np.isfinite(a).all(),'Native prediction contract')
            pred[m]=a.astype(np.float64)
            feature=regime(masks[m]);regimes.append(dict(world_key=key,base_world=w['base_world'],G=w['group_level'],policy=m,**feature))
            if m!='C':
                expected={'E_original':(0,32),'E_complement':(0,32),'E_block':(16,16),'E_block_complement':(16,16)}.get(m,(8,24))
                require(feature['exposed_units']==32 and (feature['doubly_exposed_pairs'],feature['unique_exposed_pairs'])==expected,'Regime counts changed')
        family=np.repeat(FAMILIES,16)
        diffs={metric:np.empty((3,64,4)) for metric in METRICS};pdiffs={metric:np.empty((3,64,4,16)) for metric in METRICS}
        crosses=np.empty((3,64,4,16),dtype=bool)
        compare_names=np.empty((64,4),dtype=object);panel_names=compare_names.copy()
        for i in range(64):
            for state in range(4):
                panel=[m for m in E if m.startswith('E_P') and 2*masks[m][i]+masks[m][i^1]==state]
                other=[m for m in E[:4] if 2*masks[m][i]+masks[m][i^1]==state]
                require(len(panel)==len(other)==1,'Exactly two state-matched policies required')
                p,q=panel[0],other[0];panel_names[i,state]=p;compare_names[i,state]=q
                require(masks[p][i]==masks[q][i] and masks[p][i^1]==masks[q][i^1],'Local state mismatch')
                require(regime(masks[q])['doubly_exposed_pairs']-regime(masks[p])['doubly_exposed_pairs']==(-8 if state in [1,2] else 8),'Remote pair-state shift identity')
                raw_h=np.abs(pred[q][:,i]-target[:,i])-np.abs(pred[p][:,i]-target[:,i])
                delta=pred[q][:,i]-pred[p][:,i]
                crosses[:,i,state]=(pred[q][:,i]-target[:,i])*(pred[p][:,i]-target[:,i])<0
                for metric,div in [('mae',1.),('scaled_mae',scale[i])]:
                    diffs[metric][:,i,state]=raw_h.mean(1)/div;pdiffs[metric][:,i,state]=delta/div
                    require(np.all(np.abs(diffs[metric][:,i,state])<=np.mean(np.abs(delta/div),axis=1)+1e-12),'MAE Lipschitz bound')
                    for j,period in enumerate(PERIODS):
                        dp=delta[j]/div;dh=raw_h[j]/div
                        units.append(dict(world_key=key,base_world=w['base_world'],G=w['group_level'],metric=metric,period=period,
                            family=str(family[i]),unit_id=i,pair_id=i//2,state=f'{state//2}{state%2}',panel_policy=p,other_policy=q,
                            other_regime='single' if state in [1,2] else 'block',loss_difference=float(dh.mean()),
                            prediction_rms=float(np.sqrt(np.mean(dp*dp))),horizon_loss_difference_rms=float(np.sqrt(np.mean(dh*dh))),
                            target_crossings=int(crosses[j,i,state].sum()),remote_label_hamming=int(np.count_nonzero(masks[q]!=masks[p]))))
        scopes={'all':np.ones(64,dtype=bool),**{f:family==f for f in FAMILIES}}
        for metric in METRICS:
            for j,period in enumerate(PERIODS):
                for scope,chosen in scopes.items():
                    total=stats(diffs[metric][j,chosen,:]);saved=next(z for z in combined['worlds'] if z['world_key']==key)['same_state_mapping'][metric][scope][period]
                    require(np.isclose(total['rms'],saved['rms'],atol=1e-12,rtol=1e-12),'Reconstructed original mapping RMS differs');mapping_checks+=1
                    energy=float(np.mean(diffs[metric][j,chosen,:]**2))
                    state_means=[]
                    for state in range(4):
                        d=diffs[metric][j,chosen,state];dp=pdiffs[metric][j,chosen,state,:];s=stats(d);state_means.append(s['mean'])
                        rows.append(dict(level='world',world_key=key,base_world=w['base_world'],G=w['group_level'],metric=metric,period=period,scope=scope,
                            state=f'{state//2}{state%2}',other_regime='single' if state in [1,2] else 'block',**s,
                            state_energy_share=None if energy==0 else s['mean_square']/(4*energy),
                            prediction_rms=float(np.sqrt(np.mean(dp*dp))),target_crossing_fraction=float(crosses[j,chosen,state,:].mean())))
                    require(np.isclose(sum(float(np.mean(diffs[metric][j,chosen,s]**2)) for s in range(4))/4,total['mean_square'],atol=1e-15),'State energy decomposition')
                    rows.append(dict(level='world',world_key=key,base_world=w['base_world'],G=w['group_level'],metric=metric,period=period,scope=scope,
                        state='all',other_regime='mixed',**total,state_energy_share=1.,prediction_rms=float(np.sqrt(np.mean(pdiffs[metric][j,chosen,:,:]**2))),target_crossing_fraction=float(crosses[j,chosen,:,:].mean())))
        # Loss identities local00 residual = same-state B00-P00 + C-B00.
        for metric,div in [('mae',np.ones(64)),('scaled_mae',scale)]:
            losses={m:np.abs(p-target).mean(2)/div[None,:] for m,p in pred.items()}
            m00=np.stack([losses[panel_names[i,0]][:,i] for i in range(64)],axis=1)
            b00=np.stack([losses[compare_names[i,0]][:,i] for i in range(64)],axis=1)
            for j,period in enumerate(PERIODS):
                for scope,chosen in scopes.items():
                    b=float(np.mean(losses['C'][j,chosen]-m00[j,chosen]));state00=float(np.mean(b00[j,chosen]-m00[j,chosen]));cb=float(np.mean(losses['C'][j,chosen]-b00[j,chosen]))
                    require(abs(b-state00-cb)<1e-12,'C/M00 residual identity')
                    if period=='pre':
                        saved=next(z for z in combined['worlds'] if z['world_key']==key)['scores'][metric][scope]['local00_bias'];require(abs(b-saved)<1e-12,'Residual differs from frozen finite-target bias')
                    residuals.append(dict(world_key=key,base_world=w['base_world'],G=w['group_level'],metric=metric,period=period,scope=scope,
                        C_minus_P00=b,B00_minus_P00=state00,C_minus_B00=cb))
        cache.append(dict(w=w,diffs=diffs,pdiffs=pdiffs,crosses=crosses,family=family))
    # Pool worlds within G without inventing unit-level independence.
    for g in (0,1):
        current=[c for c in cache if c['w']['group_level']==g]
        for metric in METRICS:
            for j,period in enumerate(PERIODS):
                for scope in ('all',)+FAMILIES:
                    chosen=np.ones(64,dtype=bool) if scope=='all' else current[0]['family']==scope
                    d=np.stack([c['diffs'][metric][j,chosen,:] for c in current]);p=np.stack([c['pdiffs'][metric][j,chosen,:,:] for c in current]);cross=np.stack([c['crosses'][j,chosen,:,:] for c in current]);energy=float(np.mean(d*d))
                    for state in range(4):
                        s=stats(d[:,:,state]);rows.append(dict(level='pooled_four_bases',world_key='all',base_world='four_dependent_panels',G=g,metric=metric,period=period,scope=scope,
                            state=f'{state//2}{state%2}',other_regime='single' if state in [1,2] else 'block',**s,state_energy_share=None if energy==0 else s['mean_square']/(4*energy),prediction_rms=float(np.sqrt(np.mean(p[:,:,state,:]**2))),target_crossing_fraction=float(cross[:,:,state,:].mean())))
                    total=stats(d);saved=combined['pooled_same_state_mapping'][str(g)][metric][scope][period]
                    require(abs(total['rms']-saved)<1e-12,'Pooled frozen mapping differs');mapping_checks+=1
                    rows.append(dict(level='pooled_four_bases',world_key='all',base_world='four_dependent_panels',G=g,metric=metric,period=period,scope=scope,state='all',other_regime='mixed',**total,state_energy_share=1.,prediction_rms=float(np.sqrt(np.mean(p*p))),target_crossing_fraction=float(cross.mean())))
    pooled_pre=[z for z in rows if z['level']=='pooled_four_bases' and z['metric']=='scaled_mae' and z['period']=='pre' and z['scope']=='all']
    pooled_residual=[]
    for g in (0,1):
        for scope in ('all',)+FAMILIES:
            rr=[z for z in residuals if z['G']==g and z['metric']=='scaled_mae' and z['period']=='pre' and z['scope']==scope]
            pooled_residual.append(dict(G=g,scope=scope,**{field:float(np.mean([z[field] for z in rr])) for field in ['C_minus_P00','B00_minus_P00','C_minus_B00']}))
    for p,h in baseline.items():require(sha(ROOT/p)==h,'Baseline changed during diagnostics '+p)
    require('torch' not in sys.modules,'Unexpected model runtime')
    write_csv(ROOT/'evidence/CORRECTION_MAPPING_STATES_v01.csv',rows)
    write_csv(ROOT/'evidence/CORRECTION_MAPPING_UNITS_v01.csv',units)
    flat_regimes=[dict(**{k:v for k,v in z.items() if k!='pair_state_counts'},**{f'n{state:02b}':v for state,v in enumerate(z['pair_state_counts'])}) for z in regimes]
    write_csv(ROOT/'evidence/CORRECTION_MAPPING_REGIMES_v01.csv',flat_regimes)
    write_csv(ROOT/'evidence/CORRECTION_MAPPING_RESIDUALS_v01.csv',residuals)
    result=dict(status='completed_posthoc_saved_prediction_mapping_diagnostic',created_utc=datetime.now(timezone.utc).isoformat(),
        independent_base_worlds=4,dependent_training_cells=8,loaded_prediction_arrays=loaded,original_mapping_numeric_checks=mapping_checks,
        fixture_tests=fixtures,post_hoc_development=True,statistical_inference=False,correction_fitted=False,new_model_execution=False,
        policy_regime_structural_counts=dict(single=dict(exposed_units=32,n11=0,unique_exposed_pairs=32),panel=dict(exposed_units=32,n11=8,unique_exposed_pairs=24),block=dict(exposed_units=32,n11=16,unique_exposed_pairs=16)),
        orientation='difference = second same-state comparator loss minus P-panel loss; state00/11 use B, state01/10 use Z',
        structural_interpretation='Same-local-state contrasts necessarily alter remote pair-state composition in this release; unique coverage is a count, not established independent information.',
        identifiability_limit='Loss differences may reflect remote distribution, training dynamics or unmeasured numerical variation. The observed contrasts do not isolate those causes.',
        pooled_pre_scaled_all_states=pooled_pre,pooled_pre_scaled_C_M00_decomposition=pooled_residual,
        csv_rows=dict(states=len(rows),units=len(units),regimes=len(flat_regimes),residuals=len(residuals)),
        old_frozen_files_preserved=len(baseline),input_sha256=INPUTS,source_sha256=sha(Path(__file__)))
    write(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['input_sha256','pooled_pre_scaled_all_states','pooled_pre_scaled_C_M00_decomposition']},indent=2))

if __name__=='__main__':main()
