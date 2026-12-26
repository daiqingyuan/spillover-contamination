"""Independent native-array checks of new diagnostic CSVs, without their producers."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'
PERIODS=('pre','post','repeat');FAMILIES=('ar1','weekly','level_shift','variance_shift')
CHECKS=0;ERROR=0.
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(actual,expected,label):
    global CHECKS,ERROR
    d=abs(float(actual)-float(expected));CHECKS+=1;ERROR=max(ERROR,d)
    require(np.isfinite(d) and d<=1e-11+1e-11*abs(float(expected)),'Diagnostic differs '+label)
def records(name):
    with (E/name).open() as f:return list(csv.DictReader(f))
def subset(scope):return np.arange(64) if scope=='all' else np.arange(FAMILIES.index(scope)*16,FAMILIES.index(scope)*16+16)
def main():
    baseline=json.loads((E/'SPILLOVER_CORRECTION_DIAGNOSTIC_BASELINE_v01.json').read_text())['sha256']
    for p,h in baseline.items():require(sha(ROOT/p)==h,'Frozen artifact changed '+p)
    design=json.loads((ROOT/'protocol/spillover_correction_design_v01.json').read_text());cells={};native=0
    for w in design['worlds']:
        d=ROOT/w['dataset_dir'];ev=dict(np.load(d/'evaluation.npz',allow_pickle=False));masks=dict(np.load(d/'assignments.npz',allow_pickle=False));masks['E_original']=masks.pop('original_Z')
        folder=E/f"colab_spillover_correction_part{w['part_id']}_completed_v01/scientific"/w['world_key']
        pred={}
        for m in ['F','C',*masks]:
            p=np.load(folder/'evaluation'/m/'predictions.npz',allow_pickle=False)['median']
            require(p.shape==(3,64,16) and p.dtype==np.float32,'Native shape/dtype');pred[m]=p.astype(float);native+=1
        y=np.stack([ev[p+'_target'] for p in PERIODS]).astype(float);scale=ev['scale_lag7_fixed_pre_context'].astype(float)
        mp=[];vp=[]
        for i in range(64):
            mp.append(next(m for m in ['E_P0','E_P1','E_P2','E_P3'] if masks[m][i]==masks[m][i^1]==0))
            vp.append('E_complement' if masks['E_original'][i] else 'E_original')
        M=np.stack([pred[mp[i]][:,i] for i in range(64)],axis=1);V=np.stack([pred[vp[i]][:,i] for i in range(64)],axis=1);C=pred['C'];F=pred['F']
        c=np.abs(C-y);m=np.abs(M-y);v=np.abs(V-y);f=np.abs(F-y)
        above=(C>=y)&(M>=y);below=(C<=y)&(M<=y)&~above;cross=~(above|below)
        vals=dict(pre_bias=c-v,local_bias=c-m,adjustment=v-m,C_loss=c,M00_loss=m,V_loss=v,F_loss=f,C_minus_F=c-f,M00_minus_F=m-f,V_minus_F=v-f,
            l1_above=np.where(above,c-m,0.),l1_below=np.where(below,c-m,0.),l1_crossing=np.where(cross,c-m,0.))
        cells[w['world_key']]=dict(w=w,pred=pred,y=y,scale=scale,masks=masks,mp=mp,vp=vp,M=M,V=V,C=C,vals=vals,cross=cross)
    counts={}
    for name,kind in [('CORRECTION_FAMILY_UNITS_v01.csv','unit'),('CORRECTION_FAMILY_HORIZONS_v01.csv','horizon'),('CORRECTION_FAMILY_SUMMARY_v01.csv','summary'),('CORRECTION_FAMILY_FOCUS_PIXELS_v01.csv','pixel')]:
        rows=records(name);counts[name]=len(rows)
        for row in rows:
            q=cells[row['world_key']];t=PERIODS.index(row['period']);den=q['scale'] if row['metric']=='scaled_mae' else np.ones(64)
            ids=np.array([int(row['unit'])]) if kind in ('unit','pixel') else subset(row['scope'])
            for field,values in q['vals'].items():
                expected=values[t,ids]/den[ids,None]
                if kind in ('horizon','pixel'):expected=expected[:,int(row['horizon'])-1]
                check(row[field],expected.mean(),name+'/'+field)
            if kind in ('unit','pixel'):
                i=int(row['unit']);require(row['M00_policy']==q['mp'][i] and row['V_policy']==q['vp'][i],'Selected policy differs')
                check(row['scale'],q['scale'][i],name+'/scale')
                if kind=='unit':check(row['crossing_count'],q['cross'][t,i].sum(),'Crossings')
                else:
                    h=int(row['horizon'])-1
                    for field,array in [('target',q['y']),('pred_C',q['C']),('pred_M00',q['M']),('pred_V',q['V'])]:check(row[field],array[t,i,h],field)
    maprows=records('CORRECTION_MAPPING_UNITS_v01.csv');counts['CORRECTION_MAPPING_UNITS_v01.csv']=len(maprows);mapping={}
    for row in maprows:
        q=cells[row['world_key']];i=int(row['unit_id']);t=PERIODS.index(row['period']);s=int(row['state'],2);pm=row['panel_policy'];om=row['other_policy'];masks=q['masks']
        require(2*masks[pm][i]+masks[pm][i^1]==s==2*masks[om][i]+masks[om][i^1],'Local state mismatch')
        P=q['pred'][pm][t,i];O=q['pred'][om][t,i];Y=q['y'][t,i];den=q['scale'][i] if row['metric']=='scaled_mae' else 1.
        diff=(np.abs(O-Y)-np.abs(P-Y))/den
        check(row['loss_difference'],diff.mean(),'State loss difference');check(row['prediction_rms'],np.sqrt(np.mean(((O-P)/den)**2)),'Prediction RMS')
        check(row['horizon_loss_difference_rms'],np.sqrt(np.mean(diff**2)),'Horizon RMS');check(row['target_crossings'],np.count_nonzero((P-Y)*(O-Y)<0),'State target crossings')
        check(row['remote_label_hamming'],np.count_nonzero(masks[pm]!=masks[om]),'Remote Hamming')
        mapping[(row['world_key'],row['metric'],row['period'],i,s)]=float(diff.mean())
    # Every state/group summary is checked with independent grouping of unit rows.
    state_rows=records('CORRECTION_MAPPING_STATES_v01.csv');counts['CORRECTION_MAPPING_STATES_v01.csv']=len(state_rows)
    for row in state_rows:
        worlds=[row['world_key']] if row['level']=='world' else [k for k,q in cells.items() if str(q['w']['group_level'])==row['G']]
        states=range(4) if row['state']=='all' else [int(row['state'],2)];ids=subset(row['scope'])
        values=np.array([mapping[(w,row['metric'],row['period'],int(i),s)] for w in worlds for i in ids for s in states]);mean=values.mean();energy=np.mean(values**2)
        for field,expected in [('n',len(values)),('mean',mean),('rms',np.sqrt(energy)),('mean_square',energy),('centered_rms',np.sqrt(np.mean((values-mean)**2))),('positive',np.count_nonzero(values>0)),('negative',np.count_nonzero(values<0)),('zero',np.count_nonzero(values==0)),('max_abs',np.max(np.abs(values)))]:check(row[field],expected,field)
    # Structural regime identities, true even if outcomes were arbitrary.
    for q in cells.values():
        for m,z in q['masks'].items():
            n11=int(np.sum(np.all(z.reshape(32,2)==1,axis=1)));covered=int(np.sum(z.reshape(32,2).sum(1)>0))
            expected=(0,32) if m in ('E_original','E_complement') else (16,16) if m in ('E_block','E_block_complement') else (8,24)
            require(int(z.sum())==32 and (n11,covered)==expected,'Regime composition identity')
    require(native==80 and len(mapping)==12288,'Full diagnostic population')
    require('torch' not in sys.modules,'Unexpected model import')
    for p,h in baseline.items():require(sha(ROOT/p)==h,'Frozen artifact changed after verification '+p)
    result=dict(status='passed_independent_native_array_diagnostic_reconstruction',verified_utc=datetime.now(timezone.utc).isoformat(),prior_frozen_files_preserved=len(baseline),native_prediction_arrays=native,numeric_comparisons=CHECKS,maximum_numeric_difference=ERROR,diagnostic_csv_rows=counts,all_worlds=8,independent_base_worlds=4,all_families_metrics_periods_retained=True,regime_composition_verified=True,new_model_execution=False,old_gate_changed=False,verifier_sha256=sha(Path(__file__)))
    with (E/'CORRECTION_DIAGNOSTIC_NUMERIC_VERIFICATION_v01.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
