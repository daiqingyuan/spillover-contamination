"""Fixed Walsh projection of already saved mapping contrasts; no fitted model."""
from datetime import datetime,timezone
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'evidence/CORRECTION_MAPPING_UNITS_v01.csv'
OUT=ROOT/'evidence/CORRECTION_MAPPING_WALSH_v01.json'
FAMILIES=('ar1','weekly','level_shift','variance_shift')
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
NAMES=('constant','own','twin','composition_interaction')
H=np.array([[1,1,1,1],[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1]],dtype=float)

def require(x,msg):
    if not x:raise RuntimeError(msg)

def projection(d):
    d=np.asarray(d,dtype=float);c=d@H.T/4
    require(np.allclose(c@H,d,atol=1e-14,rtol=1e-12),'Inverse Walsh identity')
    require(np.allclose(np.mean(d*d,axis=-1),np.sum(c*c,axis=-1),atol=1e-15,rtol=1e-12),'Walsh Parseval identity')
    return c

def main():
    require(not OUT.exists(),'Do not overwrite prior projection')
    require(np.array_equal(H@H.T,4*np.eye(4)),'Orthogonal basis')
    fixture=[]
    for k in range(4):
        c=projection(H[k]);require(np.array_equal(c,np.eye(4)[k]),'Pure-mode fixture');fixture.append('pure_'+NAMES[k])
    d=np.array([8.,-8.,-8.,8.]);require(np.array_equal(projection(d),[0,0,0,8]),'Global n11 linear signature fixture');fixture.append('linear_n11_signature')
    source=list(csv.DictReader(SOURCE.open()));keys=sorted({r['world_key'] for r in source});arrays={}
    for key in keys:
        for metric in METRICS:
            for period in PERIODS:
                values=np.full((64,4),np.nan)
                selected=[r for r in source if r['world_key']==key and r['metric']==metric and r['period']==period]
                require(len(selected)==256,'Full unit/state denominator')
                for r in selected:values[int(r['unit_id']),int(r['state'],2)]=float(r['loss_difference'])
                require(np.isfinite(values).all(),'Missing unit state')
                arrays[key,metric,period]=values
    rows=[];unitrows=[]
    for level,g,group_keys in [('world',int(next(r['G'] for r in source if r['world_key']==key)),[key]) for key in keys]+[('pooled_four_bases',g,[key for key in keys if int(next(r['G'] for r in source if r['world_key']==key))==g]) for g in (0,1)]:
        for metric in METRICS:
            for period in PERIODS:
                d=np.stack([arrays[key,metric,period] for key in group_keys]);c=projection(d)
                family=np.repeat(FAMILIES,16)
                for scope in ('all',)+FAMILIES:
                    mask=np.ones(64,dtype=bool) if scope=='all' else family==scope
                    current=c[:,mask,:];den=float(np.mean(d[:,mask,:]**2));world_means=current.mean(axis=1)
                    for k,name in enumerate(NAMES):
                        energy=float(np.mean(current[:,:,k]**2));mean=float(np.mean(current[:,:,k]));between=float(np.mean(world_means[:,k]**2));within=float(np.mean((current[:,:,k]-world_means[:,None,k])**2))
                        require(np.isclose(energy,between+within,atol=1e-15,rtol=1e-12),'World mean/within-unit energy identity')
                        rows.append(dict(level=level,world_key=group_keys[0] if level=='world' else 'all',G=g,metric=metric,period=period,scope=scope,mode=name,
                            mean_coefficient=mean,coefficient_rms=float(np.sqrt(energy)),energy_fraction=None if den==0 else energy/den,
                            world_mean_energy_fraction=None if den==0 else between/den,within_world_unit_energy_fraction=None if den==0 else within/den,
                            grand_mean_energy_fraction=None if den==0 else mean*mean/den))
                    require(np.isclose(sum(float(np.mean(current[:,:,k]**2)) for k in range(4)),den,atol=1e-15,rtol=1e-12),'Pooled energy sum')
                if level=='world':
                    for i in range(64):unitrows.append(dict(world_key=group_keys[0],G=g,metric=metric,period=period,unit_id=i,family=str(family[i]),**{name:float(c[0,i,k]) for k,name in enumerate(NAMES)}))
    for name,records in [('CORRECTION_MAPPING_WALSH_SUMMARY_v01.csv',rows),('CORRECTION_MAPPING_WALSH_UNITS_v01.csv',unitrows)]:
        with (ROOT/'evidence'/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    result=dict(status='completed_fixed_walsh_mapping_decomposition',created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),basis_order=['00','01','10','11'],basis=dict(zip(NAMES,H.tolist())),coefficient_rule='sum_state(basis*D)/4',fixtures=fixture,
        scope='Descriptive orthogonal projection; not a fitted correction or identified causal channel',
        linear_n11_hypothesis='An additive loss shift linear in remote n11 alone gives only composition_interaction energy. Other mechanisms, panel identity effects and local interactions can also project into this basis.',
        statistical_inference=False,correction_fitted=False,new_model_execution=False,summary_rows=len(rows),unit_rows=len(unitrows),
        pooled_pre_scaled_all=[r for r in rows if r['level']=='pooled_four_bases' and r['period']=='pre' and r['metric']=='scaled_mae' and r['scope']=='all'])
    require('torch' not in sys.modules,'Model runtime imported')
    with OUT.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
