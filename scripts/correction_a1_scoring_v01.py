"""Frozen descriptive comparisons for the A1 same-configuration repeat panel.

No model loading, correction fitting, variance subtraction or effect estimation.
"""
import itertools
import numpy as np

ARMS=('C','E_original','E_complement','E_P0','E_block','E_block_complement')
MODELS=('F',)+ARMS
REPLICATES=('original','A','B')
PAIRS=tuple(itertools.combinations(REPLICATES,2))
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
SCOPES=('all',)+FAMILIES
THRESHOLD=.001

def require(ok,message):
    if not ok:raise RuntimeError(message)

def validate_prediction(a):
    require(isinstance(a,np.ndarray) and a.dtype==np.float32 and a.shape==(3,64,16)
        and np.isfinite(a).all(),'Malformed native repeat prediction')

def compare_panel(predictions,targets,scale,state_hashes,group_level):
    """Return 630 descriptive rows for one G cell over three replicate pairs."""
    require(set(predictions)==set(REPLICATES) and set(state_hashes)==set(REPLICATES),'All three repeat sources required')
    require(targets.shape==(3,64,16) and targets.dtype==np.float32 and np.isfinite(targets).all(),'Malformed evaluation target')
    require(scale.shape==(64,) and scale.dtype==np.float32 and np.isfinite(scale).all() and (scale>0).all(),'Invalid fixed scale')
    for label in REPLICATES:
        require(set(predictions[label])==set(state_hashes[label])==set(MODELS),'Missing repeat model or state hash')
        for model in MODELS:
            validate_prediction(predictions[label][model])
            h=state_hashes[label][model]
            require(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef'),'Invalid model-state digest')
    y=targets.astype(np.float64);scales=scale.astype(np.float64)
    losses={label:{m:np.mean(np.abs(predictions[label][m].astype(np.float64)-y),axis=2)
        for m in MODELS} for label in REPLICATES}
    rows=[]
    for left,right in PAIRS:
        for model in MODELS:
            for j,period in enumerate(PERIODS):
                for metric in METRICS:
                    denominator=scales if metric=='scaled_mae' else np.ones(64)
                    loss_difference=(losses[right][model][j]-losses[left][model][j])/denominator
                    native=predictions[right][model][j].astype(np.float64)-predictions[left][model][j].astype(np.float64)
                    normalized=native/denominator[:,None]
                    for scope in SCOPES:
                        ids=np.arange(64) if scope=='all' else np.arange(16*FAMILIES.index(scope),16*(FAMILIES.index(scope)+1))
                        d=loss_difference[ids];p=normalized[ids];raw=native[ids]
                        lp=predictions[left][model][j,ids].copy();rp=predictions[right][model][j,ids].copy()
                        primary=period=='pre' and metric=='scaled_mae' and model in ARMS
                        rms=float(np.sqrt(np.mean(d*d)))
                        rows.append(dict(G=int(group_level),model=model,left=left,right=right,period=period,metric=metric,scope=scope,
                            unit_count=len(ids),loss_difference_direction='right_minus_left',loss_difference_mean=float(d.mean()),
                            loss_difference_rms=rms,loss_difference_max_abs=float(np.max(np.abs(d))),
                            left_loss_mean=float(np.mean(losses[left][model][j,ids]/denominator[ids])),
                            right_loss_mean=float(np.mean(losses[right][model][j,ids]/denominator[ids])),
                            prediction_rms=float(np.sqrt(np.mean(p*p))),prediction_max_abs=float(np.max(np.abs(p))),
                            native_prediction_rms=float(np.sqrt(np.mean(raw*raw))),native_prediction_max_abs=float(np.max(np.abs(raw))),
                            bitwise_prediction_equal=bool(np.array_equal(lp.view(np.uint32),rp.view(np.uint32))),
                            model_state_sha256_equal=state_hashes[left][model]==state_hashes[right][model],
                            primary_engineering_gate=primary,threshold=THRESHOLD if primary else None,
                            engineering_tolerance_passed=bool(rms<=THRESHOLD) if primary else None))
    require(len(rows)==630,'One-G comparison denominator differs')
    return rows

def summarize(rows):
    require(len(rows)==1260,'Both G levels and all descriptive comparisons required')
    identities=[(r['G'],r['model'],r['left'],r['right'],r['period'],r['metric'],r['scope']) for r in rows]
    require(len(set(identities))==1260,'Duplicate comparison identity')
    expected={(g,m,l,r,p,metric,s) for g in (0,1) for m in MODELS for l,r in PAIRS for p in PERIODS for metric in METRICS for s in SCOPES}
    require(set(identities)==expected,'Frozen repeat comparison population differs')
    primary=[]
    for row in rows:
        wanted=row['period']=='pre' and row['metric']=='scaled_mae' and row['model'] in ARMS
        require(row['primary_engineering_gate'] is wanted,'Incorrect primary-gate membership')
        rms=row['loss_difference_rms']
        require(isinstance(rms,(int,float)) and np.isfinite(rms) and rms>=0,'Nonfinite/negative repeat RMS')
        if wanted:
            require(row['threshold']==THRESHOLD and row['engineering_tolerance_passed'] is (rms<=THRESHOLD),'Gate decision differs')
            primary.append(row)
    require(len(primary)==180,'Primary engineering-gate denominator differs')
    failures=[{k:r[k] for k in ('G','model','left','right','scope','loss_difference_rms')} for r in primary if not r['engineering_tolerance_passed']]
    return dict(engineering_gate_passed=not failures,engineering_gate_threshold=THRESHOLD,
        primary_engineering_rows=180,descriptive_rows=1260,maximum_primary_loss_rms=max(r['loss_difference_rms'] for r in primary),
        engineering_gate_failures=failures,F_is_descriptive_only=True,variance_subtraction=False,
        inference_scope='One reused base02; G, repeated runs, policies, units, families and periods are dependent. Operational repeat tolerance only.',
        scientific_effect_estimated=False,statistical_confirmation_claimed=False,confidence_intervals=None,p_values=None,power=None)
