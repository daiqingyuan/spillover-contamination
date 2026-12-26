"""Fixed paired-seed descriptive diagnostics, with no seed-difference pass gate."""
import numpy as np

ARMS=('C','E_original','E_complement','E_P0','E_block','E_block_complement')
MODELS=('F',)+ARMS
LABELS=('original','seed2')
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
SCOPES=('all',)+FAMILIES
STATES=('00','01','10','11')

def require(ok,message):
    if not ok:raise RuntimeError(message)

def scope_ids(scope):
    return np.arange(64) if scope=='all' else np.arange(16*FAMILIES.index(scope),16*(FAMILIES.index(scope)+1))

def valid_array(x,shape,dtype):
    return isinstance(x,np.ndarray) and x.shape==shape and x.dtype==dtype and np.isfinite(x).all()

def statistics(left_loss,right_loss,native_difference,denominator,ids):
    """Unit loss changes and elementwise forecast changes are distinct summaries."""
    require(len(ids)>0,'Empty diagnostic support must not become a zero')
    d=(right_loss[ids]-left_loss[ids])/denominator[ids]
    raw=native_difference[ids];normalized=raw/denominator[ids,None]
    return dict(unit_count=len(ids),left_loss_mean=float(np.mean(left_loss[ids]/denominator[ids])),
        right_loss_mean=float(np.mean(right_loss[ids]/denominator[ids])),
        loss_difference_mean=float(np.mean(d)),loss_difference_rms=float(np.sqrt(np.mean(d*d))),
        loss_difference_max_abs=float(np.max(np.abs(d))),
        prediction_rms=float(np.sqrt(np.mean(normalized*normalized))),prediction_max_abs=float(np.max(np.abs(normalized))),
        native_prediction_rms=float(np.sqrt(np.mean(raw*raw))),native_prediction_max_abs=float(np.max(np.abs(raw))))

def compare_panel(predictions,targets,scale,state_hashes,masks,group_level):
    require(group_level in (0,1),'Unknown G level')
    require(set(predictions)==set(state_hashes)==set(LABELS),'Both fixed seed labels required')
    require(valid_array(targets,(3,64,16),np.float32),'Invalid target')
    require(valid_array(scale,(64,),np.float32) and (scale>0).all(),'Invalid fixed scale')
    require(set(masks)==set(ARMS),'Six fixed assignment masks required')
    for m,x in masks.items():
        require(x.shape==(64,) and x.dtype==np.int8 and np.isin(x,[0,1]).all(),'Invalid assignment mask')
    require(not masks['C'].any() and np.array_equal(masks['E_complement'],1-masks['E_original'])
        and np.array_equal(masks['E_block_complement'],1-masks['E_block']),'Assignment identities differ')
    require(np.all(masks['E_original'].reshape(32,2).sum(1)==1)
        and np.array_equal(masks['E_block'][::2],masks['E_block'][1::2]),'Original/block assignment structure differs')
    for label in LABELS:
        require(set(predictions[label])==set(state_hashes[label])==set(MODELS),'Missing seed/model')
        for m in MODELS:
            require(valid_array(predictions[label][m],(3,64,16),np.float32),'Invalid native prediction')
            h=state_hashes[label][m]
            require(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef'),'Invalid state fingerprint')
    y=targets.astype(np.float64);scales=scale.astype(np.float64)
    pred={s:{m:x.astype(np.float64) for m,x in predictions[s].items()} for s in LABELS}
    loss={s:{m:np.mean(np.abs(x-y),axis=2) for m,x in pred[s].items()} for s in LABELS}
    tables={k:[] for k in ('seed_comparisons','policy_contrasts','policy_seed_changes','p0_state_slices','p0_state_seed_changes')}
    # The fixed comparator for each unit matches its own/twin P0 state exactly.
    twin=np.arange(64)^1
    states={m:np.array([str(int(a))+str(int(b)) for a,b in zip(mask,mask[twin])]) for m,mask in masks.items()}
    chosen=[]
    for i,state in enumerate(states['E_P0']):
        candidates=('E_original','E_complement') if state in ('01','10') else ('E_block','E_block_complement')
        matches=[m for m in candidates if states[m][i]==state]
        require(len(matches)==1,'Observed P0 local state has no unique comparator')
        chosen.append(matches[0])
    for scope in SCOPES:
        ids=scope_ids(scope)
        for state in STATES:require(int(np.sum(states['E_P0'][ids]==state))==(16 if scope=='all' else 4),'P0 slice support changed')
    matched_pred={s:np.stack([pred[s][chosen[i]][:,i] for i in range(64)],axis=1) for s in LABELS}
    matched_loss={s:np.stack([loss[s][chosen[i]][:,i] for i in range(64)],axis=1) for s in LABELS}
    for j,period in enumerate(PERIODS):
        for metric in METRICS:
            den=scales if metric=='scaled_mae' else np.ones(64)
            for scope in SCOPES:
                ids=scope_ids(scope);base=dict(G=int(group_level),period=period,metric=metric,scope=scope)
                for m in MODELS:
                    native=pred['seed2'][m][j]-pred['original'][m][j]
                    lp=predictions['original'][m][j,ids].copy();rp=predictions['seed2'][m][j,ids].copy()
                    tables['seed_comparisons'].append(dict(base,model=m,left='original',right='seed2',
                        loss_difference_direction='seed2_minus_original',
                        **statistics(loss['original'][m][j],loss['seed2'][m][j],native,den,ids),
                        bitwise_prediction_equal=bool(np.array_equal(lp.view(np.uint32),rp.view(np.uint32))),
                        model_state_sha256_equal=state_hashes['original'][m]==state_hashes['seed2'][m],
                        primary_sensitivity_focus=period=='pre' and metric=='scaled_mae' and m in ARMS,
                        seed_sensitivity_gate_applied=False))
                for m in ARMS[1:]:
                    for s in LABELS:
                        tables['policy_contrasts'].append(dict(base,seed_label=s,policy=m,comparator='C',
                            loss_difference_direction='policy_minus_C_all_units',
                            contrast_scope='whole_policy_all_units_not_exposure_selected_reference',
                            **statistics(loss[s]['C'][j],loss[s][m][j],pred[s][m][j]-pred[s]['C'][j],den,ids)))
                    old=loss['original'][m][j]-loss['original']['C'][j]
                    new=loss['seed2'][m][j]-loss['seed2']['C'][j]
                    native=(pred['seed2'][m][j]-pred['seed2']['C'][j])-(pred['original'][m][j]-pred['original']['C'][j])
                    tables['policy_seed_changes'].append(dict(base,policy=m,comparator='C',
                        loss_difference_direction='seed2_minus_original_of_policy_minus_C',
                        contrast_scope='whole_policy_all_units_not_exposure_selected_reference',
                        **statistics(old,new,native,den,ids)))
                for state in STATES:
                    selected=ids[states['E_P0'][ids]==state]
                    for s in LABELS:
                        tables['p0_state_slices'].append(dict(base,seed_label=s,local_state=state,
                            loss_difference_direction='matched_comparator_minus_E_P0',
                            comparator_rule='exact_unit_state_Z_or_complement_for01_10_B_or_complement_for00_11',
                            P0_observed_slice_only=True,overall_composition_fixed=False,
                            **statistics(loss[s]['E_P0'][j],matched_loss[s][j],
                                matched_pred[s][j]-pred[s]['E_P0'][j],den,selected)))
                    old=matched_loss['original'][j]-loss['original']['E_P0'][j]
                    new=matched_loss['seed2'][j]-loss['seed2']['E_P0'][j]
                    native=(matched_pred['seed2'][j]-pred['seed2']['E_P0'][j])-(matched_pred['original'][j]-pred['original']['E_P0'][j])
                    tables['p0_state_seed_changes'].append(dict(base,local_state=state,
                        loss_difference_direction='seed2_minus_original_of_matched_comparator_minus_E_P0',
                        P0_observed_slice_only=True,overall_composition_fixed=False,
                        **statistics(old,new,native,den,selected)))
    require({k:len(v) for k,v in tables.items()}==dict(seed_comparisons=210,policy_contrasts=300,
        policy_seed_changes=150,p0_state_slices=240,p0_state_seed_changes=120),'One-G diagnostic denominator differs')
    return tables

def summarize(tables):
    expected=dict(seed_comparisons=420,policy_contrasts=600,policy_seed_changes=300,p0_state_slices=480,p0_state_seed_changes=240)
    require({k:len(v) for k,v in tables.items()}==expected,'Both G cells and every diagnostic required')
    rows=tables['seed_comparisons']
    population={(g,m,p,t,s) for g in (0,1) for m in MODELS for p in PERIODS for t in METRICS for s in SCOPES}
    require({(r['G'],r['model'],r['period'],r['metric'],r['scope']) for r in rows}==population,'Duplicate/missing seed comparison')
    focus=[r for r in rows if r['primary_sensitivity_focus']]
    require(len(focus)==60 and all(not r['seed_sensitivity_gate_applied'] for r in rows),'Incorrect descriptive focus or hidden passgate')
    require(all(r['primary_sensitivity_focus'] is (r['period']=='pre' and r['metric']=='scaled_mae' and r['model'] in ARMS)
        for r in rows),'Relabelled sensitivity focus')
    for name,rs in tables.items():
        if name=='seed_comparisons':continue
        extra=('policy',) if name in ('policy_contrasts','policy_seed_changes') else ('local_state',)
        if name in ('policy_contrasts','p0_state_slices'):extra+=('seed_label',)
        ids=[tuple(r[k] for k in ('G','period','metric','scope')+extra) for r in rs]
        values=ARMS[1:] if name in ('policy_contrasts','policy_seed_changes') else STATES
        expected_ids={(g,p,m,scope,value)+((seed,) if len(extra)==2 else ())
            for g in (0,1) for p in PERIODS for m in METRICS for scope in SCOPES
            for value in values for seed in (LABELS if len(extra)==2 else (None,))}
        require(len(set(ids))==len(rs) and set(ids)==expected_ids,'Duplicate/missing/unknown diagnostic row '+name)
    return dict(descriptive_rows=420,primary_sensitivity_rows=60,diagnostic_row_counts=expected,
        maximum_pre_scaled_trained_seed_loss_rms=max(r['loss_difference_rms'] for r in focus),
        seed_sensitivity_gate_applied=False,finite_policy_contrasts_computed=True,
        variance_subtraction=False,scientific_effect_estimated=False,statistical_confirmation_claimed=False,
        confidence_intervals=None,p_values=None,power=None,seed_values_total=2,
        independent_base_worlds=1,new_independent_base_worlds=0,
        inference_scope='Targeted base02 two-training-seed sensitivity; dependent units/G/policies; restricted observed P0 state slice; no fixed-composition identity experiment or seed-distribution inference.')
