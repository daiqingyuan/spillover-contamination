"""Paired operational-repeat and fixed-composition mapping diagnostics only."""
import numpy as np

POLICIES=tuple(f'P_{p}{k}' for p in ('A','B') for k in range(4))
MODELS=('F',)+POLICIES
SEEDS=('s01','s02','s03')
REPEATS=('R1','R2')
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
SCOPES=('all',)+FAMILIES
STATES=('all_states','00','01','10','11')
REPEAT_THRESHOLD=.001
IDENTITY_THRESHOLD=.005

def require(ok,message):
    if not ok:raise RuntimeError(message)

def units(scope):
    return np.arange(64) if scope=='all' else np.arange(16*FAMILIES.index(scope),16*(FAMILIES.index(scope)+1))

def validate_panel(predictions,targets,scale):
    require(set(predictions)==set(MODELS),'Nine newly evaluated models required')
    for x in list(predictions.values())+[targets]:
        require(isinstance(x,np.ndarray) and x.shape==(3,64,16) and x.dtype==np.float32 and np.isfinite(x).all(),'Invalid native median/target')
    require(scale.shape==(64,) and scale.dtype==np.float32 and np.isfinite(scale).all() and (scale>0).all(),'Invalid fixed pre scale')

def stat(left,right,native,den,ids):
    require(len(ids)>0,'No empty diagnostic support')
    difference=(right[ids]-left[ids])/den[ids]
    raw=native[ids];scaled=raw/den[ids,None]
    return dict(entry_count=len(ids),left_loss_mean=float(np.mean(left[ids]/den[ids])),
        right_loss_mean=float(np.mean(right[ids]/den[ids])),loss_difference_mean=float(np.mean(difference)),
        loss_difference_rms=float(np.sqrt(np.mean(difference*difference))),
        loss_difference_max_abs=float(np.max(np.abs(difference))),
        prediction_rms=float(np.sqrt(np.mean(scaled*scaled))),prediction_max_abs=float(np.max(np.abs(scaled))),
        native_prediction_rms=float(np.sqrt(np.mean(raw*raw))),native_prediction_max_abs=float(np.max(np.abs(raw))))

def repeat_comparisons(first,second,first_states,second_states,targets,scale,seed_id,g):
    require(seed_id in SEEDS and g in (0,1),'Unknown seed/G')
    validate_panel(first,targets,scale);validate_panel(second,targets,scale)
    require(set(first_states)==set(second_states)==set(MODELS),'Incomplete state fingerprints')
    y=targets.astype(np.float64);rows=[]
    for model in MODELS:
        require(all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')
            for h in (first_states[model],second_states[model])),'Invalid state fingerprint')
        left=first[model].astype(np.float64);right=second[model].astype(np.float64)
        left_loss=np.mean(np.abs(left-y),axis=2);right_loss=np.mean(np.abs(right-y),axis=2)
        for j,period in enumerate(PERIODS):
            for metric in METRICS:
                den=scale.astype(np.float64) if metric=='scaled_mae' else np.ones(64)
                for scope in SCOPES:
                    ids=units(scope);primary=period=='pre' and metric=='scaled_mae' and model in POLICIES
                    result=stat(left_loss[j],right_loss[j],right[j]-left[j],den,ids)
                    rows.append(dict(seed_id=seed_id,G=int(g),model=model,left='R1',right='R2',period=period,metric=metric,scope=scope,
                        unique_units=len(ids),loss_difference_direction='R2_minus_R1_same_policy_seed',
                        **result,bitwise_prediction_equal=bool(np.array_equal(first[model][j,ids].copy().view(np.uint32),second[model][j,ids].copy().view(np.uint32))),
                        model_state_sha256_equal=first_states[model]==second_states[model],
                        primary_repeat_diagnostic=primary,threshold=REPEAT_THRESHOLD if primary else None,
                        within_tolerance=bool(result['loss_difference_rms']<=REPEAT_THRESHOLD) if primary else None))
    require(len(rows)==270,'Repeat population differs')
    return rows

def matched_policy_indices(masks):
    require(set(masks)==set(POLICIES),'Eight panel assignments required')
    for m in masks.values():
        require(m.shape==(64,) and m.dtype==np.int8 and np.isin(m,[0,1]).all(),'Invalid binary mask')
    twin=np.arange(64)^1;selected={}
    for panel in ('A','B'):
        panel_policies=[p for p in POLICIES if p.startswith('P_'+panel)]
        canonical=np.stack([2*masks[p][::2]+masks[p][1::2] for p in panel_policies])
        require(np.array_equal(np.sort(canonical,axis=0),np.tile(np.arange(4)[:,None],(1,32))),'Each pair must have all four states')
        for row in canonical:
            for f in range(4):require(np.array_equal(np.bincount(row[8*f:8*f+8],minlength=4),[2,2,2,2]),'Composition histogram differs')
        codes={p:2*masks[p]+masks[p][twin] for p in panel_policies}
        selected[panel]=[]
        for unit in range(64):
            for state in range(4):
                matches=[p for p in panel_policies if codes[p][unit]==state]
                require(len(matches)==1,'Ambiguous matched unit/state');selected[panel].append(matches[0])
    for index,(a,b) in enumerate(zip(selected['A'],selected['B'])):
        unit=index//4;remote=np.array([k for k in range(64) if k not in (unit,unit^1)])
        require(np.count_nonzero(masks[a][remote]!=masks[b][remote])>0,'Degenerate remote identity')
    return selected

def identity_comparisons(predictions,targets,scale,masks,seed_id,g,repeat_id):
    require(seed_id in SEEDS and g in (0,1) and repeat_id in REPEATS,'Unknown identity block')
    validate_panel(predictions,targets,scale);selected=matched_policy_indices(masks)
    unit_ids=np.repeat(np.arange(64),4);state_ids=np.tile(np.arange(4),64)
    forecasts={panel:np.stack([predictions[p][:,index//4,:] for index,p in enumerate(selected[panel])],axis=1).astype(np.float64)
        for panel in ('A','B')}
    y=targets[:,unit_ids,:].astype(np.float64)
    left_loss=np.mean(np.abs(forecasts['A']-y),axis=2);right_loss=np.mean(np.abs(forecasts['B']-y),axis=2)
    native=forecasts['B']-forecasts['A'];rows=[]
    for j,period in enumerate(PERIODS):
        for metric in METRICS:
            den=scale[unit_ids].astype(np.float64) if metric=='scaled_mae' else np.ones(256)
            for scope in SCOPES:
                ids=units(scope)
                for local_state in STATES:
                    choose=np.isin(unit_ids,ids)
                    if local_state!='all_states':choose &= state_ids==int(local_state,2)
                    entries=np.flatnonzero(choose)
                    require(len(entries)==len(ids)*(4 if local_state=='all_states' else 1),'Matched-state support differs')
                    primary=period=='pre' and metric=='scaled_mae'
                    result=stat(left_loss[j],right_loss[j],native[j],den,entries)
                    rows.append(dict(seed_id=seed_id,G=int(g),repeat_id=repeat_id,period=period,metric=metric,scope=scope,
                        local_state=local_state,unique_units=len(ids),loss_difference_direction='panel_B_minus_A_at_fixed_unit_state_and_histogram',
                        **result,entries_are_independent_sample_size=False,primary_identity_diagnostic=primary,
                        threshold=IDENTITY_THRESHOLD if primary else None,
                        within_tolerance=bool(result['loss_difference_rms']<=IDENTITY_THRESHOLD) if primary else None))
    require(len(rows)==150,'Identity population differs')
    return rows

def summarize(repeats,identities):
    repeat_population={(s,g,m,p,t,f) for s in SEEDS for g in (0,1) for m in MODELS for p in PERIODS for t in METRICS for f in SCOPES}
    identity_population={(s,g,r,p,t,f,z) for s in SEEDS for g in (0,1) for r in REPEATS for p in PERIODS for t in METRICS for f in SCOPES for z in STATES}
    require(len(repeats)==1620 and {(r['seed_id'],r['G'],r['model'],r['period'],r['metric'],r['scope']) for r in repeats}==repeat_population,'Missing/duplicate/unknown repeat row')
    require(len(identities)==1800 and {(r['seed_id'],r['G'],r['repeat_id'],r['period'],r['metric'],r['scope'],r['local_state']) for r in identities}==identity_population,'Missing/duplicate/unknown identity row')
    repeat_primary=[];identity_primary=[]
    for rs,flag,threshold,primary_list in ((repeats,'primary_repeat_diagnostic',REPEAT_THRESHOLD,repeat_primary),
        (identities,'primary_identity_diagnostic',IDENTITY_THRESHOLD,identity_primary)):
        for row in rs:
            primary=row['period']=='pre' and row['metric']=='scaled_mae' and (flag!='primary_repeat_diagnostic' or row['model'] in POLICIES)
            require(row[flag] is primary,'Relabelled primary diagnostic')
            require(np.isfinite(row['loss_difference_rms']) and row['loss_difference_rms']>=0,'Nonfinite/negative diagnostic RMS')
            require(row['threshold']==(threshold if primary else None),'Changed diagnostic threshold')
            require(row['within_tolerance'] is (bool(row['loss_difference_rms']<=threshold) if primary else None),'Changed diagnostic decision')
            if primary:primary_list.append(row)
    require(len(repeat_primary)==240 and len(identity_primary)==300,'Wrong primary denominators')
    repeat_failures=[r for r in repeat_primary if not r['within_tolerance']]
    identity_failures=[r for r in identity_primary if not r['within_tolerance']]
    return dict(operational_repeat_gate_passed=not repeat_failures,fixed_composition_identity_gate_passed=not identity_failures,
        identity_interpretation_admissible=not repeat_failures,diagnostic_joint_gate_passed=not repeat_failures and not identity_failures,
        repeat_threshold=REPEAT_THRESHOLD,identity_threshold=IDENTITY_THRESHOLD,repeat_full_rows=1620,identity_full_rows=1800,
        repeat_primary_rows=240,identity_primary_rows=300,repeat_failure_count=len(repeat_failures),identity_failure_count=len(identity_failures),
        maximum_primary_repeat_loss_rms=max(r['loss_difference_rms'] for r in repeat_primary),
        maximum_primary_identity_loss_rms=max(r['loss_difference_rms'] for r in identity_primary),
        repeat_failures=repeat_failures,identity_failures=identity_failures,
        independent_base_worlds=1,new_independent_base_worlds=0,allocation_panels=2,training_seed_values=3,cross_session_repeats=2,
        method_efficacy_claimed=False,statistical_confirmation_claimed=False,variance_subtraction=False,
        confidence_intervals=None,p_values=None,power=None,automatic_next_experiment=False,
        scope='One existing selected base02; three paired trainingseeds and two cross-session repetitions; all unit-state entries dependent; two realized allocation panels only; no original Z-C efficacy retest.')
