"""Independent B arithmetic audit: rebuild both global diagnostic tables from native prediction bytes.

This is the separate arithmetic audit that protocol/correction_b_result_audit_contract_v01.json requires
after the frozen global analysis (scripts/analyze_correction_b_v01.py, output directory
evidence/correction_b_global_diagnostic_v01). It starts only after both independent worker integrity
audits passed. Each prediction payload is read once; its bytes and SHA-256 must equal the worker batch
provenance, the backup manifest and the evaluation artifact record before the same in-memory bytes are
decoded. NumPy only decodes .npz archives (np.load on verified bytes, tolist, tobytes); every reduction is
scalar Python float arithmetic with math.fsum. The production scorer and analyzer are fingerprinted as
bytes and never imported. One new evidence JSON is created exclusively; existing files are never touched.
Run from the project root:  python3 -B scripts/audit_correction_b_result_v01.py [--check-only]
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENT='correction_b_v01'
POLICIES=tuple(f'P_{panel}{k}' for panel in ('A','B') for k in range(4))
PANELS={panel:tuple(p for p in POLICIES if p[2]==panel) for panel in ('A','B')}
MODELS=('F',)+POLICIES
SEEDS=('s01','s02','s03');GROUPS=(0,1);REPEATS=('R1','R2')
PERIODS=('pre','post','repeat');METRICS=('scaled_mae','mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift');SCOPES=('all',)+FAMILIES
LOCAL_STATES=('00','01','10','11');STATES=('all_states',)+LOCAL_STATES
UNITS=64;HORIZON=16;CONTEXT=128;LAG=7
REPEAT_THRESHOLD=0.001;IDENTITY_THRESHOLD=0.005
TOLERANCE=dict(relative=1e-12,absolute=1e-12)
SCALE_RELATIVE_TOLERANCE=1e-6
WEIGHT_BYTES=475963368
AUDIT_SCHEMA='correction_b_worker_independent_integrity_v01'
CONTRACT='protocol/correction_b_result_audit_contract_v01.json'
DESIGN='protocol/correction_b_design_v01.json'
DESIGN_NOTE='protocol/CORRECTION_B_DESIGN_v01.md'
CONFIGS={w:f'protocol/correction_b_execution_v01_worker{w}.json' for w in (1,2)}
DELIVERIES={w:f'evidence/colab_correction_b_worker{w}_completed_v01' for w in (1,2)}
WORKER_AUDITS={w:f'evidence/CORRECTION_B_WORKER{w}_INDEPENDENT_AUDIT_v01.json' for w in (1,2)}
GLOBAL_DIR='evidence/correction_b_global_diagnostic_v01'
TABLE_FILES=dict(repeat='repeat_comparisons.csv',identity='identity_comparisons.csv')
PRODUCTION=dict(scorer='scripts/correction_b_scoring_v01.py',analyzer='scripts/analyze_correction_b_v01.py')
PRODUCTION_MODULES=('correction_b_scoring_v01','analyze_correction_b_v01','run_correction_b_v01',
    'aggregate_correction_b_worker_v01','audit_correction_b_worker_v01')
OUTPUT='evidence/CORRECTION_B_ARITHMETIC_AUDIT_v01.json'
EVALUATION_FIELDS=('pre_context','pre_target','post_context','post_target','repeat_context','repeat_target',
    'assigned_target','scale_lag7_fixed_pre_context')
ASSIGNMENT_FIELDS=('original_Z',)+POLICIES
FRESH_SOURCE=dict(F='fresh_frozen_base_evaluation',policy='fresh_audited_policy_training_and_evaluation')
FLOATS=('left_loss_mean','right_loss_mean','loss_difference_mean','loss_difference_rms','loss_difference_max_abs',
    'prediction_rms','prediction_max_abs','native_prediction_rms','native_prediction_max_abs')
COLUMNS=dict(
    repeat=dict(seed_id='str',G='int',model='str',left='str',right='str',period='str',metric='str',scope='str',
        unique_units='int',loss_difference_direction='str',entry_count='int',**{k:'float' for k in FLOATS},
        bitwise_prediction_equal='bool',model_state_sha256_equal='bool',primary_repeat_diagnostic='bool',
        threshold='float?',within_tolerance='bool?'),
    identity=dict(seed_id='str',G='int',repeat_id='str',period='str',metric='str',scope='str',local_state='str',
        unique_units='int',loss_difference_direction='str',entry_count='int',**{k:'float' for k in FLOATS},
        entries_are_independent_sample_size='bool',primary_identity_diagnostic='bool',threshold='float?',
        within_tolerance='bool?'))
KEYS=dict(repeat=('seed_id','G','model','period','metric','scope'),
    identity=('seed_id','G','repeat_id','period','metric','scope','local_state'))
POPULATION=dict(repeat=(1620,240),identity=(1800,300))
DIRECTION=dict(repeat='R2_minus_R1_same_policy_seed',identity='panel_B_minus_A_at_fixed_unit_state_and_histogram')
DEFINITIONS=dict(
    unit_loss='Per unit and period: arithmetic mean over the 16 horizon steps of |saved float32 median - float32 target|, both promoted exactly to Python float; prediction axis 0 follows the frozen period_order pre, post, repeat',
    metrics='scaled_mae divides each unit-level loss and loss difference by that unit stored float32 scale_lag7_fixed_pre_context; mae uses denominator 1',
    repeat_rows='R2 (worker 2) minus R1 (worker 1) for the same seed, G and model, F included: 6 seed/G x 9 models x 3 periods x 2 metrics x 5 scopes = 1620 rows',
    identity_rows='At every (unit, local state) the unique panel-B policy minus the unique panel-A policy giving that unit that state, within one seed/G/repeat block: 12 blocks x 3 periods x 2 metrics x 5 scopes x 5 states = 1800 rows',
    reductions='Unit(-state)-level differences are formed first; mean = fsum/n, RMS = sqrt(fsum(d*d)/n) with population denominator, max_abs exact; never a difference of two RMS values',
    supports='Matched single state: 64 entries overall, 16 per family; all_states: 256 dependent unit-state entries overall, 64 per family; unique_units = distinct units in the support',
    prediction_fields='prediction_rms/max_abs over all (entry, horizon) forecast differences in the loss-difference direction divided by the entry scale (scaled_mae) or 1 (mae); native_prediction_* unscaled for both metrics',
    repeat_flags='bitwise_prediction_equal: identical float32 bit patterns for every horizon of the scope units in that period; model_state_sha256_equal: recorded evaluation-model state SHA-256 equal for R1 and R2',
    primary='Repeat: pre and scaled_mae and one of the 8 trained policies (240 rows, threshold 0.001); identity: pre and scaled_mae for all 5 scopes x 5 states (300 rows, threshold 0.005); within_tolerance = RMS <= threshold, null on non-primary rows',
    gates='Repeat and identity gates are conjunctions over their primary rows; identity_interpretation_admissible = repeat gate passed; joint gate = both passed')
RESOLVED_AMBIGUITIES=[
    'Local-state bit order: the design states the composition with pair codes (first, second twin) while the diagnostic is per unit. The unit state was taken as own exposure bit then twin exposure bit; the independent matching reproduces all 256 rows (policy_A, policy_B, remote Hamming) of the frozen pre-execution matched_assignments.csv.',
    'Family membership and twins were taken from the frozen world_metadata.json family_labels and pair_ids, not from index arithmetic; both G worlds give contiguous 16-unit family blocks and unit XOR 1 twins.',
    'Pooled all_states rows treat the 256 (64 per family) unit-state entries as dependent entries of one vector, each unit contributing four entries with different matched policies; there is no per-unit averaging before the RMS.',
    'scaled_mae divides the per-unit loss difference by the same unit fixed pre scale before squaring (equivalently differences of scaled losses); left/right_loss_mean are means of scaled per-unit losses.',
    'RMS uses the population mean (divide by n); within_tolerance uses the inclusive <= of the frozen design.',
    'F rows are counted among the 1620 repeat rows but are descriptive only (threshold and within_tolerance null).',
    'prediction_*, native_prediction_*, unique_units, entry_count, bitwise_prediction_equal and model_state_sha256_equal are not defined in the design text; their definitions were read from the frozen scorer source (not imported) and implemented independently; bit patterns are compared as raw float32 bytes, so 0.0 and -0.0 differ.',
    'Model-state fingerprints were taken from each evaluation result.json and required equal to the batch and completion records before use.']


class AuditError(AssertionError):
    """A failed prerequisite or malformed frozen input; arithmetic disagreements are collected as mismatches."""


class _Missing:
    def __repr__(self):return 'MISSING'
MISSING=_Missing()


def require(ok,message):
    if not ok:raise AuditError(message)
def now():return datetime.now(timezone.utc).isoformat()
def sha(payload):return hashlib.sha256(payload).hexdigest()
def record_bytes(payload):return dict(bytes=len(payload),sha256=sha(payload))
def record(path):return record_bytes(Path(path).read_bytes())
def same(a,b):
    return (isinstance(a,dict) and isinstance(b,dict) and all(k in a and k in b for k in ('bytes','sha256'))
        and (a['bytes'],a['sha256'])==(b['bytes'],b['sha256']))
def safe(root,name):
    require(isinstance(name,str) and bool(name) and not Path(name).is_absolute(),'Absolute/untyped path '+repr(name))
    path=root/name;require(path.resolve()==path and path.is_relative_to(root),'Redirected/escaped path '+name)
    return path
def read_once(path,expected):
    """Read a payload once; every provenance record must describe exactly these bytes before anything decodes them."""
    payload=Path(path).read_bytes();observed=record_bytes(payload)
    require(len(expected)>0 and all(same(observed,item) for item in expected),'Payload differs from provenance '+str(path))
    return payload,observed
def load_json(path):
    payload=Path(path).read_bytes();return json.loads(payload),record_bytes(payload)
def hex64(value):
    require(isinstance(value,str) and len(value)==64 and set(value)<=set('0123456789abcdef'),'Invalid SHA-256 fingerprint')
    return value
def npz(payload,fields):
    """Decode a verified in-memory .npz payload (no pickle) into copies of its arrays."""
    with np.load(io.BytesIO(payload),allow_pickle=False) as archive:
        require(sorted(archive.files)==sorted(fields),'Unexpected archive fields '+repr(archive.files))
        return {k:archive[k].copy() for k in archive.files}
def native(array):
    """Exact float32 values as Python floats plus their C-order float32 bytes; NumPy performs no reduction."""
    require(isinstance(array,np.ndarray) and array.shape==(len(PERIODS),UNITS,HORIZON) and array.dtype.str=='<f4',
        'Invalid native float32 median')
    values=array.tolist()
    require(all(math.isfinite(x) for period in values for unit in period for x in unit),'Nonfinite native median')
    return dict(values=values,bits=array.tobytes(order='C'))
def unit_bits(item,period,unit):
    start=(period*UNITS+unit)*HORIZON*4;return item['bits'][start:start+HORIZON*4]


def mean(values):
    values=[float(x) for x in values]
    require(len(values)>0 and all(math.isfinite(x) for x in values),'Empty/nonfinite reduction')
    return math.fsum(values)/len(values)
def rms(values):return math.sqrt(mean(x*x for x in values))
def unit_mae(forecast,target):
    require(len(forecast)==len(target)==HORIZON,'Horizon length differs')
    return mean(abs(f-y) for f,y in zip(forecast,target))
def decide(value,threshold):return bool(value<=threshold)


def layout(family_labels,pair_ids):
    """Scope membership and twins from frozen per-unit labels (not from index arithmetic)."""
    require(len(family_labels)==len(pair_ids)==UNITS,'Unit layout size differs')
    scopes={'all':list(range(UNITS))}
    for family in FAMILIES:
        scopes[family]=[u for u in range(UNITS) if family_labels[u]==family]
        require(len(scopes[family])==16,'Family support differs '+family)
    require(sorted(u for f in FAMILIES for u in scopes[f])==list(range(UNITS)),'Unknown family label')
    twins=[]
    for u in range(UNITS):
        mates=[v for v in range(UNITS) if v!=u and pair_ids[v]==pair_ids[u]]
        require(len(mates)==1,'Twin pair structure differs');twins.append(mates[0])
    require(all(family_labels[u]==family_labels[t] for u,t in enumerate(twins)),'Twin pair crosses families')
    return scopes,twins
def local_state(mask,unit,twins):
    """Unit-level local twin state: own exposure bit, then twin exposure bit."""
    return f'{mask[unit]}{mask[twins[unit]]}'
def match_states(masks,scopes,twins):
    """Unique matched policy per panel for every (unit, local state); fixed composition and nondegenerate remote identity."""
    require(set(masks)==set(POLICIES),'Eight panel assignments required')
    for p,mask in masks.items():
        require(len(mask)==UNITS and all(type(x) is int and x in (0,1) for x in mask),'Invalid binary assignment '+p)
    pairs=sorted({tuple(sorted((u,twins[u]))) for u in range(UNITS)})
    for p in POLICIES:
        for family in FAMILIES:
            members=set(scopes[family]);codes=[f'{masks[p][a]}{masks[p][b]}' for a,b in pairs if a in members]
            require(len(codes)==8 and all(codes.count(q)==2 for q in LOCAL_STATES),'Fixed pair-state histogram differs '+p+'/'+family)
    selected={panel:{} for panel in PANELS}
    for panel,policies in PANELS.items():
        for u in range(UNITS):
            for q in LOCAL_STATES:
                found=[p for p in policies if local_state(masks[p],u,twins)==q]
                require(len(found)==1,'No unique matched policy for a unit/state');selected[panel][u,q]=found[0]
    hamming={}
    for u in range(UNITS):
        for q in LOCAL_STATES:
            a,b=selected['A'][u,q],selected['B'][u,q]
            hamming[u,q]=sum(masks[a][k]!=masks[b][k] for k in range(UNITS) if k not in (u,twins[u]))
            require(hamming[u,q]>0,'Degenerate remote identity')
    return selected,hamming


def statistics(left,right,difference,den,support):
    """Entry-level loss differences first, then their mean/RMS/max; prediction fields over (entry, horizon) values."""
    require(len(support)>0,'Empty support must not be represented as zero')
    loss=[(right[e]-left[e])/den[e] for e in support]
    raw=[x for e in support for x in difference[e]]
    scaled=[x/den[e] for e in support for x in difference[e]]
    return dict(entry_count=len(support),left_loss_mean=mean(left[e]/den[e] for e in support),
        right_loss_mean=mean(right[e]/den[e] for e in support),loss_difference_mean=mean(loss),
        loss_difference_rms=rms(loss),loss_difference_max_abs=max(abs(x) for x in loss),
        prediction_rms=rms(scaled),prediction_max_abs=max(abs(x) for x in scaled),
        native_prediction_rms=rms(raw),native_prediction_max_abs=max(abs(x) for x in raw))
def rebuild_repeat(first,second,first_states,second_states,target,scale,scopes,seed_id,g):
    """R2 minus R1 for one seed/G: 9 models x 3 periods x 2 metrics x 5 scopes."""
    require(set(first)==set(second)==set(first_states)==set(second_states)==set(MODELS),'Incomplete repeat model population')
    rows=[]
    for model in MODELS:
        left,right=first[model]['values'],second[model]['values']
        for j,period in enumerate(PERIODS):
            left_loss=[unit_mae(left[j][u],target[j][u]) for u in range(UNITS)]
            right_loss=[unit_mae(right[j][u],target[j][u]) for u in range(UNITS)]
            difference=[[b-a for a,b in zip(left[j][u],right[j][u])] for u in range(UNITS)]
            bitwise=[unit_bits(first[model],j,u)==unit_bits(second[model],j,u) for u in range(UNITS)]
            for metric in METRICS:
                den=[float(s) for s in scale] if metric=='scaled_mae' else [1.0]*UNITS
                for scope in SCOPES:
                    support=list(scopes[scope]);primary=period=='pre' and metric=='scaled_mae' and model!='F'
                    result=statistics(left_loss,right_loss,difference,den,support)
                    rows.append(dict(seed_id=seed_id,G=g,model=model,left='R1',right='R2',period=period,metric=metric,scope=scope,
                        unique_units=len(set(support)),loss_difference_direction=DIRECTION['repeat'],**result,
                        bitwise_prediction_equal=all(bitwise[u] for u in support),
                        model_state_sha256_equal=first_states[model]==second_states[model],primary_repeat_diagnostic=primary,
                        threshold=REPEAT_THRESHOLD if primary else None,
                        within_tolerance=decide(result['loss_difference_rms'],REPEAT_THRESHOLD) if primary else None))
    require(len(rows)==len(MODELS)*len(PERIODS)*len(METRICS)*len(SCOPES),'One seed/G repeat population differs')
    return rows
def rebuild_identity(predictions,target,scale,selected,scopes,seed_id,g,repeat_id):
    """Panel B minus panel A at every matched (unit, local state) entry for one seed/G/repeat block."""
    require(set(predictions)==set(MODELS),'Incomplete identity model population')
    entries=[(u,q) for u in range(UNITS) for q in LOCAL_STATES]
    rows=[]
    for j,period in enumerate(PERIODS):
        a=[predictions[selected['A'][e]]['values'][j][e[0]] for e in entries]
        b=[predictions[selected['B'][e]]['values'][j][e[0]] for e in entries]
        left_loss=[unit_mae(x,target[j][u]) for x,(u,q) in zip(a,entries)]
        right_loss=[unit_mae(x,target[j][u]) for x,(u,q) in zip(b,entries)]
        difference=[[z-x for x,z in zip(xa,xb)] for xa,xb in zip(a,b)]
        for metric in METRICS:
            den=[float(scale[u]) for u,q in entries] if metric=='scaled_mae' else [1.0]*len(entries)
            for scope in SCOPES:
                members=set(scopes[scope])
                for state in STATES:
                    support=[i for i,(u,q) in enumerate(entries) if u in members and state in ('all_states',q)]
                    require(len(support)==len(members)*(len(LOCAL_STATES) if state=='all_states' else 1),'Matched-state support differs')
                    primary=period=='pre' and metric=='scaled_mae'
                    result=statistics(left_loss,right_loss,difference,den,support)
                    rows.append(dict(seed_id=seed_id,G=g,repeat_id=repeat_id,period=period,metric=metric,scope=scope,local_state=state,
                        unique_units=len({entries[i][0] for i in support}),loss_difference_direction=DIRECTION['identity'],**result,
                        entries_are_independent_sample_size=False,primary_identity_diagnostic=primary,
                        threshold=IDENTITY_THRESHOLD if primary else None,
                        within_tolerance=decide(result['loss_difference_rms'],IDENTITY_THRESHOLD) if primary else None))
    require(len(rows)==len(PERIODS)*len(METRICS)*len(SCOPES)*len(STATES),'One identity block population differs')
    return rows
def key(table,row):return tuple(row[k] for k in KEYS[table])
def summarize(repeat_rows,identity_rows):
    """Conjunctive primary gates; failures stay individual rows and are never averaged away."""
    for table,rows in (('repeat',repeat_rows),('identity',identity_rows)):
        full=POPULATION[table][0];require(len(rows)==full and len({key(table,r) for r in rows})==full,'Full/unique '+table+' population differs')
    repeat_primary=[r for r in repeat_rows if r['primary_repeat_diagnostic']]
    identity_primary=[r for r in identity_rows if r['primary_identity_diagnostic']]
    require((len(repeat_primary),len(identity_primary))==(POPULATION['repeat'][1],POPULATION['identity'][1]),'Primary denominators differ')
    repeat_failures=[r for r in repeat_primary if not r['within_tolerance']]
    identity_failures=[r for r in identity_primary if not r['within_tolerance']]
    summary=dict(operational_repeat_gate_passed=not repeat_failures,fixed_composition_identity_gate_passed=not identity_failures,
        identity_interpretation_admissible=not repeat_failures,diagnostic_joint_gate_passed=not repeat_failures and not identity_failures,
        repeat_threshold=REPEAT_THRESHOLD,identity_threshold=IDENTITY_THRESHOLD,repeat_full_rows=len(repeat_rows),
        identity_full_rows=len(identity_rows),repeat_primary_rows=len(repeat_primary),identity_primary_rows=len(identity_primary),
        repeat_failure_count=len(repeat_failures),identity_failure_count=len(identity_failures),
        maximum_primary_repeat_loss_rms=max(r['loss_difference_rms'] for r in repeat_primary),
        maximum_primary_identity_loss_rms=max(r['loss_difference_rms'] for r in identity_primary))
    return summary,repeat_failures,identity_failures
def population(repeat_block,identity_block):
    """Relabel one artificial block to the full seed/G/repeat key population (fixtures only)."""
    return ([dict(r,seed_id=s,G=g) for s in SEEDS for g in GROUPS for r in repeat_block],
        [dict(r,seed_id=s,G=g,repeat_id=x) for s in SEEDS for g in GROUPS for x in REPEATS for r in identity_block])


class Mismatches:
    """Every disagreement with the analyzer output is counted; the first ones are kept verbatim."""
    def __init__(self,limit=200):self.count=0;self.items=[];self.limit=limit
    def add(self,where,kind,row=None,field=None,found=MISSING,expected=MISSING):
        self.count+=1
        if len(self.items)<self.limit:
            self.items.append(dict(where=where,kind=kind,row=None if row is None else list(row),field=field,
                found=repr(found)[:240],expected=repr(expected)[:240]))
def parse_cell(text,kind):
    if kind=='str':return text
    if kind=='int':
        require(text.isdigit() or (text[:1]=='-' and text[1:].isdigit()),'Noninteger cell '+repr(text));return int(text)
    if kind in ('float','float?'):
        if kind=='float?' and text=='':return None
        try:value=float(text)
        except ValueError:raise AuditError('Nonnumeric cell '+repr(text)) from None
        require(math.isfinite(value),'Nonfinite cell '+repr(text));return value
    if kind in ('bool','bool?'):
        if kind=='bool?' and text=='':return None
        require(text in ('True','False'),'Nonboolean cell '+repr(text));return text=='True'
    raise AuditError('Unknown column kind '+kind)
def read_csv_rows(path,table,mismatches,where):
    """Typed CSV rows; a malformed cell is recorded as a mismatch and left as text, never coerced."""
    columns=COLUMNS[table]
    with Path(path).open(newline='',encoding='utf-8') as handle:
        reader=csv.DictReader(handle);header=list(reader.fieldnames or []);raw=list(reader)
    rows=[]
    for number,item in enumerate(raw,start=2):
        typed={}
        for field,text in item.items():
            kind=columns.get(field) if isinstance(field,str) else None
            if kind is None or not isinstance(text,str):typed[field]=text;continue
            try:typed[field]=parse_cell(text,kind)
            except AuditError as error:mismatches.add(where,'malformed_cell',[number],field,text,str(error));typed[field]=text
        rows.append(typed)
    return header,rows
def compare_rows(table,where,actual,expected,mismatches):
    """Key-matched comparison; float fields within tolerance (absolute differences tracked), all others typed-exact."""
    columns=COLUMNS[table];maxima={k:0.0 for k in FLOATS};floats=exact=identical=0;index={}
    expected_keys=[key(table,r) for r in expected];wanted=set(expected_keys);order=[]
    for row in actual:
        try:k=key(table,row);hash(k)
        except (KeyError,TypeError):mismatches.add(where,'row_without_identity');continue
        order.append(k)
        if k in index:mismatches.add(where,'duplicate_row',k)
        elif k not in wanted:mismatches.add(where,'unknown_row',k)
        else:index[k]=row
    for row in expected:
        k=key(table,row);got=index.get(k)
        if got is None:mismatches.add(where,'missing_row',k);continue
        if set(got)!=set(columns):mismatches.add(where,'field_population',k,None,sorted(map(str,got)),list(columns))
        for field,kind in columns.items():
            v=row[field];x=got.get(field,MISSING)
            if kind=='float':
                floats+=1;ok=type(x) in (int,float) and math.isfinite(x)
                if ok:
                    maxima[field]=max(maxima[field],abs(x-v))
                    identical+=type(x) is float and x==v and math.copysign(1.0,x)==math.copysign(1.0,v)
                    ok=math.isclose(x,v,rel_tol=TOLERANCE['relative'],abs_tol=TOLERANCE['absolute'])
            else:
                exact+=1;ok=(x is None and v is None) or (type(x) is type(v) and x==v)
            if not ok:mismatches.add(where,'value',k,field,x,v)
    return dict(rows_expected=len(expected),rows_found=len(actual),rows_matched=len(index),row_order_identical=order==expected_keys,
        float_values_checked=floats,float_values_bit_identical=identical,exact_values_checked=exact,maximum_absolute_difference_per_field=maxima,
        maximum_absolute_difference=max(maxima.values()))
def compare_values(where,actual,expected,mismatches):
    """Typed exact comparison, tolerance only for float fields; returns the absolute differences of float fields."""
    differences={}
    for field,v in expected.items():
        x=actual.get(field,MISSING) if isinstance(actual,dict) else MISSING
        if type(v) is float:
            ok=type(x) in (int,float) and math.isfinite(x)
            if ok:
                differences[field]=abs(x-v);ok=math.isclose(x,v,rel_tol=TOLERANCE['relative'],abs_tol=TOLERANCE['absolute'])
        else:ok=(x is None and v is None) or (type(x) is type(v) and x==v)
        if not ok:mismatches.add(where,'value',None,field,x,v)
    return differences
def csv_bytes(rows,fieldnames):
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(fieldnames));writer.writeheader();writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


class Frozen:
    """Input fingerprints pinned identically by both frozen worker configurations."""
    def __init__(self,root,configs):self.root=root;self.configs=configs;self.records={}
    def item(self,name):
        items=[c['frozen_files'].get(name) for c in self.configs.values()]
        require(all(isinstance(x,dict) for x in items) and all(same(items[0],x) for x in items),'Frozen record missing/inconsistent '+name)
        return items[0]
    def check(self,name):
        _,observed=read_once(safe(self.root,name),[self.item(name)]);self.records[name]=observed
    def payload(self,name):
        payload,observed=read_once(safe(self.root,name),[self.item(name)]);self.records[name]=observed;return payload
def load_worker(root,w,contract):
    """Passed independent integrity audit, frozen config and the audited unscored batch/backup records of one worker."""
    audit,audit_record=load_json(safe(root,WORKER_AUDITS[w]))
    require(audit.get('schema')==AUDIT_SCHEMA and audit.get('worker_id')==w,f'Wrong worker {w} integrity audit')
    for field in contract['required_true_fields']:require(audit.get(field) is True,f'Worker {w} integrity prerequisite not true: {field}')
    for field in contract['required_identity_fields']:require(field in audit,f'Worker {w} audit identity field missing: {field}')
    require(str(audit.get('status','')).startswith('passed') and audit.get('failure_count')==0,f'Worker {w} integrity audit not passed')
    config,config_record=load_json(safe(root,CONFIGS[w]))
    require(audit['execution_config_sha256']==config_record['sha256'],f'Worker {w} audited config differs')
    require(config['worker_id']==w and config['repeat_id']==f'R{w}' and config['experiment_id']==EXPERIMENT,f'Worker {w} config identity differs')
    delivery=safe(root,DELIVERIES[w])
    payload,batch_record=read_once(safe(delivery,'scientific/batch_result.json'),[audit['scientific_batch_result']]);batch=json.loads(payload)
    payload,backup_record=read_once(safe(delivery,'backup_manifest.json'),[audit['backup_manifest']]);backup=json.loads(payload)
    require(batch['batch_run_id']==backup['run_id']==audit['run_id'] and audit['run_id'].startswith(config['run_prefix']),f'Worker {w} run binding differs')
    require(batch['status']=='passed' and batch['worker_id']==w and batch['repeat_id']==f'R{w}' and batch['diagnostic_metrics_computed'] is False
        and batch['execution_config_sha256']==config_record['sha256'],f'Worker {w} batch not passed/unscored or config differs')
    require([r['world_key'] for r in batch['worlds']]==list(config['world_order'])==[c['world_key'] for c in config['worlds']],f'Worker {w} cell order differs')
    weights=[item for name,item in backup['files'].items() if name.endswith('/final_model/model.safetensors')]
    require(all(item['bytes']==WEIGHT_BYTES for item in weights),f'Worker {w} remote weight size differs')
    return dict(worker=w,audit=audit,audit_record=audit_record,config=config,config_record=config_record,root=delivery,batch=batch,
        batch_record=batch_record,backup=backup,backup_record=backup_record,weight_files=len(weights),weight_bytes=sum(x['bytes'] for x in weights))
def bind_design(design,configs):
    """The constants of this audit must be the frozen design and evaluation contract."""
    d=design['diagnostics']
    require(tuple(d['periods'])==PERIODS and tuple(d['metrics'])==METRICS and tuple(d['scopes'])==SCOPES and tuple(d['states'])==STATES,'Design axes differ')
    require((d['repeat_full_rows'],d['repeat_primary_rows'])==POPULATION['repeat'] and (d['identity_full_rows'],d['identity_primary_rows'])==POPULATION['identity'],'Design populations differ')
    require(d['repeat_threshold']==REPEAT_THRESHOLD and d['identity_threshold']==IDENTITY_THRESHOLD and d['inequality']=='<=','Design tolerances differ')
    require(d['primary_period']=='pre' and d['primary_metric']=='scaled_mae','Design primary slice differs')
    require(d['identity_direction']=='panel_B_unique_matched_policy_minus_panel_A_unique_matched_policy','Design identity direction differs')
    require((d['unit_state_entries_per_state_overall'],d['unit_state_entries_per_state_family'],d['pooled_unit_state_entries_overall'],
        d['pooled_unit_state_entries_family'])==(64,16,256,64),'Design entry counts differ')
    require(all(d[k] is False for k in ('variance_subtraction','CI','p_values','power','automatic_next_experiment')),'Design inference flags differ')
    require(tuple(design['policies'])==POLICIES and tuple(design['models'])==MODELS,'Design model population differs')
    for config in configs.values():
        e=config['evaluation']
        require(tuple(e['period_order'])==PERIODS and e['native_dtype']=='float32' and e['fixed_scale']=='scale_lag7_fixed_pre_context'
            and tuple(e['models'])==MODELS and e['expected_prediction_shape']==[len(PERIODS),UNITS,HORIZON] and e['quantile']==0.5
            and e['prediction_length']==HORIZON and e['context_length']==CONTEXT,'Evaluation contract differs')
        require(config['diagnostics']==d,'Worker diagnostics differ from the design')
def load_inputs(root,configs,frozen):
    """Targets, fixed scales, panel masks and unit layout from the frozen dataset directories, with cross-checks."""
    cells=[c for config in configs.values() for c in config['worlds']];directories={}
    for g in GROUPS:
        names={c['dataset_dir'] for c in cells if c['group_level']==g}
        require(len(names)==1,'G dataset directory differs between cells');directories[g]=names.pop()
    require(len(set(directories.values()))==len(GROUPS),'G conditions share one dataset directory')
    targets={};scales={};masks={};layouts={};per_g={}
    for g,directory in directories.items():
        arrays=npz(frozen.payload(directory+'/evaluation.npz'),EVALUATION_FIELDS);stacked=[]
        for period in PERIODS:
            t=arrays[period+'_target'];require(t.shape==(UNITS,HORIZON) and t.dtype.str=='<f4','Invalid '+period+' target');stacked.append(t.tolist())
        require(all(math.isfinite(x) for p in stacked for u in p for x in u),'Nonfinite target')
        s=arrays['scale_lag7_fixed_pre_context'];require(s.shape==(UNITS,) and s.dtype.str=='<f4','Invalid fixed scale')
        scale=s.tolist();require(all(math.isfinite(x) and x>0 for x in scale),'Nonpositive/nonfinite fixed scale')
        c=arrays['pre_context'];require(c.shape==(UNITS,CONTEXT) and c.dtype.str=='<f4','Invalid pre context')
        lagged=[mean(abs(row[t]-row[t-LAG]) for t in range(LAG,CONTEXT)) for row in c.tolist()]
        scale_error=max(abs(a-b)/b for a,b in zip(lagged,scale))
        require(scale_error<=SCALE_RELATIVE_TOLERANCE,'Stored scale is not the lag-7 MAE of the pre context')
        assignment=npz(frozen.payload(directory+'/assignments.npz'),ASSIGNMENT_FIELDS);current={}
        for p in POLICIES:
            m=assignment[p];require(m.shape==(UNITS,) and m.dtype.str=='|i1','Invalid assignment array '+p);current[p]=m.tolist()
        metadata=json.loads(frozen.payload(directory+'/world_metadata.json'))
        require(metadata['dataset_dir']==directory and metadata['group_level']==g,'World metadata identity differs')
        targets[g]=stacked;scales[g]=scale;masks[g]=current;layouts[g]=(list(metadata['family_labels']),list(metadata['pair_ids']))
        per_g[str(g)]=dict(dataset_dir=directory,target_float32_sha256=sha(b''.join(arrays[p+'_target'].tobytes() for p in PERIODS)),
            scale_float32_sha256=sha(s.tobytes()),scale_lag7_fsum_max_relative_difference=scale_error)
    require(masks[0]==masks[1] and layouts[0]==layouts[1],'G conditions use different panels or unit layouts')
    labels,pair_ids=layouts[0];scopes,twins=layout(labels,pair_ids);selected,hamming=match_states(masks[0],scopes,twins)
    base=Path(directories[0]).parent.as_posix();require(base==Path(directories[1]).parent.as_posix(),'Dataset roots differ')
    randomization=json.loads(frozen.payload(base+'/panel_randomization.json'))
    require({p:randomization['masks'][p] for p in POLICIES}==masks[0],'Frozen panel randomization differs from the assignment archives')
    table=list(csv.DictReader(io.StringIO(frozen.payload(base+'/matched_assignments.csv').decode('utf-8'),newline='')))
    frozen_rows={(r['unit_id'],r['local_state']):r for r in table}
    require(len(table)==len(frozen_rows)==UNITS*len(LOCAL_STATES),'Frozen matched table population differs')
    for u in range(UNITS):
        for q in LOCAL_STATES:
            wanted=dict(unit_id=str(u),pair_id=str(pair_ids[u]),family=labels[u],local_state=q,policy_A=selected['A'][u,q],
                policy_B=selected['B'][u,q],remote_hamming_excluding_local_pair=str(hamming[u,q]))
            require(frozen_rows.get((str(u),q))==wanted,f'Independent matching differs from frozen matched_assignments.csv at unit {u} state {q}')
    evidence=dict(per_G=per_g,scale_rule='mean over t=7..127 of |pre_context[t]-pre_context[t-7]| (fsum, float64) versus the stored float32 scale',
        scale_relative_tolerance=SCALE_RELATIVE_TOLERANCE,
        layout=dict(source='world_metadata.json family_labels and pair_ids (identical for both G worlds)',
            families_are_contiguous_16_unit_blocks=all(scopes[f]==list(range(16*i,16*i+16)) for i,f in enumerate(FAMILIES)),
            twins_are_unit_xor_1=all(t==u^1 for u,t in enumerate(twins))),
        matching=dict(unit_state_entries=len(hamming),unique_policy_per_unit_state_and_panel=True,
            pair_state_histogram_per_policy_and_family={q:2 for q in LOCAL_STATES},remote_hamming_excluding_local_pair_min=min(hamming.values()),
            remote_hamming_excluding_local_pair_max=max(hamming.values()),frozen_matched_assignments_csv_rows_equal=len(table),
            frozen_panel_randomization_masks_equal=True,identical_masks_for_both_G=True))
    return dict(targets=targets,scales=scales,scopes=scopes,twins=twins,selected=selected,hamming=hamming,evidence=evidence)
def load_block(x,row,cell):
    """One seed/G/repeat cell: provenance-checked single read of each of its 9 prediction payloads."""
    w=x['worker'];files=x['backup']['files'];world_key=row['world_key']
    for field in ('world_key','world_id','worker_id','seed_id','repeat_id','group_level','source_world_key','source_world_id','training_seed'):
        require(row[field]==cell[field],f'Worker cell identity differs: {world_key}/{field}')
    require(row['repeat_id']==f'R{w}' and row['status']=='passed' and row['diagnostic_metrics_computed'] is False,'World not passed/unscored '+world_key)
    require(set(row['prediction_provenance'])==set(row['evaluation_model_state_sha256_per_model'])==set(row['evaluation_result_files'])==set(MODELS),
        'Incomplete fresh model population '+world_key)
    world=safe(x['root'],'scientific/'+world_key)
    payload,completion=read_once(safe(world,'completion.json'),[files[f'scientific/{world_key}/completion.json']]);completion_json=json.loads(payload)
    require(completion_json['prediction_provenance']==row['prediction_provenance']
        and completion_json['evaluation_model_state_sha256_per_model']==row['evaluation_model_state_sha256_per_model'],'Completion provenance differs '+world_key)
    predictions={};states={};records={};inventory=[]
    for m in MODELS:
        item=row['prediction_provenance'][m];relative=f'evaluation/{m}/predictions.npz'
        require(item['path']==relative and item['source']==(FRESH_SOURCE['F'] if m=='F' else FRESH_SOURCE['policy']),f'Not a fresh B prediction {world_key}/{m}')
        payload,_=read_once(safe(world,f'evaluation/{m}/result.json'),[row['evaluation_result_files'][m],files[f'scientific/{world_key}/evaluation/{m}/result.json']])
        evaluation=json.loads(payload)
        require(evaluation['status']=='passed' and evaluation['policy_id']==m and evaluation['world_key']==world_key and evaluation['repeat_id']==row['repeat_id']
            and evaluation['seed_id']==row['seed_id'] and evaluation['group_level']==row['group_level']
            and evaluation['model_origin']==('frozen_base' if m=='F' else 'fresh_trained_policy')
            and evaluation['prediction_shape']==[len(PERIODS),UNITS,HORIZON] and evaluation['native_prediction_dtype']=='float32',f'Evaluation record differs {world_key}/{m}')
        states[m]=hex64(evaluation['evaluation_model_state_sha256'])
        require(states[m]==row['evaluation_model_state_sha256_per_model'][m],f'Evaluation state fingerprint differs {world_key}/{m}')
        payload,observed=read_once(safe(world,relative),[item,files[f'scientific/{world_key}/{relative}'],evaluation['artifacts']['predictions.npz']])
        predictions[m]=native(npz(payload,('median',))['median']);records[m]=observed
        inventory.append(dict(worker_id=w,world_key=world_key,model=m,file=observed,native_float32_c_order_sha256=sha(predictions[m]['bits'])))
    return dict(worker=w,world_key=world_key,key=(row['seed_id'],row['group_level'],row['repeat_id']),predictions=predictions,states=states,
        records=records,completion=completion,inventory=inventory,trained=len(POLICIES),
        optimizer_updates=sum(row['actual_optimizer_updates_per_policy'][p] for p in POLICIES),
        evaluation_forwards=sum(row['actual_evaluation_forwards_per_model'][m] for m in MODELS))


def artificial():
    """ARTIFICIAL balanced two-panel layout for self-tests only (never evidence)."""
    scopes,twins=layout([f for f in FAMILIES for _ in range(16)],[u//2 for u in range(UNITS)]);masks={}
    for panel,base,step in (('A',(0,1,2,3,0,1,2,3),1),('B',(3,1,0,2,2,0,3,1),3)):
        for k,p in enumerate(PANELS[panel]):
            masks[p]=[bit for pair in range(UNITS//2) for bit in divmod((base[pair%8]+step*k)%4,2)]
    target=[[[0.0]*HORIZON for _ in range(UNITS)] for _ in PERIODS]
    return scopes,twins,masks,target
def constant_block(value=1.0,overrides=None):
    arrays={m:np.full((len(PERIODS),UNITS,HORIZON),value,dtype=np.float32) for m in MODELS}
    for m,v in (overrides or {}).items():arrays[m]=np.full((len(PERIODS),UNITS,HORIZON),v,dtype=np.float32)
    return {m:native(a) for m,a in arrays.items()}
def fixtures():
    """Self-tests of the independent arithmetic on ARTIFICIAL panels; returns named booleans or raises."""
    scopes,twins,masks,target=artificial();scale=[1.0]*UNITS;states={m:'a'*64 for m in MODELS}
    selected,_=match_states(masks,scopes,twins);ones=constant_block()
    def rep(second,first=ones,den=scale):return rebuild_repeat(first,second,states,states,target,den,scopes,'s01',0)
    def ide(block):return rebuild_identity(block,target,scale,selected,scopes,'s01',0,'R1')
    exact_repeat=rep(ones);exact_identity=ide(ones)
    require(all(r['loss_difference_rms']==0 and r['native_prediction_rms']==0 and r['loss_difference_max_abs']==0 for r in exact_repeat+exact_identity)
        and all(r['bitwise_prediction_equal'] and r['model_state_sha256_equal'] for r in exact_repeat),'Exact identity fixture failed')
    require(all(r['entry_count']==len(scopes[r['scope']])*(4 if r['local_state']=='all_states' else 1) and r['unique_units']==len(scopes[r['scope']])
        for r in exact_identity),'Identity support fixture failed')
    moved=[r for r in rep(constant_block(1.0,{'P_A0':3.0})) if r['model']=='P_A0']
    require(all(r['left_loss_mean']==1 and r['right_loss_mean']==3 and r['loss_difference_mean']==2 and not r['bitwise_prediction_equal'] for r in moved),
        'R2-minus-R1 direction fixture failed')
    require(all(r['left_loss_mean']==1 and r['right_loss_mean']==2 and r['loss_difference_mean']==1
        for r in ide(constant_block(1.0,{p:2.0 for p in PANELS['B']}))),'Panel B-minus-A direction fixture failed')
    require(all(r['loss_difference_rms']==0 and r['native_prediction_rms']==2 and r['prediction_rms']==2
        for r in ide(constant_block(1.0,{p:-1.0 for p in PANELS['B']}))),'L1 kink fixture failed')
    signed=rep(constant_block(0.0,{'F':-0.0}),first=constant_block(0.0))
    require(all(r['bitwise_prediction_equal'] is (r['model']!='F') and r['native_prediction_rms']==0 for r in signed),'Signed-zero bitwise fixture failed')
    rows={r['metric']:r for r in rep(constant_block(1.0,{'P_A0':5.0}),den=[2.0]*16+[1.0]*48) if r['model']=='P_A0' and r['scope']=='ar1' and r['period']=='pre'}
    require(rows['mae']['loss_difference_rms']==4 and rows['scaled_mae']['loss_difference_rms']==2 and rows['scaled_mae']['prediction_rms']==2
        and rows['mae']['native_prediction_rms']==rows['scaled_mae']['native_prediction_rms']==rows['mae']['prediction_rms']==4,'Fixed unit scale fixture failed')
    arrays={m:np.ones((len(PERIODS),UNITS,HORIZON),dtype=np.float32) for m in MODELS}
    for p in PANELS['B']:
        for u in range(UNITS):
            q=local_state(masks[p],u,twins);arrays[p][:,u,:]=1.0+(q=='00')-(q=='11')
    rows={(r['scope'],r['local_state']):r for r in ide({m:native(a) for m,a in arrays.items()}) if r['period']=='pre' and r['metric']=='scaled_mae'}
    require(rows['all','all_states']['loss_difference_mean']==0 and rows['all','all_states']['loss_difference_rms']==math.sqrt(0.5)
        and rows['all','00']['loss_difference_rms']==1 and rows['all','01']['loss_difference_rms']==0 and rows['ar1','11']['loss_difference_mean']==-1,
        'Pooled unit-state entry fixture failed')
    summary,_,_=summarize(*population(rep(constant_block(1.0,{'F':101.0})),exact_identity))
    require(summary['operational_repeat_gate_passed'] and summary['repeat_failure_count']==0 and summary['maximum_primary_repeat_loss_rms']==0
        and summary['diagnostic_joint_gate_passed'],'F-only repeat change entered the gate')
    summary,failures,_=summarize(*population(rep(constant_block(1.0,{'P_B3':1.5})),exact_identity))
    require(not summary['operational_repeat_gate_passed'] and summary['repeat_failure_count']==len(failures)==30 and summary['maximum_primary_repeat_loss_rms']==0.5
        and not summary['identity_interpretation_admissible'] and not summary['diagnostic_joint_gate_passed'] and summary['fixed_composition_identity_gate_passed'],
        'Conjunctive repeat failure fixture failed')
    summary,_,failures=summarize(*population(exact_repeat,ide(constant_block(1.0,{'P_B0':1.25}))))
    require(not summary['fixed_composition_identity_gate_passed'] and summary['identity_interpretation_admissible'] and summary['identity_failure_count']==len(failures)==300,
        'Identity failure fixture failed')
    require(decide(IDENTITY_THRESHOLD,IDENTITY_THRESHOLD) and not decide(math.nextafter(IDENTITY_THRESHOLD,1.0),IDENTITY_THRESHOLD),'Inclusive threshold fixture failed')
    for broken in (dict(masks,P_A1=list(masks['P_A0'])),{**masks,**{b:list(masks[a]) for a,b in zip(PANELS['A'],PANELS['B'])}},
            dict(masks,P_A0=[1,1]+masks['P_A0'][2:])):
        try:match_states(broken,scopes,twins)
        except AuditError:continue
        raise AuditError('Invalid panel fixture accepted')
    return dict(exact_identity_zero=True,identity_entry_and_unit_support=True,repeat_direction_R2_minus_R1=True,identity_direction_B_minus_A=True,
        L1_kink_prediction_fields=True,signed_zero_bitwise=True,fixed_unit_scale_before_RMS=True,pooled_states_are_dependent_entries=True,
        F_rows_descriptive_not_gated=True,repeat_failures_conjunctive=True,identity_failures_counted=True,inclusive_threshold=True,
        nonunique_match_rejected=True,degenerate_remote_identity_rejected=True,composition_histogram_enforced=True)


def margins(table,rows,flag,threshold):
    primary=[r for r in rows if r[flag]];closest=min(primary,key=lambda r:abs(r['loss_difference_rms']-threshold))
    return dict(threshold=threshold,closest_primary_row=list(key(table,closest)),closest_primary_rms=closest['loss_difference_rms'],
        closest_absolute_margin=abs(closest['loss_difference_rms']-threshold),
        primary_rows_within_1e_minus_9_of_threshold=sum(abs(r['loss_difference_rms']-threshold)<=1e-9 for r in primary))
def command_line():
    return 'python3'+(' -B' if sys.flags.dont_write_bytecode else '')+' '+' '.join(sys.argv)
def write_report(result,path):
    """Serialize first (no NaN), then create the file exclusively; an existing file is never replaced."""
    path=Path(path);text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    require(not path.exists(),'Refuse to overwrite existing evidence '+str(path))
    with path.open('x',encoding='utf-8') as handle:handle.write(text)
    return record(path)


def audit(root=ROOT,write=True,output=None):
    started=now();root=Path(root).resolve()
    require('torch' not in sys.modules,'Model runtime unexpectedly imported')
    output=safe(root,OUTPUT) if output is None else Path(output).resolve()
    if write:require(not output.exists(),'Refuse to overwrite existing evidence '+str(output))
    fixture_report=fixtures()
    contract,contract_record=load_json(safe(root,CONTRACT))
    require(contract.get('schema')==AUDIT_SCHEMA and contract.get('separate_arithmetic_audit_required_after_global_analysis') is True,
        'Contract does not call for this separate arithmetic audit')
    workers={w:load_worker(root,w,contract) for w in (1,2)};configs={w:x['config'] for w,x in workers.items()}
    frozen=Frozen(root,configs)
    for name in (CONTRACT,DESIGN,DESIGN_NOTE,PRODUCTION['scorer'],PRODUCTION['analyzer']):frozen.check(name)
    require(configs[1]['design']==configs[2]['design'] and configs[1]['design']['path']==DESIGN and same(frozen.records[DESIGN],configs[1]['design']),
        'Frozen design record differs')
    manifest_item=configs[1]['data_manifest'];require(manifest_item==configs[2]['data_manifest'],'Workers use different data manifests')
    data_manifest=json.loads(frozen.payload(manifest_item['path']));require(same(frozen.records[manifest_item['path']],manifest_item),'Data manifest record differs')
    design,_=load_json(safe(root,DESIGN));bind_design(design,configs)
    inputs=load_inputs(root,configs,frozen)
    prefix=Path(manifest_item['path']).parent.as_posix()+'/';manifest_cross_checked=0
    for name,item in frozen.records.items():
        if name.startswith(prefix) and name[len(prefix):] in data_manifest.get('files',{}):
            require(same(data_manifest['files'][name[len(prefix):]],item),'Data manifest record differs for '+name);manifest_cross_checked+=1
    combined,combined_record=load_json(safe(root,GLOBAL_DIR+'/combined_result.json'))
    require(isinstance(combined,dict) and combined.get('experiment_id')==EXPERIMENT,'Global analysis output missing or foreign')
    snapshot_started=now();blocks={};inventory=[]
    for w,x in workers.items():
        for row,cell in zip(x['batch']['worlds'],x['config']['worlds']):
            block=load_block(x,row,cell);require(block['key'] not in blocks,'Duplicate diagnostic block')
            blocks[block['key']]=block;inventory.extend(block['inventory'])
    require(set(blocks)=={(s,g,r) for s in SEEDS for g in GROUPS for r in REPEATS},'Diagnostic block population differs')
    require(all(b['worker']==REPEATS.index(k[2])+1 for k,b in blocks.items()),'Repeat label not bound to its worker')
    totals=design['totals'];trained=sum(b['trained'] for b in blocks.values());updates=sum(b['optimizer_updates'] for b in blocks.values())
    forwards=sum(b['evaluation_forwards'] for b in blocks.values())
    weight_files=sum(x['weight_files'] for x in workers.values());weight_bytes=sum(x['weight_bytes'] for x in workers.values())
    require((len(blocks),trained,updates,len(inventory),forwards,weight_files,weight_bytes)==(totals['training_cells'],totals['new_training_models'],
        totals['optimizer_updates'],totals['evaluation_models'],totals['evaluation_forwards'],totals['new_training_models'],totals['weight_bytes']),
        'Executed denominators differ from the frozen design')
    bindings={w:x['batch']['parallel_pair_binding'] for w,x in workers.items()}
    require(bindings[1]['pair_id']==bindings[2]['pair_id'] and bindings[1]['pair_identity']==bindings[2]['pair_identity']
        and sha(json.dumps(bindings[1]['pair_identity'],sort_keys=True,separators=(',',':')).encode())==bindings[1]['pair_id']
        and all(bindings[w]['own_run_id']==workers[w]['audit']['run_id'] and bindings[w]['peer_run_id']==workers[3-w]['audit']['run_id'] for w in (1,2)),
        'Workers are not one reciprocal parallel pair')

    repeat_rows=[];identity_rows=[]
    for seed in SEEDS:
        for g in GROUPS:
            first,second=blocks[seed,g,'R1'],blocks[seed,g,'R2']
            repeat_rows.extend(rebuild_repeat(first['predictions'],second['predictions'],first['states'],second['states'],
                inputs['targets'][g],inputs['scales'][g],inputs['scopes'],seed,g))
            for repeat in REPEATS:
                identity_rows.extend(rebuild_identity(blocks[seed,g,repeat]['predictions'],inputs['targets'][g],inputs['scales'][g],
                    inputs['selected'],inputs['scopes'],seed,g,repeat))
    summary,repeat_failures,identity_failures=summarize(repeat_rows,identity_rows);rebuilt=dict(repeat=repeat_rows,identity=identity_rows)

    mismatches=Mismatches();table_checks={}
    listed=combined.get('comparison_tables') if isinstance(combined.get('comparison_tables'),dict) else {}
    for table,name in TABLE_FILES.items():
        path=safe(root,f'{GLOBAL_DIR}/{name}');payload=path.read_bytes();observed=record_bytes(payload)
        listed_ok=same(observed,listed.get(name))
        if not listed_ok:mismatches.add('combined_result.json:comparison_tables','byte_record',None,name,listed.get(name),observed)
        header,csv_rows=read_csv_rows(path,table,mismatches,name)
        if header!=list(COLUMNS[table]):mismatches.add(name,'header',None,None,header,list(COLUMNS[table]))
        csv_check=compare_rows(table,name,csv_rows,rebuilt[table],mismatches)
        json_rows=combined.get(table+'_rows') if isinstance(combined.get(table+'_rows'),list) else []
        json_check=compare_rows(table,f'combined_result.json:{table}_rows',json_rows,rebuilt[table],mismatches)
        try:reserialized=csv_bytes(json_rows,COLUMNS[table])==payload
        except (ValueError,TypeError,AttributeError):reserialized=False
        if not reserialized:mismatches.add(name,'csv_bytes_differ_from_reserialized_combined_json_rows')
        rebuilt_payload=csv_bytes(rebuilt[table],COLUMNS[table])
        table_checks[name]=dict(file=dict(path=f'{GLOBAL_DIR}/{name}',**observed),listed_record=listed.get(name),listed_record_matches=listed_ok,
            header_matches_documented_columns=header==list(COLUMNS[table]),csv=csv_check,combined_result_json_rows=json_check,
            csv_bytes_equal_reserialized_combined_json_rows=reserialized,rebuilt_table_csv=record_bytes(rebuilt_payload),
            rebuilt_table_csv_byte_identical_to_analyzer_csv=rebuilt_payload==payload)
    summary_differences=compare_values('combined_result.json:summary',combined,summary,mismatches)
    failure_checks={field:compare_rows(table,'combined_result.json:'+field,combined.get(field) if isinstance(combined.get(field),list) else [],rows,mismatches)
        for field,table,rows in (('repeat_failures','repeat',repeat_failures),('identity_failures','identity',identity_failures))}
    bookkeeping=dict(status='completed_global_fixed_composition_diagnostic',experiment_id=EXPERIMENT,diagnostic_metrics_computed=True,
        worker_count=len(workers),training_cells=len(blocks),trained_models=trained,optimizer_updates=updates,evaluated_models=len(inventory),
        evaluation_forwards=forwards,all_workers_independently_validated_before_numeric_loading=True,remote_weight_files=weight_files,
        remote_weight_bytes=weight_bytes,analysis_weight_tensors_read=0,new_model_execution=False,
        independent_base_worlds=design['existing_independent_base_worlds'],new_independent_base_worlds=design['new_independent_base_worlds'],
        allocation_panels=len(design['panel_seeds']),training_seed_values=len(design['training_seeds']),cross_session_repeats=len(REPEATS),
        method_efficacy_claimed=False,statistical_confirmation_claimed=design['statistical_confirmation_claimed'],
        variance_subtraction=design['diagnostics']['variance_subtraction'],confidence_intervals=None,p_values=None,power=None,
        automatic_next_experiment=design['diagnostics']['automatic_next_experiment'])
    compare_values('combined_result.json:bookkeeping',combined,bookkeeping,mismatches)
    records_expected=dict(
        source_deliveries={str(w):dict(run_id=x['audit']['run_id'],audit=x['audit_record'],backup_manifest=x['backup_record'],unscored_batch=x['batch_record'])
            for w,x in workers.items()},
        execution_configs={str(w):x['config_record'] for w,x in workers.items()},
        analyzer=frozen.records[PRODUCTION['analyzer']],scorer=frozen.records[PRODUCTION['scorer']],
        independent_audit_weight_scope={str(w):dict(actual_local_weight_tensors_read=x['audit']['actual_local_weight_tensors_read'],
            boundary=x['audit']['weight_verification_boundary']) for w,x in workers.items()},
        parallel_pair_id=bindings[1]['pair_id'],parallel_pair_identity=bindings[1]['pair_identity'])
    compare_values('combined_result.json:records',combined,records_expected,mismatches)
    found={(f.get('worker_id'),f.get('world_key')):f for f in combined.get('prediction_fingerprints') or [] if isinstance(f,dict)}
    expected_fingerprints={(b['worker'],b['world_key']):dict(completion=b['completion'],predictions={m:b['records'][m] for m in MODELS}) for b in blocks.values()}
    if len(combined.get('prediction_fingerprints') or [])!=len(blocks) or set(found)!=set(expected_fingerprints):
        mismatches.add('combined_result.json:prediction_fingerprints','population',None,None,sorted(map(str,found)),sorted(map(str,expected_fingerprints)))
    for k,v in expected_fingerprints.items():compare_values(f'combined_result.json:prediction_fingerprints:{k[0]}:{k[1]}',found.get(k,{}),v,mismatches)
    try:
        audits_done=max(datetime.fromisoformat(x['audit']['created_utc']) for x in workers.values())
        ordered=audits_done<datetime.fromisoformat(combined['numerical_loading_started_utc'])<=datetime.fromisoformat(combined['created_utc'])
    except (KeyError,TypeError,ValueError):ordered=False
    if not ordered:mismatches.add('combined_result.json','prerequisite_order',None,'numerical_loading_started_utc',combined.get('numerical_loading_started_utc'),'after both worker audits')

    field_maxima={f:max(c[s]['maximum_absolute_difference_per_field'][f] for c in table_checks.values() for s in ('csv','combined_result_json_rows')) for f in FLOATS}
    overall=max([c[s]['maximum_absolute_difference'] for c in table_checks.values() for s in ('csv','combined_result_json_rows')]
        +[c['maximum_absolute_difference'] for c in failure_checks.values()]+list(summary_differences.values()))
    pairs=[dict(seed_id=s,G=g,model=m,full_native_prediction_bitwise_equal=blocks[s,g,'R1']['predictions'][m]['bits']==blocks[s,g,'R2']['predictions'][m]['bits'],
        evaluation_state_sha256_equal=blocks[s,g,'R1']['states'][m]==blocks[s,g,'R2']['states'][m]) for s in SEEDS for g in GROUPS for m in MODELS]
    block_maxima=[dict(seed_id=s,G=g,repeat_id=r,
        maximum_primary_identity_loss_rms=max(x['loss_difference_rms'] for x in identity_rows if x['primary_identity_diagnostic'] and (x['seed_id'],x['G'],x['repeat_id'])==(s,g,r)),
        primary_identity_failures=sum(1 for x in identity_failures if (x['seed_id'],x['G'],x['repeat_id'])==(s,g,r))) for s in SEEDS for g in GROUPS for r in REPEATS]
    imported=sorted(m for m in PRODUCTION_MODULES if m in sys.modules)
    require(not imported,'Production module imported: '+', '.join(imported));require('torch' not in sys.modules,'Model runtime unexpectedly imported')
    passed=mismatches.count==0 and all(v is True for v in fixture_report.values())
    script=Path(__file__).resolve()
    result=dict(status='passed_independent_B_arithmetic_rebuild' if passed else 'failed_independent_B_arithmetic_rebuild',audit_passed=passed,
        created_utc=now(),audit_started_utc=started,prediction_snapshot_started_utc=snapshot_started,experiment_id=EXPERIMENT,
        audit_role='Separate arithmetic audit required after the frozen global B analysis: independent scalar rebuild of both comparison tables and the summary',
        audit_script=dict(path=script.relative_to(root).as_posix() if script.is_relative_to(root) else str(script),**record(script)),
        command=command_line(),working_directory_is_project_root=Path.cwd().resolve()==root,
        runtime=dict(python=platform.python_version(),numpy=np.__version__),
        implementation='Independent scalar Python float arithmetic: math.fsum means and RMS, exact abs/max, float32 bytes compared directly; NumPy only decodes verified in-memory .npz bytes (np.load, tolist, tobytes); production scorer/analyzer never imported',
        production_modules_imported=imported,numerical_validation_tolerance=TOLERANCE,
        prerequisites=dict(contract=dict(path=CONTRACT,**contract_record,separate_arithmetic_audit_required_after_global_analysis=True),
            worker_integrity_audits={str(w):dict(path=WORKER_AUDITS[w],**x['audit_record'],status=x['audit']['status'],run_id=x['audit']['run_id'],
                created_utc=x['audit']['created_utc'],failure_count=x['audit']['failure_count']) for w,x in workers.items()},
            worker_deliveries={str(w):dict(directory=DELIVERIES[w],scientific_batch_result=x['batch_record'],backup_manifest=x['backup_record'],
                execution_config=dict(path=CONFIGS[w],**x['config_record'])) for w,x in workers.items()},
            global_analysis=dict(directory=GLOBAL_DIR,combined_result=dict(path=GLOBAL_DIR+'/combined_result.json',**combined_record),
                created_utc=combined.get('created_utc'),numerical_loading_started_utc=combined.get('numerical_loading_started_utc'),
                worker_audits_precede_global_numeric_loading=ordered),
            parallel_pair_id=bindings[1]['pair_id']),
        frozen_inputs=dict(records=frozen.records,verified_against='identical frozen_files records of both worker execution configs',
            data_manifest_records_cross_checked=manifest_cross_checked),
        definitions=DEFINITIONS,resolved_ambiguities=RESOLVED_AMBIGUITIES,inputs=inputs['evidence'],
        prediction_snapshot=dict(rule='Each payload read once; bytes and SHA-256 equal to the batch prediction_provenance, backup manifest and evaluation artifact records; decoded from the same in-memory bytes',
            native_arrays=len(inventory),native_scalars=len(inventory)*len(PERIODS)*UNITS*HORIZON,inventory=inventory),
        executed_denominators=dict(training_cells=len(blocks),trained_models=trained,optimizer_updates=updates,evaluated_models=len(inventory),
            evaluation_forwards=forwards,remote_weight_files=weight_files,remote_weight_bytes=weight_bytes),
        repeat_pairs=dict(pairs=len(pairs),full_native_prediction_bitwise_equal=sum(p['full_native_prediction_bitwise_equal'] for p in pairs),
            evaluation_state_sha256_equal=sum(p['evaluation_state_sha256_equal'] for p in pairs),records=pairs),
        rebuilt_population={k:summary[k] for k in ('repeat_full_rows','identity_full_rows','repeat_primary_rows','identity_primary_rows')},
        table_checks=table_checks,
        summary_checks=dict(fields_compared=sorted(summary),maximum_absolute_difference_per_numeric_field=summary_differences,failure_lists=failure_checks,
            bookkeeping_fields_compared=sorted(bookkeeping),record_fields_compared=sorted(records_expected),prediction_fingerprints_compared=len(expected_fingerprints)),
        byte_records=dict(comparison_tables={n:dict(listed=c['listed_record'],observed={k:c['file'][k] for k in ('bytes','sha256')},matches=c['listed_record_matches'])
                for n,c in table_checks.items()},
            combined_result=dict(path=GLOBAL_DIR+'/combined_result.json',**combined_record),
            combined_result_note='combined_result.json cannot list its own fingerprint and no other project file records it; its bytes and SHA-256 are pinned here'),
        decision_margins=dict(repeat=margins('repeat',repeat_rows,'primary_repeat_diagnostic',REPEAT_THRESHOLD),
            identity=margins('identity',identity_rows,'primary_identity_diagnostic',IDENTITY_THRESHOLD)),
        identity_block_maxima=block_maxima,rebuilt_summary=summary,
        maximum_absolute_difference_per_field=field_maxima,maximum_absolute_float_difference=overall,
        mismatch_count=mismatches.count,mismatches=mismatches.items,fixture_results=fixture_report,
        models_loaded=False,inference_executed=False,weight_tensors_read=0,new_experiment_prepared_or_started=False,
        scientific_scope='Arithmetic reproduction only: no new inference, statistics, gate or threshold change, and no change to the original efficacy target',
        output_path=output.relative_to(root).as_posix() if output.is_relative_to(root) else str(output),written=False)
    if write:result['written']=True;result['output_record']=write_report(result,output)
    return result


def brief(result):
    t=result['table_checks']
    return dict(status=result['status'],audit_passed=result['audit_passed'],mismatch_count=result['mismatch_count'],
        rows_compared={n:dict(csv=c['csv']['rows_matched'],combined_json=c['combined_result_json_rows']['rows_matched'],
            float_values=c['csv']['float_values_checked']+c['combined_result_json_rows']['float_values_checked'],
            float_values_bit_identical=c['csv']['float_values_bit_identical']+c['combined_result_json_rows']['float_values_bit_identical'],
            exact_values=c['csv']['exact_values_checked']+c['combined_result_json_rows']['exact_values_checked']) for n,c in t.items()},
        failure_rows_compared={k:v['rows_matched'] for k,v in result['summary_checks']['failure_lists'].items()},
        maximum_absolute_difference_per_field=result['maximum_absolute_difference_per_field'],
        summary_numeric_differences=result['summary_checks']['maximum_absolute_difference_per_numeric_field'],
        maximum_absolute_float_difference=result['maximum_absolute_float_difference'],
        rebuilt_csv_byte_identical={n:c['rebuilt_table_csv_byte_identical_to_analyzer_csv'] for n,c in t.items()},
        csv_equals_combined_json={n:c['csv_bytes_equal_reserialized_combined_json_rows'] for n,c in t.items()},
        listed_csv_records_match={n:c['listed_record_matches'] for n,c in t.items()},
        rebuilt_summary={k:result['rebuilt_summary'][k] for k in ('operational_repeat_gate_passed','fixed_composition_identity_gate_passed',
            'identity_interpretation_admissible','diagnostic_joint_gate_passed','repeat_failure_count','identity_failure_count',
            'maximum_primary_repeat_loss_rms','maximum_primary_identity_loss_rms')},
        repeat_pairs_bitwise_equal=result['repeat_pairs']['full_native_prediction_bitwise_equal'],
        decision_margins=result['decision_margins'],output_path=result['output_path'],written=result['written'],
        output_record=result.get('output_record'),first_mismatches=result['mismatches'][:5])
def main(argv=None):
    parser=argparse.ArgumentParser(description='Independent arithmetic audit of the frozen B global diagnostic')
    parser.add_argument('--check-only',action='store_true',help='Run the complete audit and print the summary without writing evidence')
    parser.add_argument('--fixtures-only',action='store_true',help='Run only the artificial self-tests')
    parser.add_argument('--root',type=Path,default=ROOT,help='Project root (default: parent of scripts/)')
    parser.add_argument('--output',type=Path,default=None,help='Output JSON (default: '+OUTPUT+' under the root)')
    args=parser.parse_args(argv)
    if args.fixtures_only:print(json.dumps(fixtures(),indent=2));return 0
    result=audit(args.root,write=not args.check_only,output=args.output)
    print(json.dumps(brief(result),indent=2))
    return 0 if result['audit_passed'] else 1


if __name__=='__main__':
    sys.exit(main())
