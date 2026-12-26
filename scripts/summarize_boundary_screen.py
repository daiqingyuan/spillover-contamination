"""Describe fixed candidate attrition and observed covariates, without inference."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def summary(values):
    values = [x for x in values if x is not None and math.isfinite(x)]
    return {"n":len(values),"median":median(values) if values else None,"min":min(values) if values else None,"max":max(values) if values else None}


def smd(left,right):
    left=[x for x in left if x is not None and math.isfinite(x)]
    right=[x for x in right if x is not None and math.isfinite(x)]
    if min(len(left),len(right))<2:
        return None
    a,b=sum(left)/len(left),sum(right)/len(right)
    va=sum((x-a)**2 for x in left)/(len(left)-1)
    vb=sum((x-b)**2 for x in right)/(len(right)-1)
    scale=math.sqrt((va+vb)/2)
    return (a-b)/scale if scale else 0.0 if a==b else None


def age_years(row, start):
    stamp=row.get('earliest_visible_revision_timestamp')
    if not stamp:
        return None
    first=datetime.fromisoformat(stamp.replace('Z','+00:00'))
    cutoff=datetime.fromisoformat(start+'T00:00:00+00:00')
    return (cutoff-first).total_seconds()/(365.25*86400)


def main():
    path=ROOT/'data/manifests/boundary_candidates.json'
    data=json.loads(path.read_text())
    rows=data['rows']
    groups=[]
    comparison=[]
    for boundary in data['config']['boundaries']:
        pair={}
        for side in ['lower','upper']:
            group=[r for r in rows if r['boundary']==boundary['id'] and r['side']==side]
            old=[r for r in group if r.get('old_revision_screen')=='supported_before_start']
            covered=[r for r in old if r.get('historical_observation',{}).get('complete_observed_api_series')]
            complete_features=[r for r in covered if r.get('design_features',{}).get('coverage')==1]
            counts={'boundary':boundary['id'],'side':side,'candidate_n':len(group),'exact_current_title_in_corpus_n':sum(r['released_corpus_membership']=='included' for r in group),'history_checked_n':sum('old_revision_screen' in r for r in group),'old_visible_history_n':len(old),'later_visible_history_n':sum(r.get('old_revision_screen')=='later_visible_history' for r in group),'identity_unresolved_n':sum(r.get('old_revision_screen')=='identity_unresolved' for r in group),'api_retrieved_n':sum(r.get('pageview_status')=='retrieved' for r in group),'api_404_ambiguous_n':sum(r.get('pageview_status')=='http_404_ambiguous' for r in group),'old_and_complete_api_n':len(covered),'exact_member_old_complete_n':sum(r['released_corpus_membership']=='included' for r in covered),'exact_absent_old_complete_n':sum(r['released_corpus_membership']=='excluded' for r in covered),'current_title_move_log_hits_n':sum(bool(r.get('current_title_move_log',{}).get('events')) for r in group),'disambiguation_n':sum(r.get('is_disambiguation',False) for r in group),'wikidata_item_available_n':sum(bool(r.get('wikidata_item')) for r in group)}
            counts['complete_history_feature_summary']={k:summary([r['design_features'].get(k) for r in complete_features]) for k in ['log1p_mean_observed','cv_observed','lag7_correlation_pairwise']}
            counts['complete_history_feature_summary']['visible_history_age_years_at_start']=summary([age_years(r,data['config']['historical_start']) for r in complete_features])
            groups.append(counts)
            pair[side]=complete_features
        differences={k:smd([r['design_features'].get(k) for r in pair['lower']],[r['design_features'].get(k) for r in pair['upper']]) for k in ['log1p_mean_observed','cv_observed','lag7_correlation_pairwise']}
        differences['visible_history_age_years_at_start']=smd([age_years(r,data['config']['historical_start']) for r in pair['lower']],[age_years(r,data['config']['historical_start']) for r in pair['upper']])
        comparison.append({'boundary':boundary['id'],'comparison':'lower minus upper; only old-visible-history and complete-API candidates, exact-title member status not forced','n_lower':len(pair['lower']),'n_upper':len(pair['upper']),'standardized_mean_differences':differences})
    unresolved_history=sum('old_revision_screen' not in r for r in rows)
    unresolved_views=sum(r.get('old_revision_screen')=='supported_before_start' and r.get('pageview_status') not in ['retrieved','http_404_ambiguous','response_semantics_unresolved'] for r in rows)
    report={'audit_date_local':'2026-11-04','candidate_snapshot_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':data.get('public_corpus_source'),'config_sha256':data['config_sha256'],'rows':len(rows),'unique_current_pageids':len({r['current_pageid'] for r in rows}),'history_pending_n':unresolved_history,'views_pending_n':unresolved_views,'acquisition_complete_for_current_plan':unresolved_history==unresolved_views==0,'groups':groups,'positional_balance':comparison,'pageview_status_counts':dict(Counter(r.get('pageview_status','pending') for r in rows)),'no_model_predictions':True,'limitations':['Current-title neighborhoods are not a historical exhaustive eligible universe.','Exact current-title absence is not proof of absence under aliases or from other training sources.','Old visible history plus a complete API series is only an observable screen, not original-dump eligibility or title continuity.','Small-sample covariate balance is descriptive; no significance tests or random-assignment claim.','Feature comparisons exclude incomplete historical coverage rather than imputing unobserved dates as zero.']}
    out=ROOT/'evidence/BOUNDARY_SCREEN_RESULTS.json'
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    csv_path=ROOT/'data/manifests/boundary_screen_summary.csv'
    fields=[k for k in groups[0] if k!='complete_history_feature_summary']
    with csv_path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in groups)
    print(json.dumps({'acquisition_complete':report['acquisition_complete_for_current_plan'],'history_pending':unresolved_history,'views_pending':unresolved_views,'groups':[{k:g[k] for k in ['boundary','side','candidate_n','exact_current_title_in_corpus_n','old_visible_history_n','old_and_complete_api_n','exact_member_old_complete_n','exact_absent_old_complete_n']} for g in groups]},ensure_ascii=False))


if __name__=='__main__':
    main()
