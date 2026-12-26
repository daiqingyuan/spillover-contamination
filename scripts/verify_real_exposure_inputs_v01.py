import gzip, json, hashlib, sys
from pathlib import Path
from datetime import date, timedelta
import numpy as np
R=Path(sys.argv[1]); D=R/'data/controlled/real_exposure_v01'; RAW=R/'data/raw/real_exposure_v01/pageviews'
design=json.loads((R/'protocol/real_exposure_design_v01.json').read_text()); W=design['windows']
d0=date(2024,1,1)
def idx(s): return (date.fromisoformat(s)-d0).days
def raw_series(lang,title):
    p=RAW/f'{lang}.wikipedia'/(hashlib.sha1(title.encode()).hexdigest()+'.json.gz')
    items=json.loads(gzip.decompress(p.read_bytes()))['items']; x=np.zeros(1035)
    for it in items:
        k=(date(int(it['timestamp'][:4]),int(it['timestamp'][4:6]),int(it['timestamp'][6:8]))-d0).days
        if 0<=k<1035: x[k]=it['views']
    return x
def win(x,a,b): return x[idx(a):idx(b)+1]
problems=[]; all_eval=set(); all_res=set()
for w in range(1,9):
    wd=D/f'world_{w:02d}'; meta=json.loads((wd/'world_metadata.json').read_text())
    ev=np.load(wd/'evaluation.npz'); m=np.load(wd/'assignments.npz')
    units=meta['units']; res=meta['reserve_pages']
    if [u['unit_id'] for u in units]!=list(range(64)): problems.append((w,'unit order'))
    strata=[u['stratum'] for u in units]
    if [strata[16*s:16*s+16].count(s) for s in range(4)]!=[16]*4: problems.append((w,'strata layout'))
    for p in range(32):
        if units[2*p]['language']!='en' or units[2*p+1]['language']!='de' or units[2*p]['pair_id']!=p: problems.append((w,'pair layout',p))
    pages_eval={(u['language'],u['title']) for u in units}; pages_res={(r['language'],r['title']) for r in res}
    if pages_eval & pages_res: problems.append((w,'eval/reserve overlap'))
    if all_eval & pages_eval or all_res & pages_res or all_eval & pages_res or all_res & pages_eval: problems.append((w,'cross-world reuse'))
    all_eval|=pages_eval; all_res|=pages_res
    X=[raw_series(u['language'],u['title']) for u in units]; Rv=[raw_series(r['language'],r['title']) for r in res]
    for per in ('pre','post_near','post_far'):
        for part in ('context','target'):
            want=np.stack([win(x,*W[f'{per}_{part}']) for x in X]).astype(np.float32)
            if not np.array_equal(want,ev[f'{per}_{part}']): problems.append((w,'eval array',per,part))
    sc=np.mean(np.abs(ev['pre_context'][:,7:].astype(np.float64)-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    if not np.array_equal(sc,ev['scale_lag7_fixed_pre_context']): problems.append((w,'scale'))
    for u in units[::2]:
        xe=raw_series('en',u['title']); xd=raw_series('de',units[u['unit_id']+1]['title'])
        a,b=np.log1p(win(xe,*W['pre_context'])),np.log1p(win(xd,*W['pre_context']))
        r=float(np.corrcoef(a,b)[0,1])
        if abs(r-u['similarity'])>1e-9: problems.append((w,'similarity',u['unit_id']))
    masks={k:m[k] for k in m.files}
    if masks['C'].sum()!=0 or masks['Z'].sum()!=32 or masks['R'].sum()!=32 or masks['L'].sum()!=8 or not np.array_equal(masks['Z_complement'],1-masks['Z']): problems.append((w,'mask sums'))
    for k in ('Z','R','L'):
        if any(masks[k][2*p]+masks[k][2*p+1]>1 for p in range(32)): problems.append((w,'two per pair',k))
    if [int(masks['L'][16*s:16*s+16].sum()) for s in range(4)]!=[2]*4: problems.append((w,'L strata'))
    for pol in ('C','Z','Z_complement','R','L'):
        f=np.load(wd/pol/'train.npz')['fragments']; sch=json.loads((wd/pol/'schedule.json').read_text())
        bg=np.stack([np.concatenate([win(r,*W['train_background_reserve']['context']),win(r,*W['train_background_reserve']['label'])]) for r in Rv])
        eh=np.stack([np.concatenate([win(x,*W['train_early_history_eval']['context']),win(x,*W['train_early_history_eval']['label'])]) for x in X])
        ip=np.stack([np.concatenate([win(x,*W['train_internal_pre_context_eval']['context']),win(x,*W['train_internal_pre_context_eval']['label'])]) for x in X])
        pr=np.stack([np.concatenate([win(x if masks[pol][i] else Rv[i],*W['train_probe_slot']['context']),win(x if masks[pol][i] else Rv[i],*W['train_probe_slot']['label'])]) for i,x in enumerate(X)])
        want=np.concatenate([bg,eh,ip,pr]).astype(np.float32)
        if not np.array_equal(want,f): problems.append((w,'fragments',pol))
        ids=[i for b in sch['batches'] for i in b['fragment_ids']]
        if len(sch['batches'])!=96 or sorted(ids)!=sorted(list(range(256))*3): problems.append((w,'schedule',pol))
        # independent leak scan: any 16-window of any fragment equal to any post target / unexposed pre target
        targets={}
        for i,y in enumerate(np.concatenate([ev['post_near_target'],ev['post_far_target']])): targets[y.tobytes()]=('post',i)
        for i,y in enumerate(ev['pre_target']):
            if not masks[pol][i]: targets[y.tobytes()]=('pre_unexposed',i)
        hits=[(fi,s) for fi in range(256) for s in range(129) if f[fi,s:s+16].tobytes() in targets]
        if hits: problems.append((w,'leak',pol,hits[:3]))
    sched=[json.loads((wd/p/'schedule.json').read_text())['batches'] for p in ('C','Z','Z_complement','R','L')]
    if any(s!=sched[0] for s in sched): problems.append((w,'schedule differs across policies'))
print('worlds checked: 8; eval pages', len(all_eval), 'reserve pages', len(all_res))
print('PROBLEMS:', problems if problems else 'none')
