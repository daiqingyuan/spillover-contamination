"""Run the fixed Shane comparability protocol offline, with no model inference."""
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median, stdev, variance
from shane_matching_core import exact_matching, edge_metrics, distance, caliper_failures

ROOT = Path(__file__).resolve().parents[1]
CALIPERS = dict(mean_ratio=2., cv_ratio=2., lag7_difference=.20, age_difference_years=5.)
GRID = dict(mean_ratio=[1.5, 2., 3.], cv_ratio=[1.5, 2., 3.], lag7_difference=[.10, .20, .30], age_difference_years=[3., 5., 8.])
FEATURES = ['ln_mean', 'ln_cv', 'lag7_correlation_pairwise', 'visible_history_age_years_at_start',
            'mean_observed', 'cv_observed', 'seasonal_naive_mae_scale_lag7']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text())


def write_json(path, obj):
    (ROOT / path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT / path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def value(row, name):
    f = row['features']
    if name == 'ln_mean':
        return math.log(f['mean_observed'])
    if name == 'ln_cv':
        return math.log(f['cv_observed']) if f['cv_observed'] > 0 else None
    return f[name]


def desc(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return dict(n=0, mean=None, median=None, sd=None, min=None, max=None)
    return dict(n=len(finite), mean=mean(finite), median=median(finite), sd=stdev(finite) if len(finite)>1 else None,
                min=min(finite), max=max(finite))


def augmenting_path_cardinality(left, right, costs):
    """Independent Kuhn search verifies the primary DP objective."""
    match = {}
    def augment(a, visited):
        for b in right:
            if (a, b) not in costs or b in visited:
                continue
            visited.add(b)
            if b not in match or augment(match[b], visited):
                match[b] = a
                return True
        return False
    return sum(augment(a, set()) for a in left)


def shared_topics(a, b):
    shared = set(a['topic']['design_era_topic_labels']) & set(b['topic']['design_era_topic_labels'])
    shared.discard('sports_unspecified')
    if 'sports_other_explicit' in shared:
        # Never treat a catch-all sport as an exact sport match without an exact name.
        normalize = lambda name: ' '.join(name.casefold().split())
        an = {normalize(n) for n in a['topic'].get('explicit_sport_names', [])}
        bn = {normalize(n) for n in b['topic'].get('explicit_sport_names', [])}
        if not (an & bn):
            shared.remove('sports_other_explicit')
    for label in tuple(shared):
        if label.startswith('sports_'):
            ra, rb = a['topic'].get('sport_role'), b['topic'].get('sport_role')
            # Athlete+coach can share either evidenced role; no unknown-role edge.
            aliases = {'athlete': {'athlete'}, 'coach': {'coach'}, 'mixed': {'athlete', 'coach'},
                       'athlete_and_coach': {'athlete', 'coach'}, 'player': {'athlete'}}
            if not (aliases.get(ra, set()) & aliases.get(rb, set())):
                shared.remove(label)
    return sorted(shared)


def balance(rows, pairs, reference_scales):
    byid = {r['current_pageid']: r for r in rows}
    left = [byid[a] for a, _ in pairs]
    right = [byid[b] for _, b in pairs]
    answer = {}
    for key in FEATURES:
        x, y = [value(r, key) for r in left], [value(r, key) for r in right]
        a, b = desc(x), desc(y)
        diff = a['mean'] - b['mean'] if a['mean'] is not None and b['mean'] is not None else None
        scale = reference_scales[key]
        answer[key] = dict(included=a, exact_absent=b, raw_mean_difference=diff,
                           fixed_pre_match_sd=scale, smd=diff/scale if diff is not None and scale and min(a['n'],b['n'])>=2 else None)
    return answer


def run_variant(rows, edges, scheme, limits, scales, conditional=False):
    def identity_ok(r):
        return r['identity_status'] == 'supported' or (conditional and r['identity_status'] in ('pending', 'unresolved'))
    def page_ok(r):
        return identity_ok(r) and r['topic']['entity_type'] == 'human' and r['features_valid']
    left = sorted(r['current_pageid'] for r in rows if r['released_corpus_membership']=='included' and page_ok(r))
    right = sorted(r['current_pageid'] for r in rows if r['released_corpus_membership']=='excluded' and page_ok(r))
    qualified = [e for e in edges if e['included_pageid'] in left and e['excluded_pageid'] in right
                 and (scheme=='broad_human' or e['shared_topics'])]
    feasible = [e for e in qualified if not caliper_failures(e['metrics'], limits)]
    costs = {(e['included_pageid'], e['excluded_pageid']): e['distance'] for e in feasible}
    solved = exact_matching(left, right, costs)
    assert solved['pair_count'] == augmenting_path_cardinality(left, right, costs)
    selected = {tuple(pair) for pair in solved['pairs']}
    used = {p for pair in selected for p in pair}
    unmatched = []
    for row in rows:
        pid = row['current_pageid']
        candidates = [e for e in qualified if pid in (e['included_pageid'], e['excluded_pageid'])]
        available = [e for e in feasible if pid in (e['included_pageid'], e['excluded_pageid'])]
        failures = Counter(reason for e in candidates for reason in caliper_failures(e['metrics'], limits))
        if pid in used:
            reason = 'matched'
        elif not identity_ok(row):
            reason = 'identity_' + row['identity_status']
        elif row['topic']['entity_type'] != 'human':
            reason = 'nonhuman_or_unresolved_entity'
        elif not row['features_valid']:
            reason = 'feature_unresolved'
        elif scheme=='strict_thematic' and not candidates:
            reason = 'no_eligible_opposite_same_topic'
        elif not candidates:
            reason = 'no_eligible_opposite_candidate'
        elif not available:
            reason = 'all_topic_compatible_edges_fail_calipers'
        else:
            reason = 'unmatched_competition'
        can_appear = None
        if reason == 'unmatched_competition':
            can_appear = False
            for e in available:
                a, b = e['included_pageid'], e['excluded_pageid']
                rem = {(u, v): d for (u, v), d in costs.items() if u != a and v != b}
                n = augmenting_path_cardinality([u for u in left if u != a], [v for v in right if v != b], rem)
                if n+1 == solved['pair_count']:
                    can_appear = True
                    break
        unmatched.append(dict(current_pageid=pid, current_title=row['current_title'], reason=reason,
                              topic_compatible_opponents=len(candidates), feasible_opponents=len(available),
                              caliper_failure_counts=dict(failures), can_appear_in_another_maximum_matching=can_appear))
    selected_details = [{**e, 'selected': True} for e in feasible if (e['included_pageid'], e['excluded_pageid']) in selected]
    return dict(scheme=scheme, conditional_identity=conditional, calipers=limits,
                eligible_included=len(left), eligible_exact_absent=len(right), topic_compatible_edges=len(qualified),
                feasible_edges=len(feasible), feasible_edge_ids=[[e['included_pageid'],e['excluded_pageid']] for e in feasible],
                **solved, pairs_detail=selected_details, page_disposition=unmatched,
                disposition_counts=dict(Counter(r['reason'] for r in unmatched)),
                balance=balance(rows, solved['pairs'], scales), independent_cardinality_verification=True)


def main():
    paths = ['protocol/SHANE_MATCHING_PILOT_v0.1.md', 'protocol/shane_matching_config_v0.1.json',
             'data/manifests/shane_matching_inputs.json', 'data/manifests/shane_topic_coding.json',
             'evidence/SHANE_IDENTITY_AUDIT.json', 'scripts/shane_matching_core.py', 'scripts/run_shane_matching.py']
    # Freeze input hashes before any matching graph is calculated.
    refs = {p:sha(ROOT/p) for p in paths}
    config = read(paths[1])
    data, topics, identities = (read(p) for p in paths[2:5])
    assert config['default_calipers'] == CALIPERS and config['grid'] == GRID
    assert config['protocol_sha256'] == refs[paths[0]]
    assert config['feature_input_sha256'] == refs[paths[2]]
    schema_bytes = json.dumps(topics['schema'], sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    assert hashlib.sha256(schema_bytes).hexdigest() == topics['schema_sha256'] == config['topic']['schema_sha256']
    assert data['candidate_snapshot_sha256'] == topics['candidate_input_sha256'] == identities['plan']['candidate_sha256'] == config['candidate_sha256']
    assert topics['status'] in ('completed', 'completed_design_era_coding') and identities['status'] == 'completed', 'Evidence audit not complete'
    topic = {r['current_pageid']:r for r in topics['rows']}
    identity = {r['current_pageid']:r for r in identities['rows']}
    rows = data['rows']
    assert len(rows)==len(topic)==len(identity)==26
    for r in rows:
        r['topic'] = topic[r['current_pageid']]
        assert r['topic']['historical_revision_id'] and r['topic']['historical_revision_timestamp'] <= config['topic']['historical_cutoff_utc']
        assert r['topic']['evidence'], 'Historical entity evidence absent'
        status = identity[r['current_pageid']].get('operational_entity_status', 'pending')
        r['identity_status'] = 'pending' if status == 'unresolved' else status
        assert r['identity_status'] in ('supported', 'pending', 'conflict')
        assert set(r['topic']['design_era_topic_labels']) <= set(config['topic']['allowed_human_topic_labels'])
        f = r['features']
        r['features_valid'] = all(isinstance(f[k], (int,float)) and math.isfinite(f[k]) for k in
                                   ['mean_observed','cv_observed','lag7_correlation_pairwise','visible_history_age_years_at_start'])
    pool = [r for r in rows if r['identity_status']=='supported' and r['topic']['entity_type']=='human' and r['features_valid']]
    pre = {}
    scales = {}
    for k in FEATURES:
        x = [value(r,k) for r in pool if r['released_corpus_membership']=='included']
        y = [value(r,k) for r in pool if r['released_corpus_membership']=='excluded']
        scale = math.sqrt((variance(x)+variance(y))/2) if min(len(x),len(y))>=2 and None not in x+y else None
        scales[k] = scale if scale else None
        pre[k] = dict(included=desc(x), exact_absent=desc(y), fixed_sd=scales[k],
                      smd=(mean(x)-mean(y))/scale if scale else None)
    write_json('evidence/SHANE_MATCHING_RUN_INPUTS.json', dict(frozen_before_graph_utc=datetime.now(timezone.utc).isoformat(),
               inputs=refs, model_predictions_generated=False, schema_sha256=topics['schema_sha256']))
    edges = []
    for a in rows:
        if a['released_corpus_membership'] != 'included':
            continue
        for b in rows:
            if b['released_corpus_membership'] != 'excluded':
                continue
            metrics = edge_metrics(a['features'], b['features'])
            edges.append(dict(included_pageid=a['current_pageid'], excluded_pageid=b['current_pageid'],
                              included_title=a['current_title'], excluded_title=b['current_title'],
                              included_identity=a['identity_status'], excluded_identity=b['identity_status'],
                              both_human=a['topic']['entity_type']==b['topic']['entity_type']=='human',
                              shared_topics=shared_topics(a,b), included_topics=a['topic']['design_era_topic_labels'],
                              excluded_topics=b['topic']['design_era_topic_labels'], metrics=metrics,
                              default_caliper_failures=caliper_failures(metrics,CALIPERS), distance=distance(metrics,CALIPERS)))
    assert len(edges)==168
    default = {s:run_variant(rows,edges,s,CALIPERS,scales) for s in ['strict_thematic','broad_human']}
    conditional = {s:run_variant(rows,edges,s,CALIPERS,scales,True) for s in ['strict_thematic','broad_human']}
    grid = []
    for scheme in ['strict_thematic','broad_human']:
        for vals in itertools.product(*GRID.values()):
            limits = dict(zip(GRID, vals))
            grid.append(run_variant(rows,edges,scheme,limits,scales))
    assert len(grid)==162
    frequencies = {}
    for scheme in default:
        subset = [g for g in grid if g['scheme']==scheme]
        page_counts = Counter(p for g in subset for pair in g['pairs'] for p in pair)
        pair_counts = Counter(tuple(pair) for g in subset for pair in g['pairs'])
        frequencies[scheme] = dict(denominator=81, page_counts=dict(page_counts),
                                   pair_counts=[dict(included_pageid=a,excluded_pageid=b,selected_count=n) for (a,b),n in sorted(pair_counts.items())],
                                   pair_count_distribution=dict(Counter(g['pair_count'] for g in subset)))
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), inputs=refs,
                  candidate_snapshot_sha256=data['candidate_snapshot_sha256'], no_model_predictions=True,
                  status='completed_outcome_free_comparability_diagnostic', protocol_status='exploratory_after_features_seen_before_matching',
                  population_counts=dict(pages=26, included=14, exact_absent=12, entity_types=dict(Counter(r['topic']['entity_type'] for r in rows)),
                                         operational_identity=dict(Counter(r['identity_status'] for r in rows))),
                  distance='mean of four squared differences normalized by fixed default calipers',
                  solver='stdlib exact subset dynamic programming; independent augmenting-path cardinality check',
                  solver_cost_tie_absolute_tolerance=1e-12,
                  solver_tolerance_scope='Per DP subproblem; at most 14e-12 accumulated distance allowance; cardinality and calipers exact',
                  pre_matching_balance=pre, rows=rows, all_168_edges=edges,
                  default=default, conditional_default=conditional, sensitivity_grid=grid, sensitivity_frequencies=frequencies)
    for p, digest in refs.items():
        assert sha(ROOT/p)==digest, 'Input changed during run: '+p
    write_json('evidence/SHANE_MATCHING_RESULTS.json',result)
    write_csv('data/manifests/shane_matching_sensitivity.csv', [dict(scheme=g['scheme'],**g['calipers'],pair_count=g['pair_count'],
              feasible_edges=g['feasible_edges'], total_distance=g['total_distance'], pairs=g['pairs'],
              maximum_cardinality_assignment_count=g['maximum_cardinality_assignment_count'],
              **{'smd_'+k:v['smd'] for k,v in g['balance'].items()}) for g in grid])
    write_csv('data/manifests/shane_matching_all_edges.csv',edges)
    write_csv('data/manifests/shane_matching_default_pairs.csv',[dict(scheme=s,**e) for s,g in default.items() for e in g['pairs_detail']])
    write_csv('data/manifests/shane_matching_page_disposition.csv',[dict(scheme=s,**e) for s,g in default.items() for e in g['page_disposition']])
    print(json.dumps(dict(default={s:dict(pair_count=g['pair_count'],edges=g['feasible_edges']) for s,g in default.items()},
                          counts=result['population_counts'],grid_distributions={s:v['pair_count_distribution'] for s,v in frequencies.items()})))


if __name__=='__main__':
    main()
