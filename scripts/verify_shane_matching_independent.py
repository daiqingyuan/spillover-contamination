"""Independently verify the frozen Shane matching result, entirely offline.

No matching helpers from the producing implementation are imported. Design
features are recomputed from cached API observations. A residual-network
min-cost max-flow algorithm checks every grid result; default graphs are also
exhaustively enumerated. The only write is the independent verification report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = 'verify_shane_matching_independent'
CONFIG_PATH = 'protocol/shane_matching_config_v0.1.json'
FEATURE_PATH = 'data/manifests/shane_matching_inputs.json'
TOPIC_PATH = 'data/manifests/shane_topic_coding.json'
IDENTITY_PATH = 'evidence/SHANE_IDENTITY_AUDIT.json'
BALANCE_FEATURES = ['ln_mean', 'ln_cv', 'lag7_correlation_pairwise',
                    'visible_history_age_years_at_start', 'mean_observed',
                    'cv_observed', 'seasonal_naive_mae_scale_lag7']


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def path_in_project(path):
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT), 'Input or output leaves project')
    return resolved


def close(a, b, *, tolerance=1e-12):
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


def minimum_cost_max_flow(left, right, costs):
    """Successive Bellman-Ford augmentations, independent of the producer DP."""
    source, sink = ('source',), ('sink',)
    vertices = [source, sink] + [('L', p) for p in left] + [('R', p) for p in right]
    graph = {v: [] for v in vertices}

    def add(u, v, cost):
        graph[u].append([v, 1, cost, len(graph[v])])
        graph[v].append([u, 0, -cost, len(graph[u])-1])

    for a in left:
        add(source, ('L', a), 0.0)
    for b in right:
        add(('R', b), sink, 0.0)
    for (a, b), cost in costs.items():
        add(('L', a), ('R', b), cost)
    flow = 0
    while True:
        distance = {v: math.inf for v in vertices}
        distance[source] = 0.0
        previous = {}
        for _ in range(len(vertices)-1):
            changed = False
            for u in vertices:
                if not math.isfinite(distance[u]):
                    continue
                for index, (v, capacity, cost, reverse) in enumerate(graph[u]):
                    if capacity and distance[u]+cost < distance[v]-1e-14:
                        distance[v] = distance[u]+cost
                        previous[v] = (u, index)
                        changed = True
            if not changed:
                break
        if sink not in previous:
            break
        v, visited = sink, set()
        while v != source:
            require(v not in visited, 'Cycle in residual augmenting path')
            visited.add(v)
            u, index = previous[v]
            arc = graph[u][index]
            arc[1] -= 1
            graph[v][arc[3]][1] += 1
            v = u
        flow += 1
    selected = []
    for a in left:
        for v, capacity, cost, reverse in graph[('L', a)]:
            if v[0] == 'R' and capacity == 0:
                selected.append((a, v[1]))
    require(len(selected) == flow, 'Residual flow does not match selected edges')
    return flow, sum(costs[p] for p in selected)


def verify(result_path):
    reads = {}

    def read(relative):
        path = path_in_project(relative)
        raw = path.read_bytes()
        reads[str(path.relative_to(ROOT))] = sha(raw)
        return json.loads(raw)

    result = read(result_path)
    config = read(CONFIG_PATH)
    inputs = read(FEATURE_PATH)
    topics = read(TOPIC_PATH)
    identity = read(IDENTITY_PATH)
    checks = {}
    for relative, expected in result['inputs'].items():
        path = path_in_project(relative)
        actual = sha(path.read_bytes())
        require(actual == expected, f'Producer input hash changed: {relative}')
        reads[relative] = actual
    candidate_path = path_in_project(config['candidate_path'])
    candidate_sha = sha(candidate_path.read_bytes())
    reads[config['candidate_path']] = candidate_sha
    require(candidate_sha == config['candidate_sha256'] == result['candidate_snapshot_sha256'],
            'Candidate snapshot pin differs')
    require(reads[FEATURE_PATH] == config['feature_input_sha256'], 'Feature input pin differs')
    schema_bytes = json.dumps(topics['schema'], sort_keys=True, ensure_ascii=False,
                             separators=(',', ':')).encode()
    require(sha(schema_bytes) == config['topic']['schema_sha256'], 'Topic schema pin differs')
    require(result['no_model_predictions'] is True, 'Unexpected model-outcome scope')
    checks['all_input_and_result_pins_match'] = True

    topic = {r['current_pageid']: r for r in topics['rows']}
    identities = {r['current_pageid']: r for r in identity['rows']}
    features, pages, cache_refs = {}, {}, []
    start = datetime(2015, 7, 1, tzinfo=timezone.utc)
    dates = [(start+timedelta(days=i)).strftime('%Y%m%d00') for i in range(366)]
    for row in inputs['rows']:
        pid = row['current_pageid']
        path = path_in_project(row['pageview_cache_path'])
        raw = path.read_bytes()
        raw_sha = sha(raw)
        require(raw_sha == row['pageview_cache_sha256'], f'API cache hash differs: {pid}')
        reads[str(path.relative_to(ROOT))] = raw_sha
        items = json.loads(raw)['items']
        by_date = {item['timestamp']: item['views'] for item in items}
        require(len(by_date) == len(items) == 2741, f'API dates duplicated or incomplete: {pid}')
        values = [by_date[day] for day in dates]
        mu, sd = statistics.mean(values), statistics.pstdev(values)
        first = datetime.fromisoformat(row['earliest_visible_revision_timestamp'].replace('Z', '+00:00'))
        age = (start-first).total_seconds()/(365.25*86400)
        computed = {
            'mean_observed': mu, 'cv_observed': sd/mu,
            'lag7_correlation_pairwise': statistics.correlation(values[:-7], values[7:]),
            'visible_history_age_years_at_start': age,
            'seasonal_naive_mae_scale_lag7': statistics.mean(abs(a-b) for a, b in zip(values[:-7], values[7:])),
        }
        for field, value in computed.items():
            require(close(value, row['features'][field]), f'Recomputed feature differs: {pid}, {field}')
        features[pid], pages[pid] = computed, row
        cache_refs.append({'current_pageid': pid, 'path': str(path.relative_to(ROOT)), 'sha256': raw_sha,
                           'design_values_checked': len(values)})
    require(len(features) == len(topic) == len(identities) == 26, 'Unexpected candidate count')
    checks['raw_cache_design_features_recomputed'] = True

    left_all = sorted(pid for pid, row in pages.items() if row['released_corpus_membership'] == 'included')
    right_all = sorted(set(pages)-set(left_all))
    require(len(left_all) == 14 and len(right_all) == 12, 'Unexpected source-membership counts')
    roles = {'athlete': {'athlete'}, 'coach': {'coach'}, 'mixed': {'athlete', 'coach'}}

    def common(a, b):
        ta, tb = topic[a], topic[b]
        shared = set(ta['design_era_topic_labels']) & set(tb['design_era_topic_labels'])
        shared.discard('sports_unspecified')
        for label in list(shared):
            if label.startswith('sports_'):
                if not roles.get(ta.get('sport_role'), set()) & roles.get(tb.get('sport_role'), set()):
                    shared.remove(label)
                    continue
                if label == 'sports_other_explicit':
                    normalize = lambda names: {' '.join(name.casefold().split()) for name in names}
                    if not normalize(ta.get('explicit_sport_names', [])) & normalize(tb.get('explicit_sport_names', [])):
                        shared.remove(label)
        return sorted(shared)

    def edge_metrics(a, b):
        x, y = features[a], features[b]
        return {
            'mean_ratio': max(x['mean_observed'], y['mean_observed'])/min(x['mean_observed'], y['mean_observed']),
            'cv_ratio': max(x['cv_observed'], y['cv_observed'])/min(x['cv_observed'], y['cv_observed']),
            'lag7_difference': abs(x['lag7_correlation_pairwise']-y['lag7_correlation_pairwise']),
            'age_difference_years': abs(x['visible_history_age_years_at_start']-y['visible_history_age_years_at_start']),
        }

    def cost(metrics):
        return .25*((math.log(metrics['mean_ratio'])/math.log(2))**2
                    +(math.log(metrics['cv_ratio'])/math.log(2))**2
                    +(metrics['lag7_difference']/.2)**2
                    +(metrics['age_difference_years']/5)**2)

    edges = {(a, b): (edge_metrics(a, b), common(a, b)) for a in left_all for b in right_all}
    reported_edges = result['all_168_edges']
    require(len(reported_edges) == len(edges) == 168, 'Unexpected full edge-table size')
    require({(e['included_pageid'], e['excluded_pageid']) for e in reported_edges} == set(edges),
            'Full edge table has duplicates or missing pairs')
    for edge in reported_edges:
        metrics, labels = edges[edge['included_pageid'], edge['excluded_pageid']]
        require(labels == edge['shared_topics'], 'Strict topic keys differ')
        for field, value in metrics.items():
            require(close(value, edge['metrics'][field]), 'Recomputed edge metric differs')
        require(close(cost(metrics), edge['distance']), 'Recomputed edge cost differs')
    checks['all_168_edge_metrics_and_topics_recomputed'] = True

    def human(pid):
        return topic[pid]['entity_type'] == 'human' and identities[pid]['operational_entity_status'] == 'supported'

    left, right = [p for p in left_all if human(p)], [p for p in right_all if human(p)]
    require(len(left) == 13 and len(right) == 9, 'Unexpected supported-human pool')
    require(all(r['operational_entity_status'] == 'supported' for r in identities.values()),
            'This audit expects the frozen all-supported identity result')

    def make_graph(scheme, limits):
        qualified = {(a, b): m for (a, b), (m, labels) in edges.items()
                     if a in left and b in right and (scheme == 'broad_human' or labels)}
        feasible = {p: cost(m) for p, m in qualified.items() if all(m[key] <= limits[key] for key in limits)}
        return qualified, feasible

    def dispositions(scheme, qualified, feasible, pairs, limits):
        used = {p for pair in pairs for p in pair}
        answer = {}
        for pid in pages:
            q = [p for p in qualified if pid in p]
            f = [p for p in feasible if pid in p]
            if pid in used:
                reason = 'matched'
            elif identities[pid]['operational_entity_status'] != 'supported':
                reason = 'identity_'+identities[pid]['operational_entity_status']
            elif topic[pid]['entity_type'] != 'human':
                reason = 'nonhuman_or_unresolved_entity'
            elif scheme == 'strict_thematic' and not q:
                reason = 'no_eligible_opposite_same_topic'
            elif not q:
                reason = 'no_eligible_opposite_candidate'
            elif not f:
                reason = 'all_topic_compatible_edges_fail_calipers'
            else:
                reason = 'unmatched_competition'
            failures = Counter(key for p in q for key, value in qualified[p].items() if value > limits[key])
            answer[pid] = (reason, len(q), len(f), dict(failures))
        return answer

    def value(pid, field):
        f = features[pid]
        if field == 'ln_mean':
            return math.log(f['mean_observed'])
        if field == 'ln_cv':
            return math.log(f['cv_observed'])
        return f[field]

    scales = {field: math.sqrt((statistics.variance([value(p, field) for p in left])
                                +statistics.variance([value(p, field) for p in right]))/2)
              for field in BALANCE_FEATURES}
    max_cost_difference = 0.0
    outcomes = [*result['default'].values(), *result['conditional_default'].values(), *result['sensitivity_grid']]
    for outcome in outcomes:
        scheme, limits = outcome['scheme'], outcome['calipers']
        qualified, feasible = make_graph(scheme, limits)
        require(len(qualified) == outcome['topic_compatible_edges'], 'Topic-compatible edge count differs')
        require(len(feasible) == outcome['feasible_edges'], 'Feasible edge count differs')
        require(set(feasible) == set(map(tuple, outcome['feasible_edge_ids'])), 'Feasible edge set differs')
        pair_count, minimum_cost = minimum_cost_max_flow(left, right, feasible)
        require(pair_count == outcome['pair_count'], 'Independent maximum cardinality differs')
        delta = abs(minimum_cost-outcome['total_distance'])
        max_cost_difference = max(max_cost_difference, delta)
        require(delta < 1e-9, 'Independent minimum total distance differs')
        pairs = [tuple(p) for p in outcome['pairs']]
        require(all(p in feasible for p in pairs), 'Selected pair violates an edge condition')
        require(len({a for a, b in pairs}) == len(pairs) == len({b for a, b in pairs}),
                'A page was reused within a matching')
        require(close(sum(feasible[p] for p in pairs), outcome['total_distance']), 'Selected-pair cost differs')
        reasons = dispositions(scheme, qualified, feasible, pairs, limits)
        for row in outcome['page_disposition']:
            require(reasons[row['current_pageid']] == (row['reason'], row['topic_compatible_opponents'],
                                                      row['feasible_opponents'], row['caliper_failure_counts']),
                    'Unmatched reason or opponent/caliper count differs')
        for field, summary in outcome['balance'].items():
            require(close(summary['fixed_pre_match_sd'], scales[field]), 'Balance denominator was not fixed')
            if len(pairs) < 2:
                require(summary['smd'] is None, 'Small matched sample should have null SMD')
            else:
                smd = (statistics.mean(value(a, field) for a, b in pairs)
                       -statistics.mean(value(b, field) for a, b in pairs))/scales[field]
                require(close(smd, summary['smd'], tolerance=1e-11), 'Recomputed fixed-denominator SMD differs')
    checks['every_grid_cardinality_and_minimum_cost_independently_verified'] = True
    checks['default_and_conditional_objectives_independently_verified'] = True
    checks['selected_pairs_feasible_without_replacement'] = True
    checks['all_page_dispositions_and_caliper_counts_agree'] = True
    checks['fixed_balance_denominators_and_small_n_policy_agree'] = True

    seen, distributions = set(), {}
    for outcome in result['sensitivity_grid']:
        key = (outcome['scheme'], tuple(outcome['calipers'][k] for k in config['grid']))
        require(key not in seen, 'Duplicate sensitivity-grid setting')
        seen.add(key)
        distributions.setdefault(outcome['scheme'], Counter())[outcome['pair_count']] += 1
    expected_settings = {(scheme, values) for scheme in ['strict_thematic', 'broad_human']
                         for values in itertools.product(*config['grid'].values())}
    require(seen == expected_settings and len(seen) == 162, 'Sensitivity grid is not the complete fixed grid')
    checks['all_162_prespecified_settings_present_once'] = True

    default_enumeration = {}
    for scheme, default in result['default'].items():
        qualified, feasible = make_graph(scheme, config['default_calipers'])
        edge_list, valid = list(feasible), []
        require(len(edge_list) <= 20, 'Default exhaustive audit requires a small edge graph')
        for mask in range(1 << len(edge_list)):
            chosen = [edge_list[index] for index in range(len(edge_list)) if mask >> index & 1]
            if len({a for a, b in chosen}) == len(chosen) == len({b for a, b in chosen}):
                valid.append((len(chosen), sum(feasible[p] for p in chosen), tuple(sorted(chosen))))
        maximum = max(v[0] for v in valid)
        maximum_assignments = [v for v in valid if v[0] == maximum]
        minimum = min(v[1] for v in maximum_assignments)
        optimal = [v for v in maximum_assignments if abs(v[1]-minimum) <= 1e-12]
        chosen = min(optimal, key=lambda v: v[2])
        require(maximum == default['pair_count'], 'Default exhaustive cardinality differs')
        require(chosen[2] == tuple(map(tuple, default['pairs'])), 'Default minimum-cost/lexicographic pairs differ')
        require(len(maximum_assignments) == default['maximum_cardinality_assignment_count'], 'Maximum-assignment count differs')
        require(len(optimal) == default['minimum_cost_assignment_count'], 'Minimum-cost-assignment count differs')
        for row in default['page_disposition']:
            if row['reason'] == 'unmatched_competition':
                possible = any(row['current_pageid'] in {p for pair in v[2] for p in pair}
                               for v in maximum_assignments)
                require(row['can_appear_in_another_maximum_matching'] == possible, 'Alternative-matching membership differs')
        default_enumeration[scheme] = {
            'pair_count': maximum, 'feasible_edges': len(edge_list),
            'maximum_cardinality_assignments': len(maximum_assignments),
            'minimum_cost_assignments': len(optimal),
            'selected_pairs': [{'included_pageid': a, 'excluded_pageid': b,
                                'included_title': pages[a]['current_title'], 'excluded_title': pages[b]['current_title']}
                               for a, b in chosen[2]],
        }
    checks['default_graphs_exhaustively_enumerated'] = True
    checks['default_pair_ids_and_lexicographic_ties_agree'] = True
    checks['default_competition_alternative_assignments_agree'] = True
    for relative, expected in reads.items():
        require(sha(path_in_project(relative).read_bytes()) == expected, f'Input changed during audit: {relative}')
    checks['inputs_unchanged_during_verification'] = True
    return {
        'generated_by': GENERATOR, 'status': 'passed',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'verifier_path': str(Path(__file__).resolve().relative_to(ROOT)),
        'verifier_sha256': sha(Path(__file__).read_bytes()),
        'result_path': str(result_path.relative_to(ROOT)), 'result_sha256': reads[str(result_path.relative_to(ROOT))],
        'input_and_cache_sha256': reads, 'checks': checks,
        'methods': {
            'offline_only': True, 'producer_matching_helpers_imported': False,
            'raw_features': 'Recompute mean, population CV, Pearson lag-7, visible-history age and lag-7 naive scale from 366 cached daily observations per page.',
            'optimization': 'Independent residual-network successive shortest augmenting paths with Bellman-Ford; no subset dynamic programming imported.',
            'grid_results_verified': 162, 'default_and_conditional_results_verified': 4,
            'default_enumeration': 'Enumerate every edge subset, reject reused vertices, compare cardinality, total cost, assignment counts and lexicographic pair list.',
            'residual_relaxation_tolerance': 1e-14, 'total_cost_verification_absolute_tolerance': 1e-9,
            'default_numeric_tie_absolute_tolerance': 1e-12,
            'feature_metric_relative_and_absolute_tolerance': 1e-12,
            'smd_relative_and_absolute_tolerance': 1e-11,
        },
        'raw_cache_pages': 26, 'raw_design_values_checked': 9516,
        'all_cross_side_edges_checked': 168,
        'supported_human_pool': {'included': len(left), 'exact_absent': len(right)},
        'maximum_total_distance_difference': max_cost_difference,
        'default_exhaustive_results': default_enumeration,
        'grid_pair_count_distributions': {scheme: dict(sorted(counts.items())) for scheme, counts in distributions.items()},
        'cache_references': cache_refs,
        'interpretation_limit': 'Computational consistency and protocol reproduction only; not evidence that matching establishes a natural experiment or causal exposure effect.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('evidence/SHANE_MATCHING_RESULTS.json'))
    parser.add_argument('--output', type=Path, default=Path('evidence/SHANE_MATCHING_INDEPENDENT_CHECK.json'))
    args = parser.parse_args()
    result_path, output_path = path_in_project(args.results), path_in_project(args.output)
    require(output_path.is_relative_to(ROOT / 'evidence'), 'Independent report must be inside evidence/')
    require(output_path != result_path, 'Cannot overwrite the formal matching result')
    if output_path.exists():
        require(json.loads(output_path.read_text()).get('generated_by') == GENERATOR,
                'Output belongs to a different artifact')
    report = verify(result_path)
    require(str(output_path.relative_to(ROOT)) not in report['input_and_cache_sha256'], 'Cannot overwrite an audit input')
    temporary = output_path.with_suffix(output_path.suffix+'.tmp')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(output_path)
    print(json.dumps({'status': report['status'], 'output': str(output_path),
                      'raw_design_values_checked': report['raw_design_values_checked'],
                      'grid_results_verified': report['methods']['grid_results_verified'],
                      'maximum_total_distance_difference': report['maximum_total_distance_difference'],
                      'all_checks_passed': all(report['checks'].values())}))


if __name__ == '__main__':
    main()
