"""Summarize nested boundary screens without network access or model outcomes.

C means old visible history plus complete valid API dates. P additionally
requires no explicit zero. Neither is a verified original-dump eligibility
label or proof of actual checkpoint exposure.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ('log1p_mean_observed', 'cv_observed', 'lag7_correlation_pairwise',
            'visible_history_age_years_at_start')
ANNULI = (('0-19', 0, 20), ('20-39', 20, 40), ('40-79', 40, 80))
FINISHED_VIEW_STATUSES = {'retrieved', 'http_404_ambiguous', 'response_semantics_unresolved'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def project_path(path):
    return path if path.is_absolute() else ROOT / path


def eligible_c(row):
    return (row.get('old_revision_screen') == 'supported_before_start'
            and row.get('historical_observation', {}).get('complete_observed_api_series') is True)


def eligible_p(row):
    return eligible_c(row) and row['historical_observation'].get('zero_observations_returned') == 0


def quantile(values, probability):
    """Linear interpolation between ordered observations (R type 7)."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*probability
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position-low)*(ordered[high]-ordered[low])


def finite_values(values):
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def distribution(values):
    values = finite_values(values)
    if not values:
        return dict(n=0, mean=None, median=None, min=None, max=None, q1=None, q3=None, iqr=None)
    q1, q3 = quantile(values, .25), quantile(values, .75)
    return dict(n=len(values), mean=mean(values), median=median(values), min=min(values),
                max=max(values), q1=q1, q3=q3, iqr=q3-q1)


def standardized_difference(lower, upper):
    lower, upper = finite_values(lower), finite_values(upper)
    if min(len(lower), len(upper)) < 2:
        return None
    a, b = mean(lower), mean(upper)
    va = sum((x-a)**2 for x in lower)/(len(lower)-1)
    vb = sum((x-b)**2 for x in upper)/(len(upper)-1)
    scale = math.sqrt((va+vb)/2)
    return (a-b)/scale if scale else (0.0 if a == b else None)


def feature(row, key, historical_start):
    if key != 'visible_history_age_years_at_start':
        return row.get('design_features', {}).get(key)
    timestamp = row.get('earliest_visible_revision_timestamp')
    if not timestamp:
        return None
    first = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    start = datetime.fromisoformat(historical_start+'T00:00:00+00:00')
    return (start-first).total_seconds()/(365.25*86400)


def member_counts(rows):
    counts = Counter(row['released_corpus_membership'] for row in rows)
    included, excluded = counts['included'], counts['excluded']
    return dict(n=len(rows), exact_included_n=included, exact_excluded_n=excluded,
                exact_membership_unknown_n=len(rows)-included-excluded,
                exact_included_fraction=included/len(rows) if rows else None)


def page_record(row):
    return {key: row.get(key) for key in (
        'boundary', 'side', 'rank_from_boundary', 'current_title', 'current_pageid',
        'released_corpus_membership', 'corpus_id', 'expected_included_side',
        'wikidata_item', 'is_disambiguation', 'earliest_visible_revision_timestamp',
        'historical_title_identity', 'original_dump_eligibility',
        'checkpoint_exposure_status', 'historical_observation', 'design_features')}


def summarize_group(rows, start):
    c_rows = [r for r in rows if eligible_c(r)]
    p_rows = [r for r in rows if eligible_p(r)]
    history_pending = sum('old_revision_screen' not in r for r in rows)
    old = [r for r in rows if r.get('old_revision_screen') == 'supported_before_start']
    views_pending = sum(r.get('pageview_status') not in FINISHED_VIEW_STATUSES for r in old)
    counts = {
        'candidate_n': len(rows), 'history_checked_n': len(rows)-history_pending,
        'history_pending_n': history_pending, 'old_visible_history_n': len(old),
        'history_status_counts': dict(Counter(r.get('old_revision_screen', 'pending') for r in rows)),
        'pageview_status_counts': dict(Counter(r.get('pageview_status', 'pending') for r in rows)),
        'views_pending_after_old_history_n': views_pending,
        'acquisition_complete': history_pending == views_pending == 0,
        'all_candidates_membership': member_counts(rows),
        'C': member_counts(c_rows), 'P': member_counts(p_rows),
    }
    for label, selected in [('C', c_rows), ('P', p_rows)]:
        exceptions = [r for r in selected if (r['released_corpus_membership'] == 'included') != r['expected_included_side']]
        counts[f'{label}_direction_exception_n'] = len(exceptions)
        counts[f'{label}_direction_exceptions'] = [page_record(r) for r in exceptions]
    counts['feature_distributions'] = {}
    for label, selected in [('C', c_rows), ('P', p_rows)]:
        # Feature period completeness is independently required, even though a
        # complete historical series should normally imply it here.
        complete_features = [r for r in selected if r.get('design_features', {}).get('coverage') == 1]
        counts['feature_distributions'][label] = {
            'complete_feature_period_n': len(complete_features),
            'features': {key: distribution([feature(r, key, start) for r in complete_features]) for key in FEATURES},
        }
    return counts


def verify_nesting(data, path):
    """Verify pinned parent bytes and every existing parent row field."""
    verification = []
    seen_paths = {path.resolve()}
    child = data
    while child.get('parent_snapshot'):
        parent_info = child['parent_snapshot']
        parent_path = project_path(Path(parent_info['path'])).resolve()
        if parent_path in seen_paths:
            raise RuntimeError('Cycle in parent snapshot lineage')
        seen_paths.add(parent_path)
        raw = parent_path.read_bytes()
        if digest(raw) != parent_info['sha256'] or digest(raw) != child['config']['parent_snapshot_sha256']:
            raise RuntimeError(f'Parent snapshot changed: {parent_path}')
        parent = json.loads(raw)
        width = parent['config']['pages_per_side']
        lookup = {(r['boundary'], r['side'], r['rank_from_boundary']): r for r in child['rows']}
        parent_rows = parent['rows']
        for old in parent_rows:
            key = (old['boundary'], old['side'], old['rank_from_boundary'])
            current = lookup.get(key)
            if current is None or any(current.get(k) != v for k, v in old.items()):
                raise RuntimeError(f'Parent row fields were not preserved: {key}')
        if len([r for r in child['rows'] if r['rank_from_boundary'] < width]) != len(parent_rows):
            raise RuntimeError('Unexpected parent-prefix rows')
        if child.get('public_corpus_source') != parent.get('public_corpus_source'):
            raise RuntimeError('Public source identity changed across expansion')
        verification.append({'path': str(parent_path), 'sha256': digest(raw),
                             'pages_per_side': width, 'rows_verified': len(parent_rows),
                             'all_existing_parent_fields_equal': True})
        child = parent
    return verification


def build_report(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows, config = data['rows'], data['config']
    width = config['pages_per_side']
    if width not in [20, 40, 80]:
        raise RuntimeError('Only the fixed 20, 40, and 80 widths are supported')
    config_path = ROOT / 'protocol' / ('boundary_screen_config.json' if width == 20 else f'boundary_screen_config_n{width}.json')
    config_bytes = config_path.read_bytes()
    if digest(config_bytes) != data['config_sha256'] or json.loads(config_bytes) != config:
        raise RuntimeError('Candidate configuration differs from its pinned file')
    if len(rows) != 2*len(config['boundaries'])*width:
        raise RuntimeError('Fixed candidate snapshot is incomplete')
    if len({r['current_pageid'] for r in rows}) != len(rows):
        raise RuntimeError('Page ID is duplicated in candidate snapshot')
    ancestry = verify_nesting(data, path)
    groups, balance, membership_comparisons = [], [], []
    for boundary in config['boundaries']:
        for annulus, lower, upper in [('all', 0, width), *ANNULI]:
            if lower >= width:
                continue
            pair = {}
            for side in ['lower', 'upper']:
                selected = [r for r in rows if r['boundary'] == boundary['id'] and r['side'] == side and lower <= r['rank_from_boundary'] < min(upper, width)]
                expected_n = min(upper, width)-lower
                if len(selected) != expected_n or sorted(r['rank_from_boundary'] for r in selected) != list(range(lower, min(upper, width))):
                    raise RuntimeError('Rank sequence is incomplete or duplicated')
                if any(r['expected_included_side'] != (side == boundary['included_side']) for r in selected):
                    raise RuntimeError('Candidate direction label differs from frozen boundary configuration')
                groups.append({'boundary': boundary['id'], 'side': side, 'annulus': annulus,
                               'expected_included_side': side == boundary['included_side'],
                               **summarize_group(selected, config['historical_start'])})
                pair[side] = selected
            for label, predicate in [('C', eligible_c), ('P', eligible_p)]:
                expected_side = boundary['included_side']
                outside_side = 'upper' if expected_side == 'lower' else 'lower'
                expected = member_counts([r for r in pair[expected_side] if predicate(r)])
                outside = member_counts([r for r in pair[outside_side] if predicate(r)])
                expected_fraction, outside_fraction = expected['exact_included_fraction'], outside['exact_included_fraction']
                expected_pairs = min(expected['exact_included_n'], outside['exact_excluded_n'])
                reverse_pairs = min(expected['exact_excluded_n'], outside['exact_included_n'])
                membership_comparisons.append({
                    'boundary': boundary['id'], 'annulus': annulus, 'screen': label,
                    'expected_included_side': expected_side, 'outside_side': outside_side,
                    'expected_side_membership': expected, 'outside_side_membership': outside,
                    'expected_side_minus_outside_side_included_fraction':
                        expected_fraction-outside_fraction if expected_fraction is not None and outside_fraction is not None else None,
                    'expected_direction_pair_upper_bound': expected_pairs,
                    'reverse_direction_pair_upper_bound': reverse_pairs,
                    'total_cross_side_opposite_membership_pair_upper_bound': expected_pairs+reverse_pairs,
                    'pairing_scope': 'same boundary and annulus; disjoint pages across sides with opposite exact-title membership; count bound only, no feature or identity matching',
                })
                lower_rows = [r for r in pair['lower'] if predicate(r) and r.get('design_features', {}).get('coverage') == 1]
                upper_rows = [r for r in pair['upper'] if predicate(r) and r.get('design_features', {}).get('coverage') == 1]
                balance.append({'boundary': boundary['id'], 'annulus': annulus, 'screen': label,
                                'lower_n': len(lower_rows), 'upper_n': len(upper_rows),
                                'difference_direction': 'lower minus upper, descriptive only',
                                'standardized_mean_differences': {key: standardized_difference(
                                    [feature(r, key, config['historical_start']) for r in lower_rows],
                                    [feature(r, key, config['historical_start']) for r in upper_rows]) for key in FEATURES}})
    total = summarize_group(rows, config['historical_start'])
    all_groups = [g for g in groups if g['annulus'] == 'all']
    below = [{'boundary': g['boundary'], 'side': g['side'], 'C_n': g['C']['n']} for g in all_groups if g['C']['n'] < 10]
    complete = total['acquisition_complete']
    if not complete:
        decision = 'pending_acquisition'
    elif width == 20:
        decision = 'extend_all_sides_to_40' if below else 'availability_threshold_met_at_20'
    elif width == 40:
        decision = 'extend_all_sides_to_80' if below else 'availability_threshold_met_at_40'
    else:
        decision = 'maximum_prespecified_width_reached'
    return {
        'generated_utc': datetime.now(timezone.utc).isoformat(), 'input_path': str(path),
        'candidate_snapshot_sha256': digest(raw), 'config_path': str(config_path),
        'config_sha256': data['config_sha256'], 'public_corpus_source': data.get('public_corpus_source'),
        'parent_prefix_verification': ancestry, 'pages_per_side': width,
        'screen_definitions': {'C': 'old visible history and complete valid daily API observations',
                              'P': 'C and zero_observations_returned == 0; exploratory original-eligibility proxy'},
        'annulus_interpretation': {'0-19': 'initial mechanism exploration', '20-39': 'first added annulus', '40-79': 'second added annulus'},
        'summary': total, 'groups': groups, 'positional_balance': balance,
        'positional_membership': membership_comparisons,
        'P_candidates': [page_record(r) for r in rows if eligible_p(r)],
        'C_candidates': [page_record(r) for r in rows if eligible_c(r)],
        'expansion_decision': {'status': decision, 'acquisition_complete': complete,
                               'availability_threshold_per_side_C': 10,
                               'sides_currently_below_C_threshold': below,
                               'trigger_extend_to_80': bool(width == 40 and complete and below),
                               'rule_uses_P_or_balance_or_model_effects': False},
        'limitations': [
            'No significance tests, causal effect estimates, or model predictions are computed.',
            'Conditional membership fractions describe this fixed current-title sample; they do not establish randomized assignment.',
            'P is an exploratory eligibility proxy, not verified Chronos preprocessing or actual checkpoint exposure.',
            'New-annulus exceptions refute an exception-free current-title proxy rule, not necessarily the historical selection mechanism.',
            'Incomplete acquisition cannot trigger the final expansion decision.',
            'Feature balance uses only complete feature periods and remains descriptive, especially at small sample sizes.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    input_path, output_path = project_path(args.input), project_path(args.output)
    if output_path.resolve() == input_path.resolve():
        raise RuntimeError('Output cannot overwrite input snapshot')
    report = build_report(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix+'.tmp')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(output_path)
    print(json.dumps({
        'output': str(output_path), 'pages_per_side': report['pages_per_side'],
        'candidate_n': report['summary']['candidate_n'],
        'history_pending_n': report['summary']['history_pending_n'],
        'views_pending_n': report['summary']['views_pending_after_old_history_n'],
        'C': report['summary']['C'], 'P': report['summary']['P'],
        'P_direction_exception_n': report['summary']['P_direction_exception_n'],
        'C_direction_exception_n': report['summary']['C_direction_exception_n'],
        'decision': report['expansion_decision']['status'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
