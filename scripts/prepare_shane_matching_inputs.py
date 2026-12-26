"""Recheck the frozen Shane P cohort and design-period features, offline."""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from boundary_screen import features
from summarize_boundary_expansion import eligible_p, feature, verify_nesting

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/manifests/boundary_candidates_n80.json'
EXPECTED_SHA = '22e133d21627fc08a67d1a5e50b6bb89b328038b25245550f266fb50d022cdfd'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    raw = SOURCE.read_bytes()
    assert sha(raw) == EXPECTED_SHA, 'Frozen candidate bytes changed'
    data = json.loads(raw)
    parents = verify_nesting(data, SOURCE)
    rows = [r for r in data['rows'] if r['boundary'] == 'shane_start' and eligible_p(r)]
    assert len(rows) == 26 and len({r['current_pageid'] for r in rows}) == 26
    assert sum(r['released_corpus_membership'] == 'included' for r in rows) == 14
    config = data['config']
    assert [config['feature_start'], config['feature_end']] == ['2015-07-01', '2016-06-30']
    output = []
    for row in rows:
        request = row['pageview_request']
        key = sha(request['url'].encode())
        path = ROOT / f'data/raw/boundary_screen/{key}.json'
        meta_path = path.with_suffix('.meta.json')
        body = path.read_bytes()
        meta = json.loads(meta_path.read_text())
        assert sha(body) == request['sha256'] == meta['sha256']
        assert meta['url'] == request['url']
        values = {}
        for item in json.loads(body)['items']:
            day = datetime.strptime(item['timestamp'][:8], '%Y%m%d').date().isoformat()
            if config['feature_start'] <= day <= config['feature_end']:
                assert day not in values and item['views'] > 0
                values[day] = item['views']
        assert len(values) == 366
        recomputed = features(values, config)
        for key, value in row['design_features'].items():
            if isinstance(value, float):
                assert math.isclose(recomputed[key], value, rel_tol=1e-12, abs_tol=1e-12)
            else:
                assert recomputed[key] == value
        recomputed['visible_history_age_years_at_start'] = feature(row, 'visible_history_age_years_at_start', '2015-07-01')
        sequence = [values[k] for k in sorted(values)]
        recomputed['seasonal_naive_mae_scale_lag7'] = sum(abs(sequence[i] - sequence[i-7]) for i in range(7, len(sequence))) / (len(sequence)-7)
        copied = {k: row[k] for k in ['current_pageid', 'current_title', 'wikidata_item', 'side', 'rank_from_boundary',
                  'released_corpus_membership', 'corpus_id', 'earliest_visible_revision_timestamp',
                  'historical_title_identity', 'original_dump_eligibility', 'checkpoint_exposure_status']}
        copied.update(features=recomputed, raw_design_values_sha256=sha(json.dumps(values, sort_keys=True).encode()),
                      pageview_cache_path=str(path.relative_to(ROOT)), pageview_cache_sha256=sha(body))
        output.append(copied)
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), candidate_snapshot_sha256=EXPECTED_SHA,
                  selection='All and only Shane P pages in frozen n80; no new pages or outcomes',
                  candidate_path=str(SOURCE.relative_to(ROOT)), parent_verification=parents,
                  feature_period=['2015-07-01', '2016-06-30'], feature_recomputation_passed=26,
                  source_identity_and_exposure_scope='Original unresolved labels preserved; supplements do not overwrite source.',
                  seasonal_naive_scale_scope='Design-period diagnostic only; no additional matching caliper.',
                  model_predictions_generated=False, rows=output)
    path = ROOT / 'data/manifests/shane_matching_inputs.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(path=str(path), pages=len(output), included=14, exact_absent=12,
                          sha256=sha(path.read_bytes()), feature_recomputation_passed=True)))


if __name__ == '__main__':
    main()
