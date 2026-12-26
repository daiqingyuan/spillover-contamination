"""Offline test of the summary of scripts/count_llm_module_pilot_pool_v01.py on synthetic metadata (no network)."""
import json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_llm_module_feasibility_v01 as C
import count_llm_module_pilot_pool_v01 as K


@pytest.fixture(autouse=True)
def constants_restored():
    saved = C.START, C.SEED
    yield
    C.START, C.SEED = saved


def test_window_and_constants():
    assert K.START == '2025-07-01T00:00:00Z' and K.END == '2025-12-31T23:59:59Z' and K.START < K.END < '2026-01-01T00:00:00Z'
    K.configure()
    assert C.START == K.START and C.SEED == K.SEED != 20261110
    state = K.load_state(Path('/nonexistent'))
    assert state == dict(count_time=K.END, phase='log', log_continue=None, requests={})


def test_summary_counts_only_pairs_created_inside_the_window(tmp_path):
    def de(pid, length=5000, en=None, **kw):
        return dict(dict(pageid=pid, missing=False, ns=0, redirect=False, length=length, disambiguation=False, en_title=en), **kw)

    def en(title, first, length=5000, **kw):
        return dict(dict(asked=title, title=title, followed_redirect=False, missing=False, ns=0, length=length, disambiguation=False, first_revision=first), **kw)
    german = [de(1, en='A'), de(2, en='B'), de(3, en='C'), de(4, en='D', length=3000), de(5), de(6, redirect=True, en='E'), de(7, en='F'),
              de(8, missing=True), de(9, en='G', length=9000), de(10, en='H')]
    english = [en('A', '2025-08-01T00:00:00Z'), en('B', '2024-01-01T00:00:00Z'), en('C', '2026-02-01T00:00:00Z'), en('D', '2025-09-01T00:00:00Z'),
               en('E', '2025-09-01T00:00:00Z'), en('F', '2025-12-31T23:59:59Z', length=2500), en('G', '2025-07-01T00:00:00Z', length=8000),
               en('H', '2025-10-01T00:00:00Z', disambiguation=True)]
    (tmp_path / 'sample.json').write_text(json.dumps([[100 + i, i, '2025-08-15T00:00:00Z'] for i in range(1, 11)]))
    (tmp_path / 'de.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in german))
    (tmp_path / 'en.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in english))
    state = dict(log_records=1000, first_record='2025-07-01T00:00:10Z', last_record='2025-12-31T23:50:00Z', log_sha256='ab' * 32, requests=dict(log=1))
    result, rows = K.summarize(tmp_path, state)
    assert result['sample_flow'] == dict(sampled=10, german_article=8, with_english_link=7, english_article=6, english_created_before_window=1,
                                          english_created_in_window=4, english_created_after_window=1)
    by = result['by_length_threshold']
    assert [by[t]['pairs_both_created_in_window']['sample_count'] for t in ('2000', '4000', '8000')] == [4, 2, 1]      # A, D, F, G / A, G / G
    assert by['4000']['pairs_both_created_in_window']['estimated_total'] == 200.0 and by['4000']['german_only_articles']['sample_count'] == 1
    low, high = by['4000']['pairs_both_created_in_window']['interval_95']
    assert low < 200 < high and by['4000']['pilot_worlds_supported_at_interval_lower'] == int(low // 64)
    assert result['article_text_requested'] is False and result['population']['start'] == K.START and result['population']['end'] == K.END
    assert len(rows) == 10 and 'title' not in rows[0] and rows[0]['en_created_in_window'] is True and rows[2]['en_created_after_window'] is True
