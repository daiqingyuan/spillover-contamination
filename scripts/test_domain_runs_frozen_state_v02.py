"""The frozen state of the domain runs under the second attempt of the station domains (freeze of 2026-11-20).

What scripts/test_freeze_tpami_domain_runs_v01.assert_frozen_state asserts, with the files the freeze pins under the
second attempt: OTHERS, SECOND_OTHERS and the records station_domains_v02.pinned names (rules, their freeze and
registration records, the start record, the gate record of the first attempt, the admission records). The earlier
assertion expects OTHERS alone; three tests of that file therefore fail at that line once the second attempt has started
and the design is frozen. That file is pinned by the freeze record and is not changed; this test states the frozen state
as it is. It reads the project and writes nothing; before the freeze, or before the second attempt has started, it is
skipped.
Run from the project root: python3 -m pytest -q -p no:cacheprovider scripts/test_domain_runs_frozen_state_v02.py
"""
import hashlib, json, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_domain_runs_v01 as F
import station_domains_v02 as AM

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pytestmark = pytest.mark.skipif(not (ROOT / F.RECORD).exists() or not (ROOT / AM.SA.START_RECORD).exists(),
                                reason='the domain runs are not frozen under the second attempt')


def test_the_frozen_state_of_the_domain_runs():
    rec = json.loads((ROOT / F.RECORD).read_text())
    design, plan = (json.loads((ROOT / p).read_text()) for p in (F.DESIGN, F.PLAN))
    assert design['status'] == 'frozen_before_domain_runs' and plan['status'] == 'frozen_before_domain_predictions'
    assert rec['design']['sha256'] == sha(ROOT / F.DESIGN) and rec['plan_sha256'] == sha(ROOT / F.PLAN)
    assert rec['runner_sha256'] == sha(ROOT / F.RUNNER) and rec['analysis_script_sha256'] == sha(ROOT / F.ANALYSIS)
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in (ROOT / F.RUNNER).read_text()
    assert f"PLAN_SHA = '{rec['plan_sha256']}'" in (ROOT / F.ANALYSIS).read_text()
    section = rec['station_second_attempt']
    domains = tuple(section['domains'])
    assert section == design['station_second_attempt'] and set(domains) <= set(F.DOMAINS) and domains
    assert set(rec['files']) == set(F.OTHERS) | set(F.SECOND_OTHERS) | set(AM.pinned(ROOT, domains))
    assert all(sha(ROOT / p) == h for p, h in rec['files'].items())
    for domain in F.DOMAINS:
        pins = design['input_pins'][domain]
        if domain not in domains:
            assert pins is None
            continue
        assert pins == rec['input_pins'][domain] and AM.input_pins(domain, ROOT) == (pins, AM.RUN_DESIGN)
        wdir = ROOT / design['domains'][domain]['worlds']
        man = json.loads((wdir / 'manifest.json').read_text())
        assert pins['manifest_sha256'] == sha(wdir / 'manifest.json')
        assert pins['candidates_sha256'] == sha(ROOT / design['domains'][domain]['acquisition'] / 'candidates.json')
        assert list(pins['world_metadata_sha256']) == F.world_keys(man) and len(pins['world_metadata_sha256']) == rec['worlds'][domain] == man['worlds']
        assert all(sha(wdir / w / 'world_metadata.json') == h == man['files'][f'{w}/world_metadata.json'] for w, h in pins['world_metadata_sha256'].items())
        admission = section['admissions'][domain]
        assert admission['sha256'] == sha(ROOT / admission['path']) and admission['world_keys'] == F.world_keys(man)
        assert AM.utc(admission['created_utc']) < AM.utc(rec['created_utc'])
    assert section['input_pin_records'] == {}
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(ROOT)
