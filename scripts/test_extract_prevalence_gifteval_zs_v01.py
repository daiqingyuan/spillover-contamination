"""Tests of scripts/extract_prevalence_gifteval_zs_v01.py: parsing of fictitious table text, and the extraction from the
pinned documents on a copy of the files it reads (the project itself is never changed)."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_prevalence_gifteval_zs_v01 as X  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402

PAGE = '''Table 7: GiftEval benchmark datasets and evaluation settings. Evaluation settings
that are part of GiftEval-ZS benchmark are marked in the respective column.
          alpha_one                x              5T      1250        48   18   480    2   720    2
          alpha_one                                H      1250        48    2     -    -     -    -
          beta                     x               A     22974         6    1     -    -     -    -
                                                             23
'''


def test_parse_rows_and_configurations():
    rows = X.parse(PAGE)
    assert rows == [dict(name='alpha_one', marked=True, freq='5T', series=1250, short=[48, 18], medium=[480, 2], long=[720, 2]),
                    dict(name='alpha_one', marked=False, freq='H', series=1250, short=[48, 2], medium=None, long=None),
                    dict(name='beta', marked=True, freq='A', series=22974, short=[6, 1], medium=None, long=None)]
    assert X.configurations(rows, True) == ['alpha_one/5T/long', 'alpha_one/5T/medium', 'alpha_one/5T/short', 'beta/A/short']
    assert X.configurations(rows, False) == ['alpha_one/H/short']


def test_parse_refuses_a_horizon_without_windows():
    with pytest.raises(SystemExit, match='disagree'):
        X.parse('          gamma   x   D   10   30   1   480   -   -   -\n')


def project(tmp_path):
    root = tmp_path / 'project'
    for p in (FZ.RECORD, X.D08, X.D20):
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    return root


def test_extraction_from_the_pinned_documents(tmp_path):
    root = project(tmp_path)
    rec = X.main(root, now=datetime(2026, 11, 24, tzinfo=timezone.utc))
    assert len(rec['rows']) == 55 and rec['marked_rows'] == 45 and rec['source']['page'] == 23
    assert len(rec['giftevalzs_configurations']) == 81
    assert rec['other_configurations'] == sorted(
        ['electricity/15T/short', 'electricity/15T/medium', 'electricity/15T/long', 'electricity/H/short',
         'electricity/H/medium', 'electricity/H/long', 'electricity/W/short', 'kdd_cup_2018/D/short', 'kdd_cup_2018/H/short',
         'kdd_cup_2018/H/medium', 'kdd_cup_2018/H/long', 'm4_daily/D/short', 'm4_hourly/H/short', 'm4_monthly/M/short',
         'm4_weekly/W/short', 'temperature_rain/D/short'])
    assert json.loads((root / X.OUT).read_text(encoding='utf-8')) == rec
    with pytest.raises(SystemExit, match='exists'):
        X.main(root)


def test_refused_when_a_document_differs(tmp_path):
    root = project(tmp_path)
    with open(root / X.D20, 'a', encoding='utf-8') as f:
        f.write('extra/D/short,Other,1\n')
    with pytest.raises(SystemExit, match='pinned in section 8'):
        X.main(root)
    assert not (root / X.OUT).exists()
