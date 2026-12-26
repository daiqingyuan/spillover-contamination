"""Tests of the second freeze of the exposure-intensity study (the record is written to a temporary folder)."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_intensity_wiki_analysis_v01 as Fz
import run_intensity_wiki_v01 as R
import verify_intensity_wiki_session_v01 as V


@pytest.fixture(autouse=True)
def temporary(tmp_path, monkeypatch):
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', tmp_path / 'record.json')
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')


def test_the_record_is_written_once_and_accepted_by_the_verifier():
    out = Fz.freeze(tests=False)
    assert set(out['files']) == set(Fz.FILES) and all(out['files'][p] == R.file_sha(V.ROOT / p) for p in Fz.FILES)
    assert out['first_freeze_record_sha256'] == R.file_sha(V.FREEZE_RECORD) and out['design_sha256'] == R.DESIGN_SHA
    assert V.frozen()[1] == out
    with pytest.raises(RuntimeError, match='second freeze record exists'):
        Fz.freeze(tests=False)


@pytest.mark.parametrize('name', Fz.RESULT_FOLDERS)
def test_refused_when_results_of_a_training_session_are_present(tmp_path, name):
    (tmp_path / 'evidence' / name).mkdir(parents=True)
    with pytest.raises(RuntimeError, match='Results of training sessions are present: ' + name):
        Fz.freeze(tests=False)
    assert not V.ANALYSIS_FREEZE_RECORD.exists()
