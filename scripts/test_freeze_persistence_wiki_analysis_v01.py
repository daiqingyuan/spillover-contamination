"""Tests of the second freeze of the persistence study (the record is written to a temporary folder; the frozen state is
stood in for as in the tests of the session verifier).
Run from the project root: python3 -m pytest -q scripts/test_freeze_persistence_wiki_analysis_v01.py"""
from pathlib import Path
import json, sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_persistence_wiki_analysis_v01 as Fz
import run_persistence_wiki_v01 as R
import verify_persistence_wiki_session_v01 as V
import test_verify_persistence_wiki_session_v01 as H


@pytest.fixture(autouse=True)
def temporary(tmp_path, monkeypatch, tmp_path_factory):
    H.use_stand_in(monkeypatch, tmp_path_factory)
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', tmp_path / 'record.json')
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')
    design = R.design
    monkeypatch.setattr(R, 'design', lambda: dict(design(), status=Fz.F1.STATUS))


def test_the_record_is_written_once_and_accepted_by_the_verifier():
    out = Fz.freeze(tests=False)
    assert set(out['files']) == set(Fz.FILES) and all(out['files'][p] == R.file_sha(V.ROOT / p) for p in Fz.FILES)
    assert out['first_freeze_record_sha256'] == R.file_sha(V.FREEZE_RECORD) and out['design_sha256'] == R.DESIGN_SHA
    assert out['dry_run']['sha256'] == R.file_sha(V.ROOT / Fz.DRY_RUN) and set(out['dry_run']['result']) == set(R.FAMILIES)
    assert V.frozen()[1] == out
    with pytest.raises(RuntimeError, match='second freeze record exists'):
        Fz.freeze(tests=False)


@pytest.mark.parametrize('name', Fz.RESULT_FOLDERS)
def test_refused_when_results_of_a_training_session_are_present(tmp_path, name):
    (tmp_path / 'evidence' / name).mkdir(parents=True)
    with pytest.raises(RuntimeError, match='Results of training sessions are present: ' + name):
        Fz.freeze(tests=False)
    assert not V.ANALYSIS_FREEZE_RECORD.exists()


def test_refused_for_a_draft_design(monkeypatch):
    design = R.design
    monkeypatch.setattr(R, 'design', lambda: dict(design(), status='draft_not_frozen'))
    with pytest.raises(RuntimeError, match='The design is not frozen'):
        Fz.freeze(tests=False)


def test_refused_when_the_dry_run_belongs_to_another_analysis_script(tmp_path, monkeypatch):
    dry = tmp_path / 'dry.json'
    dry.write_text(json.dumps(dict(json.loads((V.ROOT / Fz.DRY_RUN).read_text()), analysis_sha256='0' * 64)))
    monkeypatch.setattr(Fz, 'ROOT', V.ROOT)
    monkeypatch.setattr(Fz, 'DRY_RUN', str(dry))
    monkeypatch.setattr(Fz, 'FILES', Fz.FILES[:-1] + (str(dry),))
    with pytest.raises(RuntimeError, match='another analysis script'):
        Fz.freeze(tests=False)
