"""Tests of scripts/freeze_tpami_wind_runs_v01.py in a temporary project with a formal-marked copy of the 2025 wind
rehearsal worlds and acquisition files, a stand-in station freeze and synthetic Wikipedia evidence per family (no model).
Run from the project root. The freeze needs the drafts, so its procedure is tested before the freeze; after it, the same
tests check that the project's freeze record matches the frozen files."""
import hashlib, json, shutil, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_wind_runs_v01 as F

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'worlds/manifest.json').exists(), reason='no wind rehearsal worlds present')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NOW = '2026-11-26T00:00:00+00:00'


def draft_state():
    """True before the freeze (no record, DESIGN_SHA and PLAN_SHA None, design and plan drafts), False after it."""
    design, plan = (json.loads((ROOT / p).read_text()) for p in (F.DESIGN, F.PLAN))
    draft = (not (ROOT / F.RECORD).exists() and F.RUNNER_LINE in (ROOT / F.RUNNER).read_text()
             and (ROOT / F.ANALYSIS).read_text().count('\nPLAN_SHA = None ') == 1 and design['status'] == plan['status'] == 'draft_not_frozen')
    assert draft or (ROOT / F.RECORD).exists(), 'neither a complete draft nor a freeze record'
    return draft


def assert_frozen_state():
    rec = json.loads((ROOT / F.RECORD).read_text())
    design, plan = (json.loads((ROOT / p).read_text()) for p in (F.DESIGN, F.PLAN))
    assert design['status'] == 'frozen_before_wind_runs' and plan['status'] == 'frozen_before_wind_predictions'
    assert rec['design']['sha256'] == sha(ROOT / F.DESIGN) and rec['plan_sha256'] == sha(ROOT / F.PLAN)
    assert rec['runner_sha256'] == sha(ROOT / F.RUNNER) and rec['analysis_script_sha256'] == sha(ROOT / F.ANALYSIS)
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in (ROOT / F.RUNNER).read_text()
    assert f"PLAN_SHA = '{rec['plan_sha256']}'" in (ROOT / F.ANALYSIS).read_text()
    assert set(rec['files']) == set(F.OTHERS) and all(sha(ROOT / p) == h for p, h in rec['files'].items())
    pins = design['input_pins']['wind']
    wdir = ROOT / design['domains']['wind']['worlds']
    assert pins == rec['input_pins']['wind'] and pins['manifest_sha256'] == sha(wdir / 'manifest.json')
    assert all(sha(wdir / w / 'world_metadata.json') == h for w, h in pins['world_metadata_sha256'].items())
    assert all(sha(ROOT / design['domains']['wind']['acquisition'] / n) == h for n, h in pins['acquisition_sha256'].items())
    assert rec['station_plan_sha256'] == sha(ROOT / F.STATION_PLAN)
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(ROOT)


def wiki_evidence(root, family):
    folder = root / F.SF.WIKI_EVIDENCE / family
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'DRAWS.npz').write_bytes(f'draws of {family}'.encode())
    wiki = json.loads((ROOT / F.SF.WIKI_RECORD).read_text())
    (folder / 'RESULT.json').write_text(json.dumps(dict(status=F.SF.WIKI_STATUS, family=family, analysis_script_sha256=wiki['analysis_script_sha256'],
                                                        plan_sha256=wiki['plan_sha256'], draws_file=dict(sha256=sha(folder / 'DRAWS.npz')))))


def project(tmp_path, mode='formal', station=True):
    """A temporary project: the files of the freeze, a stand-in for the frozen station runs, the wind worlds as a
    formal-marked copy of the rehearsal worlds built from the frozen wind design, and the rehearsal acquisition files."""
    root = tmp_path / 'project'
    for rel in (F.DESIGN, F.PLAN, F.RUNNER, F.ANALYSIS) + F.OTHERS:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / rel).is_file() and rel != F.STATION_RECORD:
            shutil.copyfile(ROOT / rel, dst)
        elif rel != F.STATION_RECORD:
            dst.write_text('# stand-in for a file written later\n')
    shutil.copyfile(ROOT / F.SF.WIKI_RECORD, root / F.SF.WIKI_RECORD)
    plan_sha = sha(root / F.STATION_PLAN)                    # the station runs marked frozen in the temporary project
    text = (root / F.STATION_ANALYSIS).read_text()
    if '\nPLAN_SHA = None ' in text:
        text = F.SF.replace_line(text, 'PLAN_SHA = None', f"PLAN_SHA = '{plan_sha}'  # frozen domain plan\n", F.STATION_ANALYSIS)
        (root / F.STATION_ANALYSIS).write_text(text)
    if station:
        (root / F.STATION_RECORD).write_text(json.dumps(dict(created_utc='2026-11-24T00:00:00+00:00', plan_sha256=plan_sha,
                                                              analysis_script_sha256=sha(root / F.STATION_ANALYSIS), runner_sha256=sha(root / F.STATION_RUNNER))))
    design = json.loads((root / F.DESIGN).read_text())
    spec = design['domains']['wind']
    wdir = root / spec['worlds']
    shutil.copytree(REHEARSAL / 'worlds', wdir)
    man = json.loads((wdir / 'manifest.json').read_text())
    man.update(mode=mode, design_sha256=spec['design_sha256'])
    (wdir / 'manifest.json').write_text(json.dumps(man))
    acq = root / spec['acquisition']
    acq.mkdir(parents=True)
    for name in F.ACQUISITION_FILES:
        shutil.copyfile(REHEARSAL / 'acquisition' / name, acq / name)
    for family in design['families']:
        wiki_evidence(root, family)
    return root


def test_freeze_pins_worlds_and_files(tmp_path):
    if not draft_state():
        assert_frozen_state()
        return
    root = project(tmp_path)
    rec = F.freeze(root, now=NOW)
    design = json.loads((root / F.DESIGN).read_text())
    wdir, acq = root / design['domains']['wind']['worlds'], root / design['domains']['wind']['acquisition']
    pins = design['input_pins']['wind']
    assert design['status'] == 'frozen_before_wind_runs' and design['frozen_utc'] == NOW and rec['design']['sha256'] == sha(root / F.DESIGN)
    assert pins == rec['input_pins']['wind'] and pins['manifest_sha256'] == sha(wdir / 'manifest.json') and rec['worlds'] == dict(wind=8)
    assert pins['world_metadata_sha256'] == {f'world_{i:02d}': sha(wdir / f'world_{i:02d}/world_metadata.json') for i in range(1, 9)}
    assert pins['acquisition_sha256'] == {n: sha(acq / n) for n in ('daily.npz', 'passed_pairs.json')}
    assert set(rec['wikipedia_inputs']) == set(design['families']) == {'chronos2', 'timesfm25', 'moirai2', 'tirex'}
    runner = (root / F.RUNNER).read_text()
    assert f"\nDESIGN_SHA = '{rec['design']['sha256']}'  # frozen design" in runner and rec['runner_sha256'] == sha(root / F.RUNNER)
    assert f"\nPLAN_SHA = '{rec['plan_sha256']}'  # frozen wind plan\n" in (root / F.ANALYSIS).read_text() and rec['analysis_script_sha256'] == sha(root / F.ANALYSIS)
    assert json.loads((root / F.PLAN).read_text())['status'] == 'frozen_before_wind_predictions' and rec['plan_sha256'] == sha(root / F.PLAN)
    assert set(rec['files']) == set(F.OTHERS) and all(sha(root / p) == h for p, h in rec['files'].items())
    assert rec['station_plan_sha256'] == sha(root / F.STATION_PLAN) and rec['station_freeze_record']['sha256'] == sha(root / F.STATION_RECORD)
    assert rec['label'] == 'non-blind supplementary domain' and rec['record_id'] == 'wind_runs_freeze_record_v01'
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root)


def test_the_record_serves_the_scripts_that_read_it():
    """The keys and files the wind verifier, builder test and analysis expect from the freeze record."""
    import analyze_tpami_wind_v01 as AW
    import verify_tpami_wind_session_v01 as V
    required = AW.REQUIRED_FROZEN
    assert set(required) <= set(F.OTHERS) and set(V.BUNDLED_FROZEN) <= set(F.OTHERS)
    assert AW.SOURCES[0] == F.RUNNER and AW.VERIFIER in F.OTHERS and Path(AW.__file__).name == Path(F.ANALYSIS).name
    assert F.RECORD == 'protocol/wind_runs_freeze_record_v01.json' and F.LABEL == AW.LABEL and F.SF.RECORD in F.OTHERS
    design = json.loads((ROOT / F.DESIGN).read_text())
    if design['status'] == 'draft_not_frozen':
        rule = design['input_pins']['rule']
        assert all(k in rule for k in ('"manifest_sha256"', '"world_metadata_sha256"', '"acquisition_sha256"', 'daily.npz', 'passed_pairs.json'))
        assert 'after the run design of the station domains is frozen' in design['order'][0]


def test_freeze_refuses_what_it_must(tmp_path):
    if not draft_state():
        assert_frozen_state()
        return
    cases = []
    cases.append((project(tmp_path / 'a', station=False), 'station domains is not frozen yet'))
    cases.append((project(tmp_path / 'b', mode='rehearsal'), 'not formal'))
    root = project(tmp_path / 'c')
    design = json.loads((root / F.DESIGN).read_text())
    target = root / design['domains']['wind']['worlds'] / 'world_05/evaluation.npz'
    target.write_bytes(target.read_bytes() + b'\0')
    cases.append((root, 'differs from its manifest'))
    root = project(tmp_path / 'd')
    (root / design['domains']['wind']['acquisition'] / 'passed_pairs.json').write_text('[]')
    cases.append((root, 'not the file the worlds were built from'))
    root = project(tmp_path / 'e')
    (root / design['domains']['wind']['acquisition'] / 'daily.npz').unlink()
    cases.append((root, 'No daily.npz in the wind acquisition'))
    root = project(tmp_path / 'f')
    (root / 'evidence/gradpred_domain_v01/wind').mkdir(parents=True)
    cases.append((root, 'precedes every wind prediction'))
    root = project(tmp_path / 'g')
    (root / F.STATION_PLAN).write_text((root / F.STATION_PLAN).read_text() + ' ')
    cases.append((root, 'differs from the station freeze record'))
    root = project(tmp_path / 'h')
    wdir = root / design['domains']['wind']['worlds']
    man = json.loads((wdir / 'manifest.json').read_text())
    man['design_sha256'] = '0' * 64
    (wdir / 'manifest.json').write_text(json.dumps(man))
    cases.append((root, 'built from another design'))
    root = project(tmp_path / 'i')
    shutil.rmtree(root / F.SF.WIKI_EVIDENCE / 'tirex')
    cases.append((root, 'Wikipedia evidence of tirex missing'))
    root = project(tmp_path / 'j')
    d = json.loads((root / F.DESIGN).read_text())
    d['status'] = 'frozen_before_wind_runs'
    (root / F.DESIGN).write_text(json.dumps(d))
    cases.append((root, 'not a draft'))
    for root, message in cases:
        before = {p: sha(root / p) for p in (F.DESIGN, F.PLAN, F.RUNNER, F.ANALYSIS)}
        with pytest.raises(RuntimeError, match=message):
            F.freeze(root, now=NOW)
        assert not (root / F.RECORD).exists() and {p: sha(root / p) for p in before} == before, message


def test_the_frozen_project_runs_its_own_checks(tmp_path):
    """After a freeze in the temporary project, its runner and analysis script pin the design and the plan, and the frozen
    runner lists the jobs of a session from the pinned worlds outside the test mode."""
    if not draft_state():
        assert_frozen_state()
        return
    import os, subprocess
    import analyze_tpami_wind_v01 as AW
    root = project(tmp_path)
    rec = F.freeze(root, now=NOW)
    env = {k: v for k, v in os.environ.items() if k != 'TPAMI_PILOT_TEST'}
    p = subprocess.run([sys.executable, str(root / F.RUNNER), '--session', 'tirex_wind_a', '--list'], capture_output=True, text=True, env=env, cwd=str(root))
    assert p.returncode == 0, p.stderr[-1500:]
    jobs = json.loads(p.stdout)
    assert len(jobs) == 74 and jobs[0]['id'] == 'gate_tirex' and jobs[-1]['repeat_of'] == 'train_tirex_wind_world_01_C'
    p = subprocess.run([sys.executable, '-c', 'import analyze_tpami_wind_v01 as AW; AW.verify_frozen(); print("verified", len(AW.REQUIRED_FROZEN))'],
                       capture_output=True, text=True, env=env, cwd=str(root / 'scripts'))          # every module the analysis loads is among the frozen files
    assert p.returncode == 0 and p.stdout.startswith('verified'), p.stderr[-1500:]
    assert all(rel in rec['files'] for rel in AW.REQUIRED_FROZEN)
    target = root / json.loads((root / F.DESIGN).read_text())['domains']['wind']['worlds'] / 'manifest.json'
    target.write_text(target.read_text() + ' ')
    p = subprocess.run([sys.executable, str(root / F.RUNNER), '--session', 'tirex_wind_a', '--list'], capture_output=True, text=True, env=env, cwd=str(root))
    assert p.returncode != 0 and 'Worlds manifest changed' in p.stderr
    assert rec['runner_sha256'] == sha(root / F.RUNNER)
