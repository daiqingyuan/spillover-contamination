"""Tests of scripts/freeze_tpami_domain_runs_v01.py in a temporary project with formal-marked copies of the GHCN
rehearsal worlds standing in for both domains, a stand-in candidates.json per domain and synthetic Wikipedia evidence per
family (no model). Run from the project root. The freeze needs the drafts, so its procedure is tested before the freeze;
after it, the same tests check that the project's freeze record matches the frozen files."""
import hashlib, json, shutil, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_tpami_domain_runs_v01 as F

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/ghcn_2020_worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists() or not (ROOT / 'protocol/ghcn_freeze_record_v01.json').exists(),
                                reason='GHCN rehearsal worlds or station freeze records not present')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def draft_state():
    """True before the freeze (no record, DESIGN_SHA and PLAN_SHA None, design and plan drafts), False after it; the files
    themselves are read, so the answer does not depend on module constants that other tests replace."""
    design, plan = (json.loads((ROOT / p).read_text()) for p in (F.DESIGN, F.PLAN))
    draft = (not (ROOT / F.RECORD).exists() and F.RUNNER_LINE in (ROOT / F.RUNNER).read_text()
             and (ROOT / F.ANALYSIS).read_text().count('\nPLAN_SHA = None ') == 1
             and design['status'] == plan['status'] == 'draft_not_frozen')
    assert draft or (ROOT / F.RECORD).exists(), 'neither a complete draft nor a freeze record'
    return draft


def assert_frozen_state():
    """After the freeze: every hash of the record equals the file it names, the design's input pins are the record's and
    match the formal worlds, candidates.json and metadata, and a second freeze is refused."""
    rec = json.loads((ROOT / F.RECORD).read_text())
    design, plan = (json.loads((ROOT / p).read_text()) for p in (F.DESIGN, F.PLAN))
    assert design['status'] == 'frozen_before_domain_runs' and plan['status'] == 'frozen_before_domain_predictions'
    assert rec['design']['sha256'] == sha(ROOT / F.DESIGN) and rec['plan_sha256'] == sha(ROOT / F.PLAN)
    assert rec['runner_sha256'] == sha(ROOT / F.RUNNER) and rec['analysis_script_sha256'] == sha(ROOT / F.ANALYSIS)
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in (ROOT / F.RUNNER).read_text()
    assert f"PLAN_SHA = '{rec['plan_sha256']}'" in (ROOT / F.ANALYSIS).read_text()
    assert set(rec['files']) == set(F.OTHERS) and all(sha(ROOT / p) == h for p, h in rec['files'].items())
    for domain in F.DOMAINS:
        pins = design['input_pins'][domain]
        assert pins == rec['input_pins'][domain]
        wdir = ROOT / design['domains'][domain]['worlds']
        assert pins['manifest_sha256'] == sha(wdir / 'manifest.json')
        assert pins['candidates_sha256'] == sha(ROOT / design['domains'][domain]['acquisition'] / 'candidates.json')
        assert len(pins['world_metadata_sha256']) == rec['worlds'][domain]
        assert all(sha(wdir / w / 'world_metadata.json') == h for w, h in pins['world_metadata_sha256'].items())
    assert set(rec['wikipedia_inputs']) == set(design['families'])
    assert all(sha(ROOT / f['path']) == f['sha256'] for v in rec['wikipedia_inputs'].values() for f in v.values())
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(ROOT)


def wiki_evidence(root, family, draws=None, **changes):
    """A stand-in Wikipedia result of the family: the freeze reads only status, family, the analysis script and plan
    SHA-256 (those of the Wikipedia freeze record) and the DRAWS.npz SHA-256; changes replace fields."""
    folder = root / F.WIKI_EVIDENCE / family
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'DRAWS.npz').write_bytes((draws or f'draws of {family}').encode())
    wiki = json.loads((ROOT / F.WIKI_RECORD).read_text())
    res = dict(status=F.WIKI_STATUS, family=family, analysis_script_sha256=wiki['analysis_script_sha256'], plan_sha256=wiki['plan_sha256'],
               draws_file=dict(sha256=sha(folder / 'DRAWS.npz')))
    (folder / 'RESULT.json').write_text(json.dumps(dict(res, **changes)))


def project(tmp_path, mode='formal'):
    root = tmp_path / 'project'
    for rel in (F.DESIGN, F.PLAN, F.RUNNER) + F.OTHERS:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / rel).is_file():
            shutil.copyfile(ROOT / rel, dst)
        else:
            dst.write_text('# stand-in for a file written later\n')
    (root / F.ANALYSIS).write_text('"""stand-in"""\nPLAN_SHA = None   # filled at freezing\n')
    shutil.copyfile(ROOT / F.WIKI_RECORD, root / F.WIKI_RECORD)
    design = json.loads((root / F.DESIGN).read_text())
    for domain in F.DOMAINS:
        fr = json.loads((root / f'protocol/{domain}_freeze_record_v01.json').read_text())
        wdir = root / design['domains'][domain]['worlds']
        shutil.copytree(REHEARSAL, wdir)
        man = json.loads((wdir / 'manifest.json').read_text())
        man.update(domain=domain, mode=mode, design_sha256=fr['design']['sha256'])
        (wdir / 'manifest.json').write_text(json.dumps(man))
        acq = root / design['domains'][domain]['acquisition']
        acq.mkdir(parents=True)
        (acq / 'candidates.json').write_text(json.dumps(dict(domain=domain, stations=[], pairs=[])))
    for family in design['families']:
        wiki_evidence(root, family)
    return root


def test_freeze_pins_worlds_and_files(tmp_path):
    if not draft_state():
        assert_frozen_state()
        return
    root = project(tmp_path)
    rec = F.freeze(root, now='2026-11-21T00:00:00+00:00')
    design = json.loads((root / F.DESIGN).read_text())
    assert design['status'] == 'frozen_before_domain_runs' and rec['design']['sha256'] == sha(root / F.DESIGN)
    for domain in F.DOMAINS:
        wdir = root / design['domains'][domain]['worlds']
        assert design['input_pins'][domain]['manifest_sha256'] == sha(wdir / 'manifest.json') == rec['input_pins'][domain]['manifest_sha256']
        assert design['input_pins'][domain]['world_metadata_sha256']['world_16'] == sha(wdir / 'world_16/world_metadata.json')
        cand = root / design['domains'][domain]['acquisition'] / 'candidates.json'                  # review F1
        assert design['input_pins'][domain]['candidates_sha256'] == sha(cand) == rec['input_pins'][domain]['candidates_sha256']
        assert rec['worlds'][domain] == 16
    assert set(rec['wikipedia_inputs']) == set(design['families']) == {'chronos2', 'timesfm25', 'moirai2', 'tirex'}   # review F5
    for family, files in rec['wikipedia_inputs'].items():
        assert files == {k: dict(path=f'evidence/tpami_main_wiki_v01/{family}/{n}', sha256=sha(root / 'evidence/tpami_main_wiki_v01' / family / n))
                         for k, n in (('result', 'RESULT.json'), ('draws', 'DRAWS.npz'))}
    runner = (root / F.RUNNER).read_text()
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in runner and rec['runner_sha256'] == sha(root / F.RUNNER)
    assert f"PLAN_SHA = '{rec['plan_sha256']}'" in (root / F.ANALYSIS).read_text() and rec['analysis_script_sha256'] == sha(root / F.ANALYSIS)
    assert json.loads((root / F.PLAN).read_text())['status'] == 'frozen_before_domain_predictions'
    assert set(rec['files']) == set(F.OTHERS)
    assert rec['files']['scripts/run_tpami_main_wiki_v01.py'] == sha(ROOT / 'scripts/run_tpami_main_wiki_v01.py')       # review F6
    assert rec['files']['scripts/run_tpami_main_wiki_v01.py'] == json.loads((ROOT / 'protocol/tpami_main_wiki_freeze_record_v01.json').read_text())['runner_sha256']
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root)


def test_freeze_refuses_rehearsal_or_changed_worlds(tmp_path):
    if not draft_state():
        assert_frozen_state()
        return
    root = project(tmp_path / 'a', mode='rehearsal')
    with pytest.raises(RuntimeError, match='not formal'):
        F.freeze(root)
    root = project(tmp_path / 'b')
    design = json.loads((root / F.DESIGN).read_text())
    target = root / design['domains']['ghcn']['worlds'] / 'world_05/evaluation.npz'
    target.write_bytes(target.read_bytes() + b'\0')
    with pytest.raises(RuntimeError, match='differs from its manifest'):
        F.freeze(root)
    assert not (root / F.RECORD).exists() and json.loads((root / F.DESIGN).read_text())['status'] == 'draft_not_frozen'


def test_freeze_needs_candidates_and_wikipedia_evidence(tmp_path):
    """Reviews F1 and F5: the freeze stops, writing nothing, when a domain's candidates.json or a family's Wikipedia
    RESULT.json or DRAWS.npz is missing, or when that result is not the family's result naming its DRAWS.npz."""
    if not draft_state():
        assert_frozen_state()
        return
    cases = []
    root = project(tmp_path / 'c')
    design = json.loads((root / F.DESIGN).read_text())
    (root / design['domains']['usgs']['acquisition'] / 'candidates.json').unlink()
    cases.append((root, 'No candidates.json in the usgs acquisition'))
    root = project(tmp_path / 'd')
    (root / F.WIKI_EVIDENCE / 'tirex' / 'DRAWS.npz').unlink()
    cases.append((root, r'Wikipedia evidence of tirex missing .*evidence/tpami_main_wiki_v01/tirex/DRAWS.npz'))
    root = project(tmp_path / 'e')
    shutil.rmtree(root / F.WIKI_EVIDENCE / 'chronos2')
    cases.append((root, 'Wikipedia evidence of chronos2 missing'))
    root = project(tmp_path / 'f')
    wiki_evidence(root, 'moirai2', draws='other draws')                       # the result names another DRAWS.npz
    (root / F.WIKI_EVIDENCE / 'moirai2' / 'DRAWS.npz').write_bytes(b'changed')
    cases.append((root, 'Wikipedia evidence of moirai2 is not a passed Wikipedia result'))
    root = project(tmp_path / 'g')
    shutil.copyfile(root / F.WIKI_EVIDENCE / 'tirex' / 'RESULT.json', root / F.WIKI_EVIDENCE / 'timesfm25' / 'RESULT.json')
    shutil.copyfile(root / F.WIKI_EVIDENCE / 'tirex' / 'DRAWS.npz', root / F.WIKI_EVIDENCE / 'timesfm25' / 'DRAWS.npz')
    cases.append((root, 'Wikipedia evidence of timesfm25 is not a passed Wikipedia result of that family'))
    for name, field in (('h', 'analysis_script_sha256'), ('i', 'plan_sha256')):   # review round 2, N2
        root = project(tmp_path / name)
        wiki_evidence(root, 'tirex', **{field: '0' * 64})                        # consistent, but another script or plan
        cases.append((root, 'Wikipedia evidence of tirex was not written by the frozen Wikipedia analysis and plan'))
    for root, message in cases:
        before = {p: sha(root / p) for p in (F.DESIGN, F.PLAN, F.RUNNER, F.ANALYSIS)}
        with pytest.raises(RuntimeError, match=message):
            F.freeze(root)
        assert not (root / F.RECORD).exists() and {p: sha(root / p) for p in before} == before


def test_input_pins_rule_matches_the_freeze_and_the_builder():
    """Reviews F1 and F7: the design's input_pins rule names the three pins the freeze writes and states that the world
    builder's manifest lists the world_metadata.json files (the separate metadata pins are redundant)."""
    design = json.loads((ROOT / F.DESIGN).read_text())
    rule = design['input_pins']['rule']
    assert all(k in rule for k in ('"manifest_sha256"', '"world_metadata_sha256"', '"candidates_sha256"'))
    assert 'acquisition/candidates.json' in rule and 'but not the metadata files' not in rule
    assert 'world_metadata.json files included' in rule and 'redundant' in rule
    man = json.loads((REHEARSAL / 'manifest.json').read_text())       # the builder's manifest lists every metadata file
    names = [f'world_{i:02d}' for i in range(1, man['worlds'] + 1)]
    assert all(man['files'][f'{w}/world_metadata.json'] == sha(REHEARSAL / w / 'world_metadata.json') for w in names)
    runner = (ROOT / F.RUNNER).read_text()                              # the runner's docstring says so too (round 2, N4)
    assert 'does not list metadata files' not in runner and "manifest lists world_metadata.json as well, so this pin is redundant" in runner
    assert 'Wikipedia RESULT.json and DRAWS.npz' in design['freeze'] and 'scripts/run_tpami_main_wiki_v01.py' in F.OTHERS
