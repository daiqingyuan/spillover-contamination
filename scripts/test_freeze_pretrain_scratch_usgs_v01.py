"""Tests of the freeze step of the control pretrained from scratch in the streamflow domain (E8), on a copy of the files in a
temporary folder brought back to the draft state; the project is not changed."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze_pretrain_scratch_usgs_v01 as F

ROOT = F.ROOT
PINNED = re.compile(r"DESIGN_SHA = '[0-9a-f]{64}'   # frozen design \([^)]*\)\n")


@pytest.fixture()
def tree(tmp_path):
    """A copy of what the freeze reads, as a draft: the design without status and time of a freeze, the runner without its pin."""
    d = json.loads((ROOT / F.DESIGN).read_text(encoding='utf-8'))
    base = tuple(d['relation']['called_files'])
    for rel in (F.DESIGN, F.RUNNER, F.TEXT, d['corpus']['plan']) + F.SCRIPTS + F.TESTS + base + tuple(p for p in F.NOT_EVIDENCE if (ROOT / p).is_file()):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    shutil.copytree(ROOT / d['worlds']['pack'], tmp_path / d['worlds']['pack'])
    d.pop('frozen_utc', None)
    d['status'] = 'draft'
    (tmp_path / F.DESIGN).write_text(F.dump(d), encoding='utf-8')
    runner = tmp_path / F.RUNNER
    runner.write_text(PINNED.sub(F.RUNNER_LINE, runner.read_text(encoding='utf-8')), encoding='utf-8')
    return dict(root=tmp_path, base=base, design=d)


def freeze(t, **kw):
    return F.freeze(root=t['root'], now='2027-01-01T00:00:00+00:00', base=t['base'], checks=False, **kw)


def test_freeze_pins_the_design_in_the_runner_and_writes_the_record(tree):
    t = tree
    rec = freeze(t)
    d = json.loads((t['root'] / F.DESIGN).read_text())
    assert d['status'] == F.STATUS and d['frozen_utc'] == '2027-01-01T00:00:00+00:00' and {k: v for k, v in d.items() if k not in ('status', 'frozen_utc')} == {
        k: v for k, v in t['design'].items() if k != 'status'}
    runner = (t['root'] / F.RUNNER).read_text()
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in runner and F.RUNNER_LINE not in runner and F.sha(t['root'] / F.DESIGN) == rec['design']['sha256']
    assert F.sha(t['root'] / F.RUNNER) == rec['runner']['sha256'] and rec['design_text'] == dict(path=F.TEXT, sha256=F.sha(ROOT / F.TEXT))
    assert sorted(rec['scripts']) == sorted(F.SCRIPTS) and sorted(rec['tests']) == sorted(F.TESTS) and sorted(rec['base_files']) == sorted(t['base'])
    assert rec['world_pack']['worlds_sha256'] == d['worlds']['pack_sha256'] and rec['corpus']['digest'] == d['corpus']['digest'] and rec['registered_control']['registration'].endswith('2eqj4')
    assert rec['state_at_freeze']['formal_sessions'].startswith('none') and rec['state_at_freeze']['gpu_training'].startswith('none')
    assert json.loads((t['root'] / F.RECORD).read_text()) == rec
    with pytest.raises(RuntimeError, match='Already frozen'):
        freeze(t)


@pytest.mark.parametrize('later', F.LATER)
def test_nothing_of_the_formal_stages_may_exist(tree, later):
    path = tree['root'] / later
    if later.endswith('.json'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    else:
        path.mkdir(parents=True)
    with pytest.raises(RuntimeError, match='precedes the stage records'):
        freeze(tree)


def test_changed_inputs_are_refused(tree):
    t, root = tree, tree['root']
    design = root / F.DESIGN
    saved = design.read_text()
    design.write_text(saved.replace('"status": "draft"', '"status": "frozen_before_any_formal_session"'))
    with pytest.raises(RuntimeError, match='Not a draft'):
        freeze(t)
    design.write_text(json.dumps(json.loads(saved)))                                   # another layout
    with pytest.raises(RuntimeError, match='Not a draft'):
        freeze(t)
    design.write_text(saved)
    plan = root / t['design']['corpus']['plan']
    plan_saved = plan.read_bytes()
    plan.write_bytes(plan_saved + b' ')
    with pytest.raises(RuntimeError, match='corpus plan'):
        freeze(t)
    plan.write_bytes(plan_saved)
    manifest = root / t['design']['worlds']['pack'] / 'manifest.json'
    manifest_saved = manifest.read_bytes()
    manifest.write_bytes(manifest_saved + b'\n')
    with pytest.raises(RuntimeError, match='world pack'):
        freeze(t)
    manifest.write_bytes(manifest_saved)
    called = root / t['base'][0]
    called_saved = called.read_bytes()
    called.write_bytes(called_saved + b'\n')
    with pytest.raises(RuntimeError, match='registered control'):
        freeze(t)
    called.write_bytes(called_saved)
    (root / F.TESTS[0]).rename(root / 'moved.py')
    with pytest.raises(RuntimeError, match='Missing files'):
        freeze(t)
    (root / 'moved.py').rename(root / F.TESTS[0])
    runner = root / F.RUNNER
    runner.write_text(runner.read_text().replace(F.RUNNER_LINE, 'DESIGN_SHA = None\n'))
    with pytest.raises(RuntimeError, match='No line to pin'):
        freeze(t)


def test_base_files_are_the_imported_project_files():
    base = F.imported_files()
    d = json.loads((ROOT / F.DESIGN).read_text(encoding='utf-8'))
    assert set(d['relation']['called_files']) <= set(base) and not set(base) & set(F.SCRIPTS + F.TESTS + (F.RUNNER,))
    assert {'scripts/prepare_station_same_date_v01.py', 'scripts/prepare_station_worlds_v01.py', 'scripts/analyze_tpami_domain_v01.py', 'scripts/build_pretrain_scratch_colab_v01.py',
            'scripts/build_tpami_lr_pilot_colab_v01.py', 'scripts/tpami_domain_common_v01.py'} <= set(base)
    assert all((ROOT / p).is_file() for p in base)


def test_the_project_equals_its_freeze_record_once_frozen():
    record = ROOT / F.RECORD
    if not record.exists():
        pytest.skip('the study is not frozen yet')
    rec = json.loads(record.read_text())
    assert F.sha(ROOT / F.DESIGN) == rec['design']['sha256'] and F.sha(ROOT / F.RUNNER) == rec['runner']['sha256'] and F.sha(ROOT / F.TEXT) == rec['design_text']['sha256']
    for group in ('scripts', 'tests', 'base_files'):
        assert all(F.sha(ROOT / p) == h for p, h in rec[group].items()), group
    assert sorted(rec['base_files']) == sorted(F.imported_files())
    pack = ROOT / rec['world_pack']['path']
    assert F.sha(pack / 'worlds_v01.npz') == rec['world_pack']['worlds_sha256'] and F.sha(pack / 'manifest.json') == rec['world_pack']['manifest_sha256']
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in (ROOT / F.RUNNER).read_text()
