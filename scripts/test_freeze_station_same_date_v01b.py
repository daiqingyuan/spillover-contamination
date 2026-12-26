"""The tests of scripts/test_freeze_station_same_date_v01.py for the project after its freezes. That file rehearses both freezes,
the bundle build, the OSF package and the registration record in a copy of the project, and it passed on the drafts before the
first freeze (2026-11-26). It is pinned by the first freeze record and is left as it is; in the frozen project its copy holds the
freeze records, so its first step stops at 'Already frozen'. Here the copy is prepared from the frozen project instead: the two
freeze records and the registration record are left out of the copy and the design, the input builder and the runner are put
back to their draft lines; the tests themselves are those of the pinned file, imported unchanged. Nothing of the project is
changed."""
from pathlib import Path
import json, os, shutil, sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_freeze_station_same_date_v01 as T
from test_freeze_station_same_date_v01 import (test_the_first_freeze_pins_design_inputs_and_runner, test_the_project_is_not_touched,          # noqa: F401
                                               test_the_frozen_runner_lists_its_jobs_outside_the_test_mode, test_the_formal_bundle_and_the_second_freeze,
                                               test_the_osf_package_holds_no_operating_note_and_passes_the_word_check,
                                               test_the_registration_record_and_the_frozen_state_of_the_analysis)

F1, F2, ROOT = T.F1, T.F2, T.ROOT
RECORDS = (F1.RECORD, F2.RECORD, 'protocol/station_same_date_registration_record_v01.json')


@pytest.fixture(scope='module')
def chain(tmp_path_factory):
    root = tmp_path_factory.mktemp('freeze_b') / 'project'
    for name in ('scripts', 'protocol', 'release'):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns('__pycache__', 'BUILD_REPORT*', 'public', 'upload', 'variants',
                                                                                 *(Path(r).name for r in RECORDS)))
    (root / 'data/domains_v02').mkdir(parents=True)
    (root / 'notebooks').mkdir()
    for p in (ROOT / 'data').iterdir():
        if p.name != 'domains_v02':
            os.symlink(p, root / 'data' / p.name)
    for p in (ROOT / 'data/domains_v02').iterdir():
        if p.is_dir() and p.name in F1.DOMAINS:
            (root / 'data/domains_v02' / p.name).mkdir()
            for q in p.iterdir():
                if q.name != 'same_date_v01':
                    os.symlink(q, root / 'data/domains_v02' / p.name / q.name)
        else:
            os.symlink(p, root / 'data/domains_v02' / p.name)
    (root / 'evidence/station_same_date_v01').mkdir(parents=True)
    os.symlink(ROOT / 'evidence/tpami_domain_v01', root / 'evidence/tpami_domain_v01')
    os.symlink(ROOT / 'evidence/station_same_date_v01/feasibility', root / 'evidence/station_same_date_v01/feasibility')
    before = {p: F1.sha(ROOT / p) for p in (F1.DESIGN, F1.BUILDER, F1.RUNNER)}
    draft = json.loads((root / F1.DESIGN).read_text())
    draft.update(status='draft_not_frozen', frozen_utc=None)
    (root / F1.DESIGN).write_text(F1.dump(draft))
    for rel, lines in ((F1.BUILDER, (F1.BUILDER_LINE,)), (F1.RUNNER, F1.RUNNER_LINES)):
        text = (root / rel).read_text().splitlines(keepends=True)
        for line in lines:
            hits = [i for i, x in enumerate(text) if x.startswith(line.split(' = ')[0] + ' = ')]
            assert len(hits) == 1
            text[hits[0]] = line
        (root / rel).write_text(''.join(text))
    rec1 = F1.freeze(root, now=T.T1, tests=False)
    bundle_out = T.run(root, 'scripts/build_station_same_date_colab_v01.py')
    rec2 = F2.freeze(root, now=T.T2, tests=False)
    osf_out = T.run(root, 'scripts/build_osf_addendum_station_same_date_v01.py')
    return dict(root=root, rec1=rec1, rec2=rec2, before=before, bundle=json.loads(bundle_out), osf=json.loads(osf_out))
