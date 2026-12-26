"""The USGS path of the second attempt from the start record to the admission, in a temporary project root that reads the
formal USGS acquisition of the first attempt (read-only) and holds its own records: start record, formal world build,
A report, admission checks and what makes them refuse. The freeze and registration records of the temporary root are
written by the test; they are not the records of the project."""
import json, os, shutil, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA
import second_attempt_start_v01 as START
import second_attempt_admit_v01 as ADMIT
import prepare_station_worlds_v02 as V
import report_a_removed_v02 as RA

ACQ = ROOT / 'data/domains_v01/usgs/acquisition'
pytestmark = pytest.mark.skipif(not (ACQ / 'acquisition_report.json').is_file(), reason='needs the formal USGS acquisition of the first attempt')
T0 = datetime(2026, 11, 21, 0, 0, tzinfo=timezone.utc)


def make_root(tmp, pinned):
    root = tmp / 'root'
    (root / 'protocol').mkdir(parents=True)
    for p in (ROOT / 'protocol').iterdir():
        if p.is_file() and not p.name.startswith('station_second_attempt_'):
            os.symlink(p, root / 'protocol' / p.name)
    os.symlink(ROOT / 'scripts', root / 'scripts')
    (root / 'data/domains_v01/usgs').mkdir(parents=True)
    os.symlink(ACQ, root / 'data/domains_v01/usgs/acquisition')
    rules = json.loads((ROOT / SA.RULES).read_text())
    rules['status'] = 'frozen_for_this_test'
    (root / SA.RULES).write_text(json.dumps(rules, indent=1) + '\n')
    freeze = dict(record_id='test', created_utc=T0.isoformat(), files={p: SA.file_sha(root / p) for p in pinned})
    (root / SA.FREEZE_RECORD).write_text(json.dumps(freeze) + '\n')
    files = {SA.RULES: freeze['files'][SA.RULES], SA.FREEZE_RECORD: SA.file_sha(root / SA.FREEZE_RECORD)}
    reg = dict(url='https://osf.io/abcde', registered_utc=(T0 + timedelta(hours=1)).isoformat(), effective_utc=(T0 + timedelta(hours=2)).isoformat(),
               files=files, remote_check=dict(verified_utc=(T0 + timedelta(hours=3)).isoformat(), files=files))
    (root / SA.REGISTRATION).write_text(json.dumps(reg) + '\n')
    return root


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    pinned = tuple(p for p in SA.PINNED if (ROOT / p).is_file())          # the GHCN acquisition script is written later
    mp.setattr(SA, 'PINNED', pinned)
    root = make_root(tmp_path_factory.mktemp('second_attempt'), pinned)
    with pytest.raises(RuntimeError, match='has not started'):
        V.formal('usgs', root)
    start = START.start_record(root, now=T0 + timedelta(hours=4))
    assert START.start_record(root) == start and start['gate_record']['case'] == 'C'
    man, rec = V.formal('usgs', root)
    report = RA.formal('usgs', root)
    yield root, man, rec, report
    mp.undo()


def test_formal_build_keeps_fifteen_worlds_and_records_its_environment(built):
    root, man, rec, report = built
    assert man['worlds'] == 15 and man['worlds_constructed'] == 16 and man['world_keys'] == [f'world_{i:02d}' for i in range(1, 17) if i != 6]
    (left,) = man['excluded_worlds']
    assert left['world_key'] == 'world_06' and list(left['policies']) == ['C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T'] and len(left['pairs']) == 32
    hit = left['policies']['C']['unexpected_post_hits'][0]
    assert hit['fragment_station'] == hit['target_station'] == 'USGS-02231600' and hit['fragment_dates'] == ['2025-04-11', '2025-04-26'] and hit['target_dates'] == ['2026-05-17', '2026-06-01']
    assert rec['environment']['numpy'] == '2.2.6' and rec['worlds']['left_out'] == ['world_06'] and rec['values'] == 'request cache of the first attempt'
    assert not (root / SA.SPEC['usgs']['worlds'] / 'world_06').exists()
    with pytest.raises(RuntimeError, match='exist'):                      # a second formal build is refused
        V.formal('usgs', root)


def test_a_report_takes_the_selected_units_from_the_remaining_worlds(built):
    root, man, rec, report = built
    assert report['counts']['selected_units'] == 15 * 64 and report['counts']['units_of_worlds_left_out'] == 64
    assert report['world_keys'] == man['world_keys'] and report['worlds_left_out'] == ['world_06'] and report['delayed_reporting_threshold'] == '2026-10-06'
    assert report['standardized_mean_difference_left_out_vs_selected'] is not None


def test_admission_passes_then_stands(built):
    root, man, rec, report = built
    found = ADMIT.check('usgs', root)
    assert found['world_keys'] == man['world_keys'] and found['request_records_checked'] == 501 and not (root / SA.ADMISSION.format(domain='usgs')).exists()
    assert SA.admitted(root) == ()
    with pytest.raises(RuntimeError, match='does not follow the start record'):       # an admission dated before the start record is refused
        ADMIT.admit('usgs', root, now=T0 + timedelta(hours=3))
    (root / SA.ADMISSION.format(domain='usgs')).unlink()
    out = ADMIT.admit('usgs', root, now=T0 + timedelta(hours=5))
    assert SA.admitted(root) == ('usgs',) and SA.admission('usgs', root)['worlds_left_out'] == ['world_06']
    assert SA.pinned_records(root, ('usgs',))[-1] == SA.ADMISSION.format(domain='usgs') and out['evidence'][SA.SPEC['usgs']['a_report']]
    with pytest.raises(RuntimeError, match='stands'):
        ADMIT.admit('usgs', root, now=T0 + timedelta(hours=6))
    with pytest.raises(RuntimeError, match='not admitted'):
        SA.admission('ghcn', root)


def test_what_makes_the_admission_refuse(built, tmp_path):
    root, man, rec, report = built
    spec = SA.SPEC['usgs']
    def refused(match):
        with pytest.raises(RuntimeError, match=match):
            ADMIT.check('usgs', root)
    f = root / spec['worlds'] / 'world_03' / 'assignments.npz'
    data = f.read_bytes(); f.write_bytes(data[:-1] + bytes([data[-1] ^ 1])); refused('World files differ'); f.write_bytes(data)
    extra = root / spec['worlds'] / 'world_06'; extra.mkdir(); refused('world folders differ'); extra.rmdir()
    a = root / spec['a_report']; a_text = a.read_text(); a.write_text(a_text.replace(report['worlds_manifest_sha256'], '0' * 64)); refused('A report does not belong'); a.write_text(a_text)
    later = root / 'evidence/gradpred_domain_v01/usgs'; later.mkdir(parents=True); refused('Outputs of later steps'); later.rmdir()
    b = root / spec['build_record']; b_text = b.read_text(); b.write_text(b_text.replace('"numpy": "2.2.6"', '"numpy": "2.3.0"')); refused('another numpy'); b.write_text(b_text)
    ADMIT.check('usgs', root)                                             # restored: the checks pass again
    a.write_text(a_text + ' ')                                            # after the admission a changed A report is seen by every later step
    with pytest.raises(RuntimeError, match='Evidence of the admission record changed'):
        SA.admission('usgs', root)
    a.write_text(a_text)
    s = root / SA.START_RECORD; s_text = s.read_text(); s.write_text(s_text.replace('"case": "C"', '"case": "A"'))
    with pytest.raises(RuntimeError, match='does not follow the start record'):
        SA.admission('usgs', root)
    s.write_text(s_text)
    assert SA.admitted(root) == ('usgs',)


def fresh_root(tmp_path, monkeypatch):
    pinned = tuple(p for p in SA.PINNED if (ROOT / p).is_file())
    monkeypatch.setattr(SA, 'PINNED', pinned)
    root = make_root(tmp_path, pinned)
    START.start_record(root, now=T0 + timedelta(hours=4))
    return root


def test_a_predefined_stop_is_recorded_once_and_any_other_failure_is_not(tmp_path, monkeypatch):
    root = fresh_root(tmp_path, monkeypatch)
    spec = SA.SPEC['usgs']

    def failing(message):
        def build(*args, **kwargs):
            raise RuntimeError(message)
        return build
    monkeypatch.setattr(V, 'build', failing('A planned exposure is not complete (world 3): the domain stops for investigation'))
    late = T0 + timedelta(hours=5)
    with pytest.raises(RuntimeError, match='planned exposure'):
        V.formal('usgs', root, now=late)
    assert not (root / spec['stop_record']).exists() and SA.stopped('usgs', root) is None and SA.decisions(root) == dict(usgs=None, ghcn=None)
    monkeypatch.setattr(V, 'build', failing(V.STOP_FILL))
    with pytest.raises(RuntimeError, match='can be filled'):
        V.formal('usgs', root, now=late)
    rec = SA.stopped('usgs', root)
    assert rec['stop_branch'] == 'construction' and rec['stop_rule'] == 'fewer_than_8_worlds' and rec['details'] is None
    assert rec['passed_pairs'] == len(json.loads((ACQ / 'passed_pairs.json').read_text())) and rec['environment']['numpy']
    assert SA.decisions(root) == dict(usgs='stopped', ghcn=None) and not (root / spec['worlds']).exists() and not (root / spec['build_record']).exists()
    for call in (lambda: V.formal('usgs', root), lambda: ADMIT.check('usgs', root), lambda: SA.admission('usgs', root)):
        with pytest.raises(RuntimeError, match='has stopped'):
            call()
    text = (root / spec['stop_record']).read_text()
    (root / spec['stop_record']).write_text(text.replace('"construction"', '"other"'))
    with pytest.raises(RuntimeError, match='no predefined stop'):
        SA.stopped('usgs', root)
    (root / spec['stop_record']).write_text(text)
    (root / spec['worlds']).mkdir(parents=True)
    with pytest.raises(RuntimeError, match='stop record and worlds'):
        SA.decisions(root)


def test_fewer_worlds_than_the_minimum_after_the_leak_check_is_a_recorded_stop(tmp_path, monkeypatch):
    root = fresh_root(tmp_path, monkeypatch)
    monkeypatch.setattr(V, 'MIN_WORLDS', 16)                             # the formal acquisition keeps 15 worlds
    with pytest.raises(RuntimeError, match='remain after the leak check'):
        V.formal('usgs', root, now=T0 + timedelta(hours=5))
    rec = SA.stopped('usgs', root)
    assert rec['stop_branch'] == 'leak_check' and rec['details']['worlds_constructed'] == 16
    assert rec['details']['world_keys'] == [f'world_{i:02d}' for i in range(1, 17) if i != 6]
    (left,) = rec['details']['excluded_worlds']
    assert left['world_key'] == 'world_06' and left['unexpected'] == 8 and not (root / SA.SPEC['usgs']['worlds']).exists()
