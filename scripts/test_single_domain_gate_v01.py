"""Tests of the single-domain amendment: scripts/station_domain_set_v01.py, scripts/formal_launch_v01.py and
scripts/single_domain_gate_v01.py, in temporary projects with synthetic acquisitions (no network, no model, no formal
data). The checks of the station freeze records (station_freeze_v01.check_record) and the world checks of the domain-run
freeze (freeze_tpami_domain_runs_v01.domain_pins) are replaced by stand-ins in the synthetic projects; the scripts that
use the domain set, and the gate followed by the real freeze, are tested in test_single_domain_paths_v01.py. The replay of
the frozen world builder runs on the 2020 rehearsal acquisitions (slow tests, marked by their names; skipped without
those data). Run from the project root."""
import hashlib, io, json, shutil, sys, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM
import formal_launch_v01 as FL
import single_domain_gate_v01 as G

REHEARSAL = ROOT / 'data/domains_rehearsal_v01'
BASE = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)
T = lambda hours: BASE + timedelta(hours=hours)
iso = lambda hours: T(hours).isoformat()
SNAPSHOT_UTC = '2026-11-07T10:00:00+00:00'      # the pinned snapshot keeps its own (earlier) time


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def body_record(raw, url, content, hours):
    name = hashlib.sha256(url.encode()).hexdigest()[:24] + '.bin'
    (raw / name).write_bytes(content)
    return dict(url=url, file=name, utc=iso(hours), bytes=len(content), sha256=hashlib.sha256(content).hexdigest(), rate_limit_wait_seconds=0)


def amend(root, register=(1, 2, 3)):
    """The amendment frozen at hour 0 in root (gate script, launch script and domain-set module copied from the project);
    unless register is None, registered (submitted, effective, remotely checked at the given hours)."""
    for rel in (AM.GATE_SCRIPT, AM.LAUNCH_SCRIPT, AM.MODULE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    write_json(root / AM.AMENDMENT, dict(amendment_id='single_domain_amendment_v01', text='stand-in'))
    pins = {p: AM.file_sha(root / p) for p in (AM.AMENDMENT, AM.GATE_SCRIPT, AM.LAUNCH_SCRIPT, AM.MODULE)}
    write_json(root / AM.AMENDMENT_RECORD, dict(record_id='single_domain_amendment_freeze_record_v01', created_utc=iso(0), files=pins))
    if register:
        register_amendment(root, *register)


def register_amendment(root, submitted, effective, verified, files=None, remote=None):
    files = files or {AM.AMENDMENT: AM.file_sha(root / AM.AMENDMENT), AM.AMENDMENT_RECORD: AM.file_sha(root / AM.AMENDMENT_RECORD)}
    write_json(root / AM.REGISTRATION, dict(url='https://osf.io/abcde', registered_utc=iso(submitted), effective_utc=iso(effective),
                                            files=files, remote_check=dict(verified_utc=iso(verified), files=dict(remote or files))))


def launch(root, hours=4, domains=AM.DOMAINS):
    for k, d in enumerate(domains):
        FL.launch(d, ['--mode', 'formal', '--out', f'data/domains_v01/{d}/acquisition'], root, execv=lambda *a: None, now=T(hours + 0.01 * k))


def seed_snapshot(root, d):
    """The pinned snapshot: one response copied into the formal cache with its own (earlier) time, named in the domain's
    station freeze record (a stand-in record, or the snapshot field of a copied record replaced)."""
    raw = root / f'data/domains_v01/{d}/acquisition/raw'
    raw.mkdir(parents=True, exist_ok=True)
    snap = body_record(raw, f'https://example.org/{d}/snapshot', f'snapshot of {d}'.encode(), 0)
    path = root / f'protocol/{d}_freeze_record_v01.json'
    fr = json.loads(path.read_text()) if path.is_file() else {}
    fr['snapshot'] = {snap['url']: dict(file=snap['file'], sha256=snap['sha256'], bytes=snap['bytes'], utc=SNAPSHOT_UTC)}
    write_json(path, fr)
    with open(raw / 'requests.jsonl', 'a') as f:
        f.write(json.dumps(dict(snap, utc=SNAPSHOT_UTC, from_snapshot=True)) + '\n')


def write_acquisition(root, d, candidates=600, passed=512, fetch_errors=0, exhausted=None, requests=(5, 6), failures=(), station_failures=(),
                      formal_start=4.5, report=True):
    """A synthetic formal acquisition of domain d (after seed_snapshot): candidates, screening log, passed pairs, report,
    request records with cached bodies at the given hours, failure records, reserve-station failures and, for GHCN, the
    formal start."""
    acq = root / f'data/domains_v01/{d}/acquisition'
    raw = acq / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    pairs = [dict(order=i, pair=[f'{d}{2 * i}', f'{d}{2 * i + 1}'], distance_km=10.0, tier=1) for i in range(candidates)]
    log, kept = [], []
    for i, p in enumerate(pairs):
        if i < fetch_errors:
            log.append(dict(pair=p['pair'], passed=False, fetch_error='HTTP 503 after retries', order=i))
        elif len(kept) < passed:
            log.append(dict(pair=p['pair'], passed=True, order=i))
            kept.append(dict(order=i, pair=p['pair'], distance_km=10.0, tier=1, series={}))
        else:
            log.append(dict(pair=p['pair'], passed=False, order=i))
    write_json(acq / 'candidates.json', dict(stations=[], pairs=pairs))
    write_json(acq / 'screening_log.json', log)
    write_json(acq / 'passed_pairs.json', kept)
    if report:
        write_json(acq / 'acquisition_report.json', dict(mode='formal', started_utc=iso(requests[0]), finished_utc=iso(requests[-1]),
                                                          candidate_pairs=candidates, screened=len(log), passed=len(kept),
                                                          exhausted=len(kept) < 512 if exhausted is None else exhausted))
    with open(raw / 'requests.jsonl', 'a') as f:
        for k, h in enumerate(requests):
            f.write(json.dumps(body_record(raw, f'https://example.org/{d}/values/{k}', f'values {d} {k}'.encode(), h)) + '\n')
    if failures:
        (raw / 'failures.jsonl').write_text(''.join(json.dumps(dict(url=f'https://example.org/{d}/failed/{k}', utc=iso(h), error=e)) + '\n'
                                                    for k, (h, e) in enumerate(failures)))
    if station_failures:
        write_json(raw / 'station_failures.json', sorted(station_failures))
    if d == 'ghcn' and formal_start is not None:
        write_json(raw / 'formal_start.json', dict(start_utc=iso(formal_start), download_day_perth='2026-11-20'))
    return acq


def write_a_report(root, d, W=16):
    write_json(root / AM.A_REPORT.format(domain=d), dict(domain=d, mode='formal', worlds_for_selected=W))


class Project:
    """A temporary project: the amendment frozen at hour 0; optionally registered (submitted, effective, remotely checked)
    and launched; per domain the pinned snapshot, a synthetic formal acquisition and, for built domains, worlds and an A
    report."""

    def __init__(self, tmp_path, register=(1, 2, 3)):
        self.root = root = tmp_path / 'project'
        (root / G.RUNS_DESIGN).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / G.RUNS_DESIGN, root / G.RUNS_DESIGN)
        amend(root, register)
        for d in AM.DOMAINS:
            seed_snapshot(root, d)
        self.worlds = {}

    def register(self, submitted, effective, verified, files=None, remote=None):
        register_amendment(self.root, submitted, effective, verified, files, remote)

    def launch(self, hours=4, domains=AM.DOMAINS):
        launch(self.root, hours, domains)

    def acquisition(self, d, **kw):
        return write_acquisition(self.root, d, **kw)

    def built(self, d, W=16, a_report=True):
        wdir = self.root / f'data/domains_v01/{d}/worlds'
        write_json(wdir / 'manifest.json', dict(domain=d, mode='formal', status='built', worlds=W))
        if a_report:
            write_a_report(self.root, d, W)
        self.worlds[d] = W

    def pins(self, root, design, d):
        man = root / design['domains'][d]['worlds'] / 'manifest.json'
        return dict(manifest_sha256=AM.file_sha(man), world_metadata_sha256={}, candidates_sha256='0' * 64), json.loads(man.read_text())['worlds']

    def assess(self, replays=None, check_record=None):
        replays = replays or {}
        return G.assess(self.root, check_record=check_record or (lambda d, r: None), domain_pins=self.pins,
                        replay_fn=lambda root, d: replays[d])


def stopped(message=G.W_STOP, outcome='stopped', new=()):
    return dict(outcome=outcome, message=message, error_type='RuntimeError', history=[], new_station_failures=list(new),
                seconds=0.0, served_from_cache=0, recorded_failures_met=0)


def single(tmp_path, q='usgs', W=16, **acq):
    """A case-B project: q built, the other domain stopped with too few passed pairs (200 of 300, records complete)."""
    s = next(d for d in AM.DOMAINS if d != q)
    pr = Project(tmp_path)
    pr.launch()
    pr.acquisition(q)
    pr.built(q, W=W)
    pr.acquisition(s, **dict(dict(candidates=300, passed=200), **acq))
    return pr, s


def both_built(tmp_path):
    pr = Project(tmp_path)
    pr.launch()
    for d in AM.DOMAINS:
        pr.acquisition(d)
        pr.built(d)
    return pr


def raw(pr, d):
    return pr.root / f'data/domains_v01/{d}/acquisition/raw'


# --- the domain set -------------------------------------------------------------------------------------------------

def test_not_in_force_keeps_both_domains(tmp_path):
    pr = Project(tmp_path)                                          # registered, not launched: no launch record
    assert not AM.in_force(pr.root)
    assert AM.continuing_domains(pr.root) == ('usgs', 'ghcn') and AM.section(pr.root) is None and AM.pinned(pr.root) == []
    assert AM.among(('ghcn',), pr.root) == ('ghcn',)
    write_json(pr.root / AM.GATE_RECORD, dict(record_id=AM.GATE_ID, case='B'))     # a gate record cannot open a path here
    with pytest.raises(RuntimeError, match='not in force'):
        AM.continuing_domains(pr.root)


@pytest.mark.parametrize('change, message', [
    ('no_record', 'not frozen'), ('pin', 'Files differ from the amendment freeze record'), ('no_registration', 'not registered'),
    ('url', 'URL of the OSF registration'), ('remote', 'remote check'), ('effective_first', 'Order required'),
    ('before_freeze', 'Order required'), ('verified_first', 'Order required')])
def test_amendment_state_refuses(tmp_path, change, message):
    pr = Project(tmp_path)
    root = pr.root
    if change == 'no_record':
        (root / AM.AMENDMENT_RECORD).unlink()
    elif change == 'pin':
        (root / AM.AMENDMENT).write_text('{"changed": true}')
    elif change == 'no_registration':
        (root / AM.REGISTRATION).unlink()
    elif change == 'url':
        reg = json.loads((root / AM.REGISTRATION).read_text())
        write_json(root / AM.REGISTRATION, dict(reg, url='https://example.org/abcde'))
    elif change == 'remote':
        pr.register(1, 2, 3, remote={AM.AMENDMENT: '0' * 64})
    elif change == 'effective_first':
        pr.register(2, 1, 3)
    elif change == 'before_freeze':
        pr.register(-1, 2, 3)
    elif change == 'verified_first':
        pr.register(1, 3, 2)
    with pytest.raises(RuntimeError, match=message):
        AM.amendment_state(root)


def test_in_force_checks_the_registration_it_names(tmp_path):
    pr = Project(tmp_path)
    pr.launch()
    assert AM.in_force(pr.root)
    reg = json.loads((pr.root / AM.REGISTRATION).read_text())
    write_json(pr.root / AM.REGISTRATION, dict(reg, note='changed after the launch'))
    with pytest.raises(RuntimeError, match='does not name the registration record'):
        AM.in_force(pr.root)                                        # in force, and failing: no fallback to either flow


def test_in_force_without_a_gate_decision_refuses(tmp_path):
    pr, s = single(tmp_path)
    for ask in (AM.continuing_domains, AM.section, AM.pinned, lambda r: AM.among(AM.DOMAINS, r)):
        with pytest.raises(RuntimeError, match='the gate has not decided'):
            ask(pr.root)


# --- the launch record ------------------------------------------------------------------------------------------------

def test_launch_record_is_written_once_and_names_the_registration(tmp_path):
    pr = Project(tmp_path)
    calls = []
    FL.launch('ghcn', ['--mode', 'formal', '--out', 'x'], pr.root, execv=lambda *a: calls.append(a), now=T(4))
    first = (pr.root / AM.LAUNCH_RECORD).read_bytes()
    FL.launch('usgs', ['--mode', 'formal', '--out', 'y'], pr.root, execv=lambda *a: calls.append(a), now=T(5))   # a restart
    FL.launch('ghcn', ['--mode', 'formal', '--out', 'x'], pr.root, execv=lambda *a: calls.append(a), now=T(6))
    assert (pr.root / AM.LAUNCH_RECORD).read_bytes() == first                                # never reset
    rec = json.loads(first)
    assert rec['created_utc'] == iso(4) and rec['registration']['sha256'] == AM.file_sha(pr.root / AM.REGISTRATION)
    log = [json.loads(l) for l in (pr.root / AM.LAUNCH_LOG).read_text().splitlines()]
    assert [r['domain'] for r in log] == ['ghcn', 'usgs', 'ghcn'] and all(r['launch_record_sha256'] == AM.file_sha(pr.root / AM.LAUNCH_RECORD) for r in log)
    assert calls[1][1][1:] == [str(pr.root / 'scripts/acquire_usgs_v01.py'), '--mode', 'formal', '--out', 'y']
    assert AM.launch_state(pr.root)['created_utc'] == iso(4)


def test_launch_refuses_other_modes_and_a_failing_registration(tmp_path):
    pr = Project(tmp_path)
    with pytest.raises(RuntimeError, match='Only formal'):
        FL.launch('usgs', ['--mode', 'rehearsal', '--out', 'x'], pr.root, execv=lambda *a: None)
    with pytest.raises(RuntimeError, match='Unknown station domain'):
        FL.launch('wind', ['--mode', 'formal'], pr.root, execv=lambda *a: None)
    pr.register(1, 2, 3, remote={AM.AMENDMENT: '0' * 64})
    with pytest.raises(RuntimeError, match='remote check'):
        FL.launch('usgs', ['--mode', 'formal', '--out', 'x'], pr.root, execv=lambda *a: None)
    assert not (pr.root / AM.LAUNCH_RECORD).exists() and not (pr.root / AM.LAUNCH_LOG).exists()


def test_launch_without_registration_leaves_the_amendment_out_of_force(tmp_path):
    pr = Project(tmp_path, register=None)
    pr.launch()                                          # launched before any registration: the record says null
    assert json.loads((pr.root / AM.LAUNCH_RECORD).read_text())['registration'] is None
    pr.register(5, 6, 7)                                 # registered afterwards: not taken back
    pr.acquisition('usgs', requests=(8, 9))
    pr.built('usgs')
    pr.acquisition('ghcn', candidates=300, passed=200, requests=(8, 9), formal_start=7.5)
    res = pr.assess(dict(ghcn=stopped()))
    assert res['case'] == 'not_in_force' and not AM.in_force(pr.root)
    with pytest.raises(RuntimeError, match='No gate record in case not_in_force'):
        G.write_record(res, pr.root)
    assert AM.continuing_domains(pr.root) == AM.DOMAINS and not (pr.root / AM.GATE_RECORD).exists()


# --- B0 ---------------------------------------------------------------------------------------------------------------

def test_old_snapshot_records_do_not_close_the_path(tmp_path):
    """The snapshot records carry their own time (2026-11-07, before the registration); they are not formal requests."""
    pr, s = single(tmp_path)
    assert all(json.loads(l)['utc'] == SNAPSHOT_UTC for l in (raw(pr, 'usgs') / 'requests.jsonl').read_text().splitlines()[:1])
    res = pr.assess({s: stopped()})
    assert res['case'] == 'B', res['reasons']


def test_registration_while_a_request_was_in_flight_is_refused(tmp_path):
    """Launch (and so the first request) before the registration, the response recorded after it: the launch record
    names no registration, so the amendment is not in force."""
    pr = Project(tmp_path, register=None)
    pr.launch(hours=1)                                   # 01:00 launch; a request is sent
    pr.register(2, 2.5, 3)                               # registered and checked while it is in flight
    pr.acquisition('usgs', requests=(4, 5))              # its record (completion) only after the registration
    pr.built('usgs')
    pr.acquisition('ghcn', candidates=300, passed=200, requests=(4, 5), formal_start=1.5)
    assert pr.assess(dict(ghcn=stopped()))['case'] == 'not_in_force'


@pytest.mark.parametrize('where', ['request', 'failure', 'formal_start', 'not_launched', 'log_first'])
def test_b0_refuses_requests_not_after_the_launch(tmp_path, where):
    pr = Project(tmp_path)
    if where == 'not_launched':
        pr.launch(domains=('usgs',))                       # ghcn was started outside the launch script
    elif where == 'log_first':
        pr.launch(hours=4)
        with open(pr.root / AM.LAUNCH_LOG, 'a') as f:
            f.write(json.dumps(dict(utc=iso(3.5), domain='ghcn', args=[], launch_record_sha256=AM.file_sha(pr.root / AM.LAUNCH_RECORD))) + '\n')
    else:
        pr.launch(hours=4)
    pr.acquisition('usgs', requests=(3.9, 5) if where == 'request' else (5, 6),
                   failures=((3.9, 'HTTP 503 after retries'),) if where == 'failure' else ())
    pr.built('usgs')
    pr.acquisition('ghcn', candidates=300, passed=200, formal_start=3.9 if where == 'formal_start' else 4.5)
    res = pr.assess(dict(ghcn=stopped()))
    assert res['case'] == 'not_applicable' and res['reasons'] and all(r.startswith('B0 order: ') for r in res['reasons']), res


# --- precedence: unreadable records and integrity problems before the order of the launch -------------------------------

def untimed_error_record(pr, d):
    with open(raw(pr, d) / 'errors.jsonl', 'a') as f:
        f.write(json.dumps(dict(url='https://example.org/x', error='HTTP 503', attempt=1)) + '\n')


def test_both_built_one_a_report_missing_and_an_untimed_record_is_case_c(tmp_path):
    """The combination of the review: two worlds manifests, the GHCN A report missing and a request-log record without a UTC
    time. Each alone stops the run; together they stop it too, and not the order check first."""
    pr = both_built(tmp_path)
    (pr.root / AM.A_REPORT.format(domain='ghcn')).unlink()
    untimed_error_record(pr, 'usgs')
    res = pr.assess({})
    assert res['case'] == 'C' and res['b0']['records'] and not res['b0']['order']
    assert any(r.startswith('B0 records: usgs: ') for r in res['reasons']) and 'ghcn: no A report: ' + AM.A_REPORT.format(domain='ghcn') in res['reasons']


def test_an_untimed_record_alone_stops_even_with_both_domains_built(tmp_path):
    pr = both_built(tmp_path)
    untimed_error_record(pr, 'ghcn')
    res = pr.assess({})
    assert res['case'] == 'C' and len(res['reasons']) == 1 and res['reasons'][0].startswith('B0 records: ghcn: ')


@pytest.mark.parametrize('problem', ['missing_a_report', 'body_differs', 'freeze_record', 'worlds_folder'])
def test_an_order_failure_with_an_integrity_problem_is_case_c(tmp_path, problem):
    """A request recorded before the launch record (B0 order) sends the run to the registered flow only when the integrity
    checks of both domains pass."""
    pr = Project(tmp_path)
    pr.launch()
    pr.acquisition('usgs', requests=(3.9, 5))
    pr.built('usgs')
    if problem == 'worlds_folder':
        pr.acquisition('ghcn', candidates=300, passed=200)
        (pr.root / 'data/domains_v01/ghcn/worlds/world_01').mkdir(parents=True)
    else:
        pr.acquisition('ghcn')
        pr.built('ghcn')
    if problem == 'missing_a_report':
        (pr.root / AM.A_REPORT.format(domain='ghcn')).unlink()
    elif problem == 'body_differs':
        body = sorted(raw(pr, 'ghcn').glob('*.bin'))[-1]
        body.write_bytes(body.read_bytes() + b'!')
    check = (lambda d, r: (_ for _ in ()).throw(RuntimeError('numpy differs'))) if problem == 'freeze_record' else None
    res = pr.assess(dict(ghcn=stopped()), check_record=check)
    assert res['case'] == 'C' and res['b0']['order'] and not res['b0']['records']
    assert any(r.startswith('B0 order: usgs: ') for r in res['reasons']) and any(r.startswith('ghcn: ') for r in res['reasons'])


def test_an_order_failure_alone_with_both_built_is_not_applicable(tmp_path):
    pr = Project(tmp_path)
    pr.launch()
    for d in AM.DOMAINS:
        pr.acquisition(d, requests=(3.9, 5) if d == 'usgs' else (5, 6))
        pr.built(d)
    orphan_body(pr, 'ghcn')                                            # tolerated as in the registered flow
    res = pr.assess({})
    assert res['case'] == 'not_applicable' and all(r.startswith('B0 order: usgs: ') for r in res['reasons'])
    assert 'B0 order: usgs: 1 formal request records are not later than the launch record' in res['reasons']
    assert len(res['tolerated']) == 1


@pytest.mark.parametrize('domain', ['usgs', 'ghcn'])
@pytest.mark.parametrize('log, damage', [('requests.jsonl', 'not_json'), ('failures.jsonl', 'not_json'), ('errors.jsonl', 'not_json'),
                                         ('requests.jsonl', 'no_utc'), ('failures.jsonl', 'no_utc'), ('errors.jsonl', 'no_utc'),
                                         ('errors.jsonl', 'z_time')])
def test_request_logs_whose_times_cannot_be_read_stop_the_run(tmp_path, domain, log, damage):
    """A line that is not JSON, or a record without a UTC time, in any of the three request logs of either domain: B0
    records, case C (not the registered two-domain flow)."""
    pr, s = single(tmp_path, q='usgs')
    line = {'not_json': '{"url": "https://example.org/x", "utc": ', 'no_utc': json.dumps(dict(url='https://example.org/x', error='HTTP 503 after retries')),
            'z_time': json.dumps(dict(url='https://example.org/x', utc='2026-11-19T05:00:00Z', error='x'))}[damage]
    with open(raw(pr, domain) / log, 'a') as f:
        f.write(line + '\n')
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and any(r.startswith('B0 records: ') and f'{domain}: ' in r and log in r and 'cannot be checked' in r
                                      for r in res['reasons']), res['reasons']


@pytest.mark.parametrize('q', ['usgs', 'ghcn'])
@pytest.mark.parametrize('damage', ['missing', 'unreadable'])
def test_b0_needs_the_ghcn_formal_start(tmp_path, q, damage):
    """GHCN stopped or continuing: without a readable raw/formal_start.json its first formal start cannot be checked (B0
    records, case C)."""
    pr, s = single(tmp_path, q=q)
    start = raw(pr, 'ghcn') / 'formal_start.json'
    if damage == 'missing':
        start.unlink()
    else:
        start.write_text('{"start_utc": "2026-11-19T04:30:00Z"}\n')
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and any(r.startswith('B0 records: ') and 'formal_start' in r for r in res['reasons']), res['reasons']


@pytest.mark.parametrize('damage', ['other_launch_record', 'no_domain', 'no_utc', 'not_json'])
def test_b0_binds_every_launch_line_to_the_launch_record(tmp_path, damage):
    pr, s = single(tmp_path)
    line = dict(utc=iso(4.5), domain='ghcn', args=['--mode', 'formal'], launch_record_sha256=AM.file_sha(pr.root / AM.LAUNCH_RECORD))
    if damage == 'other_launch_record':
        line['launch_record_sha256'] = '0' * 64
    elif damage == 'no_domain':
        line.pop('domain')
    elif damage == 'no_utc':
        line['utc'] = 'yesterday'
    text = '{"utc": ' if damage == 'not_json' else json.dumps(line)
    with open(pr.root / AM.LAUNCH_LOG, 'a') as f:
        f.write(text + '\n')
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and any(r.startswith('B0 records: ') and 'launch log' in r for r in res['reasons']), res['reasons']


# --- B3: too few passed pairs ------------------------------------------------------------------------------------------

def test_too_few_pairs_with_complete_records_is_case_b(tmp_path):
    pr, s = single(tmp_path, candidates=300, passed=200, fetch_errors=10)      # (200 + 10) // 32 = 6 < 8
    res = pr.assess({s: stopped()})
    assert res['case'] == 'B' and res['info'][s]['stop'] == ['fewer_than_8_worlds', 'candidates']


def test_too_few_pairs_that_failed_requests_may_explain_is_case_c(tmp_path):
    pr, s = single(tmp_path, candidates=300, passed=200, fetch_errors=60)      # (200 + 60) // 32 = 8
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and any('may depend on failed requests' in r for r in res['reasons'])


@pytest.mark.parametrize('broken', ['not_exhausted', 'log_short', 'order'])
def test_too_few_pairs_with_incomplete_records_is_case_c(tmp_path, broken):
    pr, s = single(tmp_path, candidates=300, passed=200, exhausted=False if broken == 'not_exhausted' else None)
    acq = pr.root / f'data/domains_v01/{s}/acquisition'
    log = json.loads((acq / 'screening_log.json').read_text())
    if broken == 'log_short':
        write_json(acq / 'screening_log.json', log[:-1])
    elif broken == 'order':
        log[3]['order'], log[4]['order'] = 4, 3
        write_json(acq / 'screening_log.json', log)
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and any('not complete' in r for r in res['reasons'])


# --- B3: reserves too few ------------------------------------------------------------------------------------------------

def test_reserve_shortage_without_any_failure_is_case_b(tmp_path):
    pr, s = single(tmp_path, candidates=600, passed=512)
    res = pr.assess({s: stopped()})
    assert res['case'] == 'B' and res['info'][s]['stop'] == ['fewer_than_8_worlds', 'reserves']


def test_reserve_shortage_after_screening_failures_is_case_c(tmp_path):
    """The counterexample: the W = 8 round has no reserve-station failure, but stations of pairs left unjudged by failed
    screening requests were excluded from the reserve pool by the frozen builder before any round."""
    pr, s = single(tmp_path, candidates=600, passed=512, fetch_errors=5)
    r = dict(stopped(), history=[dict(W=8, filled=[64] * 7 + [60], bridge_dropped=[], reserve_station_fetch_failures=[])])
    res = pr.assess({s: r})
    assert res['case'] == 'C' and any('earlier failures may have shrunk the reserve pool' in x for x in res['reasons'])


@pytest.mark.parametrize('kind', ['station', 'record'])
def test_reserve_shortage_after_other_failures_is_case_c(tmp_path, kind):
    acq = dict(station_failures=('ghcn7',)) if kind == 'station' else dict(failures=((5.5, 'HTTP 503 after retries'),))
    pr, s = single(tmp_path, candidates=600, passed=512, **acq)
    assert pr.assess({s: stopped()})['case'] == 'C'


# --- leak stops and other replay outcomes -------------------------------------------------------------------------------

@pytest.mark.parametrize('policy, world', [('C', 1), ('Q_sd', 3), ('Z_complement', 12)])
def test_every_leak_stop_is_case_c(tmp_path, policy, world):
    """One message for three causes (unexpected post hits, unexpected pre hits, missing planned exposures): case C."""
    pr, s = single(tmp_path, candidates=600, passed=512)
    res = pr.assess({s: stopped(f'Leak check failed ({policy}, world {world})')})
    assert res['case'] == 'C' and any('leak-check stop is case C' in r for r in res['reasons'])


@pytest.mark.parametrize('r, text', [
    (stopped('neither cached nor a recorded failure: https://x', outcome='needs_network'), 'needs a request'),
    (dict(stopped(), outcome='built'), 'builds the worlds'),
    (stopped(new=('usgs9',)), 'station failures the acquisition had not recorded'),
    (stopped('Invalid fixed scale'), 'another error')])
def test_other_replay_outcomes_are_case_c(tmp_path, r, text):
    pr, s = single(tmp_path)
    res = pr.assess({s: r})
    assert res['case'] == 'C' and any(text in x for x in res['reasons'])


# --- B4 and B5 ----------------------------------------------------------------------------------------------------------

def test_integrity_failures_are_case_c(tmp_path):
    def broken_record(d, root):
        if d == 'ghcn':
            raise RuntimeError('Code differs from the freeze record: scripts/tpami_domain_common_v01.py')
    pr, s = single(tmp_path, q='usgs')
    assert pr.assess({s: stopped()}, check_record=broken_record)['case'] == 'C'


@pytest.mark.parametrize('damage', ['report', 'no_report', 'failure_type', 'body', 'record_without_body', 'snapshot', 'world_folder'])
def test_acquisition_damage_is_case_c(tmp_path, damage):
    pr, s = single(tmp_path, q='usgs')
    acq = pr.root / f'data/domains_v01/{s}/acquisition'
    raw = acq / 'raw'
    if damage == 'no_report':                                   # the acquisition never finished: nothing is replayed
        (acq / 'acquisition_report.json').unlink()
        (acq / 'screening_log.json').unlink()
    elif damage == 'report':
        rep = json.loads((acq / 'acquisition_report.json').read_text())
        rep.pop('finished_utc')
        write_json(acq / 'acquisition_report.json', rep)
    elif damage == 'failure_type':
        (raw / 'failures.jsonl').write_text(json.dumps(dict(url='u', utc=iso(5), error='something else')) + '\n')
    elif damage == 'body':
        body = sorted(raw.glob('*.bin'))[-1]
        body.write_bytes(body.read_bytes() + b'!')
    elif damage == 'record_without_body':
        sorted(raw.glob('*.bin'))[-1].unlink()
    elif damage == 'snapshot':
        lines = (raw / 'requests.jsonl').read_text().splitlines()
        first = json.loads(lines[0])
        lines[0] = json.dumps(dict(first, url='https://example.org/other'))
        (raw / 'requests.jsonl').write_text('\n'.join(lines) + '\n')
    elif damage == 'world_folder':
        (pr.root / f'data/domains_v01/{s}/worlds').mkdir(parents=True)
        (pr.root / f'data/domains_v01/{s}/worlds/world_01').mkdir()
    assert pr.assess({s: stopped()})['case'] == 'C'


@pytest.mark.parametrize('damage', ['pins', 'no_a_report', 'a_report_other_W'])
def test_a_continuing_domain_failing_b5_is_case_c(tmp_path, damage):
    pr, s = single(tmp_path, q='ghcn')
    if damage == 'no_a_report':
        (pr.root / 'data/domains_v01/ghcn/a_removed_v01.json').unlink()
    elif damage == 'a_report_other_W':
        write_json(pr.root / 'data/domains_v01/ghcn/a_removed_v01.json', dict(domain='ghcn', mode='formal', worlds_for_selected=15))
    if damage == 'pins':
        def pins(root, design, d):
            raise RuntimeError(f'{d} world file differs from its manifest: world_03/evaluation.npz')
        res = G.assess(pr.root, check_record=lambda d, r: None, domain_pins=pins, replay_fn=lambda root, d: stopped())
    else:
        res = pr.assess({s: stopped()})
    assert res['case'] == 'C'


def test_both_manifests_with_one_a_report_missing_is_case_c(tmp_path):
    pr = both_built(tmp_path)
    (pr.root / AM.A_REPORT.format(domain='ghcn')).unlink()
    res = pr.assess({})
    assert res['case'] == 'C' and res['reasons'] == ['ghcn: no A report: ' + AM.A_REPORT.format(domain='ghcn')]


def orphan_body(pr, d):
    """A cached body whose request record was never written (a segment killed between the two writes)."""
    (raw(pr, d) / (hashlib.sha256(b'https://example.org/orphan').hexdigest()[:24] + '.bin')).write_bytes(b'orphan')


@pytest.mark.parametrize('where, kind', [('stopped', 'orphan'), ('continuing', 'orphan'), ('stopped', 'part'), ('continuing', 'part')])
def test_interruptions_do_not_release_case_b(tmp_path, where, kind):
    pr, s = single(tmp_path, q='usgs')
    d = s if where == 'stopped' else 'usgs'
    if kind == 'orphan':
        orphan_body(pr, d)
    else:
        (raw(pr, d) / 'abc.part').write_bytes(b'half')
    res = pr.assess({s: stopped()})
    assert res['case'] == 'C' and res['tolerated'] == []
    assert any(r.startswith(f'{d}: ') and 'need the request record and time of every cached response' in r for r in res['reasons']), res['reasons']


def test_interruptions_do_not_release_both_stopped(tmp_path):
    pr = Project(tmp_path)
    pr.launch()
    for d in AM.DOMAINS:
        pr.acquisition(d, candidates=300, passed=200)
    orphan_body(pr, 'ghcn')
    assert pr.assess(dict(usgs=stopped(), ghcn=stopped()))['case'] == 'C'


def test_interruptions_are_tolerated_in_case_a(tmp_path):
    """The registered flow keeps the interruption exception of runbook section 1: listed, not a reason."""
    pr = both_built(tmp_path)
    orphan_body(pr, 'usgs')
    (raw(pr, 'ghcn') / 'abc.part').write_bytes(b'half')
    res = pr.assess({})
    assert res['case'] == 'A' and res['reasons'] == [] and len(res['tolerated']) == 2
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['tolerated'] == res['tolerated'] and AM.continuing_domains(pr.root) == AM.DOMAINS


# --- the scenarios and their records -------------------------------------------------------------------------------------

@pytest.mark.parametrize('q, W', [('usgs', 16), ('ghcn', 16), ('usgs', 8), ('ghcn', 8)])
def test_one_domain_continues_and_the_gate_record_opens_the_path(tmp_path, q, W):
    pr, s = single(tmp_path, q=q, W=W)
    res = pr.assess({s: stopped()})
    assert res['case'] == 'B'
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['continuing_domain'] == q and rec['stopped_domain'] == s and rec['continuing']['worlds']['worlds'] == W and rec['reasons'] == []
    assert AM.A_REPORT.format(domain=q) in rec['evidence'] and AM.A_REPORT.format(domain=s) not in rec['evidence']
    assert AM.continuing_domains(pr.root) == (q,) and AM.among(AM.DOMAINS, pr.root) == (q,)
    sec = AM.section(pr.root)
    assert sec['case'] == 'B' and sec['stop_rule'] == 'fewer_than_8_worlds' and sec['stop_branch'] == 'candidates'
    assert sec['registration']['url'] == 'https://osf.io/abcde'
    assert AM.pinned(pr.root) == [AM.AMENDMENT, AM.AMENDMENT_RECORD, AM.REGISTRATION, AM.LAUNCH_RECORD, AM.GATE_RECORD]
    with pytest.raises(RuntimeError, match='The gate has decided'):
        pr.assess({s: stopped()})


def test_both_domains_normal_is_case_a_and_keeps_both(tmp_path):
    pr = both_built(tmp_path)
    res = pr.assess({})
    assert res['case'] == 'A' and res['reasons'] == [] and res['tolerated'] == []
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['case'] == 'A' and 'continuing_domain' not in rec and set(rec['domains']) == set(AM.DOMAINS)
    assert all(AM.A_REPORT.format(domain=d) in rec['evidence'] for d in AM.DOMAINS)
    assert AM.continuing_domains(pr.root) == AM.DOMAINS and AM.among(('ghcn',), pr.root) == ('ghcn',)
    sec = AM.section(pr.root)
    assert sec['case'] == 'A' and 'continuing_domain' not in sec and AM.GATE_RECORD in AM.pinned(pr.root)


def test_both_domains_stopped_is_recorded_and_refuses_every_later_step(tmp_path):
    pr = Project(tmp_path)
    pr.launch()
    for d in AM.DOMAINS:
        pr.acquisition(d, candidates=300, passed=200)
    res = pr.assess(dict(usgs=stopped(), ghcn=stopped()))
    assert res['case'] == 'both_stopped'
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['case'] == 'both_stopped' and rec['reasons'] == [] and all(rec['domains'][d]['stop'] == ['fewer_than_8_worlds', 'candidates'] for d in AM.DOMAINS)
    for ask in (AM.continuing_domains, AM.section, AM.pinned, lambda r: AM.among(AM.DOMAINS, r)):
        with pytest.raises(RuntimeError, match='case both_stopped'):
            ask(pr.root)


def test_case_c_is_recorded_and_refuses_every_later_step(tmp_path):
    pr, s = single(tmp_path)
    res = pr.assess({s: stopped('Leak check failed (C, world 1)')})
    assert res['case'] == 'C'
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['case'] == 'C' and rec['reasons'] == res['reasons'] and rec['reasons']
    for ask in (AM.continuing_domains, AM.section, AM.pinned, lambda r: AM.among(AM.DOMAINS, r)):
        with pytest.raises(RuntimeError, match='The gate decided case C'):
            ask(pr.root)
    with pytest.raises(RuntimeError, match='The gate has decided'):
        pr.assess({s: stopped()})                                    # the decision stands


def test_not_applicable_is_recorded_and_keeps_both_domains(tmp_path):
    pr, s = single(tmp_path, requests=(3.9, 5))                       # a stopped-domain request recorded before the launch
    res = pr.assess({s: stopped()})
    assert res['case'] == 'not_applicable'
    rec = G.write_record(res, pr.root, now=T(10))
    assert rec['case'] == 'not_applicable' and rec['reasons'] == res['reasons'] and rec['evidence']
    assert AM.continuing_domains(pr.root) == AM.DOMAINS and AM.section(pr.root)['case'] == 'not_applicable'


def test_gate_refuses_after_later_outputs(tmp_path):
    pr, s = single(tmp_path)
    write_json(pr.root / AM.DOMAIN_RUN_RECORD, dict(created_utc=iso(9)))
    with pytest.raises(RuntimeError, match='precedes the domain-run freeze'):
        pr.assess({s: stopped()})


@pytest.mark.parametrize('tamper', ['evidence', 'launch_log', 'registration', 'older_than_domain_freeze', 'case_b_to_a',
                                    'reasons_cleared', 'reasons_added'])
def test_the_domain_set_refuses_a_changed_gate_record_or_evidence(tmp_path, tamper):
    pr, s = single(tmp_path, q='usgs')
    res = pr.assess({s: stopped('Leak check failed (C, world 1)')} if tamper == 'reasons_cleared' else {s: stopped()})
    G.write_record(res, pr.root, now=T(10))
    root = pr.root
    rec = json.loads((root / AM.GATE_RECORD).read_text())
    if tamper == 'evidence':
        p = root / f'data/domains_v01/{s}/acquisition/passed_pairs.json'
        p.write_text(p.read_text() + ' ')
    elif tamper == 'launch_log':
        pr.launch(hours=11, domains=('ghcn',))
    elif tamper == 'registration':
        reg = json.loads((root / AM.REGISTRATION).read_text())
        write_json(root / AM.REGISTRATION, dict(reg, note='changed'))
    elif tamper == 'older_than_domain_freeze':
        write_json(root / AM.DOMAIN_RUN_RECORD, dict(created_utc=iso(9.5)))
    elif tamper == 'case_b_to_a':                                      # the stopped domain's A report is not in the evidence
        write_json(root / AM.GATE_RECORD, dict(rec, case='A'))
    elif tamper == 'reasons_cleared':                                  # a case-C record made to look like case A
        write_json(root / AM.GATE_RECORD, dict(rec, case='A', reasons=[]))
    elif tamper == 'reasons_added':
        write_json(root / AM.GATE_RECORD, dict(rec, reasons=['added']))
    with pytest.raises(RuntimeError):
        AM.continuing_domains(root)


# --- one decision, written exclusively ------------------------------------------------------------------------------

def test_the_gate_record_is_never_replaced(tmp_path):
    """Two runs that decided before either wrote (as two simultaneous runs would): the first record stands."""
    pr, s = single(tmp_path)
    first, second = pr.assess({s: stopped()}), pr.assess({s: stopped()})
    G.write_record(first, pr.root, now=T(10))
    written = (pr.root / AM.GATE_RECORD).read_bytes()
    with pytest.raises(RuntimeError, match='it is not replaced'):
        G.write_record(second, pr.root, now=T(11))
    with pytest.raises(RuntimeError, match='it is not replaced'):
        G.write_record(dict(first, case='A', reasons=[]), pr.root, now=T(12))
    assert (pr.root / AM.GATE_RECORD).read_bytes() == written and json.loads(written)['created_utc'] == iso(10)


def stand_in_assess(pr, s, before_return=None):
    real = G.assess
    def assess(root):
        res = real(root, check_record=lambda d, r: None, domain_pins=pr.pins, replay_fn=lambda r, d: stopped())
        if before_return:
            before_return()
        return res
    return assess


def test_main_prints_the_decision_only_after_its_record_is_written(tmp_path, monkeypatch, capsys):
    pr, s = single(tmp_path)
    monkeypatch.setattr(G, 'ROOT', pr.root)
    monkeypatch.setattr(G, 'assess', stand_in_assess(pr, s))
    G.main(['--write'])
    out = capsys.readouterr().out
    rec = json.loads((pr.root / AM.GATE_RECORD).read_text())
    assert rec['case'] == 'B' and '"case": "B"' in out and AM.file_sha(pr.root / AM.GATE_RECORD) in out
    with pytest.raises(RuntimeError, match='The gate has decided'):
        G.main(['--write'])
    assert '"case"' not in capsys.readouterr().out and json.loads((pr.root / AM.GATE_RECORD).read_text()) == rec


def test_main_prints_no_decision_when_its_record_cannot_be_written(tmp_path, monkeypatch, capsys):
    """Another run writes its record between this run's decision and its write: this run stops without printing a case."""
    pr, s = single(tmp_path)
    other = json.dumps(dict(record_id=AM.GATE_ID, case='written by another run'))
    monkeypatch.setattr(G, 'ROOT', pr.root)
    monkeypatch.setattr(G, 'assess', stand_in_assess(pr, s, before_return=lambda: (pr.root / AM.GATE_RECORD).write_text(other)))
    with pytest.raises(RuntimeError, match='it is not replaced'):
        G.main(['--write'])
    assert '"case"' not in capsys.readouterr().out and (pr.root / AM.GATE_RECORD).read_text() == other


# --- preflight ---------------------------------------------------------------------------------------------------------

def test_preflight_shows_readiness_and_decides_nothing(tmp_path, monkeypatch, capsys):
    pr = Project(tmp_path)
    pr.launch()
    pr.acquisition('usgs')
    pr.built('usgs', a_report=False)                                   # the A report of usgs is not written yet
    pr.acquisition('ghcn', candidates=300, passed=200)
    pf = G.preflight(pr.root)
    assert pf['in_force'] and not pf['ready'] and pf['domains']['usgs'] == dict(acquisition_report=True, worlds_manifest=True,
                                                                               worlds_folder_without_manifest=False, a_report=False)
    write_a_report(pr.root, 'usgs')
    assert G.preflight(pr.root)['ready']
    monkeypatch.setattr(G, 'ROOT', pr.root)
    G.main([])
    out = capsys.readouterr().out
    assert 'Preflight only' in out and '"case"' not in out and not (pr.root / AM.GATE_RECORD).exists()


def test_preflight_not_in_force(tmp_path):
    pr = Project(tmp_path, register=None)
    pr.launch()
    pf = G.preflight(pr.root)
    assert pf['in_force'] is False and pf['ready'] is False


# --- the replay on the 2020 rehearsal acquisitions (slow) --------------------------------------------------------------

def rehearsal(domain):
    acq = REHEARSAL / f'{domain}_2020'
    if not (acq / 'raw').is_dir() or not (REHEARSAL / f'{domain}_2020_worlds/manifest.json').is_file():
        pytest.skip('rehearsal acquisition not present')
    return acq


def listing(folder):
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_size) for p in Path(folder).rglob('*'))


def comparable(name, data):
    """Content of a world file independent of the zip header np.savez writes (its version fields follow the Python
    version; the GHCN rehearsal worlds were written by another interpreter than this one): npz files as the SHA-256 of
    their members, world_metadata.json without the SHA-256 of npz files, other files as their SHA-256."""
    if name.endswith('.npz'):
        z = zipfile.ZipFile(io.BytesIO(data))
        return [(n, hashlib.sha256(z.read(n)).hexdigest()) for n in sorted(z.namelist())]
    if name.endswith('world_metadata.json'):
        m = json.loads(data)
        m.pop('evaluation_sha256'), m.pop('assignments_sha256')
        m['policies'] = {p: v['files']['schedule.json']['sha256'] for p, v in m['policies'].items()}
        return m
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize('domain', ['usgs', 'ghcn'])
def test_slow_replay_rebuilds_the_rehearsal_worlds_offline(domain):
    acq, worlds = rehearsal(domain), REHEARSAL / f'{domain}_2020_worlds'
    before = listing(acq)
    r = G.replay(ROOT, domain, mode='rehearsal', acq=acq, keep_blobs=True)
    man = json.loads((worlds / 'manifest.json').read_text())
    assert r['outcome'] == 'built' and r['W'] == man['worlds'] and r['new_station_failures'] == [] and r['served_from_cache'] > 0
    assert r['history'] == man['world_count_history'] and set(r['blobs']) == set(man['files'])
    assert all(comparable(n, b) == comparable(n, (worlds / n).read_bytes()) for n, b in r['blobs'].items())
    assert listing(acq) == before                                       # the replay wrote nothing


def test_slow_replay_stops_with_too_few_pairs_and_needs_no_request(tmp_path):
    acq = rehearsal('usgs')
    copy = tmp_path / 'acq'
    copy.mkdir()
    for name in ('candidates.json', 'screening_log.json', 'acquisition_report.json'):
        shutil.copyfile(acq / name, copy / name)
    (copy / 'raw').mkdir()                                              # no cached body at all
    write_json(copy / 'passed_pairs.json', json.loads((acq / 'passed_pairs.json').read_text())[:200])
    r = G.replay(ROOT, 'usgs', mode='rehearsal', acq=copy)
    assert r['outcome'] == 'stopped' and r['message'] == G.W_STOP and r['served_from_cache'] == 0
    assert listing(copy / 'raw') == []


def test_slow_replay_without_the_cache_needs_the_network(tmp_path):
    acq = rehearsal('usgs')
    copy = tmp_path / 'acq'
    copy.mkdir()
    for name in ('candidates.json', 'screening_log.json', 'acquisition_report.json', 'passed_pairs.json'):
        shutil.copyfile(acq / name, copy / name)
    (copy / 'raw').mkdir()
    r = G.replay(ROOT, 'usgs', mode='rehearsal', acq=copy)
    assert r['outcome'] == 'needs_network' and listing(copy / 'raw') == []
