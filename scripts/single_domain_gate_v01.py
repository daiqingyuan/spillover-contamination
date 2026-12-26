"""Gate of the single-domain amendment (protocol/single_domain_amendment_v01.json). Run once with --write, after the world
builds of both station domains have ended (each wrote its manifest or printed its stop) and the A report of every built
domain is written, before the domain-run design is frozen. Without --write it prints only what the gate needs (preflight:
whether the amendment is in force, whether each acquisition finished, which worlds manifests, worlds folders and A reports
exist) and decides nothing. With --write it reads the launch record, the formal acquisitions and worlds, replays a stopped
world build offline, decides the case and writes protocol/single_domain_gate_record_v01.json (created exclusively, so that
no run can replace a written record) before it prints the decision; a written record stands, and the gate refuses to run
again.

  not_in_force    the launch record names no registration of the amendment, or there is no launch record: the registered
                  two-domain flow applies unchanged and nothing is written.
  not_applicable  B0 fails on readable records only (B0 order): a formal request record (raw/requests.jsonl apart from
                  the copies of the pinned snapshot, raw/failures.jsonl, raw/errors.jsonl) or the GHCN formal start is not
                  later than the launch record, a logged launch is earlier, or a domain's first record precedes every
                  logged launch of it; and the integrity checks of both domains pass (B4 apart from interruptions, B5 for
                  built domains, no worlds folder without a manifest). The registered two-domain flow applies.
  A               both domains hold formal worlds that pass every check: the registered flow. Cached bodies without a
                  request record and leftover .part files (an interrupted segment, runbook section 1) are listed and
                  tolerated.
  B               one domain holds formal worlds that pass every check (B5); the other wrote no worlds (B1) and a
                  read-only offline replay of the frozen world builder ends with the stop 'fewer than 8 worlds' (B2),
                  either because the passed pairs are too few even when every pair left unjudged by a failed request is
                  counted as passed, with complete candidate and screening records, or because the reserves cannot fill
                  eight worlds in a domain without any failed request (B3); the integrity checks of both domains pass,
                  with no cached body lacking its request record and no leftover .part file (B4).
  both_stopped    both domains wrote no worlds, their replays end with that stop, B3 and B4 pass: both are reported and
                  no station world is trained.
  C               anything else, among it records whose times cannot be checked (B0 records: a line of a request log or
                  of the launch log that is not JSON or lacks its UTC time or, in the launch log, its station domain; a
                  line of the launch log that names another launch record; a GHCN acquisition with formal records or its
                  report but no readable raw/formal_start.json), every leak-check stop in this version, a replay that
                  needs a request that is neither cached nor a recorded failure, ends with another error or builds the
                  worlds, a shortage of reserves after any failed request, a built domain without its A report, and a
                  cached body without a request record or a leftover .part file when fewer than two domains hold worlds.

Every check runs before the case is decided, by this precedence: (1) B0 records, or a failed integrity check of either
domain (B4 apart from interruptions, B5, a worlds folder without a manifest): C, whatever else holds; (2) B0 order alone:
not_applicable; (3) a stop that B1-B3 do not establish, or interruptions when fewer than two domains hold worlds: C;
(4) A, B or both_stopped. A record that cannot be read, or another integrity problem, thus stops the run even where the
order of the launch alone would send it to the registered two-domain flow.

scripts/station_domain_set_v01.py checks the record whenever a later step asks which station domains continue: both in
cases A and not_applicable, the continuing one in case B, none in cases C and both_stopped (the step refuses). The replay
imports the frozen world builder (scripts/prepare_station_worlds_v01.py) unchanged and runs it in this process with a
client that serves cached bodies and recorded failures only; two of the builder's module names are wrapped to record each
round of reserves and each assignment of main reserves (the world_count_history the builder would write), without
changing a value. Nothing is written by the replay.
Usage: python3 scripts/single_domain_gate_v01.py            (preflight: decides and writes nothing)
       python3 scripts/single_domain_gate_v01.py --write    (decides the case and writes the gate record, once)
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, os, platform, re, sys, time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM
import acquire_usgs_v01 as U

require = AM.require
RUNS_DESIGN = 'protocol/tpami_domain_runs_design_v01.json'
W_STOP = 'Fewer than 8 worlds can be filled: the domain stops (no rule is changed)'
LEAK_STOP = re.compile(r'^Leak check failed \([A-Za-z0-9_]+, world \d+\)$')
FAILURE_TYPES = (('deadline', re.compile(r'^download deadline passed$')),
                 ('rate_limit', re.compile(r'^rate limited for more than 6 hours$')),
                 ('after_retries', re.compile(r'^(?:HTTP \d{3}|unexpected response body|[A-Za-z_][A-Za-z0-9_]*) after retries$')))
A_REPORT = AM.A_REPORT
TIMING_LOGS = ('requests.jsonl', 'failures.jsonl', 'errors.jsonl')
LATER_OUTPUTS = (AM.DOMAIN_RUN_RECORD, 'protocol/gradpred_domain_bundle_freeze_record_v01.json', 'evidence/gradpred_domain_v01',
                 'evidence/tpami_domain_v01/run_copies', 'evidence/tpami_domain_v01/sessions', 'evidence/tpami_domain_v01/usgs',
                 'evidence/tpami_domain_v01/ghcn')
EVIDENCE_ACQUISITION = ('acquisition_report.json', 'candidates.json', 'screening_log.json', 'passed_pairs.json', 'raw/requests.jsonl',
                        'raw/failures.jsonl', 'raw/errors.jsonl', 'raw/station_failures.json', 'raw/formal_start.json')
NOTES = dict(
    A=('Case A of protocol/single_domain_amendment_v01.json: both station domains proceed through the registered flow with '
       'all of its checks. scripts/station_domain_set_v01.py checks this record and every evidence file whenever a later '
       'step asks which station domains continue.'),
    B=('Case B of protocol/single_domain_amendment_v01.json: the continuing domain alone proceeds through the registered '
       'flow; the stopped domain is reported with this record and is not trained. scripts/station_domain_set_v01.py '
       'checks this record and every evidence file whenever a later step asks which station domains continue.'),
    C=('Case C of protocol/single_domain_amendment_v01.json (reasons above): no station-domain run is frozen under the '
       'amendment, and every later step that asks which station domains continue refuses. A continuation would be a '
       'separate decision, reported as a deviation together with this record.'),
    both_stopped=('Case both_stopped of protocol/single_domain_amendment_v01.json: both station domains ended with the '
                  'predefined stop; both are reported with this record and no station world is trained.'),
    not_applicable=('Condition B0 of protocol/single_domain_amendment_v01.json is not met (reasons above): the amendment '
                    'does not apply, and the registered two-domain flow applies with all of its checks.'))


def rel(path, root=ROOT):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def jsonl(path):
    """(records, number of lines that are not JSON) of a JSON-lines file; ([], 0) when it does not exist."""
    path = Path(path)
    if not path.is_file():
        return [], 0
    recs, bad = [], 0
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return recs, bad


def domain_paths(root, domain):
    d = json.loads((Path(root) / RUNS_DESIGN).read_text())['domains'][domain]
    return Path(root) / d['acquisition'], Path(root) / d['worlds']


def parse_utc(value):
    """The time of a UTC field of a record, or None when the field holds none."""
    try:
        return AM.utc(value)
    except (RuntimeError, ValueError, TypeError):
        return None


def record_times(acq):
    """UTC times of the formal request records of one domain: completed requests of raw/requests.jsonl (the copies of the
    pinned snapshot, which keep the snapshot's own time, excepted), raw/failures.jsonl and raw/errors.jsonl. Each is written
    after its request was sent, so these times bound the sending from above only. Returns (sorted times, problems: lines
    that are not JSON and records without a UTC time, whose requests cannot be timed)."""
    times, problems = [], []
    for name in TIMING_LOGS:
        recs, malformed = jsonl(Path(acq) / 'raw' / name)
        if malformed:
            problems.append(f'{malformed} lines of raw/{name} are not JSON')
        untimed = 0
        for r in recs:
            if name == 'requests.jsonl' and isinstance(r, dict) and r.get('from_snapshot'):
                continue
            t = parse_utc(r.get('utc')) if isinstance(r, dict) else None
            if t is None:
                untimed += 1
            else:
                times.append(t)
        if untimed:
            problems.append(f'{untimed} records of raw/{name} have no UTC time')
    return sorted(times), problems


def b0(root):
    """B0 of an amendment in force: (launch record, order, records).
    records: what leaves the times unchecked. A line of the launch log that is not JSON, lacks its station domain or UTC
    time, or names another launch record than the launch record as it is; a line of a request log of either domain
    (raw/requests.jsonl, raw/failures.jsonl, raw/errors.jsonl) that is not JSON or lacks its UTC time; a GHCN acquisition
    with formal records or its report but no readable formal start.
    order: what readable records show. A formal request record of either domain or the GHCN formal start not later than
    the launch record; a logged launch earlier than it; a domain with request records whose first record precedes every
    logged launch of it."""
    root = Path(root)
    launch = AM.launch_state(root)
    t0, order, records = AM.utc(launch['created_utc']), [], []
    launch_sha = AM.file_sha(root / AM.LAUNCH_RECORD)
    log, malformed = jsonl(root / AM.LAUNCH_LOG)
    if malformed:
        records.append(f'{malformed} lines of the launch log are not JSON')
    launches, incomplete, other = [], 0, 0
    for r in log:
        t = parse_utc(r.get('utc')) if isinstance(r, dict) else None
        if t is None or r.get('domain') not in AM.DOMAINS:
            incomplete += 1
            continue
        if r.get('launch_record_sha256') != launch_sha:
            other += 1
        launches.append((r['domain'], t))
    if incomplete:
        records.append(f'{incomplete} lines of the launch log lack a station domain or a UTC time')
    if other:
        records.append(f'{other} lines of the launch log name another launch record than {AM.LAUNCH_RECORD} as it is')
    if any(t < t0 for _, t in launches):
        order.append('the launch log has a launch earlier than the launch record')
    for d in AM.DOMAINS:
        acq = domain_paths(root, d)[0]
        times, bad = record_times(acq)
        records += [f'{d}: {p}: the times of these requests cannot be checked' for p in bad]
        early = sum(t <= t0 for t in times)
        if early:
            order.append(f'{d}: {early} formal request records are not later than the launch record')
        start = acq / 'raw' / 'formal_start.json'
        if start.is_file():
            try:
                s = parse_utc(json.loads(start.read_text()).get('start_utc'))
            except (ValueError, AttributeError):
                s = None
            if s is None:
                records.append(f'{d}: raw/formal_start.json holds no UTC start time')
            elif s <= t0:
                order.append(f'{d}: the formal start is not later than the launch record')
        elif d == 'ghcn' and (times or bad or (acq / 'acquisition_report.json').is_file()):
            records.append('ghcn: the acquisition has formal records or its report but no raw/formal_start.json: its first formal '
                           'start cannot be checked')
        starts = sorted(t for dom, t in launches if dom == d)
        if times and (not starts or starts[0] >= times[0]):
            order.append(f'{d}: the first formal request record precedes every logged launch of the domain')
    return launch, order, records


def failure_types(acq):
    """Failure records of raw/failures.jsonl by type of the design's fetch_failures rule: (counts, errors of other types,
    lines that are not JSON)."""
    recs, malformed = jsonl(Path(acq) / 'raw' / 'failures.jsonl')
    counts, other = {}, []
    for r in recs:
        kind = next((k for k, pattern in FAILURE_TYPES if pattern.match(str(r.get('error', '')))), None)
        if kind is None:
            other.append(str(r.get('error')))
        else:
            counts[kind] = counts.get(kind, 0) + 1
    return counts, other, malformed


def cache_state(acq):
    """Every cached body against raw/requests.jsonl: bodies without a record, records without a body, bodies whose SHA-256
    or size differs from their record, leftover .part files, and one digest over all bodies (name and SHA-256)."""
    raw = Path(acq) / 'raw'
    recs, malformed = jsonl(raw / 'requests.jsonl')
    by_file = {}
    for r in recs:
        by_file.setdefault(r.get('file'), []).append(r)
    bodies = sorted(p.name for p in raw.glob('*.bin'))
    lines, total, differ = [], 0, []
    for name in bodies:
        digest, size = AM.file_sha(raw / name), (raw / name).stat().st_size
        lines.append(f'{name} {digest}')
        total += size
        if name in by_file and any(r.get('sha256') != digest or r.get('bytes') != size for r in by_file[name]):
            differ.append(name)
    present = set(bodies)
    return dict(bodies=len(bodies), bytes=total, digest=hashlib.sha256('\n'.join(lines).encode()).hexdigest(),
                without_record=[n for n in bodies if n not in by_file], records_without_body=sorted(n for n in by_file if n not in present),
                differ_from_record=differ, part_files=sorted(p.name for p in raw.glob('*.part')), malformed_lines=malformed)


def snapshot_problems(root, domain, acq):
    """The snapshot records of raw/requests.jsonl are the copies of the snapshot pinned by the domain's freeze record."""
    snap = json.loads((Path(root) / f'protocol/{domain}_freeze_record_v01.json').read_text()).get('snapshot') or {}
    recs = [r for r in jsonl(Path(acq) / 'raw' / 'requests.jsonl')[0] if r.get('from_snapshot')]
    seen = {r.get('url') for r in recs}
    bad = [r.get('url') for r in recs if r.get('url') not in snap or snap[r['url']].get('file') != r.get('file')
           or snap[r['url']].get('sha256') != r.get('sha256')]
    out = [f'{len(bad)} snapshot records differ from the pinned snapshot'] if bad else []
    if set(snap) - seen:
        out.append(f'{len(set(snap) - seen)} pinned snapshot responses have no snapshot record')
    return out


def default_check_record(domain, root):
    import station_freeze_v01 as SF
    return SF.check_record(domain, Path(root))


def integrity(root, domain, acq, check_record=None):
    """B4 for one domain: (problems, details, interruptions). The interruptions are the cached bodies without a request
    record and the leftover .part files that an interrupted segment can leave (runbook section 1): case A lists and
    tolerates them; cases B and both_stopped need the request record, and so the time, of every cached response."""
    problems = []
    try:
        (check_record or default_check_record)(domain, root)
    except Exception as e:
        problems.append(f'design, code or numpy differ from the freeze record: {e}')
    rep_path, rep = Path(acq) / 'acquisition_report.json', {}
    if not rep_path.is_file():
        problems.append('no acquisition_report.json: the acquisition did not finish')
    else:
        rep = json.loads(rep_path.read_text())
        if rep.get('mode') != 'formal':
            problems.append('the acquisition is not formal')
        if not all(k in rep for k in ('finished_utc', 'screened', 'passed', 'exhausted', 'candidate_pairs')):
            problems.append('the acquisition did not finish')
    counts, other, malformed = failure_types(acq)
    if other:
        problems.append(f'{len(other)} failure records of a type outside the design rule fetch_failures')
    cache = cache_state(acq)
    if cache['records_without_body']:
        problems.append(f"{len(cache['records_without_body'])} request records without a cached body")
    if cache['differ_from_record']:
        problems.append(f"{len(cache['differ_from_record'])} cached bodies differ from their request records")
    if malformed or cache['malformed_lines']:
        problems.append('lines of raw/failures.jsonl or raw/requests.jsonl are not JSON')
    interruptions = []
    if cache['without_record']:
        interruptions.append(f"{len(cache['without_record'])} cached bodies without a request record (their request time is unknown)")
    if cache['part_files']:
        interruptions.append(f"{len(cache['part_files'])} leftover .part files of interrupted requests")
    try:
        problems += snapshot_problems(root, domain, acq)
    except (OSError, ValueError) as e:
        problems.append(f'snapshot records cannot be checked: {e}')
    report = {k: rep.get(k) for k in ('mode', 'started_utc', 'finished_utc', 'candidate_pairs', 'screened', 'passed', 'exhausted')}
    return problems, dict(report=report, failures=counts, failures_of_other_types=other[:20], cache=cache), interruptions


def screening_counts(acq):
    """Counts of the candidate and screening records, with the completeness the candidates branch of B3 needs."""
    acq = Path(acq)
    log = json.loads((acq / 'screening_log.json').read_text())
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    candidates = json.loads((acq / 'candidates.json').read_text())
    report = json.loads((acq / 'acquisition_report.json').read_text()) if (acq / 'acquisition_report.json').is_file() else {}
    screened = [r for r in log if 'fetched_after_stop' not in r]
    in_log = [(r.get('order'), r.get('pair')) for r in screened if r.get('passed')]
    complete = (report.get('exhausted') is True and len(log) == len(screened) == len(candidates['pairs']) == report.get('candidate_pairs')
                and [r.get('order') for r in screened] == list(range(len(screened)))
                and [r.get('pair') for r in screened] == [p['pair'] for p in candidates['pairs']]
                and in_log == [(p.get('order'), p.get('pair')) for p in passed])
    return dict(candidate_pairs=len(candidates['pairs']), screened=len(screened), passed=len(passed),
                fetch_failed_pairs=sum(1 for r in screened if 'fetch_error' in r), fetched_after_stop=len(log) - len(screened),
                W_initial=min(16, len(passed) // 32), records_complete=bool(complete))


def station_failures(acq):
    p = Path(acq) / 'raw' / 'station_failures.json'
    return sorted(json.loads(p.read_text())) if p.is_file() else []


def worlds_check(root, domain, runs_design, domain_pins=None):
    """B5 for a domain with formal worlds: the checks of the domain-run freeze (scripts/freeze_tpami_domain_runs_v01.py,
    domain_pins) and its A report. (problems, details)."""
    if domain_pins is None:
        import freeze_tpami_domain_runs_v01 as FR
        domain_pins = FR.domain_pins
    try:
        pins, W = domain_pins(Path(root), runs_design, domain)
    except Exception as e:
        return [f'worlds: {e}'], None
    problems, a_path = [], Path(root) / A_REPORT.format(domain=domain)
    if not a_path.is_file():
        problems.append('no A report: ' + A_REPORT.format(domain=domain))
    else:
        a = json.loads(a_path.read_text())
        if a.get('domain') != domain or a.get('mode') != 'formal' or a.get('worlds_for_selected') != W:
            problems.append('the A report does not belong to these formal worlds')
    return problems, dict(worlds=W, manifest_sha256=pins['manifest_sha256'], candidates_sha256=pins['candidates_sha256'])


class ReplayNetworkAttempt(Exception):
    """The replay would need a request that is neither cached nor a recorded failure (deliberately not a FetchError, which
    the builder catches)."""


class ReplayClient(U.Client):
    """Read-only stand-in for the acquisition's client: cached bodies (named as the client names them) and recorded
    failures (raised as the client raises them); every other request, retry, pause or record raises
    ReplayNetworkAttempt. Nothing is written."""

    def __init__(self, cache):
        self.cache = Path(cache)
        self.deadline, self.log, self.failures_log = None, None, None
        self.failed = {r['url']: r['error'] for r in jsonl(self.cache / 'failures.jsonl')[0]}
        self.opener = self.sleep = self._refuse
        self.served, self.recorded_failures = 0, 0

    def _refuse(self, *args, **kwargs):
        raise ReplayNetworkAttempt('the replay would send a request or wait')

    def get(self, url, validate=None):
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + '.bin')
        if path.exists():
            self.served += 1
            return path.read_bytes()
        if url in self.failed:
            self.recorded_failures += 1
            raise U.FetchError(f'recorded failure ({self.failed[url]}): {url}')
        raise ReplayNetworkAttempt('neither cached nor a recorded failure: ' + url)

    def _fail(self, url, error):
        raise ReplayNetworkAttempt('the replay would record a failure: ' + url)

    def _note(self, *args, **kwargs):
        raise ReplayNetworkAttempt('the replay would record an error')


def history(rounds, calls, bridge_worlds=4):
    """The world_count_history the builder computes, from the recorded rounds of reserves and assignments."""
    ws = []
    for c in calls:
        if not ws or ws[-1] != c['W']:
            ws.append(c['W'])
    out = []
    for res, W in zip(rounds, ws):
        last = [c for c in calls if c['W'] == W][-1]
        out.append(dict(W=W, filled=last['filled'], bridge_dropped=sorted(set(range(min(bridge_worlds, W))) - set(last['bridge_worlds'])),
                        reserve_station_fetch_failures=sorted(res.station_failures)))
    return out


def replay(root, domain, mode='formal', acq=None, inject=None, keep_blobs=False):
    """Run the frozen world builder in this process on the saved acquisition, offline and without writing: construct, then
    the world blobs of every world (the builder's order). inject(built) runs between the two (tests only). Returns the
    outcome ('built', 'stopped' with the message, or 'needs_network'), the world_count_history computed, the station
    failures met that the acquisition had not recorded and, with keep_blobs (tests only), the world files in memory."""
    import prepare_station_worlds_v01 as P
    acq = Path(acq) if acq is not None else domain_paths(root, domain)[0]
    design = json.loads(P.ADAPTERS[domain].design_path.read_text())
    client = ReplayClient(acq / 'raw')
    rounds, calls = [], []
    original = (P.Reserves, P.assign_main)

    class RecordingReserves(original[0]):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.known_at_start = set(self.station_failures)
            self.failures_file = None
            rounds.append(self)

    def recording_assign(res, W_count, worlds_units, bridge_worlds=None):
        out = original[1](res, W_count, worlds_units, bridge_worlds)
        calls.append(dict(W=W_count, filled=[len(o) for o in out[0]], bridge_worlds=sorted(bridge_worlds or ())))
        return out

    result, started = dict(domain=domain, mode=mode), time.monotonic()
    P.Reserves, P.assign_main = RecordingReserves, recording_assign
    try:
        built = P.construct(design, mode, acq, client, domain)
        if inject is not None:
            inject(built)
        kept = {}
        for w in range(built['W']):
            blobs = P.world_blobs(built, w)
            if keep_blobs:
                kept.update(blobs)
        result.update(outcome='built', W=built['W'], blobs=kept if keep_blobs else None)
    except ReplayNetworkAttempt as e:
        result.update(outcome='needs_network', message=str(e))
    except Exception as e:
        result.update(outcome='stopped', message=str(e), error_type=type(e).__name__)
    finally:
        P.Reserves, P.assign_main = original
    new = sorted(set().union(*[r.station_failures - r.known_at_start for r in rounds])) if rounds else []
    result.update(seconds=round(time.monotonic() - started, 1), served_from_cache=client.served, recorded_failures_met=client.recorded_failures,
                  history=history(rounds, calls, P.BRIDGE_WORLDS), new_station_failures=new)
    return result


def classify_stop(r, counts, failure_records, failed_stations):
    """B1-B3 for a domain without worlds, from its replay r: ((stop rule, branch) or None, problems)."""
    if r['outcome'] == 'needs_network':
        return None, ['the replay needs a request that is neither cached nor a recorded failure: ' + r.get('message', '')]
    if r['outcome'] == 'built':
        return None, ['the replay builds the worlds: the stop is not reproduced']
    if r['new_station_failures']:
        return None, [f"the replay met {len(r['new_station_failures'])} station failures the acquisition had not recorded"]
    msg = r.get('message', '')
    if LEAK_STOP.match(msg):
        return None, ['a leak-check stop is case C in this version (unexpected hits, missing planned exposures or both)']
    if msg != W_STOP:
        return None, [f"the replay ended with another error: {r.get('error_type')}: {msg}"]
    if counts['W_initial'] < 8:
        problems = []
        if not counts['records_complete']:
            problems.append('the candidate and screening records are not complete: the bound of B3 cannot be computed')
        elif (counts['passed'] + counts['fetch_failed_pairs']) // 32 >= 8:
            problems.append(f"the stop may depend on failed requests: ({counts['passed']} passed + {counts['fetch_failed_pairs']} pairs "
                            f"left unjudged by a failed request) // 32 >= 8")
        return ('fewer_than_8_worlds', 'candidates'), problems
    problems = []
    if failure_records or counts['fetch_failed_pairs'] or failed_stations:
        problems.append(f"the reserves fall short after failed requests ({failure_records} failure records, {counts['fetch_failed_pairs']} "
                        f"pairs left unjudged, {len(failed_stations)} reserve stations lost): earlier failures may have shrunk "
                        f"the reserve pool or changed the evaluation stations")
    return ('fewer_than_8_worlds', 'reserves'), problems


def exists_nonempty(path):
    path = Path(path)
    return path.is_file() or (path.is_dir() and any(path.iterdir()))


def preflight(root=ROOT):
    """What the gate needs, without deciding: whether the amendment is in force and the gate has decided, later outputs,
    and per domain whether the acquisition finished, whether the worlds manifest, a worlds folder without a manifest and
    the A report exist. ready: in force, not decided, no later output, and every domain with a finished acquisition, an A
    report exactly when it has a worlds manifest and no worlds folder without a manifest. That a domain without worlds
    ended with the stop (rather than not having been built) is for the operator to confirm. Reads no request record and
    replays nothing."""
    root = Path(root)
    out = dict(in_force=AM.in_force(root), gate_record_exists=(root / AM.GATE_RECORD).exists(),
               later_outputs=[p for p in LATER_OUTPUTS if exists_nonempty(root / p)], domains={})
    for d in AM.DOMAINS:
        acq, wdir = domain_paths(root, d)
        manifest = (wdir / 'manifest.json').is_file()
        out['domains'][d] = dict(acquisition_report=(acq / 'acquisition_report.json').is_file(), worlds_manifest=manifest,
                                 worlds_folder_without_manifest=wdir.exists() and not manifest,
                                 a_report=(root / A_REPORT.format(domain=d)).is_file())
    out['ready'] = bool(out['in_force'] and not out['gate_record_exists'] and not out['later_outputs']
                        and all(v['acquisition_report'] and v['worlds_manifest'] == v['a_report'] and not v['worlds_folder_without_manifest']
                                for v in out['domains'].values()))
    return out


def assess(root=ROOT, check_record=None, domain_pins=None, replay_fn=None):
    """The case of the amendment with its reasons and the details the gate record keeps. Every check runs; the case follows
    the precedence of the module docstring."""
    root = Path(root)
    require(not (root / AM.GATE_RECORD).exists(), 'The gate has decided: ' + AM.GATE_RECORD + ' exists')
    later = [p for p in LATER_OUTPUTS if exists_nonempty(root / p)]
    require(not later, 'The gate precedes the domain-run freeze and every emulation or training output; found: ' + ', '.join(later))
    runs_design = json.loads((root / RUNS_DESIGN).read_text())
    info = {}
    for d in AM.DOMAINS:
        acq, wdir = domain_paths(root, d)
        times, _ = record_times(acq)
        info[d] = dict(acquisition=rel(acq, root), worlds_folder=rel(wdir, root), built=(wdir / 'manifest.json').is_file(),
                       first_request_record_utc=times[0].isoformat() if times else None)
    out = dict(case=None, reasons=[], tolerated=[], b0=dict(order=[], records=[]), info=info)
    if not AM.in_force(root):
        return dict(out, case='not_in_force', reasons=['the launch record names no registration of the amendment, or there is no '
                                                       'launch record: the registered two-domain flow applies'])
    launch, order, records = b0(root)
    reg = json.loads((root / AM.REGISTRATION).read_text())
    out.update(launch=dict(created_utc=launch['created_utc']), b0=dict(order=order, records=records),
               registration=dict(url=reg['url'], effective_utc=reg['effective_utc'], verified_utc=reg['remote_check']['verified_utc']))
    broken, unestablished, interrupted = [], [], []
    for d in AM.DOMAINS:
        acq, wdir = domain_paths(root, d)
        problems, details, interruptions = integrity(root, d, acq, check_record)
        info[d]['integrity'] = details
        broken += [f'{d}: {p}' for p in problems]
        interrupted += [f'{d}: {p}' for p in interruptions]
        if info[d]['built']:
            problems, details = worlds_check(root, d, runs_design, domain_pins)
            info[d]['worlds'] = details
            broken += [f'{d}: {p}' for p in problems]
            continue
        if wdir.exists():
            broken.append(f'{d}: the worlds folder exists without a manifest')
        if not (acq / 'acquisition_report.json').is_file():
            continue                                    # no finished acquisition (B4 failed above): nothing to replay
        r = (replay_fn or replay)(root, d)
        counts, failed = screening_counts(acq), station_failures(acq)
        failure_records = len(jsonl(acq / 'raw' / 'failures.jsonl')[0])
        stop, problems = classify_stop(r, counts, failure_records, failed)
        info[d].update(stop=list(stop) if stop else None, counts=counts, failure_records=failure_records,
                       reserve_station_failures=failed, replay={k: v for k, v in r.items() if k != 'blobs'})
        unestablished += [f'{d}: {p}' for p in problems]
    built = [d for d in AM.DOMAINS if info[d]['built']]
    two = len(built) == 2
    if not two:
        unestablished += [f'{p}: cases B and both_stopped need the request record and time of every cached response' for p in interrupted]
    tolerated = interrupted if two else []
    b0_records, b0_order = [f'B0 records: {p}' for p in records], [f'B0 order: {p}' for p in order]
    if records or broken:                               # (1) unreadable records or a failed integrity check: stop
        return dict(out, case='C', reasons=b0_records + broken + b0_order + unestablished, tolerated=tolerated)
    if order:                                           # (2) the order of readable records alone fails: registered flow
        return dict(out, case='not_applicable', reasons=b0_order, tolerated=tolerated)
    case = 'C' if unestablished else 'A' if two else 'B' if len(built) == 1 else 'both_stopped'
    return dict(out, case=case, reasons=unestablished, tolerated=tolerated)


def gate_record(result, root=ROOT, now=None):
    """The gate record of a result of an amendment in force (a dict; written by write_record). The evidence lists, for
    both domains, the acquisition files of EVIDENCE_ACQUISITION, the worlds manifest and the A report that exist, and the
    launch record and launch log."""
    case = result['case']
    require(case in AM.CASES, f'No gate record in case {case}: the registered two-domain flow applies')
    root, info = Path(root), result['info']
    files = []
    for d in AM.DOMAINS:
        acq, wdir = domain_paths(root, d)
        files += [acq / name for name in EVIDENCE_ACQUISITION]
        files += [wdir / 'manifest.json', root / A_REPORT.format(domain=d)]
    files += [root / AM.LAUNCH_RECORD, root / AM.LAUNCH_LOG]
    evidence = {rel(p, root): AM.file_sha(p) for p in files if p.is_file()}
    rec = dict(record_id=AM.GATE_ID, created_utc=(now or datetime.now(timezone.utc)).isoformat(), case=case, reasons=list(result['reasons']),
               b0=result.get('b0') or dict(order=[], records=[]))
    if case == 'B':
        q = next(d for d in AM.DOMAINS if info[d]['built'])
        s = next(d for d in AM.DOMAINS if not info[d]['built'])
        rule, branch = info[s]['stop']
        rec.update(continuing_domain=q, stopped_domain=s, stop_rule=rule, stop_branch=branch, stop_message=info[s]['replay'].get('message'))
    rec.update(launch=result['launch'], launch_record_sha256=AM.file_sha(root / AM.LAUNCH_RECORD),
               registration=result['registration'], registration_sha256=AM.file_sha(root / AM.REGISTRATION),
               amendment_freeze_record_sha256=AM.file_sha(root / AM.AMENDMENT_RECORD), gate_script_sha256=AM.file_sha(Path(__file__)))
    if case == 'B':
        rec.update(stopped=dict(domain=s, first_request_record_utc=info[s]['first_request_record_utc'], counts=info[s]['counts'],
                                failure_records=info[s]['failure_records'], reserve_station_failures=info[s]['reserve_station_failures'],
                                replay=info[s]['replay'], integrity=info[s]['integrity']),
                   continuing=dict(domain=q, first_request_record_utc=info[q]['first_request_record_utc'], worlds=info[q]['worlds'],
                                   integrity=info[q]['integrity']))
    else:
        rec.update(domains={d: dict(i) for d, i in info.items()}, tolerated=list(result.get('tolerated') or []))
    rec.update(evidence=evidence, numpy_version=np.__version__, python_version=platform.python_version(), note=NOTES[case])
    return rec


def write_record(result, root=ROOT, now=None):
    """Writes the gate record, created exclusively: an existing record is never replaced, also by a run that decided at
    the same time."""
    root = Path(root)
    path = root / AM.GATE_RECORD
    text = json.dumps(gate_record(result, root, now), indent=1, ensure_ascii=False) + '\n'
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise RuntimeError('The gate has decided: ' + AM.GATE_RECORD + ' exists; it is not replaced') from None
    with os.fdopen(fd, 'w') as f:
        f.write(text)
    return json.loads(text)


def summary(result):
    keep = ('built', 'first_request_record_utc', 'stop', 'counts', 'worlds', 'failure_records', 'reserve_station_failures')
    domains = {d: {k: v for k, v in i.items() if k in keep} for d, i in result.get('info', {}).items()}
    for d, i in result.get('info', {}).items():
        if 'replay' in i:
            domains[d]['replay'] = {k: i['replay'].get(k) for k in ('outcome', 'message', 'seconds', 'served_from_cache', 'recorded_failures_met')}
    return dict(case=result['case'], reasons=result['reasons'], tolerated=result.get('tolerated', []), b0=result.get('b0'),
                launch=result.get('launch'), domains=domains)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Gate of the single-domain amendment')
    ap.add_argument('--write', action='store_true',
                    help='decide the case and write the gate record (once, after both world builds and the A reports)')
    a = ap.parse_args(argv)
    if not a.write:
        print(json.dumps(preflight(ROOT), indent=1, ensure_ascii=False))
        print('Preflight only: nothing was decided or written. Run with --write once, after both world builds have ended '
              '(manifest written or stop printed) and the A report of every built domain is written.')
        return
    result = assess(ROOT)
    if result['case'] == 'not_in_force':
        print(json.dumps(summary(result), indent=1, ensure_ascii=False))
        print('The amendment is not in force: no gate record is written, and the registered two-domain flow applies.')
        return
    rec = write_record(result, ROOT)                     # the decision is printed only once its record is written
    print(json.dumps(summary(result), indent=1, ensure_ascii=False))
    out = dict(gate_record=AM.GATE_RECORD, sha256=AM.file_sha(ROOT / AM.GATE_RECORD), case=rec['case'])
    if rec['case'] == 'B':
        out.update({k: rec[k] for k in ('continuing_domain', 'stopped_domain', 'stop_rule', 'stop_branch')})
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
