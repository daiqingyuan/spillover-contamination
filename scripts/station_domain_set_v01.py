"""Station domains that continue after world building (single-domain amendment, protocol/single_domain_amendment_v01.json).

The amendment is in force when the launch record of the formal acquisitions (data/domains_v01/formal_launch_v01.json,
written once by scripts/formal_launch_v01.py before the first formal request) names the registration record of the
amendment; the launch script names it only when the amendment was frozen, registered, effective and remotely checked by
then. When the amendment is not in force (no launch record, or one that names no registration) the registered two-domain
flow applies unchanged: both station domains are required, every later step keeps its own checks of both, and no gate
record may exist.

When the amendment is in force, every later step asks the gate record (written once by scripts/single_domain_gate_v01.py)
and proceeds by its case:
  A, not_applicable   both station domains, with every check of the registered flow;
  B                   the continuing domain alone;
  C, both_stopped     none: the step refuses, and no station-domain run is frozen under the amendment.
A missing gate record also makes the step refuse. Before use the gate record is checked: the amendment, the gate script,
the launch script and this module equal the amendment freeze record; the registration and launch records are those the
gate record names; the record was written by the frozen gate script after the launch record; its reasons fit its case
and, in cases A and B, it lists the A report of every domain that continues; every evidence file it lists is unchanged;
it is older than the domain-run freeze record when that exists. A failed check raises; nothing falls back to two domains
or to one.
"""
from datetime import datetime
from pathlib import Path
import hashlib, json, re

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('usgs', 'ghcn')
AMENDMENT = 'protocol/single_domain_amendment_v01.json'
AMENDMENT_RECORD = 'protocol/single_domain_amendment_freeze_record_v01.json'
REGISTRATION = 'protocol/single_domain_amendment_registration_v01.json'
GATE_RECORD = 'protocol/single_domain_gate_record_v01.json'
GATE_SCRIPT = 'scripts/single_domain_gate_v01.py'
LAUNCH_SCRIPT = 'scripts/formal_launch_v01.py'
MODULE = 'scripts/station_domain_set_v01.py'
LAUNCH_RECORD = 'data/domains_v01/formal_launch_v01.json'
LAUNCH_LOG = 'data/domains_v01/formal_launches_v01.jsonl'
A_REPORT = 'data/domains_v01/{domain}/a_removed_v01.json'
DOMAIN_RUN_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
GATE_ID, LAUNCH_ID = 'single_domain_gate_record_v01', 'formal_launch_v01'
CASES = ('A', 'B', 'C', 'both_stopped', 'not_applicable')
WITH_REASONS = ('C', 'not_applicable')          # the cases whose record lists reasons; the others list none
STOP_RULES = ('fewer_than_8_worlds',)
STOP_BRANCHES = ('candidates', 'reserves')
OSF_URL = re.compile(r'^https://osf\.io/[a-z0-9]{5,}/?$')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def utc(text):
    """A UTC time written by isoformat() with the offset +00:00 (the form every record of the project uses)."""
    require(isinstance(text, str) and text.endswith('+00:00'), f'Not a UTC time ending in +00:00: {text!r}')
    return datetime.fromisoformat(text)


def amendment_state(root=ROOT):
    """The frozen amendment and its effective, remotely checked registration: (freeze record, registration record).
    Raises when the amendment is not frozen, a pinned file differs, or the registration record is missing, incomplete,
    out of order (freeze < registered <= effective <= remote check) or names other files than the remote check found."""
    root = Path(root)
    require((root / AMENDMENT_RECORD).is_file(), 'The single-domain amendment is not frozen: ' + AMENDMENT_RECORD + ' is missing')
    fr = json.loads((root / AMENDMENT_RECORD).read_text())
    pins = fr.get('files') or {}
    require(all(p in pins for p in (AMENDMENT, GATE_SCRIPT, LAUNCH_SCRIPT, MODULE)),
            'The amendment freeze record lacks the amendment, the gate script, the launch script or this module')
    changed = sorted(p for p, h in pins.items() if not (root / p).is_file() or file_sha(root / p) != h)
    require(not changed, 'Files differ from the amendment freeze record: ' + ', '.join(changed))
    require((root / REGISTRATION).is_file(), 'The amendment is not registered: ' + REGISTRATION + ' is missing')
    reg = json.loads((root / REGISTRATION).read_text())
    require(isinstance(reg.get('url'), str) and OSF_URL.match(reg['url']) is not None,
            'The registration record needs the URL of the OSF registration (https://osf.io/<id>)')
    files = reg.get('files') or {}
    require(files.get(AMENDMENT) == pins[AMENDMENT] and files.get(AMENDMENT_RECORD) == file_sha(root / AMENDMENT_RECORD),
            'The registration record does not name the frozen amendment and its freeze record with their SHA-256')
    remote = reg.get('remote_check') or {}
    require(remote.get('files') == files, 'The remote check of the registered files is missing or found other SHA-256')
    order = [utc(fr.get('created_utc')), utc(reg.get('registered_utc')), utc(reg.get('effective_utc')), utc(remote.get('verified_utc'))]
    require(order[0] < order[1] <= order[2] <= order[3],
            'Order required: amendment freeze < registration submitted <= registration effective <= remote check')
    return fr, reg


def launch_state(root=ROOT):
    """The launch record (a dict) when it names the current registration record and is later than its remote check."""
    root = Path(root)
    _, reg = amendment_state(root)
    require((root / LAUNCH_RECORD).is_file(), 'No launch record of the formal acquisitions: ' + LAUNCH_RECORD)
    launch = json.loads((root / LAUNCH_RECORD).read_text())
    named = launch.get('registration') or {}
    require(launch.get('record_id') == LAUNCH_ID and named.get('path') == REGISTRATION and named.get('sha256') == file_sha(root / REGISTRATION),
            'The launch record does not name the registration record of the amendment as it is now')
    require(utc(reg['remote_check']['verified_utc']) < utc(launch.get('created_utc')),
            'The launch record is not later than the remote check of the registration')
    return launch


def in_force(root=ROOT):
    """True when the launch record names a registration record of the amendment, after the checks of launch_state (which
    raise); False when there is no launch record or it names none."""
    root = Path(root)
    path = root / LAUNCH_RECORD
    if not path.is_file() or json.loads(path.read_text()).get('registration') is None:
        return False
    launch_state(root)
    return True


def gate_record(root=ROOT):
    """The checked gate record (a dict) of an amendment in force. Raises unless every check of the module docstring passes."""
    root = Path(root)
    fr, _ = amendment_state(root)
    launch = launch_state(root)
    require((root / GATE_RECORD).is_file(),
            'The amendment is in force and the gate has not decided: run python3 scripts/single_domain_gate_v01.py --write '
            'once, after both world builds and the A reports')
    rec = json.loads((root / GATE_RECORD).read_text())
    case = rec.get('case')
    require(rec.get('record_id') == GATE_ID and case in CASES, 'Not a record of the single-domain gate')
    require(rec.get('gate_script_sha256') == fr['files'][GATE_SCRIPT], 'The gate record was not written by the frozen gate script')
    require(rec.get('amendment_freeze_record_sha256') == file_sha(root / AMENDMENT_RECORD)
            and rec.get('registration_sha256') == file_sha(root / REGISTRATION) and rec.get('launch_record_sha256') == file_sha(root / LAUNCH_RECORD),
            'The gate record names another amendment freeze record, registration record or launch record')
    made = utc(rec.get('created_utc'))
    require(utc(launch['created_utc']) < made, 'The gate record is not later than the launch record')
    reasons = rec.get('reasons')
    require(isinstance(reasons, list) and bool(reasons) == (case in WITH_REASONS), f'The reasons of the gate record do not fit case {case}')
    evidence = rec.get('evidence') or {}
    require(evidence, 'The gate record lists no evidence files')
    changed = sorted(p for p, h in evidence.items() if not (root / p).is_file() or file_sha(root / p) != h)
    require(not changed, 'Evidence differs from the gate record: ' + ', '.join(changed))
    if (root / DOMAIN_RUN_RECORD).is_file():
        dr = json.loads((root / DOMAIN_RUN_RECORD).read_text())
        require(made < utc(dr.get('created_utc')), 'The gate record is not older than the domain-run freeze record')
    if case == 'B':
        q, s = rec.get('continuing_domain'), rec.get('stopped_domain')
        require(q in DOMAINS and s in DOMAINS and q != s, 'The gate record does not name one continuing and one stopped station domain')
        require(rec.get('stop_rule') in STOP_RULES and rec.get('stop_branch') in STOP_BRANCHES, 'The gate record names no admissible stop')
    continuing = DOMAINS if case == 'A' else (rec['continuing_domain'],) if case == 'B' else ()
    require(all(A_REPORT.format(domain=d) in evidence for d in continuing),
            f'The gate record of case {case} does not list the A report of every continuing domain')
    return rec


def continuing_domains(root=ROOT):
    """The station domains a later step works on: both when the amendment is not in force (the registered flow, whose
    steps then require both); otherwise by the checked gate record (module docstring), refusing in cases C and
    both_stopped and without a gate record."""
    root = Path(root)
    if not in_force(root):
        require(not (root / GATE_RECORD).exists(), 'A gate record exists although the amendment is not in force')
        return DOMAINS
    rec = gate_record(root)
    if rec['case'] in ('A', 'not_applicable'):
        return DOMAINS
    if rec['case'] == 'B':
        return (rec['continuing_domain'],)
    raise RuntimeError(f"The gate decided case {rec['case']}: no station-domain run is frozen under the amendment "
                       f"(reasons in {GATE_RECORD}); a continuation is a separate decision, reported as a deviation")


def among(domains, root=ROOT):
    """The given station domains that continue, in their order."""
    cont = continuing_domains(root)
    return tuple(d for d in domains if d in cont)


def section(root=ROOT):
    """What a later freeze record or manifest writes about the amendment (key station_domain_amendment): None when it is
    not in force; otherwise the gate's case and the paths and SHA-256 of the amendment, its freeze, registration, launch
    and gate records, with the domains and the stop in case B. Refuses where continuing_domains refuses."""
    root = Path(root)
    if not in_force(root):
        return None
    continuing_domains(root)
    rec = gate_record(root)
    reg = json.loads((root / REGISTRATION).read_text())
    entry = lambda p: dict(path=p, sha256=file_sha(root / p))
    out = dict(case=rec['case'], amendment=entry(AMENDMENT), amendment_freeze_record=entry(AMENDMENT_RECORD),
               registration=dict(entry(REGISTRATION), url=reg['url'], effective_utc=reg['effective_utc']),
               launch_record=entry(LAUNCH_RECORD), gate_record=dict(entry(GATE_RECORD), created_utc=rec['created_utc']))
    if rec['case'] == 'B':
        out.update(continuing_domain=rec['continuing_domain'], stopped_domain=rec['stopped_domain'],
                   stop_rule=rec['stop_rule'], stop_branch=rec['stop_branch'])
    return out


def pinned(root=ROOT):
    """Files a later freeze record pins in addition to its own when the amendment is in force (none otherwise)."""
    return [] if section(root) is None else [AMENDMENT, AMENDMENT_RECORD, REGISTRATION, LAUNCH_RECORD, GATE_RECORD]
