"""Second attempt of the station domains (protocol/station_second_attempt_v01.json): draft, not frozen.

What every script of the second attempt asks before it acts:
  rules_state()   the rules frozen (every pinned file unchanged) and their OSF registration recorded, effective and
                  remotely checked, in the order freeze < registered <= effective <= remote check;
  start_state()   the start record, written once by scripts/second_attempt_start_v01.py after those checks, naming the
                  registration record and the gate record of the first attempt as they are;
  admission(d)    the admission record of a station domain, written once by scripts/second_attempt_admit_v01.py after
                  the domain's acquisition, worlds and A report passed their checks; without it every later step
                  refuses the domain. A record that exists and fails its checks raises; nothing falls back.
  stopped(d)      the stop record of a station domain, written once by the formal world build when it ends with a
                  predefined stop (fewer than 8 worlds); None when the domain has no such record. A domain is decided
                  when it is admitted or stopped (decisions); it is never both.
SPEC gives per domain what the rules fix: where the acquisition is read from, the calendar shift, and where the worlds,
the build record and the A report of the second attempt are written.
"""
from datetime import datetime
from pathlib import Path
import json, platform

import station_domain_set_v01 as SD1   # helpers only (require, file_sha, utc, OSF_URL); frozen, unchanged

ROOT = Path(__file__).resolve().parents[1]
require, file_sha, utc, OSF_URL = SD1.require, SD1.file_sha, SD1.utc, SD1.OSF_URL
DOMAINS = ('usgs', 'ghcn')
RULES = 'protocol/station_second_attempt_v01.json'
FREEZE_RECORD = 'protocol/station_second_attempt_freeze_record_v01.json'
REGISTRATION = 'protocol/station_second_attempt_registration_v01.json'
START_RECORD = 'data/domains_v02/second_attempt_start_v01.json'
GATE_RECORD = 'protocol/single_domain_gate_record_v01.json'           # of the first attempt
ADMISSION = 'protocol/station_second_attempt_admission_{domain}_v01.json'
START_ID, ADMISSION_ID = 'second_attempt_start_v01', 'station_second_attempt_admission_{domain}_v01'
MODULE, START_SCRIPT, ADMIT_SCRIPT = 'scripts/station_second_attempt_v01.py', 'scripts/second_attempt_start_v01.py', 'scripts/second_attempt_admit_v01.py'
BUILDER, FROZEN_BUILDER, A_REPORT_SCRIPT = 'scripts/prepare_station_worlds_v02.py', 'scripts/prepare_station_worlds_v01.py', 'scripts/report_a_removed_v02.py'
PINNED = (RULES, MODULE, START_SCRIPT, BUILDER, 'scripts/ghcn_static_source_v01.py', 'scripts/acquire_ghcn_v02.py', A_REPORT_SCRIPT, ADMIT_SCRIPT,
          'scripts/station_domains_v02.py', 'scripts/second_attempt_input_pins_v01.py', 'scripts/invariance_test_station_v02.py')
SPEC = {
    'usgs': dict(design='protocol/usgs_design_v01.json', acquisition='data/domains_v01/usgs/acquisition', shift=0, values='request cache of the first attempt',
                 worlds='data/domains_v02/usgs/worlds', build_record='data/domains_v02/usgs/world_build_v02.json', a_report='data/domains_v02/usgs/a_removed_v02.json',
                 stop_record='data/domains_v02/usgs/world_build_stop_v02.json'),
    'ghcn': dict(design='protocol/ghcn_design_v01.json', acquisition='data/domains_v02/ghcn/acquisition', shift=61, values='static files',
                 static='data/domains_v02/ghcn/static', index='data/domains_v02/ghcn/index', invariance='data/domains_v02/ghcn/invariance_v02.json',
                 worlds='data/domains_v02/ghcn/worlds', build_record='data/domains_v02/ghcn/world_build_v02.json', a_report='data/domains_v02/ghcn/a_removed_v02.json',
                 stop_record='data/domains_v02/ghcn/world_build_stop_v02.json'),
}
MIN_WORLDS = 8
STOP_ID, STOP_RULES, STOP_BRANCHES = 'world_build_stop_v02_{domain}', ('fewer_than_8_worlds',), ('construction', 'leak_check')
# outputs of later steps: none may exist when the start record is written; those of a domain, when it is admitted
LATER_COMMON = ('protocol/tpami_domain_runs_freeze_record_v01.json',)
LATER_BY_DOMAIN = ('protocol/tpami_domain_input_pins_{domain}_v01.json', 'protocol/gradpred_domain_bundle_freeze_record_{domain}_v01.json',
                   'evidence/gradpred_domain_v01/{domain}', 'evidence/tpami_domain_v01/{domain}')


def environment():
    import numpy
    return dict(python=platform.python_version(), numpy=numpy.__version__, machine=platform.machine(), system=platform.system())


def later_outputs(root=ROOT, domain=None):
    root = Path(root)
    paths = [p.format(domain=d) for d in ((domain,) if domain else DOMAINS) for p in LATER_BY_DOMAIN] + ([] if domain else list(LATER_COMMON))
    return sorted(p for p in paths if (root / p).exists())


def rules_state(root=ROOT):
    """(freeze record, registration record) of the rules; raises when they are not frozen, a pinned file differs, or the
    registration record is missing, incomplete, out of order or names other files than its remote check found."""
    root = Path(root)
    require((root / FREEZE_RECORD).is_file(), 'The rules of the second attempt are not frozen: ' + FREEZE_RECORD + ' is missing')
    fr = json.loads((root / FREEZE_RECORD).read_text())
    pins = fr.get('files') or {}
    require(all(p in pins for p in PINNED), 'The freeze record of the second attempt lacks one of: ' + ', '.join(PINNED))
    changed = sorted(p for p, h in pins.items() if not (root / p).is_file() or file_sha(root / p) != h)
    require(not changed, 'Files differ from the freeze record of the second attempt: ' + ', '.join(changed))
    require(json.loads((root / RULES).read_text()).get('status', '').startswith('frozen'), 'The rules of the second attempt are a draft')
    require((root / REGISTRATION).is_file(), 'The second attempt is not registered: ' + REGISTRATION + ' is missing')
    reg = json.loads((root / REGISTRATION).read_text())
    require(isinstance(reg.get('url'), str) and OSF_URL.match(reg['url']) is not None, 'The registration record needs the URL of the OSF registration (https://osf.io/<id>)')
    files = reg.get('files') or {}
    require(files.get(RULES) == pins[RULES] and files.get(FREEZE_RECORD) == file_sha(root / FREEZE_RECORD),
            'The registration record does not name the frozen rules and their freeze record with their SHA-256')
    remote = reg.get('remote_check') or {}
    require(remote.get('files') == files, 'The remote check of the registered files is missing or found other SHA-256')
    order = [utc(fr.get('created_utc')), utc(reg.get('registered_utc')), utc(reg.get('effective_utc')), utc(remote.get('verified_utc'))]
    require(order[0] < order[1] <= order[2] <= order[3], 'Order required: freeze of the rules < registration submitted <= registration effective <= remote check')
    return fr, reg


def gate_of_first_attempt(root=ROOT):
    """The gate record of the first attempt as the rules name it (path, SHA-256, case)."""
    root = Path(root)
    named = json.loads((root / RULES).read_text())['first_attempt']['gate_record']
    require(named['path'] == GATE_RECORD and (root / GATE_RECORD).is_file(), 'The gate record of the first attempt is missing: ' + GATE_RECORD)
    require(file_sha(root / GATE_RECORD) == named['sha256'], 'The gate record of the first attempt differs from the one the rules name')
    require(json.loads((root / GATE_RECORD).read_text()).get('case') == named['case'], 'The gate record holds another case than the rules name')
    return named


def start_state(root=ROOT):
    """The start record (a dict); raises when it is missing or does not name the registration record and the gate record
    of the first attempt as they are, or is not later than the remote check of the registration."""
    root = Path(root)
    fr, reg = rules_state(root)
    require((root / START_RECORD).is_file(), 'The second attempt has not started: ' + START_RECORD + ' is missing')
    start = json.loads((root / START_RECORD).read_text())
    named = start.get('registration') or {}
    require(start.get('record_id') == START_ID and named.get('path') == REGISTRATION and named.get('sha256') == file_sha(root / REGISTRATION),
            'The start record does not name the registration record of the second attempt as it is now')
    require(utc(reg['remote_check']['verified_utc']) < utc(start.get('created_utc')), 'The start record is not later than the remote check of the registration')
    gate = gate_of_first_attempt(root)
    require((start.get('gate_record') or {}).get('sha256') == gate['sha256'], 'The start record names another gate record of the first attempt')
    return start


def stopped(domain, root=ROOT):
    """The stop record of a domain (a dict) after its checks, or None when the domain has none: written by the pinned
    builder after the start record, with a predefined stop, and neither worlds nor an admission record beside it."""
    root = Path(root)
    require(domain in DOMAINS, f'Unknown station domain: {domain}')
    path = root / SPEC[domain]['stop_record']
    if not path.exists():
        return None
    start = start_state(root)
    fr, _ = rules_state(root)
    rec = json.loads(path.read_text())
    require(rec.get('record_id') == STOP_ID.format(domain=domain) and rec.get('domain') == domain, 'Not the stop record of ' + domain)
    require(rec.get('builder_sha256') == fr['files'][BUILDER], 'The stop record was not written by the frozen builder')
    require(rec.get('start_record_sha256') == file_sha(root / START_RECORD) and utc(start['created_utc']) < utc(rec.get('finished_utc')),
            'The stop record does not follow the start record as it is')
    require(rec.get('stop_rule') in STOP_RULES and rec.get('stop_branch') in STOP_BRANCHES, 'The stop record names no predefined stop')
    require(not (root / SPEC[domain]['worlds']).exists() and not (root / ADMISSION.format(domain=domain)).exists(),
            f'The domain {domain} has a stop record and worlds or an admission record')
    return rec


def admission(domain, root=ROOT):
    """The admission record of a domain after its checks: written by the pinned admission script after the start record,
    for worlds of the second attempt, with every evidence file unchanged."""
    root = Path(root)
    require(domain in DOMAINS, f'Unknown station domain: {domain}')
    start = start_state(root)
    fr, _ = rules_state(root)
    path = root / ADMISSION.format(domain=domain)
    require(not (root / SPEC[domain]['stop_record']).exists(), f"The domain {domain} has stopped in the second attempt: {SPEC[domain]['stop_record']}")
    require(path.is_file(), f'The domain {domain} is not admitted to the second attempt: {ADMISSION.format(domain=domain)} is missing')
    rec = json.loads(path.read_text())
    require(rec.get('record_id') == ADMISSION_ID.format(domain=domain) and rec.get('domain') == domain, 'Not the admission record of ' + domain)
    require(rec.get('admit_script_sha256') == fr['files'][ADMIT_SCRIPT], 'The admission record was not written by the frozen admission script')
    require(rec.get('start_record_sha256') == file_sha(root / START_RECORD) and utc(start['created_utc']) < utc(rec.get('created_utc')),
            'The admission record does not follow the start record as it is')
    keys = rec.get('world_keys') or []
    require(len(keys) >= MIN_WORLDS and keys == sorted(set(keys)), 'The admission record lists fewer than 8 worlds or an unordered list')
    evidence = rec.get('evidence') or {}
    require(SPEC[domain]['worlds'] + '/manifest.json' in evidence and SPEC[domain]['a_report'] in evidence, 'The admission record lacks the worlds manifest or the A report')
    changed = sorted(p for p, h in evidence.items() if not (root / p).is_file() or file_sha(root / p) != h)
    require(not changed, 'Evidence of the admission record changed: ' + ', '.join(changed))
    return rec


def admitted(root=ROOT):
    """The station domains admitted so far, in the order of DOMAINS. An admission record that fails its checks raises."""
    root = Path(root)
    return tuple(d for d in DOMAINS if (root / ADMISSION.format(domain=d)).is_file() and admission(d, root))


def decisions(root=ROOT):
    """{domain: 'admitted', 'stopped' or None} after the checks of the records that exist."""
    root = Path(root)
    out = {}
    for d in DOMAINS:
        if stopped(d, root) is not None:
            out[d] = 'stopped'
        elif (root / ADMISSION.format(domain=d)).is_file():
            admission(d, root)
            out[d] = 'admitted'
        else:
            out[d] = None
    return out


def pinned_records(root=ROOT, domains=()):
    """Records a later freeze pins: rules, their freeze and registration records, the start record, the gate record of
    the first attempt and the admission records of the given domains."""
    return [RULES, FREEZE_RECORD, REGISTRATION, START_RECORD, GATE_RECORD] + [ADMISSION.format(domain=d) for d in domains]
