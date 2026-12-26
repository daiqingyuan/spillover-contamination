"""Station domains a later step works on: by the rules of the first attempt or of the second. Draft, not frozen.

Every step after world building asks this module: the freeze of the domain runs, the bundles of the emulation and
training sessions and their freeze records, scoring, verification, the evaluation of the auditor methods.

Second attempt not started (no start record, data/domains_v02/second_attempt_start_v01.json): the registered flow and
the single-domain amendment apply. Every function answers as scripts/station_domain_set_v01.py does, and name() leaves
every name as it is.

Second attempt started (protocol/station_second_attempt_v01.json, progress_by_domain): each station domain goes through
the later steps on its own.
  select(domain)    a step names the one station domain it works on; the domain must be admitted
                    (station_second_attempt_v01.admission: start record, registered rules, every evidence file of the
                    admission unchanged, no stop record);
  among(domains)    the selected domain alone, after check_domain; a step that has selected none refuses;
  check_domain      the admission again and, once the domain-run design is frozen, the input pins of the domain
                    (input_pins): those of the design or, for a domain admitted after that freeze, of its record of
                    input pins; either way the pinned worlds manifest and candidate file are those the admission names;
  freeze_domains    the domains whose input pins the freeze of the domain-run design fills: every domain admitted by
                    then, at least one. The design is frozen once; a domain admitted later adds its record of input
                    pins (scripts/second_attempt_input_pins_v01.py) and changes no rule;
  name(path)        the names of the files a step writes or reads per domain carry the selected domain before the
                    version (x_v01.json becomes x_<domain>_v01.json): bundles, their manifests and freeze records, the
                    registration record of a prediction archive. Without a selected domain a name is unchanged;
  section, pinned   what a later record writes about the rules it ran under (under the key section_key) and the
                    records it pins: the rules, their freeze and registration records, the start record, the gate
                    record of the first attempt, the admission records and the records of input pins of its domains;
  evaluation_domains   the station domains of an evaluation over both (auditor methods): requires every station domain
                    to be decided, admitted or stopped, and returns the admitted ones.
A check that fails raises; nothing falls back to the other set of rules.
"""
from pathlib import Path, PurePosixPath
import json

import station_domain_set_v01 as SD1      # first attempt: registered flow and single-domain amendment (frozen, unchanged)
import station_second_attempt_v01 as SA   # second attempt: rules, start record, admissions, stops

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = SD1.DOMAINS
require, file_sha, utc, OSF_URL = SD1.require, SD1.file_sha, SD1.utc, SD1.OSF_URL
GATE_RECORD = SD1.GATE_RECORD
RUN_DESIGN = 'protocol/tpami_domain_runs_design_v01.json'
RUN_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
INPUT_PINS = 'protocol/tpami_domain_input_pins_{domain}_v01.json'
PINS_ID = 'tpami_domain_input_pins_{domain}_v01'
PINS_SCRIPT = 'scripts/second_attempt_input_pins_v01.py'
PIN_KEYS = ('manifest_sha256', 'world_metadata_sha256', 'candidates_sha256')
VERSION = '_v01'
SELECTED = dict(domain=None)              # the station domain of this step (second attempt); set by select


def started(root=ROOT):
    """True when the second attempt has started: its start record exists and passes its checks (which raise)."""
    root = Path(root)
    if not (root / SA.START_RECORD).exists():
        return False
    SA.start_state(root)
    return True


def select(domain, root=ROOT):
    """Name the station domain this step works on (second attempt only; the domain must be admitted). None clears it."""
    if domain is None:
        SELECTED['domain'] = None
        return None
    require(domain in DOMAINS, f'Unknown station domain: {domain}')
    require(started(root), 'A step names its station domain in the second attempt only: its start record is missing')
    SA.admission(domain, root)
    SELECTED['domain'] = domain
    return domain


def selected():
    return SELECTED['domain']


def name(path):
    """The name of a file that exists once per station domain: the selected domain is put before the version of the file
    name (x_v01.json -> x_<domain>_v01.json); the folders of the path are unchanged. Without a selected domain: path."""
    return name_for(path, SELECTED['domain'])


def name_for(path, domain):
    """name() for a given station domain (None: the path as it is)."""
    if domain is None:
        return path
    require(domain in DOMAINS, f'Unknown station domain: {domain}')
    p = PurePosixPath(str(path))
    head, sep, tail = p.name.rpartition(VERSION)
    require(sep == VERSION and p.name.count(VERSION) == 1, f'No single version {VERSION} in the file name: {p.name}')
    out = str(p.with_name(f'{head}_{domain}{VERSION}{tail}'))
    return Path(out) if isinstance(path, Path) else out


def admission_record(domain):
    """The path of the admission record of a station domain (second attempt)."""
    require(domain in DOMAINS, f'Unknown station domain: {domain}')
    return SA.ADMISSION.format(domain=domain)


def check_design_paths(design, domains):
    """The domain-run design names, for each given domain, the worlds and the acquisition the rules of the second
    attempt fix (station_second_attempt_v01.SPEC)."""
    for d in domains:
        spec = SA.SPEC[d]
        require(design['domains'][d]['worlds'] == spec['worlds'] and design['domains'][d]['acquisition'] == spec['acquisition'],
                f'The domain-run design names other worlds or another acquisition of {d} than the rules of the second attempt')


def input_pins(domain, root=ROOT, adm=None):
    """(pins, source) of an admitted domain under the frozen domain-run design: the pins of the design (source: the
    design) when the freeze filled them, otherwise those of the domain's record of input pins (source: the record),
    which must be the record of this domain, written by the pinned script after the freeze and after the admission, and
    name the design, its freeze record and the admission record as they are. Either way the design names the worlds and
    the acquisition the rules of the second attempt fix, and the pinned worlds manifest and candidate file are those
    the admission names."""
    root = Path(root)
    adm = adm or SA.admission(domain, root)
    require((root / RUN_RECORD).is_file(), 'The domain-run design is not frozen: ' + RUN_RECORD + ' is missing')
    fr = json.loads((root / RUN_RECORD).read_text())
    require(file_sha(root / RUN_DESIGN) == fr['design']['sha256'], 'The domain-run design differs from its freeze record')
    design, spec = json.loads((root / RUN_DESIGN).read_text()), SA.SPEC[domain]
    check_design_paths(design, (domain,))
    pins, path = design['input_pins'].get(domain), INPUT_PINS.format(domain=domain)
    if pins is not None:
        require(not (root / path).exists(), f'The design pins the worlds of {domain} and a record of input pins exists as well: {path}')
        require(utc(adm['created_utc']) < utc(fr['created_utc']), f'The design pins the worlds of {domain} from before its admission')
        source = RUN_DESIGN
    else:
        require((root / path).is_file(), f'The domain {domain} was admitted after the freeze of the domain-run design and has no record of '
                                         f'input pins: python3 {PINS_SCRIPT} --domain {domain}')
        rec = json.loads((root / path).read_text())
        rules, _ = SA.rules_state(root)
        require(rec.get('record_id') == PINS_ID.format(domain=domain) and rec.get('domain') == domain, f'Not the record of input pins of {domain}: {path}')
        require(rec.get('script_sha256') == rules['files'].get(PINS_SCRIPT), 'The record of input pins was not written by the pinned script')
        require(rec.get('design_sha256') == fr['design']['sha256'] and rec.get('run_freeze_record_sha256') == file_sha(root / RUN_RECORD),
                f'The input pins of {domain} name another design or freeze record of the domain runs')
        require((rec.get('admission') or {}).get('sha256') == file_sha(root / SA.ADMISSION.format(domain=domain)),
                f'The input pins of {domain} name another admission record')
        require(utc(fr['created_utc']) < utc(rec.get('created_utc')) and utc(adm['created_utc']) < utc(rec['created_utc']),
                'The record of input pins must follow the freeze of the design and the admission')
        pins, source = rec.get('input_pins'), path
    require(isinstance(pins, dict) and sorted(pins) == sorted(PIN_KEYS) and isinstance(pins['world_metadata_sha256'], dict),
            f'The input pins of {domain} are malformed')
    require(pins['manifest_sha256'] == adm['evidence'][spec['worlds'] + '/manifest.json']
            and sorted(pins['world_metadata_sha256']) == adm['world_keys']
            and pins['candidates_sha256'] == adm['evidence'].get(spec['acquisition'] + '/candidates.json'),
            f'The pinned worlds or candidate file of {domain} are not those its admission names')
    return pins, source


def check_domain(domain, root=ROOT):
    """(admission, pins or None) of a domain in the second attempt: the admission after its checks and, once the
    domain-run design is frozen, the input pins after theirs."""
    root = Path(root)
    adm = SA.admission(domain, root)
    if not (root / RUN_RECORD).is_file():
        return adm, None
    return adm, input_pins(domain, root, adm)[0]


def among(domains, root=ROOT):
    """The given station domains a later step works on, in their order: by the first attempt's rules while the second
    has not started; afterwards the selected domain alone."""
    root = Path(root)
    if not started(root):
        return SD1.among(domains, root)
    domain = SELECTED['domain']
    require(domain is not None, 'The second attempt runs each later step for one station domain: name it (--domain)')
    check_domain(domain, root)
    return tuple(d for d in domains if d == domain)


def freeze_domains(domains, root=ROOT):
    """The given station domains whose input pins the freeze of the domain-run design fills."""
    root = Path(root)
    if not started(root):
        return SD1.among(domains, root)
    admitted = SA.admitted(root)
    out = tuple(d for d in domains if d in admitted)
    require(out, 'No station domain is admitted to the second attempt: the domain-run design is frozen once the first one is')
    return out


def scope(root, domains):
    if domains is not None:
        return tuple(domains)
    require(SELECTED['domain'] is not None, 'The second attempt runs each later step for one station domain: name it (--domain)')
    return (SELECTED['domain'],)


def section_key(root=ROOT):
    """The key under which a later record or manifest writes section()."""
    return 'station_second_attempt' if started(root) else 'station_domain_amendment'


def section(root=ROOT, domains=None):
    """What a later freeze record or manifest writes about the rules it ran under. First attempt: the section of the
    single-domain amendment (None when that amendment is not in force). Second attempt: case 'second_attempt', the
    domains of the step (the selected one, or those given), and the paths and SHA-256 of the rules, their freeze and
    registration records, the start record, the gate record of the first attempt, the admission record of each domain
    and, where a domain has one, its record of input pins."""
    root = Path(root)
    if not started(root):
        return SD1.section(root)
    domains = scope(root, domains)
    _, reg = SA.rules_state(root)
    start = SA.start_state(root)
    entry = lambda p: dict(path=p, sha256=file_sha(root / p))
    out = dict(case='second_attempt', domains=list(domains), rules=entry(SA.RULES), rules_freeze_record=entry(SA.FREEZE_RECORD),
               registration=dict(entry(SA.REGISTRATION), url=reg['url'], effective_utc=reg['effective_utc']),
               start_record=dict(entry(SA.START_RECORD), created_utc=start['created_utc']),
               first_attempt_gate_record=entry(SA.GATE_RECORD), admissions={}, input_pin_records={})
    for d in domains:
        adm = SA.admission(d, root)
        out['admissions'][d] = dict(entry(SA.ADMISSION.format(domain=d)), created_utc=adm['created_utc'], world_keys=adm['world_keys'],
                                    worlds_left_out=adm['worlds_left_out'])
        if (root / INPUT_PINS.format(domain=d)).is_file():
            out['input_pin_records'][d] = entry(INPUT_PINS.format(domain=d))
    return out


def pinned(root=ROOT, domains=None):
    """Files a later freeze record pins in addition to its own."""
    root = Path(root)
    if not started(root):
        return SD1.pinned(root)
    domains = scope(root, domains)
    return SA.pinned_records(root, domains) + [INPUT_PINS.format(domain=d) for d in domains if (root / INPUT_PINS.format(domain=d)).is_file()]


def evaluation_domains(root=ROOT):
    """(station domains, rule) of an evaluation that covers the station domains together. First attempt: the domains
    that continue under the single-domain rule (none in cases C and both_stopped). Second attempt: every station domain
    must be decided, admitted or stopped; the admitted ones are returned."""
    root = Path(root)
    if not started(root):
        rule = dict(in_force=bool(SD1.in_force(root)))
        if rule['in_force']:
            rule['case'] = SD1.gate_record(root)['case']
            cont = () if rule['case'] in ('C', 'both_stopped') else tuple(SD1.continuing_domains(root))
        else:
            cont = tuple(SD1.continuing_domains(root))
        rule['continuing'] = list(cont)
        return cont, rule
    decided = SA.decisions(root)
    open_ = [d for d in DOMAINS if decided[d] is None]
    require(not open_, 'Station domains of the second attempt without an admission or a stop record: ' + ', '.join(open_))
    cont = tuple(d for d in DOMAINS if decided[d] == 'admitted')
    return cont, dict(second_attempt=True, decisions=decided, continuing=list(cont))
