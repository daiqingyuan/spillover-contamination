"""Input pins of a station domain admitted after the freeze of the domain-run design (second attempt of the station
domains, protocol/station_second_attempt_v01.json, progress_by_domain.run_design): draft, not frozen.

The domain-run design, the domain analysis plan and their scripts are frozen once, when the first station domain is
admitted (scripts/freeze_tpami_domain_runs_v01.py); the design then holds the input pins of the domains admitted by
then. A domain admitted later adds one record, written here once and exclusively:
protocol/tpami_domain_input_pins_<domain>_v01.json, with the same three pins the design holds for a domain (SHA-256 of
the worlds manifest, of every world_metadata.json and of the acquisition's candidates.json), computed by the same
function with the same checks (freeze_tpami_domain_runs_v01.domain_pins: the frozen station design, formal and built
worlds of that design, every world file equal to its manifest). No rule changes with the record.
Checks before writing: the second attempt has started and the domain is admitted; the design is frozen, equals its
freeze record and does not pin this domain; the freeze script is the one the freeze record pins; the design names the
worlds and the acquisition the rules fix; the pinned worlds manifest and candidate file are those the admission names;
no record of this domain yet, and no output of a later step of the domain (bundle freeze record, prediction archive,
training evidence).
Afterwards the runner reads the pins from the record (run_tpami_domain_v01.later_pins) and every later step checks the
record against the admission (station_domains_v02.input_pins).
Usage (project root): python3 scripts/second_attempt_input_pins_v01.py --domain {usgs,ghcn} [--write]
Without --write the checks run and the pins are printed; nothing is written.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA
import station_domains_v02 as DS
import freeze_tpami_domain_runs_v01 as FR

require, file_sha = SA.require, SA.file_sha
SCRIPT = 'scripts/second_attempt_input_pins_v01.py'
FREEZE_SCRIPT = 'scripts/freeze_tpami_domain_runs_v01.py'


def check(domain, root=ROOT):
    """Every check; returns the record without its time. Raises on the first failure."""
    root = Path(root)
    require(DS.started(root), 'The second attempt has not started')
    adm = SA.admission(domain, root)
    path = DS.INPUT_PINS.format(domain=domain)
    require(not (root / path).exists(), 'The record of input pins exists; it stands and is not written again: ' + path)
    require((root / FR.RECORD).is_file(), 'The domain-run design is not frozen: ' + FR.RECORD + ' is missing')
    fr = json.loads((root / FR.RECORD).read_text())
    require(file_sha(root / FR.DESIGN) == fr['design']['sha256'], 'The domain-run design differs from its freeze record')
    require(fr['files'].get(FREEZE_SCRIPT) == file_sha(root / FREEZE_SCRIPT), 'The freeze script differs from the freeze record of the domain runs')
    design = json.loads((root / FR.DESIGN).read_text())
    require(design['status'].startswith('frozen') and design['input_pins'].get(domain) is None,
            f'The frozen design already pins the worlds of {domain}: no record of input pins is written')
    DS.check_design_paths(design, (domain,))
    later = [p for p in SA.later_outputs(root, domain) if p != path]
    require(not later, 'Outputs of later steps of this domain exist: ' + ', '.join(later))
    pins, n = FR.domain_pins(root, design, domain)
    spec = SA.SPEC[domain]
    require(pins['manifest_sha256'] == adm['evidence'][spec['worlds'] + '/manifest.json'] and sorted(pins['world_metadata_sha256']) == adm['world_keys']
            and pins['candidates_sha256'] == adm['evidence'].get(spec['acquisition'] + '/candidates.json'),
            f'The worlds or the candidate file of {domain} are not those its admission names')
    entry = lambda p: dict(path=p, sha256=file_sha(root / p))
    return dict(record_id=DS.PINS_ID.format(domain=domain), domain=domain, design_sha256=fr['design']['sha256'],
                run_freeze_record_sha256=file_sha(root / FR.RECORD), input_pins=pins, worlds=n, world_keys=adm['world_keys'],
                admission=entry(SA.ADMISSION.format(domain=domain)), start_record=entry(SA.START_RECORD),
                script_sha256=file_sha(root / SCRIPT), freeze_script_sha256=file_sha(root / FREEZE_SCRIPT),
                note=('Input pins of a station domain admitted after the freeze of the domain-run design: the same pins, computed by the '
                      'same function, as the design holds for a domain pinned at the freeze. No rule of the design, of the domain analysis '
                      'plan or of the second attempt changes with this record.'))


def write(domain, root=ROOT, now=None):
    root = Path(root)
    rec = dict(check(domain, root), created_utc=(now or datetime.now(timezone.utc)).isoformat())
    fr = json.loads((root / FR.RECORD).read_text())
    adm = SA.admission(domain, root)
    require(SA.utc(fr['created_utc']) < SA.utc(rec['created_utc']) and SA.utc(adm['created_utc']) < SA.utc(rec['created_utc']),
            'The record of input pins must follow the freeze of the design and the admission')
    fd = os.open(root / DS.INPUT_PINS.format(domain=domain), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(rec, indent=1) + '\n')
    DS.input_pins(domain, root)          # the record as every later step will read it
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=SA.DOMAINS)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args(argv)
    rec = write(a.domain) if a.write else check(a.domain)
    print(json.dumps(dict(domain=rec['domain'], worlds=rec['worlds'], manifest_sha256=rec['input_pins']['manifest_sha256'],
                          candidates_sha256=rec['input_pins']['candidates_sha256']), indent=1))
    print('Record of input pins written.' if a.write else 'Checks passed; nothing was written. Run with --write once.')


if __name__ == '__main__':
    main()
