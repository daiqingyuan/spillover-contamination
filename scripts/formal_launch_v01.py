"""Start a formal station-domain acquisition (USGS or GHCN) through the launch record of the single-domain amendment
(protocol/single_domain_amendment_v01.json, condition B0). The frozen acquisition scripts run unchanged.

The first call, for either domain, writes data/domains_v01/formal_launch_v01.json once (created exclusively, so two
simultaneous first calls cannot both write it): its UTC time and, when the registration record of the amendment exists,
that record's path and SHA-256 after it has been checked (scripts/station_domain_set_v01.amendment_state: frozen
amendment, effective registration, remote check of the registered files). Without a registration record the field is null
and the amendment does not apply; a registration record that exists but fails the check stops the launch, so that it is
corrected or moved aside before any formal request. Later calls read the record and never change it.
Every call, first or later, appends one line to data/domains_v01/formal_launches_v01.jsonl (UTC time, domain, arguments,
SHA-256 of the launch record) and then replaces this process with the frozen acquisition script (os.execv, same arguments
and environment; the USGS key stays in the environment and is written nowhere).
Usage (project root): timeout 170 python3 scripts/formal_launch_v01.py {usgs,ghcn} -- --mode formal --out <acquisition folder>
       python3 scripts/formal_launch_v01.py --record-only        (writes the launch record if absent and prints it)
"""
from datetime import datetime, timezone
from pathlib import Path
import json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM

SCRIPTS = dict(usgs='scripts/acquire_usgs_v01.py', ghcn='scripts/acquire_ghcn_v01.py')
require = AM.require


def launch_record(root=ROOT, now=None):
    """The launch record: written once on the first call (exclusive create), read on every later call."""
    root = Path(root)
    path = root / AM.LAUNCH_RECORD
    if path.exists():
        return json.loads(path.read_text())
    registration = None
    if (root / AM.REGISTRATION).exists():
        AM.amendment_state(root)            # raises: a registration record that fails its checks stops the launch
        reg = json.loads((root / AM.REGISTRATION).read_text())
        registration = dict(path=AM.REGISTRATION, sha256=AM.file_sha(root / AM.REGISTRATION), url=reg['url'],
                            effective_utc=reg['effective_utc'], verified_utc=reg['remote_check']['verified_utc'])
    rec = dict(record_id=AM.LAUNCH_ID, created_utc=(now or datetime.now(timezone.utc)).isoformat(), registration=registration,
               note=('Written once, before the first formal request of either station domain; every formal acquisition is started '
                     'through scripts/formal_launch_v01.py, which reads this record and never changes it. registration is null when '
                     'the single-domain amendment was not registered and checked by then; the amendment then does not apply.'))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:                 # written by a simultaneous first call
        return json.loads(path.read_text())
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(rec, indent=1) + '\n')
    return rec


def mode_of(args):
    return args[args.index('--mode') + 1] if '--mode' in args[:-1] else None


def launch(domain, args, root=ROOT, execv=os.execv, now=None):
    """Launch record first, then one line of the launch log, then the frozen acquisition script in place of this process.
    now (tests only) stands for the current time."""
    root = Path(root)
    require(domain in SCRIPTS, f'Unknown station domain: {domain}')
    require(mode_of(list(args)) == 'formal', 'Only formal acquisitions are started through the launch record (--mode formal)')
    t = now or datetime.now(timezone.utc)
    launch_record(root, t)
    line = dict(utc=t.isoformat(), domain=domain, args=list(args), launch_record_sha256=AM.file_sha(root / AM.LAUNCH_RECORD))
    with open(root / AM.LAUNCH_LOG, 'a') as f:
        f.write(json.dumps(line) + '\n')
    script = str(root / SCRIPTS[domain])
    execv(sys.executable, [sys.executable, script] + list(args))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv == ['--record-only']:
        print(json.dumps(launch_record(ROOT), indent=1))
        return
    require(len(argv) >= 2 and argv[1] == '--', 'Usage: formal_launch_v01.py {usgs,ghcn} -- <arguments of the acquisition script>')
    launch(argv[0], argv[2:], ROOT)


if __name__ == '__main__':
    main()
