"""Freeze records of the later scripts of the station-domain gradient predictions, and the check of those records.

Design: protocol/gradpred_domain_prediction_design_v01.json (frozen 2026-11-11), freeze.later_scripts: the bundle builder
of the formal emulation sessions, the prediction scoring script and the comparison script are written after the freeze of
the design, and each is frozen with its own record before it is used (the builder before the bundle is built, the scorer
before any emulated forecast is scored, the comparison script before the archive manifests are registered).

A record pins the script, the two designs (prediction design, domain-run design) and every file the script's process can
load or read: the project modules reachable from the script through import statements anywhere in their code (import
closure: statements inside functions and calls of importlib.import_module or __import__ with a literal name included, and
the two runner modules that designs() imports by name) and, per kind, the inputs it reads (the builder: every file of the
bundle and the worlds manifests of the station domains that continue, scripts/station_domains_v02.among; when the
single-domain amendment is in force, also its amendment, freeze, registration, launch and gate records; under the second
attempt of the station domains, the rules, their freeze and registration records, the start record, the gate record of
the first attempt, the admission record of the domain and its record of input pins when it has one). The project modules are the flat files scripts/<name>.py: a relative import, an
imported package inside scripts/ or a module file that is a link refuses the closure. When a record is written, every
earlier record must be older and every file that an earlier freeze record pins must equal that pin (every value an
earlier record pins must be a SHA-256); the earlier records themselves are pinned in it.

check(kind) is called by the frozen scripts before they run. The record must have every field of a record of its kind,
SHA-256 values only, exactly the earlier records its kind relies on, each older than the record, and no pinned file that
is a link; the script, the two designs, every file and every earlier record named in the record must be unchanged, and
the import closure computed again from the current files (with the inputs, when the builder checks its own record) must be
pinned. Every module loaded in the process whose path, as imported or with links resolved, lies in the project folder
must be a pinned file (check_loaded, called again before anything is written, after the modules a script imports inside
its functions are loaded). Files are matched by file identity (device and inode): the project reached through a link or
a case alias of a folder outside it is the same project. A module whose path inside the project has a link on it (the
file or a folder above it) is refused wherever the link points. Files in a folder of the Python environment (prefixes and
site-packages of the interpreter, a virtual environment inside the project folder included) are not project files, unless
their path as imported lies in the project outside such a folder. Test modules (test_*.py, conftest.py) are excepted only
while pytest runs a test (pytest loaded and PYTEST_CURRENT_TEST set). Folder identities are looked up afresh in every
call; a check assumes that no folder is re-mounted or re-linked while it runs. A script that relies on the record of
another kind (the scorer on the builder's and the comparison script's, the comparison script on the scorer's) checks it
with loaded=False.

CONFIG holds the names of the chain whose scripts are running: STATION, or WIND while the wind variants run (they set it
for the duration of their run). The wind chain (protocol/wind_runs_design_v01.json predictions_before_training,
later_scripts) has its own records; its earlier records add the wind design and the station runs, and for each kind the
record of the station script of that kind, whose code the wind variant calls.
Second attempt of the station domains (protocol/station_second_attempt_v01.json; started when its start record
exists): each station domain goes through the later steps on its own. The bundle builder is then frozen once per station
domain, because its inputs are the worlds and records of that domain: the record carries the domain in its name
(record_path, protocol/gradpred_domain_bundle_freeze_record_<domain>_v01.json; --domain names the domain). The scoring
and comparison scripts read no input of a domain when they are frozen; they are frozen once, before their first use, and
check the bundle record of the domain they run for. The wind record of the bundle builder relies on the bundle record of
every station domain that has one when it is written (at least one), and names them.
Usage (project root): python3 scripts/freeze_gradpred_domain_later_v01.py [--chain wind] [--domain {usgs,ghcn}] {bundle,scoring,comparison}
Writes the record of that kind once. It refuses when the record exists, when a design is not frozen, or when a file
differs from an earlier freeze record.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import argparse, ast, hashlib, importlib, json, os, site, sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import station_domains_v02 as AM

KINDS = ('bundle', 'scoring', 'comparison')
LABELS = dict(bundle='bundle builder', scoring='scoring script', comparison='comparison script')
SCRIPT_FIELD = dict(bundle='builder_sha256', scoring='script_sha256', comparison='script_sha256')
PREDICTION_FREEZE = 'protocol/gradpred_domain_prediction_freeze_record_v01.json'
STATION = dict(
    name='station',
    scripts=dict(bundle='scripts/build_gradpred_domain_colab_v01.py', scoring='scripts/score_gradpred_domain_v01.py',
                 comparison='scripts/analyze_gradpred_domain_v01.py'),
    records=dict(bundle='protocol/gradpred_domain_bundle_freeze_record_v01.json',
                 scoring='protocol/gradpred_domain_scoring_freeze_record_v01.json',
                 comparison='protocol/gradpred_domain_comparison_freeze_record_v01.json'),
    domain_module='run_tpami_domain_v01',                       # its DESIGN_SHA pins the frozen domain-run design
    domain_freeze='protocol/tpami_domain_runs_freeze_record_v01.json',
    # single fields of the domain-run freeze record (scripts/freeze_tpami_domain_runs_v01.py: RUNNER, ANALYSIS, PLAN)
    domain_fields=dict(runner_sha256='scripts/run_tpami_domain_v01.py', analysis_script_sha256='scripts/analyze_tpami_domain_v01.py',
                       plan_sha256='protocol/tpami_domain_analysis_plan_v01.json'),
    earlier=(PREDICTION_FREEZE, 'protocol/usgs_freeze_record_v01.json', 'protocol/ghcn_freeze_record_v01.json',
             'protocol/tpami_main_wiki_freeze_record_v01.json', 'protocol/gradpred_wiki_freeze_record_v01.json',
             'protocol/gradpred_wiki_amendment_a_freeze_record_v01.json'),
    builder_files='FILES',                                      # attribute of the builder module: the files of the bundle
)
WIND = dict(
    name='wind',
    scripts=dict(bundle='scripts/build_gradpred_wind_colab_v01.py', scoring='scripts/score_gradpred_wind_v01.py',
                 comparison='scripts/analyze_gradpred_wind_v01.py'),
    records=dict(bundle='protocol/gradpred_wind_bundle_freeze_record_v01.json',
                 scoring='protocol/gradpred_wind_scoring_freeze_record_v01.json',
                 comparison='protocol/gradpred_wind_comparison_freeze_record_v01.json'),
    domain_module='run_tpami_wind_v01',
    domain_freeze='protocol/wind_runs_freeze_record_v01.json',
    domain_fields=dict(runner_sha256='scripts/run_tpami_wind_v01.py', analysis_script_sha256='scripts/analyze_tpami_wind_v01.py',
                       plan_sha256='protocol/wind_analysis_plan_v01.json'),
    other_fields={STATION['domain_freeze']: STATION['domain_fields']},
    earlier=STATION['earlier'] + ('protocol/wind_freeze_record_v01.json', STATION['domain_freeze']),
    station_kind_records=True,                                  # the record(s) of the station script of the same kind (station_records)
    builder_files='FILES',
)
CHAINS = dict(station=STATION, wind=WIND)
CONFIG = STATION
FIELDS = dict(record_id=str, kind=str, chain=str, created_utc=str, script=dict, prediction_design_sha256=str, domain_run_design_sha256=str,
              earlier_records=dict, files=dict, pinned_by_earlier_records=list, first_pinned_here=list)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def rel(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if ROOT in path.parents else str(path)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def utc(value):
    try:
        t = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        t = None
    require(t is not None and t.tzinfo is not None, f'Not a freeze time with a time zone: {value!r}')
    return t.astimezone(timezone.utc)


def imported_names(path, tree):
    """Module names a file imports: import statements anywhere (inside functions included) and calls of
    importlib.import_module or __import__ with a literal name. A relative import refuses the file."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            require(node.level == 0, f'{path}: relative import; the project modules are the flat files scripts/<name>.py')
            if node.module:
                yield node.module
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == 'import_module') or (isinstance(f, ast.Name) and f.id in ('import_module', '__import__')):
                yield node.args[0].value


def closure(paths):
    """The project modules reachable from the given files through their imports (imported_names). A project module is a
    flat file scripts/<name>.py that is not a link; an imported name that is a folder inside scripts/ (a package) refuses."""
    todo, seen = [Path(p).as_posix() for p in paths], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        require(not Path(p).is_absolute() and not (ROOT / p).is_symlink(), f'{p} is a link or outside the project; the project modules are files in scripts/')
        for n in imported_names(p, ast.parse((ROOT / p).read_text(encoding='utf-8'))):
            top = n.split('.')[0]
            require(not (SCRIPTS / top).is_dir(), f'{p} imports {n}: scripts/{top} is a folder; the project modules are the flat files scripts/<name>.py')
            f = SCRIPTS / (top + '.py')
            if f.is_file() or f.is_symlink():
                todo.append(f'scripts/{top}.py')
    return sorted(seen)


def module_roots(config):
    """The runner modules designs() imports by name; part of every closure."""
    return ['scripts/run_gradpred_domain_v01.py', f"scripts/{config['domain_module']}.py"]


def identity(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino


def project_path(path, memo=None):
    """The path below the project root of a file inside the project folder, found by file identity of the folders above
    it (a folder reached through a link or a case alias is the same folder); None for a file outside the project. memo
    keeps the answers per folder within one call of loaded_files; nothing is kept between calls."""
    memo = {} if memo is None else memo
    if '' not in memo:                                   # '' never names a folder above an absolute path: the root identity
        try:
            memo[''] = identity(ROOT)
        except OSError:
            memo[''] = None
    for q in Path(path).parents:
        s = str(q)
        if s not in memo:
            try:
                memo[s] = memo[''] is not None and identity(s) == memo['']
            except OSError:
                memo[s] = False
        if memo[s]:
            return Path(path).relative_to(q).as_posix()
    return None


def under(path, roots):
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def has_link(rel):
    """A part of the path below the project root (the file or a folder above it) is a link; for an absolute path, only
    the file itself is checked."""
    if Path(rel).is_absolute():
        return Path(rel).is_symlink()
    parts = Path(rel).parts
    return any(ROOT.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts) + 1))


PREFIXES = {sys.prefix, sys.exec_prefix, getattr(sys, 'base_prefix', sys.prefix), getattr(sys, 'base_exec_prefix', sys.exec_prefix)}


def environment_roots():
    """Folders of the Python environment (prefixes of this interpreter, site-packages), each as written and with links
    resolved, except a folder that contains the project."""
    roots = set(PREFIXES) | set(getattr(site, 'getsitepackages', lambda: [])())
    user = getattr(site, 'getusersitepackages', lambda: None)()
    if user:
        roots.add(user)
    forms = {os.path.abspath(r) for r in roots} | {os.path.realpath(r) for r in roots}
    project = {os.path.abspath(ROOT), os.path.realpath(ROOT)}
    return sorted(r for r in forms if not any(under(p, [r]) for p in project))


def in_test_context():
    """pytest is running a test: pytest is loaded and has set PYTEST_CURRENT_TEST for the set-up, call or tear-down."""
    return '_pytest' in sys.modules and 'PYTEST_CURRENT_TEST' in os.environ


def is_test_file(path):
    name = Path(path).name
    return name.startswith('test_') or name == 'conftest.py'


def loaded_files():
    """Files of the project that the modules loaded in this process come from, as paths below the project root. A module
    whose path as imported lies in the project folder is named by that path, wherever a link on it points (check_loaded
    refuses a path with a link); a module whose path lies outside the project but whose real file lies in it (the project
    reached through an alias outside it) is named by its real path. Left out: modules outside the project, modules in a
    folder of the Python environment (a virtual environment inside the project folder included), and test modules while
    pytest runs a test."""
    out, env, tests, memo = set(), environment_roots(), in_test_context(), {}
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not isinstance(f, str) or not f:
            continue
        lexical, real = os.path.abspath(f), os.path.realpath(f)
        p = project_path(lexical, memo)
        if p is not None:
            if under(lexical, env):
                continue
        else:
            p = project_path(real, memo)
            if p is None or under(real, env):
                continue
        if tests and is_test_file(p):
            continue
        out.add(p)
    return out


def designs(config=None):
    """(prediction runner module, domain-run runner module); the prediction design is checked against its pin."""
    config = config or CONFIG
    GD = importlib.import_module('run_gradpred_domain_v01')
    GD.design()
    return GD, importlib.import_module(config['domain_module'])


def record_path(kind, config=None):
    """The path of the freeze record of a later script. In the station chain the record of the bundle builder carries
    the selected station domain in its name (second attempt: one record per domain); every other record has one name."""
    config = config or CONFIG
    path = config['records'][kind]
    return AM.name(path) if config['name'] == 'station' and kind == 'bundle' else path


def station_records(kind, recorded=None):
    """The freeze record(s) of the station script of a kind, on which the wind record of that kind relies: the one
    record of that script; for the bundle builder under the second attempt of the station domains, the record of every
    station domain that has one (those a wind record names, when that record is checked), at least one."""
    base = STATION['records'][kind]
    if kind != 'bundle' or not AM.started(ROOT):
        return (base,)
    names = [AM.name_for(base, d) for d in AM.DOMAINS]
    found = tuple(p for p in names if (p in recorded if recorded is not None else (ROOT / p).is_file()))
    require(found, 'No station domain has a frozen bundle builder: ' + ', '.join(names))
    return found


def earlier_records(kind, config=None, recorded=None):
    """The earlier freeze records a record of this kind relies on, the domain-run freeze record last. recorded: the
    earlier records an existing record names (station_records)."""
    config = config or CONFIG
    by_kind = tuple(config.get('earlier_by_kind', {}).get(kind, ()))
    if config.get('station_kind_records'):
        by_kind += station_records(kind, recorded)
    return tuple(config['earlier']) + by_kind + (config['domain_freeze'],)


def earlier_pins(config=None, kind=None):
    """{path: (sha256, record)} of every file pinned by the earlier freeze records and the domain-run freeze record; a file
    pinned by two records with different SHA-256 is refused."""
    config = config or CONFIG
    pins = {}
    fields = dict(config.get('other_fields', {}))
    fields[config['domain_freeze']] = config['domain_fields']

    def add(path, digest, record):
        require(is_sha(digest), f'{record} pins {path} with a value that is not a SHA-256')
        require(path not in pins or pins[path][0] == digest, f'{path} is pinned with different SHA-256 by {pins.get(path, ("", ""))[1]} and {record}')
        pins.setdefault(path, (digest, record))
    for record in earlier_records(kind, config):
        p = ROOT / record
        require(p.is_file(), 'Earlier freeze record missing: ' + record)
        r = json.loads(p.read_text())
        if isinstance(r.get('script'), dict) and 'path' in r['script']:          # the record of a later script
            add(r['script']['path'], r['script'].get('sha256'), record)
        for key in ('files', 'code_files'):
            for f, d in (r.get(key) or {}).items():
                add(f, d, record)
        for key in ('frozen_earlier_and_used_unchanged', 'tests'):
            sub = r.get(key)
            for f, d in ((sub.get('files') if isinstance(sub, dict) else None) or {}).items():
                add(f, d, record)
        if isinstance(r.get('design'), dict) and 'path' in r['design']:
            add(r['design']['path'], r['design'].get('sha256'), record)
        for field, f in fields.get(record, {}).items():
            add(f, r.get(field), record)
    return pins


def inputs(kind, config=None):
    """Files a script of this kind reads besides its modules: for the builder, every file of the bundle except the
    builder's own freeze record (which the bundle carries) and the worlds manifests of the domains (the world files are
    checked against these manifests when the bundle is built). In the station chain the domains are those that continue
    (scripts/station_domain_set_v01.continuing_domains: both when the single-domain amendment is not in force; in force,
    as its gate record decides), and in force the files of the amendment are inputs too (station_domain_set_v01.pinned)."""
    config = config or CONFIG
    if kind != 'bundle':
        return []
    builder = importlib.import_module(Path(config['scripts']['bundle']).stem)
    _, D = designs(config)
    d = D.design()
    own = record_path('bundle', config)
    station = config['name'] == 'station'
    domains = AM.among(D.DOMAINS, ROOT) if station else D.DOMAINS
    bundled = builder.bundle_files() if station else getattr(builder, config['builder_files'])   # station: with the names of the domain
    return ([f for f in bundled if f != own]
            + [f"{d['domains'][dom]['worlds']}/manifest.json" for dom in domains] + (AM.pinned(ROOT) if station else []))


def check_loaded(record):
    """Every project file a module loaded in this process comes from is a file the record pins (the script included): the
    same file by identity, reached without a link below the project root (neither the file nor a folder above it), and
    unchanged."""
    pinned = dict(record['files'])
    pinned[record['script']['path']] = record['script']['sha256']
    by_identity = {}
    for f in pinned:
        try:
            by_identity[identity(ROOT / f)] = f
        except OSError:
            pass
    bad = []
    for f in sorted(loaded_files()):
        try:
            key = by_identity.get(identity(ROOT / f))
        except OSError:
            key = None
        if key is None or has_link(f) or has_link(key) or sha_file(ROOT / key) != pinned[key]:
            bad.append(f)
    require(not bad, f'Modules loaded but not pinned by the freeze record of the {LABELS[record["kind"]]}, or changed: ' + ', '.join(bad[:5]))


def check_fields(rec, kind, config):
    """A record of this kind: every field, SHA-256 values, exactly the earlier records its kind relies on, each older."""
    bad = [k for k, typ in FIELDS.items() if not isinstance(rec.get(k), typ)]
    require(not bad, f'The freeze record of the {LABELS[kind]} lacks fields or holds them with another type: ' + ', '.join(bad))
    require(rec['record_id'] == Path(record_path(kind, config)).stem and rec['kind'] == kind and rec['chain'] == config['name'],
            f'The freeze record of the {LABELS[kind]} names another record, kind or chain')
    values = [rec['script'].get('sha256'), rec.get(SCRIPT_FIELD[kind]), rec['prediction_design_sha256'], rec['domain_run_design_sha256'],
              *rec['earlier_records'].values(), *rec['files'].values()]
    require(all(is_sha(v) for v in values), f'The freeze record of the {LABELS[kind]} holds a value that is not a SHA-256')
    expected = set(earlier_records(kind, config, recorded=set(rec['earlier_records'])))
    require(set(rec['earlier_records']) == expected, f'The freeze record of the {LABELS[kind]} names other earlier records than its kind '
            'relies on: missing ' + ', '.join(sorted(expected - set(rec['earlier_records']))) + '; extra ' + ', '.join(sorted(set(rec['earlier_records']) - expected)))
    require(sorted(rec['pinned_by_earlier_records'] + rec['first_pinned_here']) == sorted(rec['files']),
            f'The freeze record of the {LABELS[kind]}: pinned_by_earlier_records and first_pinned_here differ from files')
    made = utc(rec['created_utc'])
    require(made <= datetime.now(timezone.utc) + timedelta(minutes=5), f'The freeze record of the {LABELS[kind]} was created in the future')
    for p in sorted(rec['earlier_records']):
        if (ROOT / p).is_file():
            r = json.loads((ROOT / p).read_text())
            require(isinstance(r.get('created_utc'), str) and utc(r['created_utc']) < made,
                    f'The earlier freeze record {p} is not older than the freeze record of the {LABELS[kind]}')
    links = sorted(f for f in [rec['script'].get('path'), *rec['earlier_records'], *rec['files']] if isinstance(f, str) and (ROOT / f).is_symlink())
    require(not links, f'Files pinned by the freeze record of the {LABELS[kind]} are links: ' + ', '.join(links[:5]))


def check(kind, config=None, loaded=True):
    """The freeze record of a later script, checked as described above; returns the record."""
    config = config or CONFIG
    path = ROOT / record_path(kind, config)
    require(path.is_file(), f'The {LABELS[kind]} is not frozen: {record_path(kind, config)} is missing')
    rec = json.loads(path.read_text())
    script = config['scripts'][kind]
    require(rec.get('kind') == kind and isinstance(rec.get('script'), dict) and rec['script'].get('path') == script
            and rec['script'].get('sha256') == sha_file(ROOT / script) and rec.get(SCRIPT_FIELD[kind]) == rec['script']['sha256'],
            f'The {LABELS[kind]} differs from its freeze record')
    check_fields(rec, kind, config)
    GD, D = designs(config)
    require(GD.DESIGN_SHA is not None and rec.get('prediction_design_sha256') == GD.DESIGN_SHA
            and D.DESIGN_SHA is not None and rec.get('domain_run_design_sha256') == D.DESIGN_SHA,
            f'The freeze record of the {LABELS[kind]} belongs to other designs')
    changed = [p for p, d in rec.get('earlier_records', {}).items() if not (ROOT / p).is_file() or sha_file(ROOT / p) != d]
    require(rec.get('earlier_records') and not changed,
            f'Earlier freeze records changed since the freeze of the {LABELS[kind]}: ' + ', '.join(changed))
    changed = sorted(p for p, d in rec.get('files', {}).items() if not (ROOT / p).is_file() or sha_file(ROOT / p) != d)
    require(rec.get('files') and not changed, f'Files pinned by the freeze record of the {LABELS[kind]} changed: ' + ', '.join(changed[:5]))
    needed = set(closure([script] + module_roots(config))) - {script}
    if loaded and kind == 'bundle':                 # the builder's own process: its module is loaded, its inputs are read
        needed |= set(inputs(kind, config))
    missing = sorted(needed - set(rec['files']))
    require(not missing, f'Files the {LABELS[kind]} loads or reads are not pinned by its freeze record: ' + ', '.join(missing[:5]))
    if loaded:
        check_loaded(rec)
    return rec


def write_record(kind, config=None, now=None):
    """Write the freeze record of one later script (once)."""
    config = config or CONFIG
    out = ROOT / record_path(kind, config)
    require(not out.exists(), f'{record_path(kind, config)} exists; a later script is frozen once')
    GD, D = designs(config)
    require(GD.DESIGN_SHA is not None and D.DESIGN_SHA is not None and D.design()['status'].startswith('frozen'),
            'The prediction design and the domain-run design must both be frozen')
    dom = json.loads((ROOT / config['domain_freeze']).read_text())
    require(dom['design']['sha256'] == D.DESIGN_SHA, 'The domain-run freeze record belongs to another design')
    script = config['scripts'][kind]
    files = sorted(set(closure([script] + module_roots(config)) + inputs(kind, config)))
    missing = [f for f in files if not (ROOT / f).is_file()]
    require(not missing, 'Files missing: ' + ', '.join(missing[:5]))
    links = [f for f in files if (ROOT / f).is_symlink()]
    require(not links, 'Files to pin are links: ' + ', '.join(links[:5]))
    current = {f: sha_file(ROOT / f) for f in files}
    pins = earlier_pins(config, kind)
    differ = sorted(f for f, d in current.items() if f in pins and pins[f][0] != d)
    require(not differ, 'Files differ from the earlier freeze records: ' + ', '.join(f'{f} ({pins[f][1]})' for f in differ[:5]))
    moment = now or datetime.now(timezone.utc)
    for p in earlier_records(kind, config):
        r = json.loads((ROOT / p).read_text())
        require(isinstance(r.get('created_utc'), str) and utc(r['created_utc']) < moment, f'The earlier freeze record {p} is not older than now')
    earlier = {p: sha_file(ROOT / p) for p in earlier_records(kind, config)}
    digest = current.pop(script)
    created = moment.isoformat()
    record = dict(
        record_id=Path(record_path(kind, config)).stem, kind=kind, chain=config['name'], created_utc=created,
        script=dict(path=script, sha256=digest), **{SCRIPT_FIELD[kind]: digest},
        prediction_design_sha256=GD.DESIGN_SHA, domain_run_design_sha256=D.DESIGN_SHA, earlier_records=earlier, files=current,
        pinned_by_earlier_records=sorted(f for f in current if f in pins), first_pinned_here=sorted(f for f in current if f not in pins),
        note=('Frozen before use (prediction design: freeze.later_scripts). files holds the import closure of the script (the '
              'flat modules scripts/<name>.py it can import, the runner modules included) and the inputs of its kind with their '
              'SHA-256; every file also pinned by an earlier record equals that pin, and every earlier record is older. The script '
              'refuses to run when it, a design, an earlier record or a file here differs, when the closure computed again is '
              'not pinned here, or when a module loaded in its process comes from a file of the project that is not pinned here '
              '(files matched by identity; test modules excepted only while pytest runs a test).'))
    out.write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    return record


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--chain', choices=sorted(CHAINS), default='station')
    ap.add_argument('--domain', choices=AM.DOMAINS, help='second attempt of the station domains: the domain of the bundle builder')
    ap.add_argument('kind', choices=KINDS)
    a = ap.parse_args(argv)
    config = CHAINS[a.chain]
    if a.domain is not None:
        require(a.chain == 'station' and a.kind == 'bundle', '--domain names the station domain of the bundle builder only')
        AM.select(a.domain, ROOT)
    r = write_record(a.kind, config)
    print(json.dumps(dict(record=record_path(a.kind, config), created_utc=r['created_utc'], script_sha256=r['script']['sha256'],
                          files=len(r['files']), first_pinned_here=r['first_pinned_here']), indent=1))


if __name__ == '__main__':
    main()
