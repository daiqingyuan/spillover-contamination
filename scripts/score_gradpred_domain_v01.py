"""Prediction scoring and archive of the station-domain gradient predictions; one domain per invocation, once.

Design: protocol/gradpred_domain_prediction_design_v01.json (frozen 2026-11-11): completeness, archive,
predicted_quantities, references. Its freeze names this script among the later scripts: it is frozen with its own record
(SCORING_FREEZE) before any emulated forecast is scored. The archive manifest written here holds the SHA-256 of this
script and of the comparison script (scripts/analyze_gradpred_domain_v01.py), which is frozen before the manifests are
registered; both freeze records must therefore exist when the manifest is written.

Frozen state (verify_frozen): the freeze records of this script, of the comparison script and of the bundle builder are
checked with scripts/freeze_gradpred_domain_later_v01.check (each script, the two designs, every file of its import
closure and every earlier freeze record unchanged; every project module loaded in this process pinned by this script's
record, checked again before anything is written); the frozen domain analysis checks its own freeze; the sources that
every emulation record names must equal the prediction-design and domain-run freeze records. The bundle manifest must be
the formal build of the frozen builder (status, builder, both designs, worlds manifest of the domain) and the bundle on
disk must be the one it names. The test mode (any TPAMI_PILOT_ variable) is refused.

Reads every emulation run of the domain (sessions fast3_<domain>, tirex_<domain>_a and, when W > 8, tirex_<domain>_b;
a session may have been repeated in a new run), from the session export (export_index.json and its parts) or, for a run
that stopped before its export, from the run folder mirrored to Drive (out/ and evidence/). Every job record is checked
against the frozen runner, the two designs, the pinned formal worlds and the GPU range; every attempt, passed or failed,
is kept in the archive with its status (completeness.failures). Every run that started an emulation job holds the
input checks of its session (evidence/input_checks.json, written by the notebook before the first GPU job;
completeness.input_checks), which must equal the checks recomputed here. Per family and world the passed job with the
earliest start enters the predictions (completeness.choice); two passed jobs with the same earliest start are refused,
not ordered. A family without a passed job on every world is incomplete, stated in the manifest, and its four cells are
not predicted (completeness.incomplete_family). Attempts are listed by start, run and job.

Scoring (predicted_quantities.scoring): the chosen forecasts are scored with the frozen domain analysis, called unchanged
(scripts/analyze_tpami_domain_v01.py: domain_inputs, world_inputs, losses_of, world_records, bootstrap_index,
pooled_group, diagnostics): the emulated policies against the emulated control, with the base forecasts F of the
emulation job. No bridge policy is emulated, so the world records are computed on a copy of the world inputs with
bridge=False. The references R1 and R2 are the values of the design; R3 is the design's line of each family evaluated at
the mean pair similarity of the domain stratum (diagnostics.strata_by_measure.all.<stratum>.<SIMILARITY_KEY>.mean, the
frozen function on the formal worlds: stratum_similarity).

Second attempt of the station domains (protocol/station_second_attempt_v01.json; started when its start record exists):
each station domain is scored on its own. main selects the domain (scripts/station_domains_v02.select: it must be
admitted, and its pinned worlds must be those its admission names); the bundle manifest, the bundle and the freeze record
of the bundle builder read here are those of that domain (of_domain: the domain in the file name); the scoring and
comparison scripts are frozen once and their records have one name. The archive manifest then carries the section
station_second_attempt (rules, registration, start record, admission of the domain).

The wind variant (scripts/score_gradpred_wind_v01.py) runs this code unchanged with the wind inputs; it sets for the
duration of its run the module names that read the domain (D, AD, the freeze records, the bundle), source_files,
check_emulation, stratum_similarity, SIMILARITY_KEY and OUTPUT_FIELDS (fields added to the three JSON files: the label of
the domain and the wind variant's own files). For the station domains OUTPUT_FIELDS is empty.

Writes, under evidence/gradpred_domain_v01/<domain>/ (which must not exist or be empty), everything computed first and
then every file created new: attempts/<run>/ (the job folders of every attempt and the run's evidence records),
PREDICTIONS.json, REFERENCES.json and, last, ARCHIVE_MANIFEST.json with the SHA-256 of every other file. These three
JSON files are what the author registers on OSF before the first training session of the domain. The numbers are
reproducible from the same runs (fixed bootstrap); the JSON files also hold the time they were written.
Usage: python3 scripts/score_gradpred_domain_v01.py --domain {usgs,ghcn} --run DIR [--run DIR ...]
"""
from pathlib import Path, PurePosixPath
import argparse, hashlib, io, json, os, re, sys, tarfile
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_domain_v01 as GD
import analyze_tpami_domain_v01 as AD
import freeze_gradpred_domain_later_v01 as FZ
import station_domains_v02 as AM

D, P, A = GD.D, GD.P, AD.A
DESIGN_FREEZE = ROOT / 'protocol/gradpred_domain_prediction_freeze_record_v01.json'
DOMAIN_FREEZE = ROOT / 'protocol/tpami_domain_runs_freeze_record_v01.json'
BUNDLE_MANIFEST = ROOT / 'dist/gradpred_domain_bundle_manifest_v01.json'
BUNDLE_ZIP = ROOT / 'dist/pretraining_exposure_gradpred_domain_v01.zip'
BUNDLE_FREEZE = ROOT / 'protocol/gradpred_domain_bundle_freeze_record_v01.json'
SCORING_FREEZE = ROOT / 'protocol/gradpred_domain_scoring_freeze_record_v01.json'
COMPARISON = ROOT / 'scripts/analyze_gradpred_domain_v01.py'
COMPARISON_FREEZE = ROOT / 'protocol/gradpred_domain_comparison_freeze_record_v01.json'
OUT_ROOT = ROOT / 'evidence/gradpred_domain_v01'
FAMILIES = ('moirai2', 'timesfm25', 'chronos2', 'tirex')
MODELS = ('F', 'C') + tuple(GD.TREATED)
PRIMARY = 'scaled_mae'
STRATA = tuple(f'stratum_{k}' for k in range(4))
SECONDARY_GROUPS = ('Q', 'L', 'S', 'T', 'half_pooled')
SECONDARY_RATIOS = ('lambda_sib', 'lambda_far', 'recovery_G')
GROUP_POLICIES = {g: (tuple(AD.HALF) if g == 'half_pooled' else (g,)) for g in SECONDARY_GROUPS}
CELL_QUANTITIES = ('lambda_sib', 'tau', 'sigma_sib')
SIMILARITY_KEY = 'first_difference_measure'       # the measure of R3 in the diagnostics of the frozen domain analysis
OUTPUT_FIELDS = {}                                # added to PREDICTIONS.json, REFERENCES.json and ARCHIVE_MANIFEST.json
STRUCTURALLY_UNDEFINED = {
    'half_pooled.lambda_far': ('not defined: at half saturation every sibling pair has exactly one exposed member, so no unexposed '
                               'unit has an unexposed sibling and sigma_far is not pooled (frozen domain analysis, pooled_group); '
                               'the design lists lambda_far for every policy group (predicted_quantities.secondary)')}
RUN_ID = re.compile(r'^gradpred_domain_(?P<session>[a-z0-9_]+?)_(?P<stamp>\d{8}T\d{6}_\d{6}Z)$')
EXPORT_PART = re.compile(r'^gradpred_domain_[a-z0-9_]+_results\.tar\.xz\.part\d{2}$')
require, file_sha = P.require, P.file_sha
sha = lambda b: hashlib.sha256(b).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    """Python, numpy, platform and the BLAS numpy uses (the warnings of macOS Accelerate in matmul do not occur with the
    OpenBLAS of the analysis environment; the outputs record which one computed them)."""
    import platform
    try:
        blas = np.show_config(mode='dicts')['Build Dependencies']['blas']
        blas = dict(name=blas.get('name'), version=blas.get('version'))
    except Exception:                                                   # numpy without the dict form of its configuration
        blas = None
    return dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(), blas=blas)


def rel(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)


def select_domain(domain):
    """Second attempt of the station domains: this run works on one admitted station domain. Nothing before its start."""
    if AM.started(ROOT):
        AM.select(domain, ROOT)


def of_domain(path):
    """A file that exists once per station domain under the second attempt (the bundle, its manifest, the freeze record
    of its builder): the path with the selected domain in the file name. Without a selected domain (first attempt, wind
    variant): the path as it is."""
    return Path(AM.name(Path(path)))


def second_attempt_fields(domain):
    """For a selected station domain: the section of the second attempt, after the checks of the domain's admission and
    input pins (station_domains_v02.among). Empty without a selected domain."""
    if AM.selected() is None:
        return {}
    require(AM.selected() == domain and AM.among(AM.DOMAINS, ROOT) == (domain,), 'The selected station domain is not the domain scored')
    return {AM.section_key(ROOT): AM.section(ROOT)}


# ---------------------------------------------------------------- frozen state

def source_files():
    """The files whose SHA-256 every emulation record holds, by record field."""
    return dict(runner_sha256=ROOT / 'scripts/run_gradpred_domain_v01.py', core_sha256=ROOT / 'scripts/gradpred_core_v01a.py',
                frozen_core_sha256=ROOT / 'scripts/gradpred_core_v01.py', wiki_runner_sha256=Path(GD.R.__file__),
                domain_runner_sha256=Path(D.__file__), main_runner_sha256=Path(GD.R.M.__file__),
                execution_core_sha256=Path(P.__file__), adapters_sha256=ROOT / 'scripts/tpami_model_adapters_v01.py')


def frozen_hashes():
    """SHA-256 of the files fixed by the prediction-design freeze (files and frozen_earlier_and_used_unchanged) and by the
    domain-run freeze record (its files, and the runner and analysis script it records in their own fields)."""
    gd = json.loads(DESIGN_FREEZE.read_text())
    require(gd['design_sha256'] == GD.DESIGN_SHA == file_sha(GD.DESIGN), 'Prediction design differs from its freeze record')
    out = dict(gd['files'])
    out.update(gd['frozen_earlier_and_used_unchanged']['files'])
    require(DOMAIN_FREEZE.is_file() and D.DESIGN_SHA is not None, 'The domain-run design is not frozen')
    dr = json.loads(DOMAIN_FREEZE.read_text())
    require(dr['design']['sha256'] == D.DESIGN_SHA, 'Domain-run freeze record belongs to another design')
    out.update(dr['files'])
    for field, path in FZ.CONFIG['domain_fields'].items():
        out[path] = dr[field]
    return out, gd, dr


def refuse_test_mode():
    flags = sorted(k for k in os.environ if k.startswith('TPAMI_PILOT_'))
    require(not P.TEST_MODE and not flags, 'Formal scripts run outside the test mode; set: ' + (', '.join(flags) or 'TEST_MODE'))


def verify_frozen():
    """The freeze records of this script, the comparison script and the bundle builder; the frozen domain analysis; the
    sources named by the emulation records against the prediction-design and domain-run freeze records."""
    refuse_test_mode()
    hashes, gd, dr = frozen_hashes()
    AD.verify_frozen()
    records = {kind: FZ.check(kind, loaded=(kind == 'scoring')) for kind in FZ.KINDS}
    for field, path in source_files().items():
        key = rel(path)
        require(key in hashes and file_sha(path) == hashes[key], f'Source not frozen or changed: {key}')
    times = dict(prediction_design=A.utc(gd['created_utc']), domain_run=A.utc(dr['created_utc']), bundle_builder=A.utc(records['bundle']['created_utc']))
    require(times['prediction_design'] < times['domain_run'] < times['bundle_builder'],
            'The bundle builder must be frozen after the domain-run design, which is frozen after the prediction design')
    return dict(prediction_design=gd, domain_run=dr, records=records, freeze_utc=max(times.values()))


def bundle_of(domain, dom, records):
    """The bundle manifest: the formal build of the frozen builder for the frozen designs and this domain's worlds; the
    bundle on disk is the one it names."""
    bundle = json.loads(of_domain(BUNDLE_MANIFEST).read_text())
    require(bundle.get('status') == 'formal' and bundle.get('builder_sha256') == records['bundle']['script']['sha256']
            and bundle.get('prediction_design_sha256') == GD.DESIGN_SHA and bundle.get('domain_run_design_sha256') == D.DESIGN_SHA
            and (bundle.get('worlds_manifest_sha256') or {}).get(domain) == dom['manifest_sha'],
            'The bundle manifest is not the formal build of the frozen builder for these designs and worlds')
    require(of_domain(BUNDLE_ZIP).is_file() and file_sha(of_domain(BUNDLE_ZIP)) == bundle.get('zip_sha256'), 'The bundle on disk differs from its manifest')
    return bundle


# ---------------------------------------------------------------- runs and attempts

def read_run(folder):
    """One emulation run: (run_id, session, {member name: bytes}). An export folder (export_index.json and its parts) is
    joined and unpacked in memory; a run folder mirrored to Drive is read as it is (out/ and evidence/). Nothing is written."""
    folder = Path(folder)
    files = {}
    if (folder / 'export_index.json').is_file():
        idx = json.loads((folder / 'export_index.json').read_text())
        data = b''
        for part in idx['parts']:
            require(EXPORT_PART.match(part['name']) is not None, 'Unexpected export part: ' + part['name'])
            blob = (folder / part['name']).read_bytes()
            require(len(blob) == part['bytes'] and sha(blob) == part['sha256'], 'Export part differs from the index: ' + part['name'])
            data += blob
        require(len(data) == idx['archive_bytes'] and sha(data) == idx['archive_sha256'], 'Joined archive differs from the index')
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:
            for m in tar.getmembers():
                parts = PurePosixPath(m.name).parts
                require(m.isfile() and parts[0] in ('out', 'evidence') and '..' not in parts, 'Unexpected archive member: ' + m.name)
                require(m.name not in files, 'Archive member given twice: ' + m.name)
                files[m.name] = tar.extractfile(m).read()
        run_id = idx['run_id']
    else:
        for sub in ('out', 'evidence'):
            for p in sorted((folder / sub).rglob('*')):
                if p.is_file() and not p.name.startswith('.'):
                    files[p.relative_to(folder).as_posix()] = p.read_bytes()
        run_id = folder.name
    run = json.loads(files['evidence/run.json'])
    match = RUN_ID.match(run_id)
    require(match is not None and run['run_id'] == run_id, 'Not a run of the domain emulation: ' + run_id)
    return run_id, match.group('session'), files


def attempts_of(run_id, session, files):
    """Every job folder of a run: (job id, record, files of the folder)."""
    out = {}
    for name, data in files.items():
        parts = PurePosixPath(name).parts
        if parts[0] == 'out':
            require(len(parts) == 4 and parts[1] == 'jobs', f'Unexpected file under out/ (only out/jobs/<job>/<file>): {run_id} {name}')
            out.setdefault(parts[2], {})[parts[3]] = data
    found = []
    for job_id, fs in sorted(out.items()):
        require('result.json' in fs, f'Job folder without a record: {run_id} {job_id}')
        found.append((job_id, json.loads(fs['result.json']), fs))
    return found


def check_emulation(r, job, fs, world_pins, base_states, equivalence, sources):
    """A passed emulation record against the frozen state; returns the forecast arrays."""
    require(r['job'] == job and r['status'] == 'passed', 'Record not passed or not of the frozen job: ' + job['id'])
    require(r['design_sha256'] == GD.DESIGN_SHA and r['domain_run_design_sha256'] == D.DESIGN_SHA and r['test_mode'] is False
            and r.get('wiki_design_sha256') == GD.R.DESIGN_SHA
            and r['worlds_mode'] == 'formal' and r['worlds_manifest_sha256'] == world_pins['manifest'],
            'Record not bound to the frozen designs and the pinned formal worlds: ' + job['id'])
    require(all(r[k] == v for k, v in sources.items()), 'Job ran other sources: ' + job['id'])
    require(r.get('gpu') in GD.ALLOWED_GPUS, 'GPU outside the allowed models: ' + job['id'])
    require(r['initial_state_sha256'] == base_states[job['family']] and r['training_mode'] is False, 'Base state or mode differs: ' + job['id'])
    require(job['family'] not in equivalence['required_for'] or r['equivalence']['max_rel'] <= equivalence['tolerance'],
            'Differentiable path outside the tolerance: ' + job['id'])
    require(r['evaluation_sha256'] == world_pins['evaluation'][job['world']], 'Evaluation arrays differ from the pin: ' + job['id'])
    require(r['intended_batches_sha256'] == world_pins['batches'][job['world']], 'Batches differ from the frozen inputs: ' + job['id'])
    require(sha(fs['emulation.npz']) == r['emulation']['file_sha256'] and sha(fs['emulation_info.json']) == r['emulation']['info_sha256'],
            'Saved emulation changed: ' + job['id'])
    with np.load(io.BytesIO(fs['emulation.npz']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    require(set(arrays) == set(MODELS), 'Unexpected emulation arrays: ' + job['id'])
    for k, v in arrays.items():
        require(v.dtype == np.float32 and v.shape == (3, 64, P.H_LEN) and np.isfinite(v).all() and P.array_hash(v) == r['emulation']['array_hashes'][k],
                f'Emulated forecasts malformed: {job["id"]} {k}')
    return arrays


def collect(domain, runs, world_pins, freeze_utc, bundle_zip):
    """All attempts of the domain's runs, the verified arrays of the passed emulation jobs, and the chosen job per family
    and world (earliest start among the passed ones)."""
    pd, wd = GD.design(), GD.R.design()
    base_states, equivalence = pd['predictor']['base_state_sha256'], wd['emulation']['equivalence']
    sources = {k: file_sha(p) for k, p in source_files().items()}
    attempts, arrays = [], {}
    for run_id, session, files in runs:
        require(session in GD.sessions() and GD.sessions()[session][1] == domain and GD.sessions()[session][2] != 'first',
                'Run of another domain or session: ' + run_id)
        run = json.loads(files['evidence/run.json'])
        require(run.get('zip_sha256') == bundle_zip, 'The run used another bundle: ' + run_id)
        frozen = {j['id']: j for j in GD.job_list(session)}
        found = attempts_of(run_id, session, files)
        if any(frozen.get(job_id, {}).get('kind') == 'emulate' for job_id, _, _ in found):
            require('evidence/input_checks.json' in files, 'A run started emulation jobs without input checks: ' + run_id)
            require(json.loads(files['evidence/input_checks.json']) == input_checks(session, world_pins),
                    'Input checks of the run differ from the formal worlds: ' + run_id)
        for job_id, r, fs in found:
            require(job_id in frozen and r.get('session') == session and r.get('job') == frozen[job_id], 'Job outside the frozen list: ' + job_id)
            job = frozen[job_id]
            start = A.utc(r['started_utc'])
            require(start > freeze_utc, 'Job started before the freezes: ' + job_id)
            entry = dict(run_id=run_id, session=session, job=job_id, kind=job['kind'], family=job['family'], world=job.get('world'),
                         status=r.get('status'), started_utc=r['started_utc'], finished_utc=r.get('finished_utc'), gpu=r.get('gpu'),
                         error_type=r.get('error_type'), error_message=(r.get('error_message') or '')[:500] or None,
                         files={n: sha(b) for n, b in sorted(fs.items())})
            if job['kind'] == 'emulate' and r.get('status') == 'passed':
                arrays[run_id, job_id] = check_emulation(r, job, fs, world_pins, base_states, equivalence, sources)
                entry['verified'] = True
            attempts.append(entry)
    attempts.sort(key=lambda e: (A.utc(e['started_utc']), e['run_id'], e['job']))
    return attempts, arrays, choose(attempts)


def input_checks(session, world_pins):
    """The runner's input checks of the session (--check-inputs), recomputed on the pinned formal worlds."""
    out = GD.check_inputs(session)
    require(all(v['evaluation_sha256'] == world_pins['evaluation'][w] and v['intended_batches_sha256'] == world_pins['batches'][w]
                for w, v in out.items()), 'Input checks differ from the world pins: ' + session)
    return json.loads(json.dumps(out))


def choose(attempts):
    """Per family and world, the verified passed emulation job with the earliest start (completeness.choice); two such
    jobs with the same earliest start are refused (the design gives no order for them)."""
    by_cell = {}
    for e in attempts:
        if e.get('verified'):
            by_cell.setdefault((e['family'], e['world']), []).append(e)
    chosen = {}
    for cell, es in by_cell.items():
        first = min(A.utc(e['started_utc']) for e in es)
        tied = [e for e in es if A.utc(e['started_utc']) == first]
        require(len(tied) == 1, f'Passed jobs with the same earliest start: {cell[0]} {cell[1]}: ' + ', '.join(e['run_id'] for e in tied))
        chosen[cell] = tied[0]
    return chosen


# ---------------------------------------------------------------- scoring with the frozen domain analysis

def score_family(family, Wd, worlds, master, arrays):
    """World records of the emulated forecasts and the pooled quantities of the predicted cells and of the secondary
    quantities; arrays: {world: {model: forecasts}}. Returns (rows, pooled, draws) with pooled[group][scope] the frozen
    pooled_group output for the batch set 'all'."""
    L = {w: {m: AD.losses_of(arrays[w][m], Wd[w]) for m in MODELS} for w in worlds}
    rows = [r for w in worlds for r in AD.world_records(family, w, dict(Wd[w], bridge=False), L[w])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key')
    return rows, *pool(by_key, worlds, Wd, master)


def pool(by_key, worlds, Wd, master):
    index = AD.bootstrap_index(master, len(worlds))
    local = {w: Wd[w]['w'] for w in worlds}
    pooled, draws = {}, {}
    for group, scope in [('half_pooled', s) for s in STRATA] + [(g, 'overall') for g in SECONDARY_GROUPS]:
        res, _, dr = AD.pooled_group(by_key, group, scope, PRIMARY, index, worlds, local)
        pooled.setdefault(group, {})[scope] = res['all']
        draws.setdefault(group, {})[scope] = dr['all']
    return pooled, draws


def predictions(domain, chosen, arrays, Wd, worlds, master, complete):
    cells, secondary, records = [], {}, {}
    for family in FAMILIES:
        if family not in complete:
            cells += [dict(family=family, stratum=k, lambda_sib=None, tau=None, sigma_sib=None, predicted=False) for k in range(4)]
            continue
        A_ = {w: arrays[chosen[family, w]['run_id'], chosen[family, w]['job']] for w in worlds}
        rows, pooled, _ = score_family(family, Wd, worlds, master, A_)
        records[family] = dict(records=len(rows), defined=sum(r['defined'] for r in rows))
        for k, s in enumerate(STRATA):
            q = pooled['half_pooled'][s]['quantities']
            cells.append(dict(family=family, stratum=k, lambda_sib=q['lambda_sib']['point'], tau=q['tau']['point'], sigma_sib=q['sigma_sib']['point'],
                              emulated_interval=dict(lambda_sib=q['lambda_sib']['interval']), predicted=True,
                              records_excluded_nonfinite=pooled['half_pooled'][s]['records_excluded_nonfinite']))
        sec = {}
        for g in SECONDARY_GROUPS:
            q = pooled[g]['overall']['quantities']
            sec[g] = {name: q[name] for name in SECONDARY_RATIOS if name in q}
        sec['Q']['sib_minus_far_over_tau'] = pooled['Q']['overall']['quantities']['sib_minus_far_over_tau']
        secondary[family] = sec
    return cells, secondary, records


def stratum_similarity(Wd, worlds, dom):
    """Mean pair similarity of every stratum over the worlds: the diagnostics of the frozen domain analysis."""
    strata = AD.diagnostics(Wd, worlds, dom['transform'])['strata_by_measure']['all']
    return [strata[s][SIMILARITY_KEY]['mean'] for s in STRATA]


def references(domain, Wd, worlds, dom):
    ref = GD.design()['comparison']['references']
    sim = stratum_similarity(Wd, worlds, dom)
    cells = []
    for family in FAMILIES:
        line = ref['R3_similarity_line']['lines'][family]
        for k in range(4):
            cells.append(dict(family=family, stratum=k, R1=ref['R1_wikipedia_same_cell']['values'][family][k],
                              R2=ref['R2_wikipedia_stratum_mean']['values'][k], R3=line['slope'] * sim[k] + line['intercept']))
    return dict(domain=domain, rules={k: ref[k]['rule'] for k in ('R1_wikipedia_same_cell', 'R2_wikipedia_stratum_mean', 'R3_similarity_line')},
                domain_stratum_mean_pair_similarity=dict(zip(STRATA, sim)), cells=cells,
                note='Predictions that use no gradient, fixed before the domain data exist (design: comparison.references).')


# ---------------------------------------------------------------- archive

def dumps(value):
    return (json.dumps(value, indent=1, allow_nan=False) + '\n').encode()


def write_new(path, data):
    """Create a file that does not exist yet (never overwrites)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as f:
        f.write(data)


def write_json(path, value):
    write_new(path, dumps(value))


def archive(domain, folders):
    require(domain not in AM.DOMAINS or not AM.started(ROOT) or AM.selected() == domain,
            'Second attempt of the station domains: the scoring runs for the selected, admitted domain (select_domain)')
    second = second_attempt_fields(domain)
    fz = verify_frozen()
    out = OUT_ROOT / domain
    require(not out.exists() or not any(out.iterdir()), 'The archive folder of this domain is not empty; the scoring runs once: ' + rel(out))
    d = D.design()
    dom = AD.domain_inputs(domain, d)
    worlds = list(dom['worlds'])
    Wd = {w: AD.world_inputs(w, dom) for w in worlds}
    world_pins = dict(manifest=dom['manifest_sha'], evaluation={w: D.resolve(w)['evaluation'][1] for w in worlds},
                      batches={w: GD.batch_digests(w) for w in worlds})
    bundle = bundle_of(domain, dom, fz['records'])
    runs = [read_run(f) for f in folders]
    require(len({r[0] for r in runs}) == len(runs), 'A run is given twice')
    runs.sort(key=lambda r: r[0])
    attempts, arrays, chosen = collect(domain, runs, world_pins, fz['freeze_utc'], bundle['zip_sha256'])
    complete, missing = [], {}
    for family in FAMILIES:
        lack = [w for w in worlds if (family, w) not in chosen]
        if lack:
            missing[family] = lack
        else:
            complete.append(family)
    cells, secondary, records = predictions(domain, chosen, arrays, Wd, worlds, dom['master'], complete)
    refs = dict(references(domain, Wd, worlds, dom), **OUTPUT_FIELDS)
    content = {}                                                        # every attempt and the run's evidence records
    for run_id, _, files in runs:
        for name, data in files.items():
            parts = PurePosixPath(name).parts
            target = PurePosixPath('attempts', run_id, *(parts[2:] if parts[0] == 'out' else parts))
            require(str(target) not in content, 'Two files with one archive path: ' + str(target))
            content[str(target)] = data
    pred = dict(domain=domain, status='predictions_archived_before_training', created_utc=now(), metric=PRIMARY,
                primary='lambda_sib, half_pooled (Z, Z_complement, R), batch set all, per stratum and family',
                design_sha256=GD.DESIGN_SHA, domain_run_design_sha256=D.DESIGN_SHA, scoring_script_sha256=file_sha(Path(__file__)),
                worlds=dict(path=rel(dom['dir']), manifest_sha256=dom['manifest_sha'], W=len(worlds)),
                complete_families=complete, incomplete_families=missing, cells=cells, secondary=secondary, records=records,
                not_defined=STRUCTURALLY_UNDEFINED, bootstrap=dict(seed_sequence=[dom['master'], AD.MAIN_KEY], draws=AD.DRAWS),
                environment=environment(), **OUTPUT_FIELDS)
    content['PREDICTIONS.json'], content['REFERENCES.json'] = dumps(pred), dumps(refs)
    files = {name: sha(data) for name, data in sorted(content.items())}
    manifest = dict(
        domain=domain, created_utc=now(), status='prediction_archive_complete' if not missing else 'prediction_archive_with_incomplete_families',
        design=dict(path=rel(GD.DESIGN), sha256=GD.DESIGN_SHA), design_freeze_record=dict(path=rel(DESIGN_FREEZE), sha256=file_sha(DESIGN_FREEZE)),
        domain_run_design_sha256=D.DESIGN_SHA, domain_run_freeze_record=dict(path=rel(DOMAIN_FREEZE), sha256=file_sha(DOMAIN_FREEZE)),
        worlds_manifest=dict(path=rel(dom['dir'] / 'manifest.json'), sha256=dom['manifest_sha']),
        bundle=dict(manifest=rel(of_domain(BUNDLE_MANIFEST)), manifest_sha256=file_sha(of_domain(BUNDLE_MANIFEST)), zip_sha256=bundle['zip_sha256'],
                    builder_sha256=bundle['builder_sha256'], builder_freeze_record_sha256=file_sha(of_domain(BUNDLE_FREEZE))),
        scoring_script=dict(path=rel(Path(__file__)), sha256=file_sha(Path(__file__)), freeze_record_sha256=file_sha(SCORING_FREEZE)),
        comparison_script=dict(path=rel(COMPARISON), sha256=file_sha(COMPARISON), freeze_record_sha256=file_sha(COMPARISON_FREEZE)),
        freeze_times=dict(prediction_design=fz['prediction_design']['created_utc'], domain_run=fz['domain_run']['created_utc'],
                          **{f'{k}_script' if k != 'bundle' else 'bundle_builder': r['created_utc'] for k, r in fz['records'].items()}),
        attempts=attempts, chosen={f'{f}/{w}': dict(run_id=e['run_id'], job=e['job'], started_utc=e['started_utc']) for (f, w), e in sorted(chosen.items())},
        completeness=dict(rule='one passed emulation job for every family and every world of the worlds manifest', complete_families=complete,
                          incomplete_families=missing,
                          statement=('every family is complete' if not missing else
                                     'incomplete families are not predicted; their cells are left out of the criteria: ' + ', '.join(sorted(missing)))),
        no_training_before_registration=('no training session of this domain has started; the registration of this manifest on OSF precedes '
                                         'the first (a statement of the procedure; the comparison checks the training start times against '
                                         'this manifest and the registration record)'),
        files=files, **OUTPUT_FIELDS, **second)
    FZ.check_loaded(fz['records']['scoring'])                           # modules imported inside functions included
    for name, data in content.items():
        write_new(out / name, data)
    write_json(out / 'ARCHIVE_MANIFEST.json', manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=D.DOMAINS)
    ap.add_argument('--run', action='append', required=True, type=Path, help='an export folder or a run folder mirrored to Drive (repeatable)')
    a = ap.parse_args(argv)
    select_domain(a.domain)
    m = archive(a.domain, a.run)
    print(json.dumps(dict(domain=a.domain, status=m['status'], attempts=len(m['attempts']), chosen=len(m['chosen']),
                          complete_families=m['completeness']['complete_families'], incomplete=m['completeness']['incomplete_families'],
                          manifest_sha256=file_sha(OUT_ROOT / a.domain / 'ARCHIVE_MANIFEST.json')), indent=1))


if __name__ == '__main__':
    main()
