"""Comparison of the registered station-domain predictions with the measured values; one domain per invocation, once.

Design: protocol/gradpred_domain_prediction_design_v01.json (frozen 2026-11-11), comparison: measured, same_records,
binding, script, functions, cells, evaluable, criteria, beyond_references, references, descriptive; archive.deposit. This
is the script the design names (comparison.script): written after the design's freeze and frozen with its own record
(COMPARISON_FREEZE) before the archive manifests are registered; its SHA-256 is in each manifest, and it refuses to run
when it differs. It runs once per domain, after the frozen analysis of the domain's four families. The decisions are made
by the frozen functions of scripts/gradpred_domain_criteria_v01.py, called unchanged; every number comes from the frozen
domain analysis (scripts/analyze_tpami_domain_v01.py), whose functions are called unchanged as well.

Steps.
0. Frozen state: the freeze record of this script (scripts/freeze_gradpred_domain_later_v01.check: this script, the two
   designs, every file of its import closure and every earlier freeze record unchanged; every project module loaded in
   this process pinned, checked again before the output is written) and the record of the scoring script, whose pooling
   is called here; the decision functions equal the prediction-design freeze; the frozen domain analysis checks its own
   freeze. The test mode (any TPAMI_PILOT_ variable) is refused.
1. The archive (evidence/gradpred_domain_v01/<domain>/) is intact: every file equals its SHA-256 in ARCHIVE_MANIFEST.json,
   and every SHA-256 the manifest records equals the current file (prediction design and its freeze record, domain-run
   design and its freeze record, worlds manifest, bundle-builder freeze record, scoring and comparison scripts and their
   freeze records). The chosen emulation jobs are read from it.
2. Order: the frozen analyses of all four families exist (the comparison runs after them); the training of the domain
   started after the archive manifest was written and after the registration of the archive (--registration: a JSON
   record with url (https://osf.io/<id>), registered_utc and, per domain, the SHA-256 of ARCHIVE_MANIFEST.json,
   PREDICTIONS.json and REFERENCES.json as registered; they must equal the archive). The training runs checked are those
   the project holds: the run copies named by the verification records of the four analyses and every other run copy of a
   session of the domain in evidence/tpami_domain_v01/run_copies, verified or not; for each, the session start that the
   notebook writes before its first job (evidence/run.json started_utc), and for the analysed runs every job start. A
   session that was never exported and copied is outside this check (runbook: no training session before the
   registration); the runs checked are listed in the output.
3. Measured cells as they are: pooled.scaled_mae.half_pooled.stratum_<k>.all.quantities.lambda_sib of each family's
   RESULT.json. The training forecasts and job records are loaded from the verified run copies with the analysis' own
   session_run and verify_session (the verification records named in RESULT.json), and the measured points and intervals
   recomputed from them must equal RESULT.json; the recomputation gives the measured draws of every quantity.
4. Binding (comparison.binding), checked before anything is compared, for every chosen emulation job (of complete and of
   incomplete families): the worlds manifest, the evaluation pin of each world and, per policy, the batch digest equal
   those of the training job of the same family, world and policy; the base forecasts of the emulation job and of the
   training session are finite and agree within a relative L2 difference of BINDING_TOLERANCE (both zero: difference 0;
   training zero and emulation not: a violation). A violation stops the comparison: BINDING_VIOLATION_<time>.json is
   written (never overwritten) and no criterion is evaluated. Each violation is recorded with its kind, family, world,
   policy and the values of both sides (the two SHA-256 that differ; for the base forecasts the SHA-256 of both arrays
   (dtype, shape and bytes) and the relative L2 difference at full precision); its identity (id) is the SHA-256 of these
   fields, the display text excluded. A later run needs --violations-explained: a JSON record with an explanation, the
   SHA-256 of every violation file of the domain (violation_files) and the identity of every violation they hold
   (violation_ids); it then compares, and reports the violations, only when the identity of every violation found is
   among those explained.
5. Same records (comparison.same_records): the emulated value of a quantity is pooled over the world-and-policy records
   that enter its measured value. A training job that ended non-finite leaves its records out of the measured analysis;
   the emulated records of the same world and policy are left out here (a control job: every policy of its world). Per
   policy group, scope and quantity: when no record of the group's policies is left out, the recomputed point must equal
   PREDICTIONS.json, and so must the interval where PREDICTIONS.json holds one (lambda_sib of every cell and every
   secondary quantity; tau and sigma_sib of the cells are deposited as points), both undefined counting as equal;
   otherwise both are reported and the recomputed values enter the criteria.
6. Statement (evaluate), the references R1 to R3 under the same statistics (reference_statistics), the comparison with the
   references and with R4 (beyond_references); the R3 similarity of the archive must equal the diagnostics of RESULT.json.
   Descriptive statistics (comparison.descriptive): paired rho; predicted and measured values with intervals and their
   paired difference (predicted minus measured over the same bootstrap draws) for tau, sigma_sib and lambda_sib of every
   cell and for the secondary quantities, over the quantities the frozen analysis defines for each policy group
   (STRUCTURALLY_UNDEFINED: half_pooled has no lambda_far); unit-level and forecast-level agreement as in G0
   (scripts/analyze_gradpred_wiki_v01.py: unit_agreement, forecast_agreement); step 0 of the control against the training
   log (a ratio whose logged value is zero, or whose values are missing or not finite, is undefined: the values and the
   reason are reported with the counts, and the comparison goes on); gradient alignment of sibling pairs by stratum; the
   family assignments.
Output: evidence/gradpred_domain_v01/<domain>/COMPARISON.json, created new. No p-values.
Second attempt of the station domains (protocol/station_second_attempt_v01.json): each station domain is compared on its
own; main selects the domain (score_gradpred_domain_v01.select_domain), the freeze record of the bundle builder is the one
of that domain, and the registration record given with --registration is the record of that domain's archive
(protocol/gradpred_osf_registration_<domain>_v01.json), checked as before (order); the training builder has checked
before the training that it lists this domain alone and names the admission record of the domain. The record must be
that file, the training bundle of the domain must hold it (the bundle manifest lists it with this SHA-256), and every
analysed session must have run that bundle (registration_binding; added after the independent review of 2026-11-20).
The wind variant (scripts/analyze_gradpred_wind_v01.py) runs this code unchanged with the wind inputs; it sets for the
duration of its run the module names that read the domain (D, AD, the freeze record), recorded_extra (the wind variant's
files recorded in the archive manifest) and OUTPUT_FIELDS (the label of the domain and its files; empty for the station
domains).
Usage: python3 scripts/analyze_gradpred_domain_v01.py --domain {usgs,ghcn} --registration FILE [--violations-explained FILE]
"""
from pathlib import Path
import argparse, hashlib, json, math, re, sys
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_domain_v01 as AD
import gradpred_domain_criteria_v01 as C
import run_gradpred_domain_v01 as GD
import score_gradpred_domain_v01 as SC
import freeze_gradpred_domain_later_v01 as FZ

D, P, A = GD.D, GD.P, AD.A
COMPARISON_FREEZE = SC.COMPARISON_FREEZE
RESULTS = ROOT / 'evidence/tpami_domain_v01'
PREDICTION_REGISTRATION = ROOT / 'protocol/gradpred_osf_registration_v01.json'   # second attempt: with the domain in its name
TRAINING_MANIFEST = ROOT / 'dist/tpami_domain_bundle_manifest_v01.json'          # second attempt: with the domain in its name
BINDING_TOLERANCE = 0.01
TOL = 1e-12
FAMILIES, STRATA, PRIMARY = SC.FAMILIES, SC.STRATA, SC.PRIMARY
REGISTERED = ('ARCHIVE_MANIFEST.json', 'PREDICTIONS.json', 'REFERENCES.json')
UNITS = 64
OSF_URL = re.compile(r'^https://osf\.io/[a-z0-9]{5,}/?$')
RUN_NAME = re.compile(r'^tpami_(?:domain|wind)_(?P<session>.+)_\d{8}T\d{6}_\d{6}Z$')   # run copies of training sessions
TWIN = np.arange(UNITS) ^ 1
SPARSE = ('Q', 'L', 'S', 'T')
STRUCTURALLY_UNDEFINED = SC.STRUCTURALLY_UNDEFINED
OUTPUT_FIELDS = {}                                # added to COMPARISON.json
require, file_sha = P.require, P.file_sha
sha = lambda b: hashlib.sha256(b).hexdigest()


def recorded_extra(man):
    """Further versions the archive manifest records, as {name: (recorded, current)}; none for the station domains."""
    return {}


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_frozen():
    """Step 0."""
    SC.refuse_test_mode()
    rec = FZ.check('comparison')
    scoring = FZ.check('scoring', loaded=False)
    pinned = json.loads(SC.DESIGN_FREEZE.read_text())['files']['scripts/gradpred_domain_criteria_v01.py']
    require(file_sha(Path(C.__file__)) == pinned, 'The decision functions differ from the prediction-design freeze')
    return dict(comparison=rec, scoring=scoring)


def read_archive(domain):
    """Step 1: the archive files against the manifest, the manifest against the current frozen files; the chosen
    emulation records, forecasts and diagnostics."""
    out = SC.OUT_ROOT / domain
    man = json.loads((out / 'ARCHIVE_MANIFEST.json').read_text())
    recorded = {
        'prediction design': (man['design']['sha256'], GD.DESIGN_SHA),
        'prediction-design freeze record': (man['design_freeze_record']['sha256'], file_sha(SC.DESIGN_FREEZE)),
        'domain-run design': (man['domain_run_design_sha256'], D.DESIGN_SHA),
        'domain-run freeze record': (man['domain_run_freeze_record']['sha256'], file_sha(SC.DOMAIN_FREEZE)),
        'bundle-builder freeze record': (man['bundle']['builder_freeze_record_sha256'], file_sha(SC.of_domain(SC.BUNDLE_FREEZE))),
        'scoring script': (man['scoring_script']['sha256'], file_sha(Path(SC.__file__))),
        'scoring freeze record': (man['scoring_script']['freeze_record_sha256'], file_sha(SC.SCORING_FREEZE)),
        'comparison script': (man['comparison_script']['sha256'], file_sha(Path(__file__))),
        'comparison freeze record': (man['comparison_script']['freeze_record_sha256'], file_sha(COMPARISON_FREEZE)), **recorded_extra(man)}
    bad = [k for k, (a, b) in recorded.items() if a != b]
    require(man['domain'] == domain and not bad, 'The archive manifest records other versions than the frozen ones: ' + ', '.join(bad))
    bad = [n for n, h in man['files'].items() if not (out / n).is_file() or file_sha(out / n) != h]
    require(not bad, 'Archive files differ from the manifest: ' + ', '.join(bad[:5]))
    pred = json.loads((out / 'PREDICTIONS.json').read_text())
    refs = json.loads((out / 'REFERENCES.json').read_text())
    chosen = {}
    for key, c in man['chosen'].items():
        family, world = key.split('/')
        folder = out / 'attempts' / c['run_id'] / c['job']
        r = json.loads((folder / 'result.json').read_text())
        with np.load(folder / 'emulation.npz', allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
        require(all(P.array_hash(v) == r['emulation']['array_hashes'][k] for k, v in arrays.items())
                and file_sha(folder / 'emulation_info.json') == r['emulation']['info_sha256'], 'Archived emulation changed: ' + key)
        chosen[family, world] = dict(record=r, arrays=arrays, info=json.loads((folder / 'emulation_info.json').read_text()))
    return man, pred, refs, chosen


def training(domain, family, result, fr, dom, Wd, d):
    """Step 3: the training job records and forecasts of a family, loaded as the frozen analysis loads them."""
    require(result['status'] == AD.STATUS and result['test_mode'] is False and result['domain'] == domain and result['family'] == family,
            'Not a passed formal analysis of this family and domain')
    require(result['analysis_script_sha256'] == file_sha(Path(AD.__file__)) and result['plan_sha256'] == AD.PLAN_SHA,
            'RESULT.json comes from another analysis')
    freeze_utc = A.utc(fr['created_utc'])
    recs, preds = {}, {}
    for session, eng in result['engineering'].items():
        ver = ROOT / eng['verification_record']['path']
        require(file_sha(ver) == eng['verification_record']['sha256'], 'Verification record changed: ' + session)
        run, vrec = AD.session_run(session, domain, ver, fr, dom)
        _, r, p = AD.verify_session(session, run, d, Wd, dom, freeze_utc, A.utc(vrec['jobs_completed_utc']), vrec['gpu'])
        recs.update(r); preds.update(p)
    return recs, preds


def training_runs(domain, results):
    """Step 2: the training runs of the domain's sessions that the project holds, as [{run_id, session, started_utc,
    referenced}] in order of start: the run copies named by the verification records of the analyses (referenced) and
    every other run copy of a session of the domain in RESULTS/run_copies, verified or not. started_utc is the session
    start that the notebook writes to evidence/run.json before its first job."""
    sessions = {s for s, spec in D.sessions().items() if spec[1] == domain}
    runs = {}

    def add(folder, referenced):
        path = folder / 'evidence/run.json'
        require(path.is_file(), 'Training run without evidence/run.json: ' + folder.name)
        info = json.loads(path.read_text())
        m = RUN_NAME.match(str(info.get('run_id')))
        require(info.get('run_id') == folder.name and m is not None and m['session'] in sessions,
                'Training run of another domain or with another identity: ' + folder.name)
        runs[folder.name] = dict(run_id=folder.name, session=m['session'], started_utc=A.utc(info['started_utc']).isoformat(),
                                 referenced=referenced or runs.get(folder.name, {}).get('referenced', False))
    for res in results.values():
        for eng in res['engineering'].values():
            ver = json.loads((ROOT / eng['verification_record']['path']).read_text())
            p = Path(ver['run_copy'])
            add(p if p.is_absolute() else ROOT / p, True)
    copies = RESULTS / 'run_copies'
    if copies.is_dir():
        for folder in sorted(copies.iterdir()):
            m = RUN_NAME.match(folder.name)
            if folder.is_dir() and m is not None and m['session'] in sessions and folder.name not in runs:
                add(folder, False)
    return sorted(runs.values(), key=lambda r: (r['started_utc'], r['run_id']))


def order(domain, man, train, registration, runs=()):
    """Step 2: the training of the domain started after the archive manifest and after its registration. train holds the
    job records of the analysed runs, runs the training runs of the domain (training_runs)."""
    starts = [A.utc(r['started_utc']) for recs, _ in train.values() for r in recs.values()]
    require(starts, 'No training job records')
    first_job = min(starts)
    sessions = [A.utc(r['started_utc']) for r in runs]
    first, made = min([first_job] + sessions), A.utc(man['created_utc'])
    require(first > made, 'A training job or session started before the archive manifest was written')
    require(registration is not None, 'The registration record of the archive is required (--registration)')
    registration = Path(registration)
    reg = json.loads(registration.read_text())
    require(isinstance(reg.get('url'), str) and OSF_URL.match(reg['url']) is not None,
            'The registration record needs the URL of the OSF registration (https://osf.io/<id>)')
    files = ((reg.get('domains') or {}).get(domain) or {}).get('files') or {}
    out = SC.OUT_ROOT / domain
    require(all(files.get(n) == file_sha(out / n) for n in REGISTERED), 'The registered files differ from the archive of this domain')
    when = A.utc(reg['registered_utc'])
    require(made < when < first, 'The registration must follow the archive manifest and precede the first training job or session')
    return dict(archive_manifest_created_utc=man['created_utc'], first_training_job_started_utc=first_job.isoformat(),
                first_training_session_started_utc=min(sessions).isoformat() if sessions else None, training_runs=list(runs),
                registration=dict(path=SC.rel(registration), sha256=file_sha(registration), url=reg['url'], registered_utc=reg['registered_utc']))


def registration_binding(domain, registration, results):
    """Second attempt of the station domains (None otherwise: first attempt, wind variant): the registration record
    checked by order() is the record of this domain's archive under its own name; the training bundle of the domain
    holds it (its manifest lists the record with this SHA-256 and names it as prediction_registration); and every
    session of the analysed results was verified as a run of that bundle. The record the comparison checks is thereby
    the record the training bundle was built with."""
    if SC.AM.selected() != domain:
        return None
    record, own = SC.of_domain(PREDICTION_REGISTRATION), SC.of_domain(TRAINING_MANIFEST)
    require(Path(registration).resolve() == record.resolve(), 'The registration record of this domain is ' + SC.rel(record))
    manifest = json.loads(own.read_text())
    bound, digest = manifest.get('prediction_registration') or {}, file_sha(record)
    require(bound.get('path') == SC.rel(record) and bound.get('sha256') == digest == manifest['files'].get(SC.rel(record)),
            'The training bundle of this domain was built with another registration record of the prediction archive')
    for res in results.values():
        for session, eng in res['engineering'].items():
            ver = json.loads((ROOT / eng['verification_record']['path']).read_text())
            require(ver.get('bundle_zip_sha256') == manifest['zip_sha256'],
                    'A session did not run the training bundle that holds the registration record: ' + session)
    return dict(manifest=SC.rel(own), manifest_sha256=file_sha(own), zip_sha256=manifest['zip_sha256'])


def measured_pool(family, domain, worlds, Wd, master, preds, result):
    """Step 3: the measured pooled quantities recomputed from the training forecasts; must equal RESULT.json. Returns
    (pooled, draws, models, losses)."""
    models = {w: {m: p for m, p in AD.world_models(family, domain, w, Wd[w], preds).items() if p is not None} for w in worlds}
    L = {w: {m: AD.losses_of(p, Wd[w]) for m, p in models[w].items()} for w in worlds}
    rows = [r for w in worlds for r in AD.world_records(family, w, Wd[w], L[w])]
    pooled, draws = SC.pool({(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}, worlds, Wd, master)
    for group, scopes in pooled.items():
        for scope, res in scopes.items():
            ref = result['pooled'][PRIMARY][group][scope]['all']
            require(res['records_excluded_nonfinite'] == ref['records_excluded_nonfinite'], f'Excluded records differ from RESULT.json: {group} {scope}')
            require(set(res['quantities']) == set(ref['quantities']), f'Quantities differ from RESULT.json: {group} {scope}')
            for q, v in res['quantities'].items():
                for k in ('point', 'interval'):
                    x, y = v[k], ref['quantities'][q][k]
                    same = (x is None and y is None) or (x is not None and y is not None and np.allclose(x, y, rtol=0, atol=TOL))
                    require(same, f'Recomputed measured value differs from RESULT.json: {group} {scope} {q} {k}')
    return pooled, draws, models, L


def violation_id(v):
    """Identity of a binding violation: SHA-256 of its fields (canonical JSON), the display text excluded."""
    return sha(json.dumps({k: x for k, x in v.items() if k not in ('id', 'text')}, sort_keys=True, allow_nan=False).encode())


def violation(text, kind, family, world, policy=None, **values):
    """A binding violation: kind, family, world, policy, the values of both sides, display text and identity."""
    v = dict(kind=kind, family=family, world=world, policy=policy, **values)
    return dict(v, text=text, id=violation_id(v))


def binding(domain, family, worlds, chosen, recs, preds, dom):
    """Step 4 for the chosen jobs of a family on the given worlds: (violations, base-forecast agreement)."""
    out, rel_l2, undefined = [], {}, {}
    for w in worlds:
        e = chosen[family, w]['record']
        if e['worlds_manifest_sha256'] != dom['manifest_sha']:
            out.append(violation(f'{family} {w}: worlds manifest differs', 'worlds_manifest', family, w,
                                 emulation=e['worlds_manifest_sha256'], analysis=dom['manifest_sha']))
        pin = D.resolve(w)['evaluation'][1]
        if e['evaluation_sha256'] != pin:
            out.append(violation(f'{family} {w}: evaluation arrays differ from the pin', 'evaluation', family, w,
                                 emulation=e['evaluation_sha256'], pin=pin))
        for pol in ('C',) + tuple(GD.TREATED):
            t = recs.get(f'train_{family}_{domain}_{w}_{pol}')
            emulated, trained = (e.get('intended_batches_sha256') or {}).get(pol), None if t is None else GD.digest(t['intended_batches'])
            if trained is None or trained != emulated:
                out.append(violation(f'{family} {w} {pol}: batches of the emulation and the training job differ', 'batches', family, w, pol,
                                     emulation=emulated, training=trained))
        base = preds.get(f'F_{family}_{domain}_{w}')
        if base is None:
            out.append(violation(f'{family} {w}: no base forecast of the training session', 'base_missing', family, w,
                                 emulation_array_sha256=P.array_hash(chosen[family, w]['arrays']['F'])))
            continue
        arrays = dict(emulation_array_sha256=P.array_hash(chosen[family, w]['arrays']['F']), training_array_sha256=P.array_hash(base))
        a, b = base.astype(np.float64), chosen[family, w]['arrays']['F'].astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            undefined[w] = 'a base forecast is not finite'
            out.append(violation(f'{family} {w}: base forecasts not finite', 'base_not_finite', family, w,
                                 emulation_finite=bool(np.isfinite(b).all()), training_finite=bool(np.isfinite(a).all()), **arrays))
            continue
        na, nd = float(np.linalg.norm(a)), float(np.linalg.norm(b - a))
        if na == 0.0 and nd > 0.0:
            undefined[w] = 'the training base forecast is zero and the emulated one is not'
            out.append(violation(f'{family} {w}: base forecasts differ (training forecast zero)', 'base_training_zero', family, w,
                                 difference_l2=nd, **arrays))
            continue
        rel_l2[w] = nd / na if na > 0.0 else 0.0
        if rel_l2[w] > BINDING_TOLERANCE:
            out.append(violation(f'{family} {w}: base forecasts differ (relative L2 {rel_l2[w]!r})', 'base_differs', family, w,
                                 relative_l2_difference=rel_l2[w], tolerance=BINDING_TOLERANCE, **arrays))
    return out, dict(worlds=len(worlds), max_relative_l2_difference=max(rel_l2.values()) if rel_l2 else None,
                     relative_l2_difference=rel_l2, undefined=undefined,
                     bit_identical_worlds=sum(int(np.array_equal(preds[f'F_{family}_{domain}_{w}'], chosen[family, w]['arrays']['F'])) for w in rel_l2))


def violations_explained(files, explained):
    """Earlier binding violations of the domain and the record that explains them: (identities explained, report). The
    record holds an explanation, names every violation file of the domain with its SHA-256 (violation_files) and lists
    the identity of every violation those files hold (violation_ids); each identity is recomputed from its fields."""
    if not files:
        require(explained is None, '--violations-explained is given, but no binding violation is recorded for this domain')
        return set(), None
    require(explained is not None, 'Binding violations are recorded for this domain; explain them first (--violations-explained): '
            + ', '.join(f.name for f in files))
    explained = Path(explained)
    rec = json.loads(explained.read_text())
    named = rec.get('violation_files') or {}
    require(bool(rec.get('explanation')) and set(named) == {f.name for f in files} and all(named[f.name] == file_sha(f) for f in files),
            'The explanation record must hold an explanation and name every violation file of the domain with its SHA-256')
    known = set()
    for f in files:
        for v in json.loads(f.read_text())['violations']:
            require(isinstance(v, dict) and v.get('id') == violation_id(v), 'A recorded violation lacks its identity: ' + f.name)
            known.add(v['id'])
    listed = rec.get('violation_ids')
    require(isinstance(listed, list) and set(listed) == known,
            'The explanation record must list the identity of every recorded violation (violation_ids)')
    return known, dict(path=SC.rel(explained), sha256=file_sha(explained), violation_files=named, violation_ids=sorted(known))


def emulated_pool(family, domain, worlds, Wd, master, chosen, recs):
    """Step 5: the emulated pooled quantities over the records that enter the measured values. Returns (pooled, draws,
    left-out world:policy records, losses)."""
    ok = lambda w, pol: recs[f'train_{family}_{domain}_{w}_{pol}']['status'] == 'passed'
    left_out = {(w, pol) for w in worlds for pol in GD.TREATED if not (ok(w, pol) and ok(w, 'C'))}   # a policy needs itself and its control
    L = {w: {m: AD.losses_of(chosen[family, w]['arrays'][m], Wd[w]) for m in SC.MODELS} for w in worlds}
    rows = []
    for w in worlds:
        for r in AD.world_records(family, w, dict(Wd[w], bridge=False), L[w]):
            rows.append(dict(r, defined=False) if (w, r['policy']) in left_out else r)
    pooled, draws = SC.pool({(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}, worlds, Wd, master)
    return pooled, draws, sorted(f'{w}:{p}' for w, p in left_out), L


def same_value(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL * max(1.0, abs(a))


def same_interval(a, b):
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))


def deposited_and_recomputed(family, pred, pooled, left_out):
    """Step 5: every deposited value of a family against its recomputation: the point of every quantity, and the interval
    where PREDICTIONS.json holds one (lambda_sib of the cells, every secondary quantity); compared names what was
    compared. The intervals of tau and sigma_sib are not deposited: they are reported with the recomputation only."""
    affected = lambda g: [x for x in left_out if x.split(':')[1] in SC.GROUP_POLICIES[g]]
    rows = []
    cells = {c['stratum']: c for c in pred['cells'] if c['family'] == family}
    for k, s in enumerate(STRATA):
        left = affected('half_pooled')
        intervals = cells[k].get('emulated_interval')
        require(isinstance(intervals, dict) and set(intervals) == {'lambda_sib'},
                f'PREDICTIONS.json holds no interval of lambda_sib for {family} {s}')
        for q in SC.CELL_QUANTITIES:
            rec = pooled['half_pooled'][s]['quantities'][q]
            dep = dict(point=cells[k][q], **({'interval': intervals[q]} if q in intervals else {}))
            eq = same_value(dep['point'], rec['point']) and (q not in intervals or same_interval(dep['interval'], rec['interval']))
            rows.append(dict(family=family, group='half_pooled', scope=s, quantity=q, deposited=dep,
                             recomputed=dict(point=rec['point'], interval=rec['interval']), compared=sorted(dep), records_left_out=left, equal=eq))
            require(bool(left) or eq, f'Recomputed prediction differs from PREDICTIONS.json: {family} {s} {q}')
    for g in SC.SECONDARY_GROUPS:
        left = affected(g)
        defined = pooled[g]['overall']['quantities']
        names = [q for q in SC.SECONDARY_RATIOS if q in defined] + (['sib_minus_far_over_tau'] if g == 'Q' else [])
        require(sorted(pred['secondary'][family][g]) == sorted(names), f'Deposited secondary quantities differ from the pooling: {family} {g}')
        for q in names:
            dep, rec = pred['secondary'][family][g][q], defined[q]
            eq = same_value(dep['point'], rec['point']) and same_interval(dep['interval'], rec['interval'])
            rows.append(dict(family=family, group=g, scope='overall', quantity=q, deposited=dict(point=dep['point'], interval=dep['interval']),
                             recomputed=dict(point=rec['point'], interval=rec['interval']), compared=['interval', 'point'], records_left_out=left, equal=eq))
            require(bool(left) or eq, f'Recomputed prediction differs from PREDICTIONS.json: {family} {g} {q}')
    return rows


# ---------------------------------------------------------------- descriptive statistics (comparison.descriptive)

def paired(measured, measured_draws, predicted, predicted_draws):
    """Predicted and measured value with intervals and their paired difference, predicted minus measured, over the same
    draws of the domain bootstrap (interval as in the frozen analysis: defined draws, linear quantiles)."""
    point = None if measured['point'] is None or predicted['point'] is None else predicted['point'] - measured['point']
    keep = lambda v: dict(point=v['point'], interval=v['interval'], draws_dropped=v.get('draws_dropped'))
    return dict(measured=keep(measured), predicted=keep(predicted),
                predicted_minus_measured=A.summarize_draws(point, np.asarray(predicted_draws, dtype=np.float64) - np.asarray(measured_draws, dtype=np.float64)))


def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def unit_agreement(Wd, worlds, Lm, Lp, policies, use):
    """Emulated against measured loss changes (policy minus control, pre period, primary metric) of exposed units and of
    units whose sibling is exposed, over the worlds and policies whose records enter both sides; overall and by stratum
    (G0: scripts/analyze_gradpred_wiki_v01.unit_agreement)."""
    layout = np.asarray(AD.S.STRATA_LAYOUT)
    pairs = {(g, k): ([], []) for g in ('exposed', 'sibling') for k in ('all', 0, 1, 2, 3)}
    for w in worlds:
        for pol in policies:
            if (w, pol) not in use:
                continue
            mask = np.asarray(Wd[w]['masks'][pol])
            dm = Lm[w][pol][PRIMARY][0] - Lm[w]['C'][PRIMARY][0]
            dp = Lp[w][pol][PRIMARY][0] - Lp[w]['C'][PRIMARY][0]
            finite = np.isfinite(dm) & np.isfinite(dp)
            for g, sel in (('exposed', mask == 1), ('sibling', (mask == 0) & (mask[TWIN] == 1))):
                for k in ('all', 0, 1, 2, 3):
                    u = sel & finite if k == 'all' else sel & finite & (layout == k)
                    pairs[g, k][0].extend(dm[u]); pairs[g, k][1].extend(dp[u])
    out = {}
    for (g, k), (a, b) in pairs.items():
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        out.setdefault(g, {})['all' if k == 'all' else f'stratum_{k}'] = dict(
            n=int(len(a)), pearson=pearson(a, b), mean_measured=A.num(a.mean()) if len(a) else None,
            mean_predicted=A.num(b.mean()) if len(b) else None,
            slope_through_origin=A.num(float(a @ b) / float(a @ a)) if len(a) and float(a @ a) > 0 else None)
    return out


def forecast_agreement(trained, emulated, worlds, policies, use):
    """Relative error, cosine and norm ratio between emulated and trained forecast changes, averaged over worlds (and
    policies) whose records enter both sides (G0: scripts/analyze_gradpred_wiki_v01.forecast_agreement)."""
    def pair(a, b):
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return (float(np.linalg.norm(b - a)) / na if na > 0 else math.nan, float(a @ b) / (na * nb) if na > 0 and nb > 0 else math.nan,
                nb / na if na > 0 else math.nan)
    rows = dict(policy=[], control=[])
    base = []
    for w in worlds:
        t, e = trained[w], emulated[w]
        if 'C' in t:
            rows['control'].append(pair(t['C'] - t['F'], e['C'] - e['F']))
        rows['policy'] += [pair(t[p] - t['C'], e[p] - e['C']) for p in policies if (w, p) in use]
        base.append(float(np.abs(e['F'].astype(np.float64) - t['F'].astype(np.float64)).max()))

    def stat(v):
        if not v:
            return dict(mean_relative_error=None, mean_cosine=None, mean_norm_ratio=None, n=0)
        mean = lambda i: A.num(np.mean([x[i] for x in v]))
        return dict(mean_relative_error=mean(0), mean_cosine=mean(1), mean_norm_ratio=mean(2), n=len(v))
    return dict(policy_minus_control=stat(rows['policy']), control_minus_base=stat(rows['control']),
                base_forecast_max_abs_difference=max(base) if base else None, base_forecast_bit_identical_worlds=int(sum(x == 0.0 for x in base)))


def ratio(emulated, logged):
    """emulated / logged, or None and the reason it is undefined."""
    if emulated is None or logged is None:
        return None, 'a value is missing'
    x, y = float(emulated), float(logged)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None, 'a value is not finite'
    if y == 0.0:
        return None, 'both values are zero' if x == 0.0 else 'the logged value is zero'
    r = x / y
    return (r, None) if math.isfinite(r) else (None, 'the ratio is not finite')


def finite_or_none(value):
    return None if value is None or not math.isfinite(float(value)) else float(value)


def step0(family, domain, worlds, chosen, recs):
    """Step 0 of the control at the released parameters (evaluation mode, emulation record) against the loss and gradient
    norm logged at step 0 by the training job of the control (training mode), for the worlds whose control job passed and
    logged losses (other worlds are not listed). Per world the two values, their ratio and, when the ratio is undefined,
    the reason; the summary is over the defined ratios, with the number of undefined ones by reason. The gradient norm is
    compared before clipping; a training log without it (Chronos-2 logs the norm after its native clipping) leaves the
    gradient-norm ratio undefined rather than comparing it with a clipped norm."""
    rows = dict(loss=[], grad_norm=[])
    for w in worlds:
        log, s0 = recs.get(f'train_{family}_{domain}_{w}_C'), chosen[family, w]['record']['step0']
        if log is None or log.get('status') != 'passed' or not log.get('losses'):
            continue
        logged = dict(loss=log['losses'][0], grad_norm=(log.get('grad_norms_before_clipping') or [None])[0])
        for name in rows:
            if name == 'grad_norm' and not log.get('grad_norms_before_clipping'):
                r, why = None, 'no gradient norm before clipping in the training log'
            else:
                r, why = ratio(s0[f'{name}_emulated'], logged[name])
            rows[name].append(dict(world=w, emulated=finite_or_none(s0[f'{name}_emulated']), logged=finite_or_none(logged[name]), ratio=r,
                                   undefined=why))

    def stat(v):
        defined = [x['ratio'] for x in v if x['ratio'] is not None]
        reasons = {}
        for x in v:
            if x['undefined'] is not None:
                reasons[x['undefined']] = reasons.get(x['undefined'], 0) + 1
        return dict(min=min(defined) if defined else None, mean=A.fmean(defined) if defined else None, max=max(defined) if defined else None,
                    n=len(defined), undefined=len(v) - len(defined), undefined_by_reason=reasons, worlds=v)
    return dict(loss_ratio_emulated_over_logged=stat(rows['loss']), grad_norm_ratio_emulated_over_logged=stat(rows['grad_norm']),
                note='The emulation takes the step-0 gradient in evaluation mode; Chronos-2 trains with dropout 0.1 (as in G0)')


def alignment(family, worlds, chosen):
    """Cosines of the unit gradient differences of sibling pairs and of units of different pairs, by stratum (G0:
    scripts/analyze_gradpred_wiki_v01.alignment; pair p holds units 2p and 2p + 1)."""
    layout = np.asarray(AD.S.STRATA_LAYOUT)
    out = {}
    for k in range(4):
        sib, other, true = [], [], []
        for w in worlds:
            for p in chosen[family, w]['info']['pair_info']:
                if int(layout[2 * p['pair']]) != k:
                    continue
                for store, key in ((sib, 'cos_delta'), (true, 'cos_true'), (other, 'cos_delta_other_pair')):
                    if p.get(key) is not None:
                        store.append(p[key])
        mean = lambda v: A.fmean(v) if v else None
        out[f'stratum_{k}'] = dict(sibling_cos_delta_mean=mean(sib), sibling_cos_true_mean=mean(true),
                                   other_pair_cos_delta_mean=mean(other), pairs=len(sib))
    return out


# ---------------------------------------------------------------- the comparison

def compare(domain, registration=None, explained=None):
    fz = verify_frozen()
    man, pred, refs, chosen = read_archive(domain)
    plan, fr, _ = AD.verify_frozen()
    d = D.design()
    dom = AD.domain_inputs(domain, d)
    require(man['worlds_manifest']['sha256'] == dom['manifest_sha'], 'The archive belongs to other worlds')
    worlds = list(dom['worlds'])
    Wd = {w: AD.world_inputs(w, dom) for w in worlds}
    missing = [f for f in FAMILIES if not (RESULTS / domain / f / 'RESULT.json').is_file()]
    require(not missing, 'The comparison runs after the frozen analysis of all four families; missing: ' + ', '.join(missing))
    out = SC.OUT_ROOT / domain
    known, explanation = violations_explained(sorted(out.glob('BINDING_VIOLATION_*.json')), explained)
    complete = [f for f in FAMILIES if all((f, w) in chosen for w in worlds)]
    require(complete == [f for f in FAMILIES if f in pred['complete_families']], 'Complete families differ from PREDICTIONS.json')
    results, train, measured, base, violations = {}, {}, {}, {}, []
    for family in FAMILIES:
        results[family] = json.loads((RESULTS / domain / family / 'RESULT.json').read_text())
        recs, preds = train[family] = training(domain, family, results[family], fr, dom, Wd, d)
        measured[family] = measured_pool(family, domain, worlds, Wd, dom['master'], preds, results[family])
        v, base[family] = binding(domain, family, [w for w in worlds if (family, w) in chosen], chosen, recs, preds, dom)
        violations += v
    unexplained = sorted({v['id'] for v in violations} - known)
    if unexplained:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        SC.write_json(out / f'BINDING_VIOLATION_{stamp}.json',
                      dict(domain=domain, created_utc=now(), violations=violations, unexplained=unexplained, base_forecasts=base,
                           explained_before=sorted(known), note='The comparison stopped before any criterion (design: comparison.binding).'))
        raise RuntimeError(f'{len(violations)} binding violations ({len(unexplained)} not explained); see BINDING_VIOLATION_{stamp}.json')
    timing = order(domain, man, train, registration, training_runs(domain, results))
    bundle = registration_binding(domain, registration, results)
    if bundle is not None:
        timing['registration']['training_bundle'] = bundle
    emulated, recomputed = {}, []
    for family in complete:
        emulated[family] = emulated_pool(family, domain, worlds, Wd, dom['master'], chosen, train[family][0])
        recomputed += deposited_and_recomputed(family, pred, emulated[family][0], emulated[family][2])
    # cells, draws and criteria
    cells, mdraws, pdraws = [], [], []
    for family in FAMILIES:
        for k, s in enumerate(STRATA):
            m = results[family]['pooled'][PRIMARY]['half_pooled'][s]['all']['quantities']['lambda_sib']
            e = emulated[family][0]['half_pooled'][s]['quantities']['lambda_sib'] if family in emulated else None
            cells.append(dict(family=family, stratum=k, measured=m['point'], interval=m['interval'], predicted=None if e is None else e['point']))
            mdraws.append(measured[family][1]['half_pooled'][s]['lambda_sib'])
            pdraws.append(emulated[family][1]['half_pooled'][s]['lambda_sib'] if family in emulated else np.full(AD.DRAWS, np.nan))
    mdraws, pdraws = np.stack(mdraws, axis=1), np.stack(pdraws, axis=1)
    statement = C.evaluate(cells, mdraws)
    sim = refs['domain_stratum_mean_pair_similarity']
    for family, res in results.items():
        diag = res['diagnostics']['strata_by_measure']['all']
        require(all(abs(diag[s][SC.SIMILARITY_KEY]['mean'] - sim[s]) <= TOL for s in STRATA), 'R3 similarity differs from RESULT.json: ' + family)
    out_refs, beyond = None, None
    if statement['evaluable']:
        values = {name: [next(c[name] for c in refs['cells'] if c['family'] == cell['family'] and c['stratum'] == cell['stratum']) for cell in cells]
                  for name in ('R1', 'R2', 'R3')}
        out_refs = {name: C.reference_statistics(cells, v) for name, v in values.items()}
        beyond = C.beyond_references(cells, mdraws, pdraws, values)
    # descriptive statistics
    cell_quantities, secondary, families = [], {}, {}
    for family in emulated:
        (ep, ed, left, Lp), (mp, md, models, Lm) = emulated[family], measured[family]
        for k, s in enumerate(STRATA):
            mq = results[family]['pooled'][PRIMARY]['half_pooled'][s]['all']['quantities']
            cell_quantities.append(dict(family=family, stratum=k, **{q: paired(mq[q], md['half_pooled'][s][q], ep['half_pooled'][s]['quantities'][q],
                                                                               ed['half_pooled'][s][q]) for q in SC.CELL_QUANTITIES}))
        secondary[family] = {}
        for g in SC.SECONDARY_GROUPS:
            mq, eq = results[family]['pooled'][PRIMARY][g]['overall']['all']['quantities'], ep[g]['overall']['quantities']
            names = [q for q in SC.SECONDARY_RATIOS + (('sib_minus_far_over_tau',) if g == 'Q' else ()) if q in mq or q in eq]
            require(all(q in mq and q in eq for q in names), f'Predicted and measured quantities differ: {family} {g}')
            for q in names:
                secondary[family][f'{g}.{q}'] = paired(mq[q], md[g]['overall'][q], eq[q], ed[g]['overall'][q])
        use = {(w, p) for w in worlds for p in GD.TREATED if f'{w}:{p}' not in left and p in models[w] and 'C' in models[w]}
        emu = {w: chosen[family, w]['arrays'] for w in worlds}
        families[family] = dict(
            unit_level=dict(half_saturation=unit_agreement(Wd, worlds, Lm, Lp, AD.HALF, use),
                            sparse={p: unit_agreement(Wd, worlds, Lm, Lp, (p,), use) for p in SPARSE}),
            forecast_level=dict(half_saturation=forecast_agreement(models, emu, worlds, AD.HALF, use),
                                **{p: forecast_agreement(models, emu, worlds, (p,), use) for p in SPARSE}),
            control_step_0=step0(family, domain, worlds, chosen, train[family][0]), gradient_alignment=alignment(family, worlds, chosen),
            records_left_out=left)
    descriptive = dict(paired_rho=C.paired_rho(cells, mdraws, pdraws) if statement['evaluable'] else None,
                       family_assignments=C.family_assignments(cells) if statement['evaluable'] else None,
                       cells=cell_quantities, families=families, not_defined=STRUCTURALLY_UNDEFINED)
    FZ.check_loaded(fz['comparison'])                                   # modules imported inside functions included
    return dict(domain=domain, status='comparison_complete', created_utc=now(), statement=statement, references=out_refs,
                beyond_references=beyond, descriptive=descriptive, cells=cells, deposited_and_recomputed=recomputed, secondary=secondary,
                binding=dict(tolerance=BINDING_TOLERANCE, base_forecasts=base, violations=violations, explanation=explanation),
                order=timing, complete_families=complete, families_with_measured_results=sorted(results),
                inputs=dict(archive_manifest_sha256=file_sha(out / 'ARCHIVE_MANIFEST.json'), predictions_sha256=file_sha(out / 'PREDICTIONS.json'),
                            references_sha256=file_sha(out / 'REFERENCES.json'),
                            results={f: dict(path=SC.rel(RESULTS / domain / f / 'RESULT.json'), sha256=file_sha(RESULTS / domain / f / 'RESULT.json')) for f in results}),
                comparison_script_sha256=file_sha(Path(__file__)), comparison_freeze_record_sha256=file_sha(COMPARISON_FREEZE),
                scoring_freeze_record_sha256=file_sha(SC.SCORING_FREEZE), design_sha256=GD.DESIGN_SHA, environment=SC.environment(), p_values=None,
                **OUTPUT_FIELDS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=D.DOMAINS)
    ap.add_argument('--registration', required=True, type=Path, help='JSON record of the OSF registration of the archive')
    ap.add_argument('--violations-explained', type=Path, help='JSON record explaining the binding violations recorded for the domain')
    a = ap.parse_args(argv)
    SC.select_domain(a.domain)        # second attempt of the station domains: the admitted domain this run works on
    target = SC.OUT_ROOT / a.domain / 'COMPARISON.json'
    require(not target.exists(), 'The comparison runs once; its output exists')
    result = compare(a.domain, a.registration, a.violations_explained)
    SC.write_json(target, result)
    print(json.dumps(dict(domain=a.domain, statement=result['statement'].get('statement'), rho=result['statement'].get('rho'),
                          informative_cells=result['statement'].get('informative_cells'), within_factor_2=result['statement'].get('within_factor_2')), indent=1))


if __name__ == '__main__':
    main()
