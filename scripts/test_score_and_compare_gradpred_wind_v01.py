"""Tests of the wind variants of the scoring and comparison scripts (scripts/score_gradpred_wind_v01.py,
scripts/analyze_gradpred_wind_v01.py) on the formal-marked copy of the 2025 wind rehearsal worlds and the synthetic
forecasts of the wind-analysis tests (scripts/test_analyze_tpami_wind_v01.py, whose fixtures are reused).

The inputs are those of the wind-analysis tests without their low-information edits, which change evaluation targets that
the emulation's input checks compare with the training fragments (env below). The whole procedure for four families:
training sessions and their frozen wind analyses (RESULT.json), emulation runs of
fast3_wind and tirex_wind_a with input checks and the label of the domain, the archive written by the station scoring code
inside the wind block, the registration, and the comparison by the station comparison code inside the wind block. Only the
freeze records of the later scripts are stand-ins (their check is tested in scripts/test_freeze_gradpred_domain_later_v01.py).
Every module name the blocks set must be restored when they end."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import hashlib, io, json, shutil, sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from test_analyze_tpami_wind_v01 import synth, write_session, FREEZE_UTC, pytestmark  # noqa: F401
import test_analyze_tpami_wind_v01 as TW
import analyze_tpami_domain_v01 as AD
import analyze_tpami_wind_v01 as AW
import run_gradpred_domain_v01 as GD
import run_gradpred_wind_v01 as RW
import run_tpami_domain_v01 as SM
import run_tpami_wind_v01 as M
import score_gradpred_domain_v01 as SC
import analyze_gradpred_domain_v01 as CMP
import score_gradpred_wind_v01 as SW
import analyze_gradpred_wind_v01 as CW
import freeze_gradpred_domain_later_v01 as FZ

sha = lambda b: hashlib.sha256(b).hexdigest()
DOMAIN = 'wind'


def names():
    return (SC.D, SC.AD, SC.DOMAIN_FREEZE, SC.BUNDLE_MANIFEST, SC.source_files, SC.check_emulation, SC.stratum_similarity,
            SC.SIMILARITY_KEY, dict(SC.OUTPUT_FIELDS), CMP.D, CMP.AD, CMP.COMPARISON_FREEZE, CMP.recorded_extra, dict(CMP.OUTPUT_FIELDS),
            FZ.CONFIG, GD.D, GD.run_emulation)


STATION = names()


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    """The env of the wind-analysis tests with the flag edits only: formal-marked, pinned copy of the rehearsal worlds,
    the rehearsal acquisition folder, temporary frozen wind design, wind plan and wind-run freeze record, the station plan
    and analysis marked frozen by a temporary station freeze record, synthetic Wikipedia evidence."""
    tmp = tmp_path_factory.mktemp('wind_inputs')
    worlds = tmp / 'worlds'
    shutil.copytree(TW.REHEARSAL / 'worlds', worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    d = json.loads(M.DESIGN.read_text())
    edits = dict(flags=TW.flag_edits(worlds, man))
    man.update(mode='formal', design_sha256=d['domains']['wind']['design_sha256'])
    (worlds / 'manifest.json').write_text(json.dumps(man))
    acq = TW.REHEARSAL / 'acquisition'
    d['domains']['wind'].update(worlds=str(worlds), acquisition=str(acq))
    d['input_pins']['wind'] = dict(manifest_sha256=TW.sha(worlds / 'manifest.json'),
                                   world_metadata_sha256={w: TW.sha(worlds / w / 'world_metadata.json') for w in M.world_names(man)},
                                   acquisition_sha256={n: TW.sha(acq / n) for n in ('daily.npz', 'passed_pairs.json')})
    design = tmp / 'design.json'
    design.write_text(json.dumps(d))
    plan = json.loads(AW.PLAN.read_text())
    plan['status'] = 'frozen_for_test'
    plan_path = tmp / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    wiki = tmp / 'wiki'
    for fam in TW.X.FAMILIES:
        TW.wiki_evidence(wiki, fam)
    saved = (M.DESIGN, M.DESIGN_SHA, AW.PLAN, AW.PLAN_SHA, AW.FREEZE_RECORD, AW.WIKI_EVIDENCE, AW.SHARED_WINDOW, AD.PLAN_SHA, AD.FREEZE_RECORD)
    M.DESIGN, M.DESIGN_SHA = design, TW.sha(design)
    AW.PLAN, AW.PLAN_SHA, AW.WIKI_EVIDENCE = plan_path, TW.sha(plan_path), wiki
    AW.SHARED_WINDOW = ('2024-08-26', '2024-12-31')
    AD.PLAN_SHA = TW.sha(AD.PLAN)
    station = tmp / 'station_freeze_record.json'
    station.write_text(json.dumps(dict(analysis_script_sha256=TW.sha(AD.__file__), plan_sha256=AD.PLAN_SHA)))
    AD.FREEZE_RECORD = station
    out = dict(tmp=tmp, worlds=worlds, acq=acq, design=d, wiki=wiki, edits=edits, freeze=tmp / 'freeze_record.json', station=station)
    AW.FREEZE_RECORD = out['freeze']
    TW.write_freeze(out)
    try:
        yield out
    finally:
        M.DESIGN, M.DESIGN_SHA, AW.PLAN, AW.PLAN_SHA, AW.FREEZE_RECORD, AW.WIKI_EVIDENCE, AW.SHARED_WINDOW, AD.PLAN_SHA, AD.FREEZE_RECORD = saved


@pytest.fixture(scope='module')
def dom(env):
    return AW.domain_inputs(M.design())


@pytest.fixture(scope='module')
def W(dom):
    return {w: AW.world_inputs(w, dom) for w in dom['worlds']}


def emulation_record(job, session, arrays, info, dom, start, sources):
    w, family = job['world'], job['family']
    buf = io.BytesIO(); np.savez(buf, **arrays); npz = buf.getvalue()
    r = dict(job=job, session=session, status='passed', started_utc=start.isoformat(), finished_utc=(start + timedelta(seconds=4)).isoformat(),
             design_sha256=GD.DESIGN_SHA, wiki_design_sha256=GD.R.DESIGN_SHA, domain_run_design_sha256=M.DESIGN_SHA, test_mode=False,
             worlds_mode='formal', worlds_manifest_sha256=dom['manifest_sha'], gpu='NVIDIA A100-SXM4-40GB', label=M.LABEL,
             initial_state_sha256=GD.design()['predictor']['base_state_sha256'][family], training_mode=False, equivalence=dict(max_rel=0.0),
             evaluation_sha256=M.resolve(w)['evaluation'][1], intended_batches_sha256=GD.batch_digests(w),
             step0=dict(loss_logged=None, loss_emulated=0.5, grad_norm_logged=None, grad_norm_emulated=2.0, gated=False),
             emulation=dict(file_sha256=sha(npz), info_sha256=sha(info), array_hashes={m: GD.P.array_hash(v) for m, v in arrays.items()}), **sources)
    return r, npz


@pytest.fixture(scope='module')
def chain(env, dom, W, tmp_path_factory):
    """Training sessions and frozen wind analyses of the four families; emulation runs of the two wind sessions;
    stand-in freeze records of the wind chain, bundle manifest and bundle; the archive; the registration. Clock as in the
    station test: wind-run freeze T0, builder frozen T0 + 1 min, emulation from T0 + 2 min, archive at T0 + 45 min,
    registration at T0 + 50 min, training from T0 + 1 h."""
    T0 = FREEZE_UTC
    tmp = tmp_path_factory.mktemp('wind_chain')
    mp = pytest.MonkeyPatch()
    try:
        fr = json.loads(env['freeze'].read_text())            # the wind-run freeze record pins the wind emulation runner (freeze script: OTHERS)
        fr['files']['scripts/run_gradpred_wind_v01.py'] = SC.file_sha(ROOT / 'scripts/run_gradpred_wind_v01.py')
        env['freeze'].write_text(json.dumps(fr))
        records = {}
        for kind in FZ.KINDS:
            records[kind] = dict(kind=kind, created_utc=(T0 + timedelta(minutes=1)).isoformat(), script=dict(path=FZ.WIND['scripts'][kind],
                                 sha256=SC.file_sha(ROOT / FZ.WIND['scripts'][kind])), files={})
            (tmp / f'{kind}_freeze.json').write_text(json.dumps(records[kind]))
        mp.setattr(FZ, 'check', lambda kind, config=None, loaded=True: records[kind])
        mp.setattr(FZ, 'check_loaded', lambda record: None)
        for name, value in dict(DOMAIN_FREEZE=env['freeze'], BUNDLE_MANIFEST=tmp / 'dist' / 'manifest.json', BUNDLE_ZIP=tmp / 'dist' / 'bundle.zip',
                                BUNDLE_FREEZE=tmp / 'bundle_freeze.json', SCORING_FREEZE=tmp / 'scoring_freeze.json',
                                COMPARISON_FREEZE=tmp / 'comparison_freeze.json').items():
            mp.setattr(SW, name, value)
        mp.setattr(SC, 'OUT_ROOT', tmp / 'archive')
        mp.setattr(CMP, 'RESULTS', tmp / 'results')
        mp.setattr(SC, 'now', lambda: (T0 + timedelta(minutes=45)).isoformat())
        mp.setattr(CMP, 'now', lambda: (T0 + timedelta(hours=30)).isoformat())
        (tmp / 'dist').mkdir()
        (tmp / 'dist' / 'bundle.zip').write_bytes(b'synthetic wind bundle')
        (tmp / 'dist' / 'manifest.json').write_text(json.dumps(dict(
            status='formal', builder_sha256=records['bundle']['script']['sha256'], prediction_design_sha256=GD.DESIGN_SHA,
            domain_run_design_sha256=M.DESIGN_SHA, worlds_manifest_sha256=dict(wind=dom['manifest_sha']), zip_sha256=sha(b'synthetic wind bundle'))))
        for family in SC.FAMILIES:                                      # training session and frozen wind analysis of each family
            path, run = write_session(tmp / 'train' / family, family, W, env['design'], dom)
            (run / 'evidence').mkdir(parents=True, exist_ok=True)       # the session start the notebook writes before its first job
            (run / 'evidence' / 'run.json').write_text(json.dumps(dict(run_id=run.name, started_utc=(T0 + timedelta(minutes=55)).isoformat())))
            result = AW.analyze(family, path)[0]
            out = tmp / 'results' / DOMAIN / family
            out.mkdir(parents=True)
            (out / 'RESULT.json').write_text(json.dumps(result))
        layout = np.asarray(AD.S.STRATA_LAYOUT)
        info = json.dumps(dict(mode='direct', pair_info=[dict(pair=p, cos_true=0.5, cos_delta=0.1 * (1 + int(layout[2 * p])),
                                                              cos_delta_other_pair=None if p == 0 else 0.05) for p in range(32)])).encode()
        runs, k = [], 0
        with SW.wind():
            files = SC.source_files()
            sources = {key: SC.file_sha(path) for key, path in files.items()}
            for session in ('fast3_wind', 'tirex_wind_a'):
                run_id = f'gradpred_domain_{session}_20261126T060200_{len(runs):06d}Z'
                run = tmp / 'emulation' / run_id

                def put(name, data):
                    (run / name).parent.mkdir(parents=True, exist_ok=True)
                    (run / name).write_bytes(data)
                put('evidence/run.json', json.dumps(dict(run_id=run_id, zip_sha256=sha(b'synthetic wind bundle'))).encode())
                put('evidence/input_checks.json', json.dumps(GD.check_inputs(session), indent=1).encode())
                for job in GD.job_list(session):
                    k += 1
                    start = T0 + timedelta(minutes=2, seconds=5 * k)
                    r = dict(job=job, session=session, status='passed', label=M.LABEL, started_utc=start.isoformat(),
                             finished_utc=(start + timedelta(seconds=4)).isoformat())
                    if job['kind'] == 'emulate':
                        arrays = {m: synth(job['world'], m, W[job['world']], job['family']) for m in SC.MODELS}
                        r, npz = emulation_record(job, session, arrays, info, dom, start, sources)
                        put(f'out/jobs/{job["id"]}/emulation.npz', npz)
                        put(f'out/jobs/{job["id"]}/emulation_info.json', info)
                    put(f'out/jobs/{job["id"]}/result.json', json.dumps(r).encode())
                runs.append(run)
            manifest = SC.archive(DOMAIN, runs)
        assert names() == STATION
        folder = tmp / 'archive' / DOMAIN
        registration = tmp / 'registration.json'
        registration.write_text(json.dumps(dict(url='https://osf.io/wind5', registered_utc=(T0 + timedelta(minutes=50)).isoformat(),
                                                domains={DOMAIN: dict(files={n: SC.file_sha(folder / n) for n in CMP.REGISTERED})})))
        yield SimpleNamespace(tmp=tmp, runs=runs, manifest=manifest, folder=folder, registration=registration, records=records, T0=T0, files=files)
    finally:
        mp.undo()


def test_the_wind_archive(chain, dom, W):
    m = chain.manifest
    assert m['domain'] == DOMAIN and m['label'] == 'non-blind supplementary domain' and m['confirmatory'] == 'none'
    assert m['status'] == 'prediction_archive_complete' and len(m['chosen']) == 4 * 8 and all(a['status'] == 'passed' for a in m['attempts'])
    assert m['scoring_script']['sha256'] == SC.file_sha(Path(SC.__file__)) and m['comparison_script']['sha256'] == SC.file_sha(Path(CMP.__file__))
    assert m['wind_scoring_script']['sha256'] == SC.file_sha(Path(SW.__file__)) and m['wind_comparison_script']['sha256'] == SC.file_sha(Path(CW.__file__))
    assert m['domain_run_freeze_record']['sha256'] == SC.file_sha(SW.DOMAIN_FREEZE) and m['domain_run_design_sha256'] == M.DESIGN_SHA
    pred = json.loads((chain.folder / 'PREDICTIONS.json').read_text())
    refs = json.loads((chain.folder / 'REFERENCES.json').read_text())
    assert pred['label'] == refs['label'] == 'non-blind supplementary domain' and pred['not_defined'] == SC.STRUCTURALLY_UNDEFINED
    sim = AW.diagnostics(W, list(dom['worlds']), dom)['strata_by_measure']['all']
    assert refs['domain_stratum_mean_pair_similarity'] == {s: sim[s]['weekday_removed_measure']['mean'] for s in SC.STRATA}
    assert set(chain.files) == set(SW.STATION_SOURCE_FILES()) | {'wind_emulation_runner_sha256'}
    assert chain.files['domain_runner_sha256'] == Path(M.__file__) and chain.files['wind_emulation_runner_sha256'] == Path(RW.__file__)
    assert SW.STATION_SOURCE_FILES()['domain_runner_sha256'] == Path(SM.__file__)          # outside the block: the station runner


def test_the_wind_comparison(chain):
    with CW.wind():
        result = CMP.compare(DOMAIN, chain.registration)
    assert names() == STATION
    json.dumps(result, allow_nan=False)
    assert result['label'] == 'non-blind supplementary domain' and result['confirmatory'] == 'none' and result['enters_no_statement_about_the_predictor']
    assert 'calendar variation' in result['intervals'] and result['wind_comparison_script']['sha256'] == SC.file_sha(Path(CW.__file__))
    assert result['statement']['evaluable'] and result['complete_families'] == list(SC.FAMILIES)
    assert all(c['predicted'] == c['measured'] for c in result['cells']) and all(r['equal'] for r in result['deposited_and_recomputed'])
    for sec in result['secondary'].values():
        assert 'half_pooled.lambda_far' not in sec and 'Q.lambda_far' in sec
    for f in result['descriptive']['families'].values():
        assert f['unit_level']['half_saturation']['exposed']['all']['pearson'] == pytest.approx(1.0)
        assert f['forecast_level']['half_saturation']['policy_minus_control']['mean_relative_error'] == 0.0
    assert result['order']['registration']['url'] == 'https://osf.io/wind5' and result['binding']['violations'] == []
    runs = result['order']['training_runs']
    assert len(runs) == 4 and all(r['referenced'] and r['session'].endswith('_wind_a') and r['run_id'].startswith('tpami_wind_') for r in runs)


def test_the_wind_block_refuses_other_domains_and_unlabelled_records(chain, dom):
    with SW.wind():
        with pytest.raises(RuntimeError, match='wind domain only'):
            SC.AD.domain_inputs('ghcn', M.design())
        world = list(dom['worlds'])[0]
        job = next(j for j in GD.job_list('fast3_wind') if j['kind'] == 'emulate')
        with pytest.raises(RuntimeError, match='without the label of the wind domain'):
            SC.check_emulation(dict(label=None), job, {}, {}, {}, {}, {})
    assert names() == STATION
    with pytest.raises(RuntimeError):                                    # the archive of the domain exists: the scoring runs once
        with SW.wind():
            SC.archive(DOMAIN, chain.runs)
    assert names() == STATION
