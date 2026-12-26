"""Tests of scripts/run_station_same_date_v01.py (runner of the same-date control, E2). The same-date inputs are a draft build
in a temporary folder; the formal worlds are read where they are; no model is loaded and nothing is written into the project."""
from pathlib import Path
import json, shutil, sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_station_same_date_v01 as E
import run_station_same_date_v01 as M

P, RD = M.P, M.RD
NEW = dict(usgs=11, ghcn=8)


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('same_date')
    for domain in M.DOMAINS:
        blobs, man = E.build(domain)
        E.write(root / domain, blobs, man)
    return root


@pytest.fixture
def test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', True)
    monkeypatch.setattr(P, 'load_world', P.load_world)
    monkeypatch.setattr(P, 'load_policy', P.load_policy)


def test_sessions():
    assert sorted(M.sessions()) == sorted(f'{f}_{d}_sd' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex') for d in ('usgs', 'ghcn'))
    assert M.SAME_DATE == ('C_sd', 'Z_sd', 'Q_sd')


@pytest.mark.parametrize('family,domain', [('chronos2', 'usgs'), ('timesfm25', 'usgs'), ('tirex', 'ghcn')])
def test_job_list(inputs, test_mode, family, domain):
    jobs = M.job_list(f'{family}_{domain}_sd', inputs_dir=inputs / domain)
    n = NEW[domain]
    kinds = [j['kind'] for j in jobs]
    gates = 0 if family == 'chronos2' else 1
    assert kinds == ['gate'] * gates + ['base_eval'] * (n + 1) + ['train'] * (1 + 3 * n + 1)
    worlds = M.new_worlds()
    assert len(worlds) == n and 'world_01' not in worlds and worlds == tuple(M.design()['domains'][domain]['new_worlds'])
    assert [j['world'] for j in jobs[gates:gates + n + 1]] == ['world_01'] + list(worlds)
    repro = jobs[gates + n + 1]
    assert repro['id'] == f'repro_train_{family}_{domain}_world_01_C_sd' and repro['reproduces'] == f'train_{family}_{domain}_world_01_C_sd'
    assert (repro['world'], repro['policy']) == ('world_01', 'C_sd')
    train = jobs[gates + n + 2:-1]
    assert [(j['world'], j['policy']) for j in train] == [(w, p) for w in worlds for p in M.SAME_DATE]
    assert all(j['id'] == f"train_{family}_{domain}_{j['world']}_{j['policy']}" for j in train)
    assert jobs[-1] == dict(train[0], id='repeat_' + train[0]['id'], repeat_of=train[0]['id'])
    lr = RD.design()['learning_rates'][family]
    assert all(j['lr'] == lr for j in jobs if j['kind'] == 'train') and len({j['id'] for j in jobs}) == len(jobs)


@pytest.mark.parametrize('domain', M.DOMAINS)
def test_loaders_of_a_new_world(inputs, test_mode, domain):
    M.job_list(f'timesfm25_{domain}_sd', inputs_dir=inputs / domain)
    world = M.new_worlds()[0]
    meta, contexts = M.load_world(world)
    formal_meta, formal_contexts = RD.load_world(world)
    assert contexts.shape == (192, P.C_LEN) and np.array_equal(contexts, formal_contexts)
    assert meta['training_seed'] == formal_meta['training_seed'] and meta['evaluation_sha256'] == formal_meta['evaluation_sha256']
    assert set(meta['files']) == set(M.SAME_DATE)
    c, batches_c = RD.load_policy(world, formal_meta, 'C')
    masks = E.npz_arrays((inputs / domain / world / 'assignments.npz').read_bytes())
    for pol, main in (('C_sd', 'C'), ('Z_sd', 'Z'), ('Q_sd', 'Q')):
        frag, batches = M.load_policy(world, meta, pol)
        assert frag.shape == (256, P.C_LEN + P.H_LEN) and len(batches) == P.STEPS and all(len(b) == P.BATCH for b in batches)
        assert np.array_equal(frag[:192], c[:192]) and np.array_equal(masks[pol], masks[main])
        formal_frag, formal_batches = RD.load_policy(world, formal_meta, main)
        exposed = np.flatnonzero(masks[pol])
        assert batches == formal_batches and np.array_equal(frag[192 + exposed], formal_frag[192 + exposed])
    with pytest.raises(RuntimeError, match='Not a same-date policy'):
        M.load_policy(world, meta, 'C')


def test_only_the_world_of_the_reproduction_comes_from_the_formal_worlds(inputs, test_mode):
    M.job_list('moirai2_ghcn_sd', inputs_dir=inputs / 'ghcn')
    meta, contexts = M.load_world('world_01')
    assert contexts.shape == (192, P.C_LEN) and 'C_sd' in meta['files']
    assert Path(meta['files']['C_sd']['train.npz'][0]) == RD.STATE['worlds_dir'] / 'world_01/C_sd/train.npz'
    frag, batches = M.load_policy('world_01', meta, 'C_sd')
    assert frag.shape == (256, P.C_LEN + P.H_LEN) and len(batches) == P.STEPS
    with pytest.raises(RuntimeError, match='Only the world of the reproduction'):
        M.load_world('world_02')


def test_inputs_outside_the_test_mode(inputs, monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        M.job_list('chronos2_usgs_sd', inputs_dir=inputs / 'usgs')
    if M.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='No manifest of the same-date inputs|not fixed by a freeze'):
            M.job_list('chronos2_usgs_sd')
        with pytest.raises(RuntimeError, match='not frozen'):
            M.main(['--session', 'chronos2_usgs_sd', '--job', 'x', '--out', 'nowhere'])


def test_a_changed_input_is_refused(inputs, test_mode, tmp_path):
    work = tmp_path / 'ghcn'
    shutil.copytree(inputs / 'ghcn', work)
    M.job_list('tirex_ghcn_sd', inputs_dir=work)
    world = M.new_worlds()[0]
    meta, _ = M.load_world(world)
    path = work / world / 'Z_sd' / 'train.npz'
    path.write_bytes(path.read_bytes() + b'0')
    with pytest.raises(RuntimeError, match='changed'):
        M.load_policy(world, meta, 'Z_sd')
    path = work / world / 'world_metadata.json'
    path.write_text(path.read_text() + ' ')
    with pytest.raises(RuntimeError, match='World metadata changed'):
        M.load_world(world)
    man = json.loads((work / 'manifest.json').read_text())
    man['formal_manifest']['sha256'] = '0' * 64
    (work / 'manifest.json').write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match='other formal worlds'):
        M.job_list('tirex_ghcn_sd', inputs_dir=work)
    man = json.loads((inputs / 'ghcn' / 'manifest.json').read_text())
    man['world_keys'] = man['world_keys'][1:]
    (work / 'manifest.json').write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match='neither built nor reported'):
        M.job_list('tirex_ghcn_sd', inputs_dir=work)


def test_main_with_the_execution_replaced(inputs, test_mode, tmp_path, monkeypatch, capsys):
    seen = []

    def execute(job, out, report):
        if job['kind'] == 'gate':
            return
        meta, contexts = P.load_world(job['world'])
        frag = P.load_policy(job['world'], meta, job['policy'])[0] if job['kind'] == 'train' else None
        seen.append((job['id'], contexts.shape, None if frag is None else frag.shape))
    monkeypatch.setattr(P, 'run_adapter_job', execute)
    monkeypatch.setattr(RD, 'session_gpu', lambda: pytest.fail('the GPU is not asked for in the test mode'))
    jobs = M.job_list('timesfm25_usgs_sd', inputs_dir=inputs / 'usgs')
    for job in (jobs[1], jobs[NEW['usgs'] + 2], jobs[NEW['usgs'] + 3]):          # F of world_01, the reproduction, the first new training job
        M.main(['--session', 'timesfm25_usgs_sd', '--job', job['id'], '--out', str(tmp_path / 'run'), '--inputs', str(inputs / 'usgs')])
        rec = json.loads((tmp_path / 'run' / 'jobs' / job['id'] / 'result.json').read_text())
        assert rec['status'] == 'passed' and rec['job'] == job and rec['test_mode'] is True and rec['design_sha256'] == M.DESIGN_SHA
        assert rec['runner_sha256'] == P.file_sha(Path(M.__file__)) and rec['domain_runner_sha256'] == P.file_sha(Path(RD.__file__))
        assert rec['inputs_manifest_sha256'] == P.file_sha(inputs / 'usgs' / 'manifest.json') and rec['domain_runs_design_sha256'] == RD.DESIGN_SHA
        assert rec['worlds_manifest_sha256'] == M.design()['domains']['usgs']['formal_worlds']['manifest_sha256']
    assert [s[0] for s in seen] == ['F_timesfm25_usgs_world_01', 'repro_train_timesfm25_usgs_world_01_C_sd', f'train_timesfm25_usgs_{M.new_worlds()[0]}_C_sd']
    assert seen[1][2] == seen[2][2] == (256, P.C_LEN + P.H_LEN)
    with pytest.raises(FileExistsError):
        M.main(['--session', 'timesfm25_usgs_sd', '--job', jobs[1]['id'], '--out', str(tmp_path / 'run'), '--inputs', str(inputs / 'usgs')])
    with pytest.raises(RuntimeError, match='Unknown job'):
        M.main(['--session', 'timesfm25_usgs_sd', '--job', 'train_timesfm25_usgs_world_01_Z_sd', '--out', str(tmp_path / 'run'), '--inputs', str(inputs / 'usgs')])
    M.main(['--session', 'timesfm25_usgs_sd', '--list', '--inputs', str(inputs / 'usgs')])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == jobs
