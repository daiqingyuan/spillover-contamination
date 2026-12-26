"""Tests for the pilot runner's frozen job list and data contracts (no GPU, no model by default).
Run from the project root: python3 -m pytest -q scripts/test_run_tpami_lr_pilot_v01.py"""
import json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01 as R


def test_design_pin():
    assert R.file_sha(R.DESIGN) == R.DESIGN_SHA
    d = json.loads(R.DESIGN.read_text())
    assert d['status'].startswith('frozen') and d['master_seed'] == 2441633178
    assert {f: tuple(v['learning_rates']) for f, v in d['families'].items()} == R.LRS


def test_job_list_shape_and_order():
    jobs = R.job_list()
    kinds = Counter(j['kind'] for j in jobs)
    assert len(jobs) == 56 and kinds == Counter(train=45, f_eval=8, gate=3)
    assert [j['id'] for j in jobs[:4]] == ['gate_timesfm25', 'gate_moirai2', 'gate_tirex', 'block1_repro_chronos2_world_01_C']
    assert all(j['kind'] == 'f_eval' for j in jobs[4:12])
    trains = [j for j in jobs if j['kind'] == 'train' and j['world'] in R.WORLDS and 'repeat_of' not in j]
    assert len(trains) == 40
    assert [j['world'] for j in trains] == ['pilot_01'] * 20 + ['pilot_02'] * 20
    per_family = Counter((j['family'], j['world']) for j in trains)
    assert per_family[('chronos2', 'pilot_01')] == 2 and per_family[('tirex', 'pilot_02')] == 6
    repeats = [j for j in jobs if 'repeat_of' in j]
    assert [j['family'] for j in repeats] == list(R.FAMILIES) and all(j['repeat_of'] in {x['id'] for x in jobs} for j in repeats)
    assert jobs[-4:] == repeats


def test_world_and_policy_contracts():
    for w in R.WORLDS:
        meta, ctx = R.load_world(w)
        assert ctx.shape == (192, 128) and ctx.dtype == np.float32
        frags = {}
        for pol in ('C', 'Z'):
            frag, batches = R.load_policy(w, meta, pol)
            frags[pol] = frag
            ids = [i for b in batches for i in b]
            assert Counter(ids) == Counter({i: 3 for i in range(256)})  # 3 presentations of every fragment
        diff = np.flatnonzero((frags['C'] != frags['Z']).any(axis=1))
        assert diff.min() >= 192 and len(diff) == 32  # only exposed probe slots differ
    meta, _ = R.load_world('block1_world_01')
    frag, _ = R.load_policy('block1_world_01', meta, 'C')
    assert frag.shape == (256, 144)


def test_intended_batches_match_runtime_hash_definition():
    meta, _ = R.load_world('pilot_01')
    frag, batches = R.load_policy('pilot_01', meta, 'Z')
    ib = R.intended_batches(frag, batches)
    import hashlib
    a = np.ascontiguousarray(frag[batches[0], :128])
    assert ib[0]['context_hash'] == hashlib.sha256(str(a.dtype).encode() + json.dumps(a.shape).encode() + a.tobytes()).hexdigest()


def test_tampered_policy_file_is_refused(tmp_path, monkeypatch):
    src = R.PILOT / 'pilot_01'
    dst = tmp_path / 'pilot_01'; shutil.copytree(src, dst)
    with np.load(dst / 'Z/train.npz') as z:
        f = z['fragments'].copy()
    f[0, 0] += 1
    np.savez(dst / 'Z/train.npz', fragments=f)
    monkeypatch.setattr(R, 'PILOT', tmp_path)
    meta, _ = R.load_world('pilot_01')
    with pytest.raises(RuntimeError):
        R.load_policy('pilot_01', meta, 'Z')
