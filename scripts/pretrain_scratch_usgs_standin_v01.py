"""Stand-ins for the tests and the CPU rehearsal of the control pretrained from scratch in the streamflow domain (E8). Nothing
here is evidence.

  toy_plan        a small corpus of generated series with its plan, in the layout that the corpus gate reads;
  stand_in_pack   a world pack in which the material of the two pilot worlds stands in for every confirmatory world, each
                  with its own training seed: the material of the confirmatory worlds does not enter a test or a rehearsal;
  evidence_files  the records that a session notebook writes beside the job records;
  export_of       a run folder packed as the parts and the index of an export.
"""
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np

import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_v01 as U


def toy_plan(tmp, seed=0):
    """(plan file, folder of the files): 30 'real' and 12 'synthetic' series of 144 to 233 values."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)

    def write(rel, n):
        path = Path(tmp) / 'raw' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        series = [list(map(float, 5 + np.sin(np.arange(L) / 3.0) + 0.1 * rng.normal(size=L))) for L in rng.integers(D.NEED, D.NEED + 90, size=n)]
        pq.write_table(pa.table({'id': [str(i) for i in range(n)], 'target': series}), path)
        return dict(path=rel, bytes=path.stat().st_size, sha256=D.file_sha(path))
    plan = dict(shares=dict(real=0.9, synthetic=0.1), real=[dict(config='a', columns=['target'], files=[write('a/train-0.parquet', 30)])],
                synthetic=dict(config='s', columns=['target'], files=[write('s/train-0.parquet', 12)]))
    (Path(tmp) / 'plan.json').write_text(json.dumps(plan))
    return Path(tmp) / 'plan.json', Path(tmp) / 'raw'


def stand_in_pack(out, pack=None):
    """Writes the stand-in pack and returns its manifest. Pilot worlds: their own material. Confirmatory world number i (in the
    order of the design): the material of pilot world i mod 2 with the training seed of that world plus i + 1."""
    out, pack = Path(out), Path(pack or U.ROOT / U.PACK)
    src = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
    arrays, worlds = {}, {}
    with np.load(pack / 'worlds_v01.npz', allow_pickle=False) as z:
        for w in U.PILOT_WORLDS:
            worlds[w] = dict(src['worlds'][w])
            arrays.update({f'{w}/{k}': z[f'{w}/{k}'] for k in D.PACK_KEYS + U.EXTRA_KEYS})
        for i, w in enumerate(U.CONFIRMATORY_WORLDS):
            s = U.PILOT_WORLDS[i % 2]
            worlds[w] = dict(training_seed=int(src['worlds'][s]['training_seed']) + i + 1, partner=U.PARTNER[w], evaluation_sha256=src['worlds'][s]['evaluation_sha256'])
            arrays.update({f'{w}/{k}': z[f'{s}/{k}'] for k in D.PACK_KEYS + U.EXTRA_KEYS})
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'worlds_v01.npz', **arrays)
    manifest = dict(worlds_sha256=D.file_sha(out / 'worlds_v01.npz'), worlds=worlds, keys=list(D.PACK_KEYS), extra_keys=list(U.EXTRA_KEYS),
                    stand_in='the material of the pilot worlds under the names of all worlds; for tests and rehearsals only')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    return manifest


def round_log(jobs):
    run_jobs = [j for j in jobs if j['kind'] != 'gate']
    return [dict(round=n, jobs=[j['id'] for j in run_jobs if j['round'] == k], cpus=os.cpu_count(), gpu_utilization_mean=None, gpu_memory_used_max_mib=None)
            for n, k in enumerate(sorted({j['round'] for j in run_jobs}), 1)]


def evidence_files(run, session, jobs, zip_sha='z' * 64, started_utc=None, run_id=None):
    """Writes run/evidence as a session notebook does (test mode: CPU, no package list, no corpus download record)."""
    ev = Path(run) / 'evidence'
    ev.mkdir(parents=True, exist_ok=True)
    trained = [j for j in jobs if j['kind'] != 'gate']
    files = {'run.json': dict(run_id=run_id or Path(run).name, zip_sha256=zip_sha, started_utc=started_utc, earlier_runs=[]),
             'gpu.json': dict(name='cpu (test mode)', driver='none'), 'job_list.json': jobs,
             'stages.json': [dict(stage=j['id'], returncode=0) for j in jobs], 'jobs_completed.json': dict(session=session, count=len(trained)),
             'rounds.json': round_log(jobs),
             'big_files.json': {f"{j['id']}/{n}": 'a' * 64 for j in trained for n in ('digests.npy', 'losses.npy')}}
    for name, value in files.items():
        (ev / name).write_text(json.dumps(value))
    return dict(zip_sha256=zip_sha, sessions={session: [j['id'] for j in jobs]}, files={})


def export_of(run, out, name, part_bytes=40_000):
    """Packs run/out and run/evidence as an export (parts and index) in the folder `out`."""
    run, out = Path(run), Path(out)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for base in ('out', 'evidence'):
            for p in sorted((run / base).rglob('*')):
                if p.is_file():
                    tar.add(p, arcname=base + '/' + str(p.relative_to(run / base)), recursive=False)
    data = buf.getvalue()
    out.mkdir(parents=True, exist_ok=False)
    parts = []
    for k in range(0, len(data), part_bytes):
        part = out / f'part{len(parts):02d}'
        part.write_bytes(data[k:k + part_bytes])
        parts.append(dict(name=part.name, bytes=part.stat().st_size, sha256=hashlib.sha256(part.read_bytes()).hexdigest()))
    (out / 'export_index.json').write_text(json.dumps(dict(run_id=name, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data), parts=parts)))
    return out
