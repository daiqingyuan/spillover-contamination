import hashlib, io, json, lzma, os, tarfile, time, datetime
from pathlib import Path

PROJECT = Path('/content/drive/MyDrive/Pretraining_Exposure_Audit')
WORKERS = [
    (1, 'correction_b_v01_worker1_20261106T084616_699618Z', 207146,
     'f7d96dc96488312c2a03062f5f1ac04b61d02444936f6200dfdef2ae538f6fc4'),
    (2, 'correction_b_v01_worker2_20261106T084606_289881Z', 207146,
     '8e09db148d0f120b9f9754641830781938e41dfeb7b899605d12b35fa6ed40d7'),
]
EXPECTED_WEIGHTS_PER_WORKER = 48
WEIGHT_MIN_BYTES = 50_000_000
PART_BYTES = 3_500_000
LOCAL_WORK = Path('/content/correction_b_export_work')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    tar.addfile(info, io.BytesIO(data))


def export_correction_b(project=PROJECT, workers=WORKERS, local_work=LOCAL_WORK, part_bytes=PART_BYTES):
    started = time.time()
    runs = project / 'runs'
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    local_work.mkdir(parents=True, exist_ok=True)
    archive_path = local_work / f'correction_b_results_v01_{stamp}.tar.xz'
    summary = {'schema': 'correction_b_nonweight_export_v01', 'created_utc': stamp,
               'read_only_on_run_folders': True, 'weights_read': 0, 'workers': {}}
    problems = []
    with lzma.open(archive_path, 'wb', preset=6) as xz:
        with tarfile.open(fileobj=xz, mode='w', format=tarfile.PAX_FORMAT) as tar:
            for worker_id, run_id, manifest_bytes, manifest_sha in workers:
                run_dir = runs / run_id
                if not run_dir.is_dir():
                    raise RuntimeError(f'Run folder not found: {run_dir}')
                raw_manifest = (run_dir / 'backup_manifest.json').read_bytes()
                if len(raw_manifest) != manifest_bytes or sha256_bytes(raw_manifest) != manifest_sha:
                    raise RuntimeError(f'worker{worker_id} backup_manifest.json changed since the completion check; stop and report.')
                manifest = json.loads(raw_manifest)
                if manifest.get('run_id') != run_id or manifest.get('execution_complete') is not True \
                        or manifest.get('final_full_readback_passed') is not True:
                    raise RuntimeError(f'worker{worker_id} manifest is not a completed final manifest')
                inventory = {}
                for root, dirs, files in os.walk(run_dir):
                    dirs.sort()
                    for fname in sorted(files):
                        full = Path(root) / fname
                        inventory[full.relative_to(run_dir).as_posix()] = full.stat().st_size
                listed = manifest['files']
                missing = sorted(k for k in listed if k not in inventory)
                extra = sorted(k for k in inventory if k not in listed and k != 'backup_manifest.json')
                exported, mismatched, weight_records, weight_size_mismatch = [], [], {}, []
                add_bytes(tar, f'{run_id}/backup_manifest.json', raw_manifest)
                for rel in sorted(listed):
                    record = listed[rel]
                    if rel in missing:
                        continue
                    if record['bytes'] >= WEIGHT_MIN_BYTES:
                        weight_records[rel] = {'manifest_bytes': record['bytes'], 'current_bytes': inventory[rel],
                                               'manifest_sha256': record['sha256']}
                        if inventory[rel] != record['bytes']:
                            weight_size_mismatch.append(rel)
                        continue
                    data = (run_dir / rel).read_bytes()
                    ok = len(data) == record['bytes'] and sha256_bytes(data) == record['sha256']
                    if not ok:
                        mismatched.append({'relative': rel, 'manifest_bytes': record['bytes'], 'read_bytes': len(data),
                                           'read_sha256': sha256_bytes(data)})
                    add_bytes(tar, f'{run_id}/{rel}', data)
                    exported.append(rel)
                extra_exported = []
                for rel in extra:
                    if inventory[rel] < WEIGHT_MIN_BYTES:
                        add_bytes(tar, f'{run_id}/__extra__/{rel}', (run_dir / rel).read_bytes())
                        extra_exported.append(rel)
                info = {'run_id': run_id, 'manifest_bytes': manifest_bytes, 'manifest_sha256': manifest_sha,
                        'manifest_files': len(listed), 'current_inventory_files': len(inventory),
                        'missing_from_drive': missing, 'extra_on_drive': extra, 'extra_exported': extra_exported,
                        'nonweight_exported': len(exported),
                        'nonweight_bytes': sum(listed[r]['bytes'] for r in exported),
                        'nonweight_mismatched': mismatched,
                        'weights_present': len(weight_records),
                        'weight_bytes_current': sum(v['current_bytes'] for v in weight_records.values()),
                        'weight_size_mismatch': weight_size_mismatch, 'weights': weight_records,
                        'current_inventory': inventory}
                summary['workers'][f'worker{worker_id}'] = info
                if missing or mismatched or weight_size_mismatch or len(weight_records) != EXPECTED_WEIGHTS_PER_WORKER:
                    problems.append(f'worker{worker_id}: missing={len(missing)} mismatched={len(mismatched)} '
                                    f'weight_size_mismatch={len(weight_size_mismatch)} weights={len(weight_records)}')
    archive = archive_path.read_bytes()
    out_dir = project / 'exports' / f'correction_b_results_v01_{stamp}'
    out_dir.mkdir(parents=True, exist_ok=False)
    parts = []
    for i in range(0, len(archive), part_bytes):
        chunk = archive[i:i + part_bytes]
        name = f'part_{i // part_bytes:03d}.bin'
        (out_dir / name).write_bytes(chunk)
        parts.append({'name': name, 'bytes': len(chunk), 'sha256': sha256_bytes(chunk)})
    summary.update({'archive_name': archive_path.name, 'archive_bytes': len(archive),
                    'archive_sha256': sha256_bytes(archive), 'part_bytes': part_bytes, 'parts': parts,
                    'status': 'passed' if not problems else 'problems_found', 'problems': problems,
                    'elapsed_seconds': round(time.time() - started, 1)})
    index = json.dumps(summary, indent=1, sort_keys=True).encode()
    (out_dir / 'export_index.json').write_bytes(index)
    os.sync()
    readback_ok = all(sha256_bytes((out_dir / p['name']).read_bytes()) == p['sha256'] for p in parts) \
        and (out_dir / 'export_index.json').read_bytes() == index
    if not readback_ok:
        raise RuntimeError('Export parts could not be read back identically from Drive; report this.')
    for key, info in summary['workers'].items():
        print(key, 'exported', info['nonweight_exported'], 'files,', info['nonweight_bytes'], 'bytes; weights present',
              info['weights_present'], '; missing', len(info['missing_from_drive']), '; mismatched',
              len(info['nonweight_mismatched']), '; extra', len(info['extra_on_drive']))
    print('archive', len(archive), 'bytes in', len(parts), 'parts; folder', out_dir)
    if problems:
        raise RuntimeError('Export written, but problems were found: ' + '; '.join(problems))
    print('Export completed:', out_dir.name)
    return summary
