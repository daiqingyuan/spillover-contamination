# Public copy (2026-12-23); the original, SHA-256 52e5e68b091d3a0560cd0ca2280fa9910f02563ae65d0599d1ecd49637e61152, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Unpack the read-only 15 export of 第1块 (real_exposure_v01) non-weight results into evidence/ and verify every byte.

Usage (from the project root):
  python3 scripts/extract_real_exposure_export_v01.py --archive PATH.tar.xz --index PATH/export_index.json

Writes (refuses to overwrite):
  evidence/colab_real_exposure_v01_worker1_completed_v01/   (worker1 run folder, non-weight files)
  evidence/colab_real_exposure_v01_worker2_completed_v01/
  evidence/REAL_EXPOSURE_EXPORT_INDEX_v01.json               (byte copy of the Drive export index)
  evidence/REAL_EXPOSURE_RESULT_DOWNLOAD_v01.json            (delivery record)
"""
import argparse, hashlib, io, json, lzma, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    1: 'real_exposure_v01_worker1_20261106T140034_436867Z',
    2: 'real_exposure_v01_worker2_20261106T140142_998241Z',
}
MANIFEST_SHA = {
    1: '921c98d81943c99d8677f6d13108d811f6516f79ea10dd59a41f3a4ff17c88a0',
    2: '39949826d0afbdd5c7c6913fd50a766252846d64c726df140172d92e06eed7d7',
}
WEIGHT_BYTES = 477930472


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fail(msg):
    raise SystemExit('REFUSED: ' + msg)


def main(argv=None, root=ROOT, runs=RUNS, manifest_sha=MANIFEST_SHA, weight_bytes=WEIGHT_BYTES, weights_per_worker=20):
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    a = p.parse_args(argv)
    index_raw = a.index.read_bytes()
    index = json.loads(index_raw)
    archive = a.archive.read_bytes()
    if len(archive) != index['archive_bytes'] or sha(archive) != index['archive_sha256']:
        fail('archive differs from export index')
    if index.get('status') != 'passed' or index.get('weights_read') != 0:
        fail('export index status is not passed')
    outs = {w: root / 'evidence' / f'colab_real_exposure_v01_worker{w}_completed_v01' for w in runs}
    index_copy = root / 'evidence' / 'REAL_EXPOSURE_EXPORT_INDEX_v01.json'
    record_path = root / 'evidence' / 'REAL_EXPOSURE_RESULT_DOWNLOAD_v01.json'
    for path in list(outs.values()) + [index_copy, record_path]:
        if path.exists():
            fail(f'{path} already exists; refusing to overwrite')
    members = {}
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(archive)), mode='r:') as tar:
        for m in tar.getmembers():
            name = PurePosixPath(m.name)
            if not m.isfile() or name.is_absolute() or '..' in name.parts or len(name.parts) < 2:
                fail('unsafe archive member ' + m.name)
            if m.name in members:
                fail('duplicate archive member ' + m.name)
            members[m.name] = tar.extractfile(m).read()
    records = {}
    for w, run_id in runs.items():
        raw_manifest = members.get(f'{run_id}/backup_manifest.json')
        if raw_manifest is None or sha(raw_manifest) != manifest_sha[w]:
            fail(f'worker{w} backup manifest missing or changed')
        manifest = json.loads(raw_manifest)
        info = index['workers'][f'worker{w}']
        if info['run_id'] != run_id or info['manifest_sha256'] != manifest_sha[w]:
            fail(f'worker{w} index binding differs')
        verified, mismatched, missing, nonweight_bytes = 0, [], [], 0
        weights = {}
        for rel, item in sorted(manifest['files'].items()):
            if rel.endswith('/final_model/model.safetensors'):
                cur = info['weights'].get(rel, {})
                weights[rel] = {'manifest_bytes': item['bytes'], 'manifest_sha256': item['sha256'],
                                'current_drive_bytes': cur.get('current_bytes')}
                continue
            data = members.get(f'{run_id}/{rel}')
            if data is None:
                missing.append(rel)
                continue
            if len(data) != item['bytes'] or sha(data) != item['sha256']:
                mismatched.append(rel)
                continue
            verified += 1
            nonweight_bytes += len(data)
        weight_ok = (len(weights) == weights_per_worker and all(v['manifest_bytes'] == weight_bytes == v['current_drive_bytes']
                                                for v in weights.values()))
        extra = sorted(k[len(run_id) + 1:] for k in members if k.startswith(f'{run_id}/__extra__/'))
        records[w] = dict(run_id=run_id, backup_manifest=dict(bytes=len(raw_manifest), sha256=sha(raw_manifest)),
                          manifest_payloads=len(manifest['files']), nonweight_payloads_raw_sha256_verified=verified,
                          nonweight_payload_bytes=nonweight_bytes, missing=missing, mismatched=mismatched,
                          remote_weight_files=len(weights),
                          remote_weight_bytes=sum(v['manifest_bytes'] for v in weights.values()),
                          remote_weight_current_sizes_match=weight_ok, extra_files_on_drive=extra,
                          execution_complete=manifest.get('execution_complete'),
                          final_full_readback_passed=manifest.get('final_full_readback_passed'),
                          source_stable_during_copy_all=all(x.get('source_stable_during_copy') is True
                                                            for x in manifest['files'].values()),
                          current_drive_inventory_files=info['current_inventory_files'],
                          local_dir=str(outs[w].relative_to(root)), remote_weights=weights)
        if missing or mismatched or not weight_ok or manifest.get('execution_complete') is not True \
                or manifest.get('final_full_readback_passed') is not True:
            fail(f'worker{w}: missing={len(missing)} mismatched={len(mismatched)} weights_ok={weight_ok}')
    # All checks passed: write files (exclusive creation everywhere).
    for w, run_id in runs.items():
        prefix = f'{run_id}/'
        for name, data in members.items():
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix):]
            target = outs[w] / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, 'xb') as f:
                f.write(data)
    with open(index_copy, 'xb') as f:
        f.write(index_raw)
    out = dict(status='passed_raw_delivery_and_current_remote_inventory',
               created_utc=datetime.now(timezone.utc).isoformat(),
               delivery_method='15号只读导出 notebook 在 Colab 内按备份清单逐个核对后打包（tar.xz 分卷），从 Drive 下载拼回，本地再逐个按清单核对 SHA-256 与字节数。',
               export_archive=dict(bytes=len(archive), sha256=sha(archive), parts=len(index['parts'])),
               export_index=dict(bytes=len(index_raw), sha256=sha(index_raw), created_utc=index['created_utc']),
               actual_local_weight_tensors_verified=0,
               weight_verification_scope='Current Drive existence/size measured inside Colab without reading weights, plus the recorded final full-byte readback in each backup manifest; weights not downloaded or tensor-read locally.',
               signed_urls_saved=False, workers={f'worker{w}': r for w, r in records.items()})
    with open(record_path, 'x', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write('\n')
    for w, r in records.items():
        print(f"worker{w}: {r['nonweight_payloads_raw_sha256_verified']} payloads verified, "
              f"{r['nonweight_payload_bytes']} bytes; weights {r['remote_weight_files']} ok={r['remote_weight_current_sizes_match']}; "
              f"extra {len(r['extra_files_on_drive'])}")
    print('Delivery record:', record_path.relative_to(root))
    return out


if __name__ == '__main__':
    main()
