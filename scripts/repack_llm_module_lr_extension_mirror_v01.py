# Public copy (2026-12-23); the original, SHA-256 4b577eb1bac2575d68af08cc13439b57ab12c9c1dcfb93a775cf4f3af74d92dc, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Repack the Drive mirror of a session of the learning-rate extension into an export that the frozen verifier reads.

Used once, for qwen3_17b_lrx: in that Colab session the export cell ran before the job cell, so the export archive on Drive
holds the gate only, while every job was mirrored to Drive file by file as it finished (MIRROR_RECEIPT.json, written by the
session, lists the SHA-256 of each mirrored file). No job is rerun and no result is changed: the mirrored files are packed
exactly as the export cell of the notebook packs them (out/ then evidence/, sorted, one tar.xz split in parts of 3.5 MB).

Input: the zip of the run folder as downloaded from Drive. Checks before anything is written:
  - the zip holds one run folder; its files under out/ and evidence/ are exactly the files of MIRROR_RECEIPT.json and every
    SHA-256 equals the receipt;
  - SCIENCE_STARTED names the run; evidence/jobs_completed.json says that all jobs ended;
  - the early export inside the zip is the one downloaded earlier from Drive (--early), and every file of
    that early archive is in the mirror (identical, or listed as changed later by the session).
Output: <out>/export_index.json and the part files (the index has the fields of the notebook plus `repacked`), and
<keep>/MIRROR_RECEIPT.json. Usage:
  python3 scripts/repack_llm_module_lr_extension_mirror_v01.py --zip Z --early DIR --out DIR --keep DIR
"""
from pathlib import Path
import argparse, hashlib, io, json, lzma, tarfile, zipfile

PART = 3_500_000


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True, type=Path)
    ap.add_argument('--early', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--keep', required=True, type=Path)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'The output folder exists: ' + str(a.out))
    zraw = a.zip.read_bytes()
    with zipfile.ZipFile(io.BytesIO(zraw)) as z:
        files = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    tops = {n.split('/')[0] for n in files}
    require(len(tops) == 1, 'The zip does not hold one run folder')
    run_id = tops.pop()
    files = {n[len(run_id) + 1:]: b for n, b in files.items()}
    receipt_raw = files['MIRROR_RECEIPT.json']
    receipt = json.loads(receipt_raw)
    mirrored = {n: b for n, b in files.items() if n.startswith(('out/', 'evidence/'))}
    require(set(mirrored) == set(receipt['files']), 'The files of the zip are not the files of the mirror receipt')
    wrong = [n for n, b in mirrored.items() if sha(b) != receipt['files'][n]]
    require(not wrong, 'Files differ from the mirror receipt: ' + ', '.join(wrong))
    require(set(files) - set(mirrored) <= {'MIRROR_RECEIPT.json', 'SCIENCE_STARTED', 'export/export_index.json'} | {n for n in files if n.startswith('export/')},
            'Unexpected files in the run folder')
    require(files['SCIENCE_STARTED'].decode().strip() == run_id, 'SCIENCE_STARTED names another run')
    run, completed, gpu = (json.loads(mirrored[f'evidence/{k}.json']) for k in ('run', 'jobs_completed', 'gpu'))
    require(run['run_id'] == run_id and completed['ended'] == 'all jobs', 'The run is not a completed run of this folder')
    early_index_raw = (a.early / 'export_index.json').read_bytes()
    early_index = json.loads(early_index_raw)
    early = b''.join((a.early / p['name']).read_bytes() for p in early_index['parts'])
    require(early_index['run_id'] == run_id and sha(early) == early_index['archive_sha256'] and files['export/export_index.json'] == early_index_raw
            and all(files['export/' + p['name']] == (a.early / p['name']).read_bytes() for p in early_index['parts']),
            'The early export in the zip is not the one fetched from Drive')
    with tarfile.open(fileobj=io.BytesIO(early), mode='r:xz') as tar:
        early_files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    require(set(early_files) <= set(mirrored), 'A file of the early export is not in the mirror')
    changed_later = sorted(n for n, b in early_files.items() if mirrored[n] != b)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for name in ('out', 'evidence'):                    # the order of the export cell of the notebook
            for n in sorted(k for k in mirrored if k.startswith(name + '/')):
                info = tarfile.TarInfo(n)
                info.size, info.mode, info.mtime = len(mirrored[n]), 0o644, 0
                tar.addfile(info, io.BytesIO(mirrored[n]))
    data = buf.getvalue()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:          # read back
        back = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    require(back == mirrored, 'The archive does not read back as the mirrored files')
    archive_name = early_index['parts'][0]['name'].rsplit('.part', 1)[0]
    parts = [dict(name=f'{archive_name}.part{k:02d}', bytes=len(data[i:i + PART]), sha256=sha(data[i:i + PART])) for k, i in enumerate(range(0, len(data), PART))]
    index = dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts, mirrored_files=len(mirrored), gpu=gpu['name'],
                 repacked=dict(reason='the export cell of the session ran before its job cell; the export archive on Drive holds the gate only',
                               source='the run folder on Drive (mirror written by the session), downloaded as a zip', zip_name=a.zip.name, zip_sha256=sha(zraw),
                               mirror_receipt_sha256=sha(receipt_raw), mirror_receipt_updated_utc=receipt['updated_utc'],
                               files_checked_against_receipt=len(mirrored), early_export_archive_sha256=early_index['archive_sha256'],
                               early_export_files=len(early_files), early_export_files_changed_later=changed_later,
                               script_sha256=sha(Path(__file__).read_bytes())))
    a.out.mkdir(parents=True)
    a.keep.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(parts):
        (a.out / p['name']).write_bytes(data[k * PART:(k + 1) * PART])
    (a.out / 'export_index.json').write_text(json.dumps(index, indent=1) + '\n')
    (a.keep / 'MIRROR_RECEIPT.json').write_bytes(receipt_raw)
    print(json.dumps(index, indent=1))


if __name__ == '__main__':
    main()
