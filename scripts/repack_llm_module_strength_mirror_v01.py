# E4 copy of scripts/repack_llm_module_formal_mirror_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/repack_llm_module_formal_mirror_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Repack the Drive mirror of a run of the formal language-model module into an export that the verifier reads.
Draft; frozen with the formal design.

For a run that left no export, which is the case of every interrupted session: the export cell of the notebooks packs
completed sessions only. A session mirrors every job to Drive file by file as the job finishes, and MIRROR_RECEIPT.json,
written by the session, lists the SHA-256 of each mirrored file. No job is rerun and no result is changed: the mirrored
files are packed exactly as the export cell packs them (out/ then evidence/, sorted, one tar.xz split in parts of 3.5 MB).

Input: the zip of the run folder as downloaded from Drive. Checks before anything is written:
  - the zip holds one run folder, named llm_strength_<run>_v01_<time stamp>; SCIENCE_STARTED and evidence/run.json name it
  - its files under out/ and evidence/ are exactly the files of MIRROR_RECEIPT.json, each with the SHA-256 of the receipt
  - it holds nothing else apart from the receipt and SCIENCE_STARTED; a run folder that holds an export is not repacked
Output: <out>/export_index.json and the part files (the index has the fields of the notebook plus `repacked`), and
<keep>/MIRROR_RECEIPT.json. The verifier then records the run as complete or as interrupted from its job records.
Usage: python3 scripts/repack_llm_module_strength_mirror_v01.py --zip Z --out DIR --keep DIR
"""
from pathlib import Path
import argparse, hashlib, io, json, re, tarfile, zipfile

PART = 3_500_000
RUN_ID = re.compile(r'llm_strength_(?P<run>[a-z0-9_]+)_v01_\d{8}T\d{6}_\d{6}Z')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def repack(zip_path, out, keep):
    zip_path, out, keep = Path(zip_path), Path(out), Path(keep)
    require(not out.exists() and not (keep / 'MIRROR_RECEIPT.json').exists(), 'The output folder or a kept receipt exists: ' + str(out))
    zraw = zip_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(zraw)) as z:
        files = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    tops = {n.split('/')[0] for n in files}
    require(len(tops) == 1, 'The zip does not hold one run folder')
    run_id = tops.pop()
    m = RUN_ID.fullmatch(run_id)
    require(m is not None, 'The folder is not a run of the formal language-model module: ' + run_id)
    files = {n[len(run_id) + 1:]: b for n, b in files.items()}
    require(not any(n.startswith('export/') for n in files), 'The run folder holds an export; that export is the one to verify')
    require({'MIRROR_RECEIPT.json', 'SCIENCE_STARTED', 'evidence/run.json', 'evidence/gpu.json'} <= set(files), 'The run folder has no mirror receipt, did not start its jobs, or lacks its run records')
    receipt_raw = files['MIRROR_RECEIPT.json']
    receipt = json.loads(receipt_raw)
    mirrored = {n: b for n, b in files.items() if n.startswith(('out/', 'evidence/'))}
    require(set(files) - set(mirrored) == {'MIRROR_RECEIPT.json', 'SCIENCE_STARTED'}, 'Unexpected files in the run folder: ' + ', '.join(sorted(set(files) - set(mirrored) - {'MIRROR_RECEIPT.json', 'SCIENCE_STARTED'})))
    only_zip, only_receipt = sorted(set(mirrored) - set(receipt['files'])), sorted(set(receipt['files']) - set(mirrored))
    require(not only_zip and not only_receipt, f'The files of the zip are not the files of the mirror receipt (only in the zip: {only_zip[:5]}; only in the receipt: {only_receipt[:5]})')
    wrong = sorted(n for n, b in mirrored.items() if sha(b) != receipt['files'][n])
    require(not wrong, 'Files differ from the mirror receipt: ' + ', '.join(wrong[:10]))
    run, gpu = json.loads(mirrored['evidence/run.json']), json.loads(mirrored['evidence/gpu.json'])
    require(files['SCIENCE_STARTED'].decode().strip() == run_id == run['run_id'], 'SCIENCE_STARTED or evidence/run.json names another run')
    completed = json.loads(mirrored['evidence/jobs_completed.json']) if 'evidence/jobs_completed.json' in mirrored else None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for name in ('out', 'evidence'):                    # the order of the export cell of the notebooks
            for n in sorted(k for k in mirrored if k.startswith(name + '/')):
                info = tarfile.TarInfo(n)
                info.size, info.mode, info.mtime = len(mirrored[n]), 0o644, 0
                tar.addfile(info, io.BytesIO(mirrored[n]))
    data = buf.getvalue()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:          # read back
        back = {t.name: tar.extractfile(t).read() for t in tar.getmembers()}
    require(back == mirrored, 'The archive does not read back as the mirrored files')
    archive_name = f"llm_strength_{m.group('run')}_results.tar.xz"
    parts = [dict(name=f'{archive_name}.part{k:02d}', bytes=len(data[i:i + PART]), sha256=sha(data[i:i + PART])) for k, i in enumerate(range(0, len(data), PART))]
    index = dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts, mirrored_files=len(mirrored), gpu=gpu['name'],
                 repacked=dict(reason='the run left no export on Drive (the export cell packs completed sessions only)',
                               source='the run folder on Drive (mirror written by the session), downloaded as a zip', zip_name=zip_path.name, zip_sha256=sha(zraw),
                               mirror_receipt_sha256=sha(receipt_raw), mirror_receipt_updated_utc=receipt['updated_utc'], files_checked_against_receipt=len(mirrored),
                               jobs_completed_recorded=bool(completed is not None and completed.get('ended') == 'all jobs'),
                               job_folders=len({n.split('/')[2] for n in mirrored if n.startswith('out/jobs/')}), script_sha256=sha(Path(__file__).read_bytes())))
    out.mkdir(parents=True)
    keep.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(parts):
        (out / p['name']).write_bytes(data[k * PART:(k + 1) * PART])
    (out / 'export_index.json').write_text(json.dumps(index, indent=1) + '\n')
    (keep / 'MIRROR_RECEIPT.json').write_bytes(receipt_raw)
    return index


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--keep', required=True)
    a = ap.parse_args(argv)
    print(json.dumps(repack(a.zip, a.out, a.keep), indent=1))


if __name__ == '__main__':
    main()
