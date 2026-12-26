import hashlib, io, json, lzma, os, shutil, tarfile, tempfile, unittest
from pathlib import Path
import export_real_exposure_results_v01 as ex


def make_run(root, run_id, files, weights, flags=True):
    run = root / 'runs' / run_id
    listed = {}
    for rel, data in {**files, **weights}.items():
        p = run / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        listed[rel] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'source_stable_during_copy': True}
    manifest = {'run_id': run_id, 'files': listed, 'execution_complete': flags,
                'final_full_readback_passed': flags, 'scientific_result_passed': flags}
    (run / 'backup_manifest.json').write_bytes(json.dumps(manifest).encode())


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.project = self.tmp / 'project'
        ex.WEIGHT_MIN_BYTES = 5000
        ex.EXPECTED_WEIGHTS_PER_WORKER = 2
        self.workers = [(1, 'run_w1'), (2, 'run_w2')]
        self.files = {}
        for w, rid in self.workers:
            files = {f'scientific/world_0{w}/arms/{p}/audit.json': os.urandom(50 + w) for p in ('C', 'Z', 'R')}
            files['real_exposure_progress.json'] = b'{"status": "passed"}'
            weights = {f'scientific/world_0{w}/arms/{p}/final_model/model.safetensors': os.urandom(6000) for p in ('C', 'Z')}
            make_run(self.project, rid, files, weights)
            self.files[rid] = (files, weights)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_happy_path(self):
        s = ex.export_real_exposure(self.project, self.workers, self.tmp / 'work', part_bytes=900)
        out = self.project / 'exports' / ('real_exposure_results_v01_' + s['created_utc'])
        index = json.loads((out / 'export_index.json').read_bytes())
        data = b''.join((out / p['name']).read_bytes() for p in index['parts'])
        self.assertEqual(hashlib.sha256(data).hexdigest(), index['archive_sha256'])
        tar = tarfile.open(fileobj=io.BytesIO(lzma.decompress(data)))
        names = set(tar.getnames())
        for rid, (files, weights) in self.files.items():
            for rel, d in files.items():
                self.assertEqual(tar.extractfile(f'{rid}/{rel}').read(), d)
            for rel in weights:
                self.assertNotIn(f'{rid}/{rel}', names)
            raw = (self.project / 'runs' / rid / 'backup_manifest.json').read_bytes()
            self.assertEqual(index['workers'][f'worker{rid[-1]}']['manifest_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(index['status'], 'passed')

    def test_unfinished_run_refused(self):
        make_run(self.project, 'run_w2', *self.files['run_w2'], flags=False)
        with self.assertRaises(RuntimeError) as cm:
            ex.export_real_exposure(self.project, self.workers, self.tmp / 'work', part_bytes=900)
        self.assertIn('has not finished', str(cm.exception))
        self.assertFalse((self.project / 'exports').exists())

    def test_wrong_weight_count_reported(self):
        ex.EXPECTED_WEIGHTS_PER_WORKER = 3
        with self.assertRaises(RuntimeError) as cm:
            ex.export_real_exposure(self.project, self.workers, self.tmp / 'work', part_bytes=900)
        self.assertIn('problems were found', str(cm.exception))

    def test_changed_payload_reported(self):
        files, _ = self.files['run_w1']
        p = self.project / 'runs' / 'run_w1' / sorted(files)[0]
        p.write_bytes(b'tampered')
        with self.assertRaises(RuntimeError):
            ex.export_real_exposure(self.project, self.workers, self.tmp / 'work', part_bytes=900)


if __name__ == '__main__':
    unittest.main()
