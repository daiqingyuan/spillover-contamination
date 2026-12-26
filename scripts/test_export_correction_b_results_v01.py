import hashlib, io, json, lzma, os, shutil, tarfile, tempfile, unittest
from pathlib import Path
import export_correction_b_results_v01 as ec


def make_run(root, run_id, files, weights):
    run = root / 'runs' / run_id
    listed = {}
    for rel, data in {**files, **weights}.items():
        p = run / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        listed[rel] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'source_stable_during_copy': True}
    manifest = {'run_id': run_id, 'files': listed, 'execution_complete': True, 'final_full_readback_passed': True}
    raw = json.dumps(manifest).encode()
    (run / 'backup_manifest.json').write_bytes(raw)
    return len(raw), hashlib.sha256(raw).hexdigest()


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.project = self.tmp / 'project'
        self.work = self.tmp / 'work'
        ec.WEIGHT_MIN_BYTES = 5000
        ec.EXPECTED_WEIGHTS_PER_WORKER = 2
        rng = __import__('random').Random(7)
        self.workers = []
        self.files = {}
        for w in (1, 2):
            run_id = f'run_w{w}'
            files = {f'scientific/s01/arms/P_{i}/audit.json': os.urandom(rng.randint(10, 4000)) for i in range(5)}
            files['b_progress.json'] = b'{"status": "passed"}'
            files['logs/a.log'] = b''
            weights = {f'scientific/s01/arms/P_{i}/final_model/model.safetensors': os.urandom(6000 + i) for i in range(2)}
            nbytes, sha = make_run(self.project, run_id, files, weights)
            self.workers.append((w, run_id, nbytes, sha))
            self.files[run_id] = (files, weights)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def reassemble(self, summary):
        out = self.project / 'exports' / ('correction_b_results_v01_' + summary['created_utc'])
        index = json.loads((out / 'export_index.json').read_bytes())
        data = b''.join((out / p['name']).read_bytes() for p in index['parts'])
        self.assertEqual(hashlib.sha256(data).hexdigest(), index['archive_sha256'])
        return index, tarfile.open(fileobj=io.BytesIO(lzma.decompress(data)))

    def test_happy_path(self):
        summary = ec.export_correction_b(self.project, self.workers, self.work, part_bytes=1000)
        self.assertEqual(summary['status'], 'passed')
        index, tar = self.reassemble(summary)
        names = set(tar.getnames())
        for run_id, (files, weights) in self.files.items():
            for rel, data in files.items():
                self.assertEqual(tar.extractfile(f'{run_id}/{rel}').read(), data)
            for rel in weights:
                self.assertNotIn(f'{run_id}/{rel}', names)
            self.assertIn(f'{run_id}/backup_manifest.json', names)
        self.assertEqual(index['workers']['worker1']['weights_present'], 2)
        self.assertEqual(index['weights_read'], 0)
        for m in tar.getmembers():
            self.assertEqual(m.mtime, 0)

    def test_mismatch_is_reported(self):
        files, _ = self.files['run_w2']
        rel = next(iter(files))
        p = self.project / 'runs' / 'run_w2' / rel
        p.write_bytes(p.read_bytes() + b'x')
        with self.assertRaises(RuntimeError) as cm:
            ec.export_correction_b(self.project, self.workers, self.work, part_bytes=1000)
        self.assertIn('problems were found', str(cm.exception))

    def test_extra_file_exported_separately(self):
        extra = self.project / 'runs' / 'run_w1' / 'late_note.json'
        extra.write_bytes(b'{"late": true}')
        summary = ec.export_correction_b(self.project, self.workers, self.work, part_bytes=1000)
        index, tar = self.reassemble(summary)
        self.assertEqual(index['workers']['worker1']['extra_on_drive'], ['late_note.json'])
        self.assertEqual(tar.extractfile('run_w1/__extra__/late_note.json').read(), b'{"late": true}')

    def test_manifest_pin_mismatch_stops(self):
        bad = [(w, r, n, '0' * 64) for (w, r, n, s) in self.workers]
        with self.assertRaises(RuntimeError) as cm:
            ec.export_correction_b(self.project, bad, self.work, part_bytes=1000)
        self.assertIn('changed since the completion check', str(cm.exception))
        self.assertFalse((self.project / 'exports').exists())

    def test_missing_file_is_reported(self):
        files, _ = self.files['run_w1']
        rel = sorted(files)[0]
        (self.project / 'runs' / 'run_w1' / rel).unlink()
        with self.assertRaises(RuntimeError):
            ec.export_correction_b(self.project, self.workers, self.work, part_bytes=1000)


if __name__ == '__main__':
    unittest.main()
