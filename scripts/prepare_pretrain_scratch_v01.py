"""Writes the world pack of the from-scratch pretraining control: the material that a training session reads (draft).

For every world of the study (two pilot worlds, eight confirmatory worlds): the exposure windows, the first and second sham
windows, the mask of policy Q, the evaluation contexts, targets and scales, all taken from the main-grid files through the
loaders pinned by the frozen main-grid design (scripts/pretrain_scratch_data_v01.world_material). Trains nothing.

Usage: python3 scripts/prepare_pretrain_scratch_v01.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D

OUT = D.ROOT / 'data/controlled/pretrain_scratch_v01'

if __name__ == '__main__':
    arrays, meta = D.build_pack()
    OUT.mkdir(parents=True, exist_ok=False)
    np.savez(OUT / 'worlds_v01.npz', **arrays)
    manifest = dict(worlds_sha256=D.file_sha(OUT / 'worlds_v01.npz'), worlds=meta, keys=list(D.PACK_KEYS),
                    data_module_sha256=hashlib.sha256((Path(__file__).resolve().parent / 'pretrain_scratch_data_v01.py').read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print('worlds', len(meta), 'pack', manifest['worlds_sha256'], (OUT / 'worlds_v01.npz').stat().st_size, 'bytes')
