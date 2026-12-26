"""Writes the world pack of the control pretrained from scratch in the streamflow domain (E8): the material that a training
session and the analysis read. Trains nothing and sends no request.

For every world of the study (two pilot worlds, 13 confirmatory worlds): the exposure windows, the first and second sham
windows, the mask of policy Q, the evaluation contexts, targets and scales in the layout of the registered control
(scripts/pretrain_scratch_data_v01.load_pack), and for the description the target flags and the distances to the exposed
units (scripts/pretrain_scratch_usgs_v01.build_pack). The manifest lists the stations of the units and of the two sham sets
and the two file lists from which every file was read.

Usage: python3 scripts/prepare_pretrain_scratch_usgs_v01.py [--out DIR]        (default: the pack folder of the study; written once)
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_v01 as U


def write(out):
    out = Path(out)
    arrays, worlds, material, sources = U.build_pack()
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'worlds_v01.npz', **arrays)
    manifest = dict(worlds_sha256=D.file_sha(out / 'worlds_v01.npz'), worlds=worlds, keys=list(D.PACK_KEYS), extra_keys=list(U.EXTRA_KEYS), material=material, sources=sources,
                    built_by='scripts/prepare_pretrain_scratch_usgs_v01.py with scripts/pretrain_scratch_usgs_v01.build_pack; the freeze of the study rebuilds the arrays and compares them',
                    python=platform.python_version(), numpy=np.__version__)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=U.ROOT / U.PACK)
    a = ap.parse_args()
    m = write(a.out)
    print('worlds', len(m['worlds']), 'pack', m['worlds_sha256'], (a.out / 'worlds_v01.npz').stat().st_size, 'bytes')
