"""Fetches the item-level data of the leaderboard analysis from their source and checks them.

The analysis reads correctness matrices of 47 public models that Xiao and others redistribute from the model outputs of
ConStat (github.com/DoriaXiao/anchor-dif). They are not part of this repository or its archive. The manifest
data/anchor_dif_v01/MANIFEST.json of the records archive names the source, the commit and the SHA-256 of each of the 14
files (3 MB in all); this tool downloads them from that commit, or copies them from a local clone, and keeps a file only
when its SHA-256 is the one in the manifest. Afterwards `python3 -I tools/rerun_exploratory_v02.py` also reruns the
leaderboard analysis. The data stay under the terms of their source.

Usage (repository root, with the records archive extracted into it):
    python3 -I tools/fetch_leaderboard_data_v01.py                     # from GitHub, at the recorded commit
    python3 -I tools/fetch_leaderboard_data_v01.py --clone <folder>    # from a clone checked out at that commit
"""
from pathlib import Path
import argparse, hashlib, json, sys, urllib.request

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data' / 'anchor_dif_v01'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--clone', type=Path, help='a local clone of the source at the recorded commit')
    a = ap.parse_args(argv)
    manifest = json.loads((FOLDER / 'MANIFEST.json').read_text(encoding='utf-8'))
    owner_repo = manifest['source'].split('github.com/')[1].strip('/')
    base = f'https://raw.githubusercontent.com/{owner_repo}/{manifest["commit"]}/'
    bad = []
    for name, rec in manifest['files'].items():
        target = FOLDER / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == rec['sha256']:
            print('here already:', name)
            continue
        if a.clone:
            data = (a.clone / rec['path_in_source']).read_bytes()
        else:
            with urllib.request.urlopen(base + rec['path_in_source'], timeout=60) as r:
                data = r.read()
        if hashlib.sha256(data).hexdigest() != rec['sha256']:
            bad.append(name)
            print('NOT KEPT, its SHA-256 differs from the manifest:', name)
            continue
        target.write_bytes(data)
        print('fetched:', name, len(data), 'bytes')
    print('all files match the manifest' if not bad else f'{len(bad)} files differ from the manifest')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
