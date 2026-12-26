"""The self-check of the Colab notebook, run on a Linux x86_64 machine without a GPU (design v03, section 10).

Same steps as the notebook except the GPU checks: the pinned uv and CPython 3.12.11, a new virtual environment from
the lock file, the task configuration, the test sets, the frozen mapping through the runner with the dummy model, all
simulation tests, the four models at their pinned commits (files and structure; no forward pass), and the format check
with a randomly initialised model on the CPU (first 8 items of every task). No Hubble model is evaluated.

    python3 -I scripts/hubble_eval_self_check_local_v01.py --base <new directory> [--no-models]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_colab_v01 as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--bundle-sha256', default='local-self-check')
    ap.add_argument('--no-models', action='store_true')
    a = ap.parse_args()
    base = Path(a.base)
    base.mkdir(parents=True, exist_ok=False)
    s = D.Session(HERE.parent, base / 'persistent', base / 'local', 'self_check_local', a.bundle_sha256)
    report = D.self_check(s, check_gpu=False, device='cpu', dtype='float32', fetch_models=not a.no_models)
    print(json.dumps({c['check']: c['passed'] for c in report['checks']}, indent=1))
    print('self-check passed' if report['passed'] else 'self-check NOT passed')
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
