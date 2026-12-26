"""Hugging Face references of the 17 models of the Hubble comparison evaluation (design draft v04), version 2.

Version 1 stopped at the record of the main branch of the first model, which carries a model card; it saved
nothing. This version reads only endpoints without a model card: /api/models/<repository>/refs (tags and
branches) and /api/models/<repository>/tree/<revision>?recursive=true (path, git blob id, size and, for weights,
the SHA-256 of every file) at the commit of the tag of the largest training step and at the main branch. A
response that mentions cardData or model-index stops the script before it is saved. README files are listed by
these records and never downloaded. Public API, no token.

Usage: python3 -I -B scripts/hubble_comparison_fetch_refs_v02.py
Writes evidence/hubble_comparison_v01_preparation/hf_model_refs/ and refuses to write into an existing folder.
"""

import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence' / 'hubble_comparison_v01_preparation' / 'hf_model_refs'
API = 'https://huggingface.co/api/models/'
PREFIX = 'allegrolab/hubble-'
MODELS = {
    '1b500b_perturbed': '1b-500b_toks-perturbed-hf',
    '1b500b_standard': '1b-500b_toks-standard-hf',
    '8b100b_perturbed': '8b-100b_toks-perturbed-hf',
    '8b100b_standard': '8b-100b_toks-standard-hf',
    '8b500b_perturbed': '8b-500b_toks-perturbed-hf',
    '8b500b_standard': '8b-500b_toks-standard-hf',
    'half_depth_perturbed': '1b-100b_toks-half_depth-perturbed-hf',
    'half_depth_standard': '1b-100b_toks-half_depth-standard-hf',
    'double_depth_perturbed': '1b-100b_toks-double_depth-perturbed-hf',
    'double_depth_standard': '1b-100b_toks-double_depth-standard-hf',
    'interference_testset': '1b-100b_toks-interference_testset-hf',
    'injectrange_0_25': '1b-100b_toks-injectrange_0_25-hf',
    'injectrange_25_50': '1b-100b_toks-injectrange_25_50-hf',
    'injectrange_50_75': '1b-100b_toks-injectrange_50_75-hf',
    'injectrange_75_100': '1b-100b_toks-injectrange_75_100-hf',
    'injectrange_0_50': '1b-100b_toks-injectrange_0_50-hf',
    'injectrange_50_100': '1b-100b_toks-injectrange_50_100-hf',
}


def get(url):
    last = None
    for wait in (0, 5, 30):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read()
            break
        except Exception as error:  # transient errors of the Hub: try again after a wait
            last = error
    else:
        raise SystemExit('could not read %s: %s' % (url, last))
    if b'cardData' in raw or b'model-index' in raw:
        raise SystemExit('%s mentions a model card; nothing of it is saved' % url)
    return raw


def tree_files(raw):
    files = []
    for entry in json.loads(raw.decode('utf-8')):
        if entry.get('type') != 'file':
            continue
        files.append({'path': entry['path'], 'blob_id': entry['oid'], 'size': entry['size'],
                      'lfs_sha256': (entry.get('lfs') or {}).get('oid')})
    return sorted(files, key=lambda f: f['path'])


def main():
    if OUT.exists():
        sys.exit('%s exists' % OUT.relative_to(ROOT))
    retrieved = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    summary, raws = {}, {}
    for key, name in MODELS.items():
        repo = PREFIX + name
        raws[key + '_refs.json'] = get(API + repo + '/refs')
        refs = json.loads(raws[key + '_refs.json'].decode('utf-8'))
        steps = []
        for tag in refs.get('tags', []):
            match = re.fullmatch(r'step(\d+)', tag['name'])
            if match:
                steps.append((int(match.group(1)), tag['name'], tag['targetCommit']))
        if not steps:
            raise SystemExit('%s has no step tag' % repo)
        step, tag, commit = max(steps)
        main_commit = {b['name']: b['targetCommit'] for b in refs.get('branches', [])}.get('main')
        raws[key + '_tree_final_tag.json'] = get(API + repo + '/tree/' + commit + '?recursive=true')
        raws[key + '_tree_main.json'] = get(API + repo + '/tree/main?recursive=true')
        files = tree_files(raws[key + '_tree_final_tag.json'])
        main_files = tree_files(raws[key + '_tree_main.json'])
        weights = {f['path']: f['lfs_sha256'] for f in files if f['lfs_sha256']}
        main_weights = {f['path']: f['lfs_sha256'] for f in main_files if f['lfs_sha256']}
        summary[key] = {
            'repository': repo,
            'final_step_tag': tag,
            'final_step': step,
            'commit': commit,
            'main_commit': main_commit,
            'step_tags': len(steps),
            'files': files,
            'weights_bytes': sum(f['size'] for f in files if f['lfs_sha256']),
            'main_weights_equal_final_tag': main_weights == weights,
            'main_extra_paths': sorted(set(f['path'] for f in main_files) - set(f['path'] for f in files)),
        }
    OUT.mkdir(parents=True)
    saved = {}
    for name, raw in raws.items():
        with open(OUT / name, 'xb') as handle:
            handle.write(raw)
        saved[name] = hashlib.sha256(raw).hexdigest()
    readme = {
        'description': ('Responses of the Hugging Face API for the 17 models of the comparison evaluation: '
                        '<model>_refs.json from /api/models/<repository>/refs; <model>_tree_final_tag.json from '
                        '/api/models/<repository>/tree/<commit>?recursive=true at the commit of the tag of the '
                        'largest training step; <model>_tree_main.json from the same endpoint at main.'),
        'retrieved_utc': retrieved,
        'script': 'scripts/hubble_comparison_fetch_refs_v02.py',
        'responses_sha256': saved,
        'models': summary,
    }
    with open(OUT / 'README.json', 'x') as handle:
        json.dump(readme, handle, indent=1)
        handle.write('\n')
    for key, s in summary.items():
        print(key, s['final_step_tag'], s['commit'][:12], 'main', (s['main_commit'] or '')[:12],
              'files', [f['path'] for f in s['files']], 'weights', s['weights_bytes'],
              'main=tag weights', s['main_weights_equal_final_tag'], 'main extra', s['main_extra_paths'])


if __name__ == '__main__':
    main()
