"""Hugging Face references of the 17 models of the Hubble comparison evaluation (design draft v04).

For every repository: /api/models/<repository>/refs (tags and branches); the tag of the largest training step and
the commit it points to; /api/models/<repository>/revision/<commit> at that commit (files, git blob ids, sizes,
SHA-256 of the weights); and /api/models/<repository>/revision/main. A response that carries a model card
(cardData or model-index) is not saved and stops the script, so that no evaluation result enters the project
through these records. Public API, no token.

Usage: python3 -I -B scripts/hubble_comparison_fetch_refs_v01.py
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
                return response.read()
        except Exception as error:  # transient errors of the Hub: try again after a wait
            last = error
    raise SystemExit('could not read %s: %s' % (url, last))


def no_card(raw, url):
    text = raw.decode('utf-8')
    if '"cardData"' in text or 'model-index' in text:
        raise SystemExit('%s carries a model card; nothing of it is saved' % url)
    return json.loads(text)


def main():
    if OUT.exists():
        sys.exit('%s exists' % OUT.relative_to(ROOT))
    OUT.mkdir(parents=True)
    retrieved = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    summary, saved = {}, {}
    for key, name in MODELS.items():
        repo = PREFIX + name
        raws = {}
        url = API + repo + '/refs'
        raws['refs'] = get(url)
        refs = no_card(raws['refs'], url)
        steps = []
        for tag in refs.get('tags', []):
            match = re.fullmatch(r'step(\d+)', tag['name'])
            if match:
                steps.append((int(match.group(1)), tag['name'], tag['targetCommit']))
        if not steps:
            raise SystemExit('%s has no step tag' % repo)
        step, tag, commit = max(steps)
        main_commit = {b['name']: b['targetCommit'] for b in refs.get('branches', [])}.get('main')
        url = API + repo + '/revision/' + commit
        raws['revision'] = get(url)
        rev = no_card(raws['revision'], url)
        url = API + repo + '/revision/main'
        raws['main_revision'] = get(url)
        main_rev = no_card(raws['main_revision'], url)
        if rev.get('sha') != commit or rev.get('private') or rev.get('gated') or rev.get('disabled'):
            raise SystemExit('%s: unexpected revision record' % repo)
        files = [{'name': s['rfilename'], 'blob_id': s.get('blobId'), 'size': s.get('size'),
                  'lfs_sha256': (s.get('lfs') or {}).get('sha256')} for s in rev['siblings']]
        weights = {f['name']: f['lfs_sha256'] for f in files if f['lfs_sha256']}
        main_weights = {s['rfilename']: (s.get('lfs') or {}).get('sha256') for s in main_rev['siblings']
                        if (s.get('lfs') or {}).get('sha256')}
        summary[key] = {
            'repository': repo,
            'final_step_tag': tag,
            'final_step': step,
            'commit': commit,
            'main_commit': main_commit,
            'step_tags': len(steps),
            'files': files,
            'weights_bytes': sum(f['size'] for f in files if f['lfs_sha256']),
            'parameters': rev.get('safetensors', {}).get('total'),
            'architectures': rev.get('config', {}).get('architectures'),
            'main_weights_equal_final_tag': main_weights == weights,
        }
        for part, raw in raws.items():
            path = OUT / ('%s_%s.json' % (key, part))
            with open(path, 'xb') as handle:
                handle.write(raw)
            saved[path.name] = hashlib.sha256(raw).hexdigest()
    readme = {
        'description': ('Responses of the Hugging Face API for the 17 models of the comparison evaluation, retrieved '
                        'on the date below: <model>_refs.json from /api/models/<repository>/refs, '
                        '<model>_revision.json from /api/models/<repository>/revision/<commit> at the commit of the '
                        'tag of the largest training step, <model>_main_revision.json from '
                        '/api/models/<repository>/revision/main.'),
        'retrieved_utc': retrieved,
        'script': 'scripts/hubble_comparison_fetch_refs_v01.py',
        'responses_sha256': saved,
        'models': summary,
    }
    with open(OUT / 'README.json', 'x') as handle:
        json.dump(readme, handle, indent=1)
        handle.write('\n')
    for key, s in summary.items():
        print(key, s['final_step_tag'], s['commit'][:12], 'main', (s['main_commit'] or '')[:12],
              'files', len(s['files']), 'weights', s['weights_bytes'], 'params', s['parameters'],
              'main=tag weights', s['main_weights_equal_final_tag'])


if __name__ == '__main__':
    main()
