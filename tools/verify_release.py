"""Checks the files of this repository against the freeze records and against MANIFEST.sha256.

Every protocol/*freeze_record*.json and protocol/*_pin_v01.json pins files by SHA-256 (a path mapped to a digest, or an
object with "path" and "sha256", or a field such as "design" with its digest in "design_sha256"; entries under
"not_frozen_here" are references, not pins). Amendment records
(protocol/*amendment*_record_v*.json, where a path is mapped to the digests of its amended versions), the freeze
manifests of the Hubble evaluations (protocol/*FREEZE_MANIFEST_v*.json) and the manifests of the OSF registrations
(osf_*/MANIFEST.json) pin later versions of some files and are read in the same way. For each pinned path:

- here, with the pinned SHA-256: matches;
- here, with another SHA-256 that a later record pins: superseded (an earlier record pinned a draft that was later
  revised and frozen again; a file of this repository that holds the pinned version is named);
- listed in REDACTIONS.json: published with changed wording; a pin of the original, whose SHA-256 REDACTIONS.json gives,
  counts as redacted, and a pin of an earlier version as superseded. The copy itself must have the SHA-256 that
  REDACTIONS.json gives for it. That a copy differs from its original in wording only cannot be checked here, since the
  originals are not part of the release;
- not here, under data/, evidence/, dist/ or dist_rehearsal/: a data file, record or session bundle that is either in
  the records archive of the deposit (when it is not extracted here) or not distributed (acquired data, experimental
  worlds, session exports and bundles, logs, rehearsals and the self-checks before the training runs);
- not here, a path inside a registered package (under files/ or Archive of OSF Storage/, as the OSF manifests name
  them) or a registered package itself (osf_*/*.zip): kept on OSF;
- not here, one of the third-party files of THIRD_PARTY, which freeze records pin as their sources published them: at
  its source, not redistributed;
- not here, any other path: missing, which is a problem.

With --list the paths that are not here are printed by these groups.

Data and result files extracted into the repository folder are not part of MANIFEST.sha256: those listed in an optional
RESULTS_MANIFEST.sha256 (the manifest of a results archive) are checked against it, and other files under data/,
evidence/, dist/ and dist_rehearsal/ are counted and left unchecked. The outputs of the reproduction tools (outputs/ and
software/spillcheck_v01/reproduce/out/) and a virtual environment in .venv/ or venv/ are not checked.

Exit status 1 when a file of this repository differs from MANIFEST.sha256 or from RESULTS_MANIFEST.sha256, or a pinned
file differs from every pin of it and is not listed in REDACTIONS.json.

Usage (repository root): python3 tools/verify_release.py [--quiet] [--list]
"""
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r'[0-9a-f]{64}')
OSF_TOPS = ('files', 'Archive of OSF Storage')       # first folders of the paths inside registered packages
THIRD_PARTY = {                                      # pinned as published by their sources; not redistributed
    'de/test-00000-of-00001.parquet': 'MGSM (juletxara/mgsm on Hugging Face), German test split',
    'en/test-00000-of-00001.parquet': 'MGSM (juletxara/mgsm on Hugging Face), English test split',
    'plotting_data/testset.csv': 'the evaluation table of the Hubble suite (github.com/allegro-lab/hubble)',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pins_of(record):
    """(path, sha256) pairs pinned by a record."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get('path'), str) and isinstance(x.get('sha256'), str) and HEX.fullmatch(x['sha256']):
                out.append((x['path'], x['sha256']))
            for k, v in x.items():
                if k == 'not_frozen_here':
                    continue
                named = x.get(k + '_sha256') if isinstance(k, str) else None
                if isinstance(v, str) and '/' in v and isinstance(named, str) and HEX.fullmatch(named):
                    out.append((v, named))
                if isinstance(k, str) and '/' in k and isinstance(v, str) and HEX.fullmatch(v):
                    out.append((k, v))
                elif (isinstance(k, str) and '/' in k and isinstance(v, dict) and v
                      and all(isinstance(d, str) and HEX.fullmatch(d) for d in v.values())):
                    out.extend((k, d) for d in v.values())          # a path mapped to the digests of its amended versions
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(record)
    return out


def main(argv=None):
    quiet = '--quiet' in (argv if argv is not None else sys.argv[1:])
    problems = []
    manifest = ROOT / 'MANIFEST.sha256'
    listed = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        listed[rel] = digest
    skip = lambda parts: ('.git' in parts or '__pycache__' in parts or '.pytest_cache' in parts or parts[-1] == '.DS_Store'
                          or parts[0] in ('.venv', 'venv')
                          or parts[0] == 'outputs' or parts[:4] == ('software', 'spillcheck_v01', 'reproduce', 'out')
                          or any(p.endswith('.egg-info') for p in parts) or parts[:3] == ('software', 'spillcheck_v01', 'build'))
    here = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and not skip(p.relative_to(ROOT).parts)}
    here -= {'MANIFEST.sha256', 'RESULTS_MANIFEST.sha256'}
    results, unchecked = {}, 0
    if (ROOT / 'RESULTS_MANIFEST.sha256').is_file():
        for line in (ROOT / 'RESULTS_MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
            digest, rel = line.split('  ', 1)
            results[rel] = digest
    for rel in sorted(results):
        if rel not in here:
            problems.append(f'listed in RESULTS_MANIFEST.sha256 but missing: {rel}')
        elif sha(ROOT / rel) != results[rel]:
            problems.append(f'differs from RESULTS_MANIFEST.sha256: {rel}')
    for rel in sorted(here | set(listed)):
        if rel in results and rel not in listed:
            continue
        if rel not in listed:
            if rel.split('/')[0] in ('data', 'evidence', 'dist', 'dist_rehearsal'):
                unchecked += 1
            else:
                problems.append(f'not in MANIFEST.sha256: {rel}')
        elif rel not in here:
            problems.append(f'listed in MANIFEST.sha256 but missing: {rel}')
        elif sha(ROOT / rel) != listed[rel]:
            problems.append(f'differs from MANIFEST.sha256: {rel}')

    redactions = json.loads((ROOT / 'REDACTIONS.json').read_text(encoding='utf-8'))
    redacted = {r['path']: r for r in redactions['files']}
    for path, r in sorted(redacted.items()):
        if path in here and sha(ROOT / path) != r['public_sha256']:
            problems.append(f'differs from the public copy named in REDACTIONS.json: {path}')
    records = (sorted((ROOT / 'protocol').glob('*freeze_record*.json')) + sorted((ROOT / 'protocol').glob('*_pin_v01.json'))
               + sorted(r for r in (ROOT / 'protocol').glob('*amendment*_record_v*.json') if 'freeze_record' not in r.name)
               + sorted((ROOT / 'protocol').glob('*FREEZE_MANIFEST_v*.json')) + sorted(ROOT.glob('osf_*/MANIFEST.json')))
    pins = {}
    for r in records:
        rel = r.relative_to(ROOT).as_posix()
        for path, digest in pins_of(json.loads(r.read_text(encoding='utf-8'))):
            pins.setdefault(path, []).append((digest, rel))
    by_digest = {listed[rel]: rel for rel in listed}
    counts = dict(matches=0, superseded=0, redacted=0, differ=0)
    tops = {p.name for p in ROOT.iterdir() if p.is_dir()}
    absent = {'data, records and bundles not here': [], 'kept on OSF': [], 'third-party files at their sources': [], 'missing': []}
    for path in sorted(pins):
        digests = {d for d, _ in pins[path]}
        if path in redacted:
            original = redacted[path]['original_sha256']
            if original not in digests:
                problems.append(f'redacted file whose original is not the pinned version: {path}')
            for digest, rec in pins[path]:
                if digest == original:
                    counts['redacted'] += 1
                elif original in digests:
                    counts['superseded'] += 1
                    if not quiet:
                        print(f'superseded: {path} pinned by {rec} at {digest[:12]}; a later record pins the original of the '
                              'redacted version')
                else:
                    counts['differ'] += 1
            continue
        if path not in here:
            top = path.split('/')[0]
            if top in ('data', 'evidence', 'dist', 'dist_rehearsal'):
                absent['data, records and bundles not here'].append(path)
            elif top in OSF_TOPS or (top.startswith('osf_') and top in tops and path.endswith('.zip')):
                absent['kept on OSF'].append(path)
            elif path in THIRD_PARTY:
                absent['third-party files at their sources'].append(path)
            else:
                absent['missing'].append(path)
                problems.append(f'pinned but missing: {path}')
            continue
        current = listed.get(path) or results.get(path) or sha(ROOT / path)
        for digest, rec in pins[path]:
            if digest == current:
                counts['matches'] += 1
            elif any(d == current for d, _ in pins[path]):
                counts['superseded'] += 1
                kept = by_digest.get(digest)
                if not quiet:
                    print(f'superseded: {path} pinned by {rec} at {digest[:12]}; the current version is pinned by a later record'
                          + (f'; the pinned version is kept as {kept}' if kept else ''))
            else:
                counts['differ'] += 1
                problems.append(f'{path} differs from its pin in {rec}')
    print(f'{len(records)} records, {sum(len(v) for v in pins.values())} pins of {len(pins)} paths: '
          + ', '.join(f'{k} {v}' for k, v in counts.items()))
    print('pinned paths not here: ' + ', '.join(f'{k} {len(v)}' for k, v in absent.items()))
    if '--list' in (argv if argv is not None else sys.argv[1:]):
        for k, v in absent.items():
            for path in v:
                print(f'{k}: {path}' + (f' ({THIRD_PARTY[path]})' if path in THIRD_PARTY else ''))
    print(f'{len(listed)} files in MANIFEST.sha256; {len(redacted)} files with changed wording (REDACTIONS.json)')
    if results or unchecked:
        print(f'{len(results)} files in RESULTS_MANIFEST.sha256; {unchecked} further data or result files not listed in a manifest')
    for p in problems:
        print('PROBLEM:', p)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
