"""Base corpus of the from-scratch pretraining control: selection rule. Draft, not frozen (protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v04.md).

The rule reads two files collected on 2026-11-18 for the prevalence study and pinned by SHA-256 here: the dataset card of
autogluon/chronos_datasets at one revision, and the file list of that revision as the Hugging Face API returned it (sizes and
SHA-256 of every file). It selects configurations by what the card states and decides nothing from the series themselves.

A configuration is selected when all of these hold:
  1. it is not a training corpus of the Chronos models (those are mixtures of real series, Wikipedia page views among them);
  2. its source is not Wikipedia page views;
  3. the card states a licence for it, and the licence is one of ALLOWED_LICENCES;
  4. its files total at most MAX_BYTES;
  5. it has exactly one sequence column besides `timestamp`; that column is the series.
Synthetic series: the first SYNTHETIC_SHARDS files of the KernelSynth corpus published in the same repository.

Usage: python3 scripts/pretrain_scratch_corpus_v01.py [--write]
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO, REVISION = 'autogluon/chronos_datasets', 'eeecad0b82a8c237e212ce6f8d1abecb513e2cec'
RAW = ROOT / 'data/prevalence_v01/raw/huggingface/datasets/autogluon__chronos_datasets'
CARD = RAW / REVISION / 'README.md'
API = RAW / '_api/20261118T165430222673Z_revision_main.json'
CARD_SHA256 = '1726bc69085b71b2189ff116b61951ae318e77a82b2103308297cf626ce14862'
API_SHA256 = 'd87b34a1214364958a2ea5f39a984ab0e840cfc37795be4439d13628799b95bc'
ALLOWED_LICENCES = ('CC BY 4.0', 'CC0', 'MIT', 'Apache 2.0')
MAX_BYTES = 1_000_000_000
SYNTHETIC_CONFIG, SYNTHETIC_SHARDS = 'training_corpus_kernel_synth_1m', 2
REAL_SHARE, SYNTHETIC_SHARE = 0.9, 0.1      # probability that a base slot draws a real or a synthetic series
PLAN = ROOT / 'protocol/PRETRAIN_SCRATCH_CORPUS_PLAN_DRAFT_v01.json'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def front_matter(card):
    require(card.startswith('---\n'), 'The card has no front matter')
    end = card.find('\n---', 4)
    require(end > 0, 'The front matter of the card is not closed')
    return card[4:end]


def parse_card(card):
    """{config: dict(series, download_bytes, licence, homepage, sequences, pattern)} from the front matter of the card."""
    front = front_matter(card)
    require(front.count('\ndataset_info:\n') == 1 and front.count('\nconfigs:\n') == 1, 'Unexpected layout of the card')
    info_part, config_part = front.split('\ndataset_info:\n', 1)[1].split('\nconfigs:\n', 1)
    out = {}
    for block in re.split(r'(?m)^- config_name: ', info_part)[1:]:
        name = block.split('\n', 1)[0].strip()
        require(name not in out, f'Configuration listed twice: {name}')
        one = lambda pattern: (lambda m: m.group(1).strip() if m else None)(re.search(pattern, block))
        out[name] = dict(series=int(one(r'(?m)^\s+num_examples: (\d+)$')) if one(r'(?m)^\s+num_examples: (\d+)$') else None,
                         download_bytes=int(one(r'(?m)^  download_size: (\d+)$')) if one(r'(?m)^  download_size: (\d+)$') else None,
                         licence=one(r'(?m)^  license: (.+)$'), homepage=one(r'(?m)^  homepage: (.+)$'),
                         columns=[n for n in re.findall(r'(?m)^  - name: (\S+)\n    sequence: ', block) if n != 'timestamp'], pattern=None)
    for block in re.split(r'(?m)^- config_name: ', config_part)[1:]:
        name = block.split('\n', 1)[0].strip()
        paths = re.findall(r'(?m)^    path: (\S+)$', block)
        require(name in out and len(paths) == 1, f'Unexpected data files of {name}')
        out[name]['pattern'] = paths[0]
    require(all(v['pattern'] for v in out.values()), 'A configuration has no data files')
    return out


def files_of(pattern, siblings):
    hits = sorted((s for s in siblings if fnmatch.fnmatchcase(s['rfilename'], pattern)), key=lambda s: s['rfilename'])
    require(hits and all(s.get('lfs', {}).get('sha256') and s['lfs']['size'] == s['size'] for s in hits), f'No hashed files match {pattern}')
    return [dict(path=s['rfilename'], bytes=s['size'], sha256=s['lfs']['sha256']) for s in hits]


def reason_excluded(name, c, total_bytes):
    """None when the configuration is selected; otherwise the first rule it fails."""
    if name.startswith('training_corpus'):
        return 'training corpus of the Chronos models'
    if name.startswith('wiki') or 'wikimedia' in (c['homepage'] or '').lower() or 'wikipedia' in (c['homepage'] or '').lower():
        return 'Wikipedia page views'
    if c['licence'] is None:
        return 'no licence stated on the card'
    if c['licence'] not in ALLOWED_LICENCES:
        return f"licence not in the list: {c['licence']}"
    if total_bytes > MAX_BYTES:
        return 'larger than the size limit'
    if len(c['columns']) != 1:
        return 'not exactly one value column'
    return None


def select(card, api):
    require(api['id'] == REPO and api['sha'] == REVISION, 'The file list is not of the pinned revision')
    configs, real, excluded = parse_card(card), [], []
    for name in sorted(configs):
        c = configs[name]
        files = files_of(c['pattern'], api['siblings'])
        total = sum(f['bytes'] for f in files)
        why = reason_excluded(name, c, total)
        row = dict(config=name, series=c['series'], bytes=total, licence=c['licence'], homepage=c['homepage'], columns=c['columns'])
        if why is None:
            real.append(dict(row, files=files))
        else:
            excluded.append(dict(row, reason=why))
    require(SYNTHETIC_CONFIG in configs, 'The synthetic corpus is not on the card')
    shards = files_of(configs[SYNTHETIC_CONFIG]['pattern'], api['siblings'])[:SYNTHETIC_SHARDS]
    require(len(shards) == SYNTHETIC_SHARDS, 'Too few synthetic files')
    require(len(configs[SYNTHETIC_CONFIG]['columns']) == 1, 'The synthetic corpus has not exactly one value column')
    synthetic = dict(config=SYNTHETIC_CONFIG, files=shards, bytes=sum(f['bytes'] for f in shards), licence=configs[SYNTHETIC_CONFIG]['licence'],
                     columns=configs[SYNTHETIC_CONFIG]['columns'], series_per_file=configs[SYNTHETIC_CONFIG]['series'] // 20)
    return dict(repository=REPO, revision=REVISION, card_sha256=CARD_SHA256, file_list_sha256=API_SHA256,
                allowed_licences=list(ALLOWED_LICENCES), max_bytes=MAX_BYTES, shares=dict(real=REAL_SHARE, synthetic=SYNTHETIC_SHARE),
                real=real, synthetic=synthetic, excluded=excluded,
                totals=dict(real_configs=len(real), real_files=sum(len(r['files']) for r in real), real_bytes=sum(r['bytes'] for r in real),
                            real_series=sum(r['series'] for r in real), synthetic_bytes=synthetic['bytes']))


def pinned_inputs():
    for path, digest in ((CARD, CARD_SHA256), (API, API_SHA256)):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'{path.name} differs from the pinned file')
    return CARD.read_text(encoding='utf-8'), json.loads(API.read_text(encoding='utf-8'))


if __name__ == '__main__':
    plan = select(*pinned_inputs())
    t = plan['totals']
    print(f"real: {t['real_configs']} configurations, {t['real_files']} files, {t['real_bytes']:,} bytes, {t['real_series']:,} series | "
          f"synthetic: {len(plan['synthetic']['files'])} files, {t['synthetic_bytes']:,} bytes | excluded: {len(plan['excluded'])}")
    if '--write' in sys.argv:
        PLAN.write_text(json.dumps(plan, indent=1) + '\n', encoding='utf-8')
        print('written', PLAN.relative_to(ROOT), hashlib.sha256(PLAN.read_bytes()).hexdigest())
