"""Worlds of the confirmatory experiment of the language-model variants study (E9). Draft; frozen with the materials of
that experiment (protocol/llm_variants_confirmatory_materials_v01.json).

Two cells with eight worlds each, world keys a_11 .. a_18 and b_11 .. b_18 (world index w = 10 .. 17; the same index gives
the same units, masks, schedule and training seed in both cells), in the file format of the worlds of the calculation
without training. A world is put together by build_world of scripts/prepare_llm_variants_worlds_v01.py, which is used
unchanged with the master seed and the families of the frozen design of that calculation: 64 units in 32 sibling pairs and
256 fragments (192 background fragments and 64 probe slots, the slot of a unit holding the unit when it is exposed and its
reserve fragment otherwise); strata by the similarity of the two questions of a pair; masks, schedule and training seed of
the world index; the leak checks.

  cell  sibling pair (member 0, member 1)                          fragment
  a     instances 0 and 1 of a template of the second module      Question: <q>\\nAnswer: <solution>
  b     as a                                                       Question: <q>\\nAnswer: <answer>

Rules:
  units       the 256 templates of scripts/llm_variants_templates_v02.py permuted with [master, 40]; world w takes the
              positions 32(w - 10) .. 32(w - 10) + 31 as its unit templates. A template is a unit template of one world.
  other       per world, the 100 templates of scripts/llm_variants_templates_v01.py permuted with [master, 41, w]; the
              first 64 of the permutation, in ascending order of their numbers, are the other templates of the world:
              slot i takes instance 5 of the i-th of them as reserve; background fragment 3j+k takes instance 2+k of the
              j-th; wording 1 everywhere. Instances 0 and 1 of the first module, the units of the pilot, are in no world,
              and no template of the second module is in a background or a reserve.
Checks, each of which must hold, beside those of build_world: the 256 unit templates of the eight worlds are distinct; the
target of every unit of cell a has at most TARGET_MAX_A tokens under every tokenizer (the limit of the generation); the
masks of every world pass the check of the policy module.

Usage: HF_HOME=... python3 scripts/prepare_llm_variants_confirmatory_worlds_v01.py [--out DIR --test]
A build outside the test mode needs the frozen materials file, writes the worlds into the folder that it names and then
writes the worlds pin, once. With --test the materials need not be frozen and the worlds go to DIR outside the project data
(not evidence).
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_variants_templates_v01 as T1
import llm_variants_templates_v02 as T2
import prepare_llm_variants_worlds_v01 as B1          # design, fragment, template_item, build_world (unchanged)
import prepare_llm_module_worlds_v01 as PW            # rng, npz_bytes, file_sha, environment_of
import tpami_policies_v01 as TP

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / 'protocol/llm_variants_confirmatory_materials_v01.json'
MATERIALS_SHA = 'fe15f0920b141a2e6accbae0b0288cc207cdebb9a562c7bbabcfd626908af546'      # frozen materials (protocol/llm_variants_confirmatory_materials_freeze_record_v01.json)
FOLDER = 'data/llm_variants_v01/confirmatory/worlds'
PIN = 'protocol/llm_variants_confirmatory_worlds_pin_v01.json'
CELLS, INDICES, PAIRS, OTHER = ('a', 'b'), tuple(range(10, 18)), 32, 64
TARGET_MAX_A = 160
STREAM_UNITS, STREAM_OTHER = 40, 41
require, rng, file_sha = PW.require, PW.rng, PW.file_sha


def materials(test=False):
    """The frozen materials file of the confirmatory experiment, or None in the test mode while it is not frozen."""
    if MATERIALS_SHA is None:
        require(test, 'The materials are not frozen (a run with --test is not evidence)')
        return None
    raw = MATERIALS.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MATERIALS_SHA, 'The materials file differs from the frozen one')
    m = json.loads(raw)
    w = m['worlds']
    require((w['folder'], w['pin'], tuple(w['cells']), tuple(w['indices']), w['target_tokens_max_a']) == (FOLDER, PIN, CELLS, INDICES, TARGET_MAX_A)
            and (w['stream_units'], w['stream_other']) == (STREAM_UNITS, STREAM_OTHER), 'The constants of this script differ from the materials file')
    require(m['templates']['sha256'] == T2.source_sha256() and m['first_module']['sha256'] == T1.source_sha256(), 'The templates are not the frozen ones')
    return m


def split(master):
    """{w: (its 32 unit templates of the second module in permuted order, its 64 other templates of the first module in
    ascending order)}."""
    new, old = sorted(T2.BY_NUMBER), sorted(T1.BY_NUMBER)
    require(len(new) == PAIRS * len(INDICES) and len(old) == 100 and not set(new) & set(old), 'Unexpected template numbers')
    perm = [new[int(i)] for i in rng(master, STREAM_UNITS).permutation(len(new))]
    out = {}
    for j, w in enumerate(INDICES):
        other = sorted(old[int(i)] for i in rng(master, STREAM_OTHER, w).permutation(len(old))[:OTHER])
        out[w] = (perm[PAIRS * j:PAIRS * j + PAIRS], other)
    require(len({n for units, _ in out.values() for n in units}) == len(new), 'A unit template is used in two worlds')
    return out


def unit_item(cell, number, instance):
    it = T2.instance(number, instance)
    text, b1 = B1.fragment(it['q1'], it['solution'] if cell == 'a' else str(it['answer']))
    return dict(text=text, b1=b1, question=it['q1'], template=number, instance=instance, wording=1, answer=it['answer'])


def world_parts(cell, units, other):
    pairs = [dict(key=n, members=[unit_item(cell, n, 0), unit_item(cell, n, 1)]) for n in units]
    background = [B1.template_item(cell, n, i, 1) for n in other for i in (2, 3, 4)]
    reserve = lambda slot, member: B1.template_item(cell, other[slot], 5, 1)
    return pairs, reserve, background


def build(out, tokenizers, environment, families, master, test=False):
    out = Path(out)
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    parts = split(master)
    out.mkdir(parents=True, exist_ok=True)
    files, keys, longest = {}, [], {}
    for cell in CELLS:
        for w in INDICES:
            units, other = parts[w]
            TP.check(TP.masks(master, w), w)
            meta, texts, arrays = B1.build_world(cell, w, master, world_parts(cell, units, other), tokenizers)
            require(meta['world_key'] == f'{cell}_{w + 1:02d}' and meta['local_index'] == w, 'Unexpected world key')
            require({u['template'] for u in meta['units']} == set(units) and {x['template'] for x in meta['reserve'] + meta['background']} <= set(other),
                    'The templates of a world differ from the rule')
            longest[meta['world_key']] = {f: int(max(v)) for f, v in meta['target_tokens'].items()}
            require(cell != 'a' or max(longest[meta['world_key']].values()) <= TARGET_MAX_A, 'A target of cell a is longer than the limit of the generation')
            folder = out / meta['world_key']
            folder.mkdir()
            blob = PW.npz_bytes(arrays)
            (folder / 'arrays.npz').write_bytes(blob)
            (folder / 'texts.json').write_text(json.dumps(texts, ensure_ascii=False) + '\n')
            meta.update(arrays_sha256=hashlib.sha256(blob).hexdigest(), texts_sha256=file_sha(folder / 'texts.json'))
            (folder / 'world_metadata.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n')
            for name in ('arrays.npz', 'texts.json', 'world_metadata.json'):
                files[f"{meta['world_key']}/{name}"] = file_sha(folder / name)
            keys.append(meta['world_key'])
    here = Path(__file__).resolve().parent
    manifest = dict(status='built', mode='test' if test else 'confirmatory', materials_sha256=None if test else file_sha(MATERIALS), materials_frozen=MATERIALS_SHA is not None,
                    master_seed=master, worlds=len(keys), world_keys=keys, cells=list(CELLS), indices=list(INDICES), created_utc=datetime.now(timezone.utc).isoformat(),
                    templates=dict(sha256=T2.source_sha256(), unit_templates={str(w): parts[w][0] for w in INDICES}),
                    first_module=dict(sha256=T1.source_sha256(), other_templates={str(w): parts[w][1] for w in INDICES}),
                    longest_target_tokens=longest, families={f: families[f]['revision'] for f in families}, policies=list(TP.POLICIES), environment=environment,
                    script_sha256={name: file_sha(here / name) for name in ('prepare_llm_variants_confirmatory_worlds_v01.py', 'prepare_llm_variants_worlds_v01.py',
                                                                            'llm_variants_templates_v02.py', 'llm_variants_templates_v01.py',
                                                                            'prepare_llm_module_worlds_v01.py', 'tpami_policies_v01.py')}, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / FOLDER))
    ap.add_argument('--test', action='store_true', help='accept materials that are not frozen; refuses the project data folder')
    args = ap.parse_args(argv)
    m = materials(args.test)
    base = B1.design()                                                       # the frozen design of the calculation without training: families and master seed
    require(m is None or (m['base']['families'] == {f: base['families'][f]['revision'] for f in base['families']} and int(m['base']['master_seed']) == int(base['master_seed'])),
            'Families or master seed differ from the materials file')
    out = Path(args.out).resolve()
    require(not args.test or (ROOT / 'data') not in (out, *out.parents), 'A test run does not write into the project data')
    require(args.test or out == (ROOT / FOLDER).resolve(), 'Another output folder is accepted only with --test')
    pin = ROOT / PIN
    require(args.test or not pin.exists(), 'The worlds are pinned already: ' + str(pin))
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in base['families'].items()}
    manifest = build(out, tokenizers, PW.environment_of(base), base['families'], int(base['master_seed']), test=args.test)
    if not args.test:
        with open(pin, 'x', encoding='utf-8') as f:
            f.write(json.dumps(dict(pin_id='llm_variants_confirmatory_worlds_pin_v01', created_utc=manifest['created_utc'], materials_sha256=file_sha(MATERIALS),
                                    worlds_folder=FOLDER, worlds_manifest_sha256=file_sha(out / 'manifest.json'), worlds=manifest['worlds'],
                                    builder_sha256=file_sha(__file__)), indent=1) + '\n')
    print(json.dumps(dict(worlds=manifest['worlds'], world_keys=manifest['world_keys'], longest_target_tokens=manifest['longest_target_tokens'])))


if __name__ == '__main__':
    main()
