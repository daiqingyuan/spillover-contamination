"""Worlds of the descriptive repeat on GSM-Symbolic of the confirmatory experiment of the language-model variants study (E9):
second build, under amendment A of the materials (protocol/llm_variants_confirmatory_materials_amendment_a_v01.json).

The first build (scripts/prepare_llm_variants_symbolic_worlds_v01.py, kept unchanged with its worlds and its pin) holds unit
fragments with a currency sign or a division sign that a tokenizer splits into several tokens. The piece of such a token is
not text, so the token-piece tables of the study do not give these fragments back, and the answers module, which reads the
token classes of a target and the generated answers from the pieces, cannot read them. The tables give every fragment of
the sixteen worlds of the experiment back exactly; the second build asks the same of the GSM-Symbolic units.

Everything is the first build (its functions load, usable and unit_item, and the constants of its rules, are used unchanged)
except for one more condition of the rule `usable`:
  a template is usable only when the token-piece table of every family gives the fragment of cell a of its instances 0 and
  1 back exactly: the pieces of the token ids of the fragment, joined, are the fragment, or the fragment after one space.
The tables are those of the pilot (data/llm_variants_v01/pilot/token_pieces, pinned by the frozen design of the pilot). After
the build, the check of the tables on built worlds (check_worlds of scripts/build_llm_variants_token_pieces_v01.py,
unchanged) must pass on the four worlds for every family.

The data are under CC BY-NC-ND 4.0: the worlds hold their texts and are not distributed with the code or the data archives
of the study.
Usage: HF_HOME=... python3 scripts/prepare_llm_variants_symbolic_worlds_v02.py [--out DIR --test]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_llm_variants_token_pieces_v01 as TB              # check_worlds (unchanged)
import prepare_llm_variants_symbolic_worlds_v01 as S1         # load, usable, unit_item and the constants of the rules (unchanged)

A, B1, C1, PW, TP, T1 = S1.A, S1.B1, S1.C1, S1.PW, S1.TP, S1.T1
ROOT = S1.ROOT
FOLDER = 'data/llm_variants_v01/confirmatory/symbolic_worlds_v02'
PIN = 'protocol/llm_variants_symbolic_worlds_pin_v02.json'
AMENDMENT = 'protocol/llm_variants_confirmatory_materials_amendment_a_v01.json'
PILOT_DESIGN = 'protocol/llm_variants_pilot_design_v01.json'
REASON = 'the token-piece tables do not give the fragments of instances 0 and 1 back'
CELLS, INDICES, STREAM_UNITS, KEY_OFFSET = S1.CELLS, S1.INDICES, S1.STREAM_UNITS, S1.KEY_OFFSET
require, rng, file_sha = S1.require, S1.rng, S1.file_sha


def tables():
    """({family: token-piece table}, SHA-256 of the manifest of the tables): the tables that the frozen design of the pilot pins."""
    g = json.loads((ROOT / PILOT_DESIGN).read_text())['generation']['pieces']
    require(file_sha(ROOT / g['folder'] / 'manifest.json') == g['manifest_sha256'], 'The manifest of the token-piece tables is not the pinned one')
    return {f: A.load_pieces(ROOT / g['folder'] / v['file'], v['sha256']) for f, v in g['files'].items()}, g['manifest_sha256']


def gives_back(pieces, tokenizers):
    """gives(family, text): the pieces of the token ids of the text, joined, are the text, or the text after one space."""
    def gives(family, text):
        return A.text_of(pieces[family], tokenizers[family](text, add_special_tokens=True)['input_ids']) in (text, ' ' + text)
    return gives


def usable(templates, tokenizers, gives):
    """(the usable templates in ascending order, {reason: the templates left out for it}): the rule of the first build and
    the condition of amendment A."""
    first, left = S1.usable(templates, tokenizers)
    good = []
    for t in first:
        if all(gives(f, B1.fragment(x['question'], x['solution'])[0]) for f in tokenizers for x in templates[t][:2]):
            good.append(t)
        else:
            left.setdefault(REASON, []).append(t)
    return good, left, len(first)


def build(out, tokenizers, environment, families, master, gives, test=False):
    """The build of the first builder with the rule `usable` of this module."""
    out = Path(out)
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    templates, source_sha = S1.load()
    good, left, first = usable(templates, tokenizers, gives)
    require(len(good) >= C1.PAIRS * len(INDICES), 'Too few usable templates for the worlds')
    perm = [good[int(i)] for i in rng(master, STREAM_UNITS).permutation(len(good))]
    old = sorted(T1.BY_NUMBER)
    out.mkdir(parents=True, exist_ok=True)
    files, keys, longest, units_of, other_of = {}, [], {}, {}, {}
    for cell in CELLS:
        for j, w in enumerate(INDICES):
            units = perm[C1.PAIRS * j:C1.PAIRS * j + C1.PAIRS]
            other = sorted(old[int(i)] for i in rng(master, C1.STREAM_OTHER, w).permutation(len(old))[:C1.OTHER])
            pairs = [dict(key=KEY_OFFSET + t, members=[S1.unit_item(cell, t, 0, templates[t][0]), S1.unit_item(cell, t, 1, templates[t][1])]) for t in units]
            background = [B1.template_item(cell, n, i, 1) for n in other for i in (2, 3, 4)]
            reserve = lambda slot, member, other=other, cell=cell: B1.template_item(cell, other[slot], 5, 1)
            TP.check(TP.masks(master, w), w)
            meta, texts, arrays = B1.build_world(cell, w, master, (pairs, reserve, background), tokenizers)
            require(meta['world_key'] == f'{cell}_{w + 1:02d}' and meta['local_index'] == w, 'Unexpected world key')
            for u, text in zip(meta['units'], texts['units']):                # the frozen answers module reads every target
                spans = A.class_spans(cell, text[u['bounds'][0]:])
                require(len(spans['answer']) == 1 and not spans['results'], 'Unexpected classes in a target')
            longest[meta['world_key']] = {f: int(max(v)) for f, v in meta['target_tokens'].items()}
            require(cell != 'a' or max(longest[meta['world_key']].values()) <= C1.TARGET_MAX_A, 'A target of cell a is longer than the limit of the generation')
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
            units_of[str(w)], other_of[str(w)] = units, other
    require(len({t for u in units_of.values() for t in u}) == C1.PAIRS * len(INDICES), 'A unit template is used in two worlds')
    here = Path(__file__).resolve().parent
    manifest = dict(status='built', mode='test' if test else 'symbolic', build='second (amendment A of the materials)', materials_sha256=None if test else file_sha(C1.MATERIALS),
                    materials_frozen=C1.MATERIALS_SHA is not None, amendment_sha256=None if test else file_sha(ROOT / AMENDMENT),
                    master_seed=master, worlds=len(keys), world_keys=keys, cells=list(CELLS), indices=list(INDICES), created_utc=datetime.now(timezone.utc).isoformat(),
                    source=dict(repo='apple/GSM-Symbolic', file=S1.SOURCE_FILE, sha256=source_sha, license='CC BY-NC-ND 4.0',
                                distribution='the worlds hold texts of the source and are not distributed with the code or the data archives of the study'),
                    templates=dict(count=len(templates), usable_by_the_rule_of_the_first_build=first, usable=len(good), left_out=left, key_offset=KEY_OFFSET, unit_original_ids=units_of),
                    first_module=dict(sha256=T1.source_sha256(), other_templates=other_of), result_tokens='none: the solutions carry no annotation of the calculations',
                    longest_target_tokens=longest, families={f: families[f]['revision'] for f in families}, policies=list(TP.POLICIES), environment=environment,
                    script_sha256={name: file_sha(here / name) for name in ('prepare_llm_variants_symbolic_worlds_v02.py', 'prepare_llm_variants_symbolic_worlds_v01.py',
                                                                            'prepare_llm_variants_confirmatory_worlds_v01.py', 'prepare_llm_variants_worlds_v01.py',
                                                                            'llm_variants_templates_v01.py', 'llm_variants_answers_v01.py', 'build_llm_variants_token_pieces_v01.py',
                                                                            'prepare_llm_module_worlds_v01.py', 'tpami_policies_v01.py')}, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


def check_tables(out, pieces, keys):
    """{family: counts of check_worlds}: every fragment and every target of the built worlds from the tables."""
    checked = {f: TB.check_worlds(f, table, worlds=Path(out), keys=keys) for f, table in pieces.items()}
    require(all((v['fragments'], v['targets']) == (320 * len(keys), 64 * len(keys)) for v in checked.values()), 'Unexpected counts of the check of the tables')
    return checked


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / FOLDER))
    ap.add_argument('--test', action='store_true', help='another output folder outside the project data; no pin is written')
    args = ap.parse_args(argv)
    m = C1.materials(args.test)
    base = B1.design()
    amendment = json.loads((ROOT / AMENDMENT).read_text()) if (ROOT / AMENDMENT).is_file() else None
    require(args.test or (m is not None and amendment is not None and amendment['amends']['materials']['sha256'] == file_sha(C1.MATERIALS) and amendment['builder']['sha256'] == file_sha(__file__)
                          and (amendment['worlds']['folder'], amendment['worlds']['pin']) == (FOLDER, PIN) and m['symbolic']['source']['sha256'] == file_sha(S1.SOURCE / S1.SOURCE_FILE)),
            'The amendment record does not carry the frozen materials and this builder')
    out = Path(args.out).resolve()
    require(not args.test or (ROOT / 'data') not in (out, *out.parents), 'A test run does not write into the project data')
    require(args.test or out == (ROOT / FOLDER).resolve(), 'Another output folder is accepted only with --test')
    pin = ROOT / PIN
    require(args.test or not pin.exists(), 'The worlds are pinned already: ' + str(pin))
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in base['families'].items()}
    pieces, tables_sha = tables()
    manifest = build(out, tokenizers, PW.environment_of(base), base['families'], int(base['master_seed']), gives_back(pieces, tokenizers), test=args.test)
    checked = check_tables(out, pieces, manifest['world_keys'])
    if not args.test:
        with open(pin, 'x', encoding='utf-8') as f:
            f.write(json.dumps(dict(pin_id='llm_variants_symbolic_worlds_pin_v02', created_utc=manifest['created_utc'], materials_sha256=file_sha(C1.MATERIALS),
                                    amendment_sha256=file_sha(ROOT / AMENDMENT), worlds_folder=FOLDER, worlds_manifest_sha256=file_sha(out / 'manifest.json'), worlds=manifest['worlds'],
                                    source_sha256=manifest['source']['sha256'], builder_sha256=file_sha(__file__), token_pieces_manifest_sha256=tables_sha,
                                    token_pieces_check=checked), indent=1) + '\n')
    print(json.dumps(dict(worlds=manifest['worlds'], world_keys=manifest['world_keys'], usable=manifest['templates']['usable'],
                          left_out={k: len(v) for k, v in manifest['templates']['left_out'].items()}, longest_target_tokens=manifest['longest_target_tokens'], token_pieces_check=checked)))


if __name__ == '__main__':
    main()
