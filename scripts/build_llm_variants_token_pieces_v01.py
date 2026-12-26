"""Token-piece tables of the three families for the pilot with training of the language-model variants study (E9). Run
locally before the pilot is frozen; loads the pinned tokenizers from local files and no model.

A table gives, for every token id below the vocabulary size of the model configuration, the text that the token adds to a
text: piece(i) = decode([anchor, i]) without decode([anchor]), where anchor is the id of the token 'a' (so that a token
that starts a word keeps its leading space). Special tokens and ids that the tokenizer does not hold get an empty piece.
The session uses the table for the stop rule of the generation and loads no tokenizer; the analysis uses it for the text
of the generations and for the character spans of the target tokens (scripts/llm_variants_answers_v01.py).

Checks, all required:
  tokenizer files   the SHA-256 of the local tokenizer files equal those recorded in the manifest of the pinned worlds
  configurations    config.json and generation_config.json of every family (--configs DIR, files <family>__config.json and
                    <family>__generation_config.json) have the SHA-256 of the design of the module; the vocabulary size and the
                    end-of-sequence id are read from them; the end-of-sequence id is the one of the tokenizer
  worlds            for the six worlds of the pilot and every family: the pieces of the token ids of every fragment (64
                    units, 64 reserve, 192 background) give the text of the fragment, and the pieces of the target tokens
                    of every unit give its target text exactly. A tokenizer that keeps the space before a word inside the
                    token (EuroLLM) drops that space at the start of a sequence; for such a family the pieces of a whole
                    fragment give one space and then the fragment, in every fragment (recorded as sequence_start_space)
Usage (project root): python3 scripts/build_llm_variants_token_pieces_v01.py --configs DIR [--out DIR]
The output folder (default data/llm_variants_v01/pilot/token_pieces) must not exist.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import llm_variants_answers_v01 as A
import prepare_llm_module_worlds_v01 as PW

FORMAL_DESIGN = ROOT / 'protocol/llm_module_formal_design_v01.json'
WORLDS = ROOT / 'data/llm_variants_v01/precheck/worlds'
PIN = ROOT / 'protocol/llm_variants_precheck_worlds_pin_v01.json'
OUT = ROOT / 'data/llm_variants_v01/pilot/token_pieces'
WORLD_KEYS = ('a_01', 'a_02', 'a_03', 'b_01', 'b_02', 'b_03')
KINDS = dict(unit='units', reserve='reserve', background='background')
require = A.require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table_of(tok, size):
    """(pieces, anchor id, special ids) of a tokenizer for the ids 0 .. size - 1."""
    anchor = tok.convert_tokens_to_ids('a')
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    head = decode([anchor])
    require(isinstance(anchor, int) and head == 'a', 'The token a does not decode to the letter a')
    special = set(int(i) for i in tok.all_special_ids) | {int(i) for i, t in tok.added_tokens_decoder.items() if t.special}
    held = [i for i in range(min(size, len(tok))) if i not in special]
    texts = tok.backend_tokenizer.decode_batch([[anchor, i] for i in held], skip_special_tokens=False)        # the decoder of tok.decode, in one call
    require(all(texts[k] == decode([anchor, held[k]]) for k in range(0, len(held), 97)), 'The batch decoder differs from decode')
    require(all(t.startswith(head) for t in texts), 'A token changes the text before it')
    pieces = [''] * size
    for i, text in zip(held, texts):
        pieces[i] = text[len(head):]
    return pieces, anchor, sorted(special)


def check_worlds(family, pieces, worlds=WORLDS, keys=WORLD_KEYS):
    """Every fragment and every target of the worlds from the table; returns the counts and the text that the pieces of a
    whole fragment put before it ('' or one space, the same in every fragment)."""
    fragments = targets = 0
    starts = set()
    for key in keys:
        meta, texts = json.loads((worlds / key / 'world_metadata.json').read_text()), json.loads((worlds / key / 'texts.json').read_text())
        with np.load(worlds / key / 'arrays.npz', allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        for kind, name in KINDS.items():
            flat, off = arrays[f'{family}__{kind}_ids'], arrays[f'{family}__{kind}_offsets']
            for i, text in enumerate(texts[name]):
                joined = A.text_of(pieces, flat[off[i]:off[i + 1]])
                require(joined in (text, ' ' + text), f'The pieces do not give the fragment: {family} {key} {kind} {i}')
                starts.add(joined[:len(joined) - len(text)])
                fragments += 1
        flat, off, start = arrays[f'{family}__unit_ids'], arrays[f'{family}__unit_offsets'], arrays[f'{family}__unit_target_start']
        for i, u in enumerate(meta['units']):
            ids, b = flat[off[i]:off[i + 1]], u['bounds'][0]
            require(A.text_of(pieces, ids[:start[i]]) in (texts['units'][i][:b], ' ' + texts['units'][i][:b]) and A.text_of(pieces, ids[start[i]:]) == texts['units'][i][b:],
                    f'The pieces do not split the unit at its target: {family} {key} {i}')
            A.token_classes(meta['cell'], texts['units'][i][b:], [pieces[int(t)] for t in ids[start[i]:]])
            targets += 1
    require(len(starts) == 1, 'The start of a sequence is not treated in one way: ' + family)
    return dict(fragments=fragments, targets=targets, sequence_start_space=starts == {' '})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'The output folder exists: ' + str(a.out))
    d = json.loads(FORMAL_DESIGN.read_text())
    man, pin = json.loads((WORLDS / 'manifest.json').read_text()), json.loads(PIN.read_text())
    require(sha((WORLDS / 'manifest.json').read_bytes()) == pin['worlds_manifest_sha256'], 'The worlds manifest is not the pinned one')
    for key in WORLD_KEYS:
        for name in ('world_metadata.json', 'arrays.npz', 'texts.json'):
            require(sha((WORLDS / key / name).read_bytes()) == man['files'][f'{key}/{name}'], f'{key}/{name} differs from the worlds manifest')
    env = PW.environment_of(d)
    require(env['tokenizer_files'] == man['environment']['tokenizer_files'], 'The local tokenizer files are not those of the worlds')
    from transformers import AutoTokenizer
    families, tables = {}, {}
    for family, spec in d['families'].items():
        configs = {}
        for name in ('config.json', 'generation_config.json'):
            raw = (a.configs / f'{family}__{name}').read_bytes()
            size, digest = spec['files'][name]
            require(len(raw) == size and sha(raw) == digest, f'{name} of {family} differs from the pin of the design of the module')
            configs[name] = json.loads(raw)
        size, eos = configs['config.json']['vocab_size'], configs['config.json']['eos_token_id']
        tok = AutoTokenizer.from_pretrained(spec['repo'], revision=spec['revision'], local_files_only=True)
        require(isinstance(eos, int) and configs['generation_config.json']['eos_token_id'] == eos == tok.eos_token_id and len(tok) <= size,
                'End-of-sequence id or vocabulary size of ' + family)
        pieces, anchor, special = table_of(tok, size)
        require(eos in special and pieces[eos] == '', 'The end-of-sequence token is not a special token: ' + family)
        counts = check_worlds(family, pieces)
        tables[family] = (json.dumps(pieces, ensure_ascii=True, separators=(',', ':')) + '\n').encode()
        require(A.text_of(json.loads(tables[family]), range(size)) == ''.join(pieces), 'The table does not survive its file format: ' + family)
        families[family] = dict(file=f'{family}.json', sha256=sha(tables[family]), bytes=len(tables[family]), entries=size, tokenizer_length=len(tok), anchor_id=anchor,
                                special_ids=len(special), empty_pieces=sum(1 for p in pieces if p == ''), eos_token_ids=[eos], tokenizer_class=type(tok).__name__,
                                repo=spec['repo'], revision=spec['revision'], config_sha256=spec['files']['config.json'][1],
                                generation_config_sha256=spec['files']['generation_config.json'][1], checked=counts)
    manifest = dict(manifest_id='llm_variants_pilot_token_pieces_v01', created_utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha(Path(__file__).read_bytes()),
                    answers_module_sha256=sha(Path(A.__file__).read_bytes()), worlds_manifest_sha256=pin['worlds_manifest_sha256'], world_keys=list(WORLD_KEYS),
                    environment=env, families=families,
                    rule="piece(i) = decode([anchor, i]) without decode([anchor]); anchor = the id of the token 'a'; empty for special tokens and for ids the tokenizer does not hold")
    a.out.mkdir(parents=True)
    for family, blob in tables.items():
        (a.out / f'{family}.json').write_bytes(blob)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps({f: {k: v[k] for k in ('entries', 'tokenizer_length', 'anchor_id', 'special_ids', 'empty_pieces', 'eos_token_ids', 'bytes', 'checked')} | dict(sha256=v['sha256'][:16])
                      for f, v in families.items()}, indent=1))


if __name__ == '__main__':
    main()
