"""Worlds of the descriptive repeat on GSM-Symbolic of the confirmatory experiment of the language-model variants study (E9).
Draft; frozen with the materials of that experiment (protocol/llm_variants_confirmatory_materials_v01.json).

Two cells with two worlds each, world keys a_21, a_22, b_21, b_22 (world index w = 20, 21), built as the worlds of the
confirmatory experiment (scripts/prepare_llm_variants_confirmatory_worlds_v01.py) with templates of the main set of
GSM-Symbolic as units: build_world of scripts/prepare_llm_variants_worlds_v01.py unchanged, with the master seed and the
families of the frozen design of the calculation without training.

  cell  sibling pair (member 0, member 1)                 fragment
  a     instances 0 and 1 of a GSM-Symbolic template      Question: <question>\\nAnswer: <answer field: the solution and #### answer>
  b     as a                                              Question: <question>\\nAnswer: <the integer after ####>
Question and answer field are taken as they are in the file, without leading and trailing white space.

Rules:
  usable      a template (the rows with one original_id) is usable when the integers after #### of its instances 0 and 1
              differ, the target of cell a of instances 0 and 1 has at most TARGET_MAX_A tokens under every tokenizer, and
              the fragments of cell a of its instances 0 to 5 have at most MAX_CHARS characters and MAX_TOKENS tokens under
              every tokenizer.
  units       the usable templates in ascending order of original_id, permuted with [master, 42]; world w takes the
              positions 32(w - 20) .. 32(w - 20) + 31. The key of a unit template is KEY_OFFSET + original_id, so that it
              cannot be the number of a template of the first module.
  other       as in the confirmatory worlds: the 100 templates of scripts/llm_variants_templates_v01.py permuted with
              [master, 41, w], the first 64 in ascending order; reserve from instance 5, background from instances 2 to 4,
              wording 1.
The solutions of GSM-Symbolic carry no <<expression=value>> annotation, so the class of result tokens of the answers module
is empty on these worlds; every target must end with one #### and an integer.

The data are under CC BY-NC-ND 4.0: the worlds hold their texts and are not distributed with the code or the data archives
of the study.
Usage: HF_HOME=... python3 scripts/prepare_llm_variants_symbolic_worlds_v01.py [--out DIR --test]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, re, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_variants_answers_v01 as A
import llm_variants_templates_v01 as T1
import prepare_llm_variants_confirmatory_worlds_v01 as C1     # materials, STREAM_OTHER, OTHER, PAIRS, TARGET_MAX_A
import prepare_llm_variants_worlds_v01 as B1                  # fragment, template_item, build_world, limits (unchanged)
import prepare_llm_module_worlds_v01 as PW
import tpami_policies_v01 as TP

ROOT = C1.ROOT
SOURCE = ROOT / 'data/llm_variants_v01/gsm_symbolic'
SOURCE_FILE, RECORD = 'main/test.jsonl', 'acquisition_record_v01.json'
FOLDER = 'data/llm_variants_v01/confirmatory/symbolic_worlds'
PIN = 'protocol/llm_variants_symbolic_worlds_pin_v01.json'
CELLS, INDICES, STREAM_UNITS, KEY_OFFSET, INSTANCES = ('a', 'b'), (20, 21), 42, 10000, 6
ANSWER = re.compile(r'####[ \t]*(-?[0-9]+)\s*$')
require, rng, file_sha = PW.require, PW.rng, PW.file_sha


def load():
    """{original_id: [the rows of instances 0 .. INSTANCES-1 as dict(question, solution, answer)]} and the SHA-256 of the
    file, which must be the one of the acquisition record."""
    path = SOURCE / SOURCE_FILE
    sha = file_sha(path)
    require(json.loads((SOURCE / RECORD).read_text())['files'][SOURCE_FILE]['sha256'] == sha, 'The file is not the acquired one')
    by = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            by.setdefault(int(r['original_id']), {})[int(r['instance'])] = r
    out = {}
    for t, rows in by.items():
        require(all(k in rows for k in range(INSTANCES)), 'A template has fewer instances than expected')
        items = []
        for k in range(INSTANCES):
            q, s = rows[k]['question'].strip(), rows[k]['answer'].strip()
            m = ANSWER.search(s)
            require(m is not None and s.count('####') == 1 and '<<' not in s, 'Unexpected answer field')
            items.append(dict(question=q, solution=s, answer=int(m.group(1))))
        out[t] = items
    return out, sha


def usable(templates, tokenizers):
    """(the usable templates in ascending order, {reason: the templates left out for it})."""
    good, left = [], {}
    for t in sorted(templates):
        items, why = templates[t], []
        frags = [B1.fragment(x['question'], x['solution'])[0] for x in items]
        if items[0]['answer'] == items[1]['answer']:
            why.append('same answer in instances 0 and 1')
        if max(len(tok(' ' + x['solution'], add_special_tokens=False)['input_ids']) for tok in tokenizers.values() for x in items[:2]) > C1.TARGET_MAX_A:
            why.append('target of cell a over the limit of the generation')
        if any(len(f) > B1.MAX_CHARS for f in frags) or any(len(tok(f, add_special_tokens=True)['input_ids']) > B1.MAX_TOKENS for tok in tokenizers.values() for f in frags):
            why.append('fragment over the limits of the module')
        for w in why:
            left.setdefault(w, []).append(t)
        if not why:
            good.append(t)
    return good, left


def unit_item(cell, t, k, item):
    text, b1 = B1.fragment(item['question'], item['solution'] if cell == 'a' else str(item['answer']))
    return dict(text=text, b1=b1, question=item['question'], template=KEY_OFFSET + t, instance=k, wording=1, answer=item['answer'])


def build(out, tokenizers, environment, families, master, test=False):
    out = Path(out)
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    templates, source_sha = load()
    good, left = usable(templates, tokenizers)
    require(len(good) >= C1.PAIRS * len(INDICES), 'Too few usable templates for the worlds')
    perm = [good[int(i)] for i in rng(master, STREAM_UNITS).permutation(len(good))]
    old = sorted(T1.BY_NUMBER)
    out.mkdir(parents=True, exist_ok=True)
    files, keys, longest, units_of, other_of = {}, [], {}, {}, {}
    for cell in CELLS:
        for j, w in enumerate(INDICES):
            units = perm[C1.PAIRS * j:C1.PAIRS * j + C1.PAIRS]
            other = sorted(old[int(i)] for i in rng(master, C1.STREAM_OTHER, w).permutation(len(old))[:C1.OTHER])
            pairs = [dict(key=KEY_OFFSET + t, members=[unit_item(cell, t, 0, templates[t][0]), unit_item(cell, t, 1, templates[t][1])]) for t in units]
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
    manifest = dict(status='built', mode='test' if test else 'symbolic', materials_sha256=None if test else file_sha(C1.MATERIALS), materials_frozen=C1.MATERIALS_SHA is not None,
                    master_seed=master, worlds=len(keys), world_keys=keys, cells=list(CELLS), indices=list(INDICES), created_utc=datetime.now(timezone.utc).isoformat(),
                    source=dict(repo='apple/GSM-Symbolic', file=SOURCE_FILE, sha256=source_sha, license='CC BY-NC-ND 4.0',
                                distribution='the worlds hold texts of the source and are not distributed with the code or the data archives of the study'),
                    templates=dict(count=len(templates), usable=len(good), left_out=left, key_offset=KEY_OFFSET, unit_original_ids=units_of),
                    first_module=dict(sha256=T1.source_sha256(), other_templates=other_of), result_tokens='none: the solutions carry no annotation of the calculations',
                    longest_target_tokens=longest, families={f: families[f]['revision'] for f in families}, policies=list(TP.POLICIES), environment=environment,
                    script_sha256={name: file_sha(here / name) for name in ('prepare_llm_variants_symbolic_worlds_v01.py', 'prepare_llm_variants_confirmatory_worlds_v01.py',
                                                                            'prepare_llm_variants_worlds_v01.py', 'llm_variants_templates_v01.py', 'llm_variants_answers_v01.py',
                                                                            'prepare_llm_module_worlds_v01.py', 'tpami_policies_v01.py')}, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / FOLDER))
    ap.add_argument('--test', action='store_true', help='accept materials that are not frozen; refuses the project data folder')
    args = ap.parse_args(argv)
    m = C1.materials(args.test)
    base = B1.design()
    s = None if m is None else m['symbolic']
    require(s is None or ((s['folder'], s['pin'], tuple(s['indices']), s['stream_units'], s['key_offset'], s['instances']) == (FOLDER, PIN, INDICES, STREAM_UNITS, KEY_OFFSET, INSTANCES)
                          and s['source']['sha256'] == file_sha(SOURCE / SOURCE_FILE)), 'The constants of this script or the source file differ from the materials file')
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
            f.write(json.dumps(dict(pin_id='llm_variants_symbolic_worlds_pin_v01', created_utc=manifest['created_utc'], materials_sha256=file_sha(C1.MATERIALS),
                                    worlds_folder=FOLDER, worlds_manifest_sha256=file_sha(out / 'manifest.json'), worlds=manifest['worlds'],
                                    source_sha256=manifest['source']['sha256'], builder_sha256=file_sha(__file__)), indent=1) + '\n')
    print(json.dumps(dict(worlds=manifest['worlds'], world_keys=manifest['world_keys'], usable=manifest['templates']['usable'],
                          left_out={k: len(v) for k, v in manifest['templates']['left_out'].items()}, longest_target_tokens=manifest['longest_target_tokens'])))


if __name__ == '__main__':
    main()
