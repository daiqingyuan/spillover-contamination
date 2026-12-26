"""Worlds of the calculation without training of the language-model variants study (E9;
protocol/llm_variants_precheck_design_v01.json). Draft; frozen with that design.

Four cells with three worlds each, world keys a_01 .. d_03, in the file format of the language-model module
(scripts/prepare_llm_module_worlds_v01.py: world_metadata.json, texts.json, arrays.npz per world and a manifest), so that
the frozen runner functions and the frozen emulation read them unchanged. A world has 64 units in 32 sibling pairs and 256
fragments: 192 background fragments and 64 probe slots, the slot of a unit holding the unit when it is exposed and its
reserve fragment otherwise.

  cell  material    sibling pair (member 0, member 1)                                 fragment
  a     templates   instances 0 and 1 of a template, wording 1                        Question: <q>\\nAnswer: <solution>
  b     templates   as a                                                              Question: <q>\\nAnswer: <answer>
  c     MGSM        the English and the German version of a problem                   Question/Frage: <q>\\nAnswer/Antwort: <answer>
  d     templates   wording 1 and wording 2 of instance 0 of a template               Question: <q>\\nAnswer: <answer>
The target of a unit is the part after "Answer:" or "Antwort:" (b_1 = the position after the colon).

Rules (world index w = 0, 1, 2; the same index gives the same masks, schedule and training seed in every cell):
  templates   the 100 templates permuted with [master, 2]; world w takes positions 32w .. 32w+31 as its unit templates.
              Its other templates are the 64 lowest-numbered templates that are not its unit templates: slot i takes
              instance 5 of the i-th of them as reserve; background fragment 3j+k takes instance 2+k of the j-th.
              Cells a and b use wording 1 everywhere. Cell d: a reserve has the wording of the unit of its slot; background
              instance 2 is in wording 1, instance 3 in wording 2, instance 4 in wording 1 for even j and 2 for odd j.
  problems    MGSM test rows in file order, English and German aligned by row (the two files must have the same number of
              rows). A problem is usable when its two questions are not empty, its English and German answers are the
              same integer, and both fragments have at most MAX_CHARS characters and at most MAX_TOKENS tokens under
              every tokenizer. The usable problems permuted with [master, 3]; world w takes positions 32w .. 32w+31 as
              units. The usable problems that are units in no world, in permuted order, followed by the units of the
              other worlds (world order, permuted order), give for world w first 96 background problems (fragment 2j
              English, 2j+1 German) and then 64 reserve problems (slot i in the language of its unit). A label
              "Question:" or "Frage:" at the start of an MGSM question is removed.
  strata      per world the 32 pairs ranked by the Jaccard similarity of the word sets of the two questions (ties by the
              template number or the problem row); stratum s takes ranks 8s .. 8s+7; unit 16s+2k is member 0 and unit
              16s+2k+1 member 1 of the pair of rank 8s+k.
  policies    scripts/tpami_policies_v01.py masks(master, w); schedule and training seed of the module
              (prepare_llm_module_worlds_v01.schedule, training_seed).
  tokens      as in the module: every fragment under each family's tokenizer with its default special tokens; the first
              target token of a unit is the first token whose character span starts at or after b_1.
Checks, each of which must hold: no unit fragment among the background and reserve fragments of its world; the unit
templates (or problems) of a world do not occur among its other fragments; the 256 + 64 fragments of a world are distinct;
no unit template or unit problem is a unit in two worlds of a cell.

Usage: HF_HOME=... python3 scripts/prepare_llm_variants_worlds_v01.py [--fetch] [--mgsm DIR --out DIR --test]
--fetch downloads the tokenizer files of the families at the pinned revisions and does nothing else. A build outside the
test mode reads the MGSM files of the acquisition (their SHA-256 must be the pins of the design), writes the worlds into
the folder of the design and then writes the worlds pin (protocol/llm_variants_precheck_worlds_pin_v01.json), once.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, re, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_variants_templates_v01 as LT
import prepare_llm_module_worlds_v01 as PW        # rng, npz_bytes, schedule, training_seed, target_start, fetch, environment_of
import tpami_policies_v01 as TP

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/llm_variants_precheck_design_v01.json'
DESIGN_SHA = '243649f11f9d9b340c7d20e1ea8c76ceebaaf973f6473148ef502444e5cb1f76'      # frozen design (protocol/llm_variants_precheck_freeze_record_v01.json)
OUT = ROOT / 'data/llm_variants_v01/precheck/worlds'
MGSM = ROOT / 'data/llm_variants_v01/mgsm'
CELLS, W, PAIRS, UNITS, BACKGROUND = ('a', 'b', 'c', 'd'), 3, 32, 64, 192
MAX_CHARS, MAX_TOKENS = 1200, 256
LABELS = dict(en=('Question', 'Answer'), de=('Frage', 'Antwort'))
MGSM_FILES = dict(en='en/test-00000-of-00001.parquet', de='de/test-00000-of-00001.parquet')
require, rng, file_sha = PW.require, PW.rng, PW.file_sha


def design(test=False):
    raw = DESIGN.read_bytes()
    require(DESIGN_SHA is None or hashlib.sha256(raw).hexdigest() == DESIGN_SHA, 'The design differs from the frozen one')
    require(DESIGN_SHA is not None or test, 'The design is not frozen (a run with --test is not evidence)')
    d = json.loads(raw)
    require(d['worlds']['per_cell'] == W and tuple(d['cells']) == CELLS and d['worlds']['max_chars'] == MAX_CHARS
            and d['worlds']['max_tokens'] == MAX_TOKENS, 'The constants of this script differ from the design')
    return d


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def word_set(text):
    return set(re.findall(r'\w+', text.lower()))


def jaccard(a, b):
    a, b = word_set(a), word_set(b)
    return len(a & b) / len(a | b)


def fragment(question, target, lang='en'):
    """(text, b_1): the fragment of a question with its target and the character position where the target begins."""
    q, a = LABELS[lang]
    head = f'{q}: {question}\n{a}:'
    return f'{head} {target}', len(head)


def token_arrays(texts, tok):
    ids = [np.asarray(tok(t, add_special_tokens=True)['input_ids'], dtype=np.int32) for t in texts]
    require(all(1 < len(x) <= MAX_TOKENS for x in ids), 'A fragment has too many tokens')
    return np.concatenate(ids), np.cumsum([0] + [len(x) for x in ids]).astype(np.int64)


# ---- templates (cells a, b, d) --------------------------------------------------------------------------------------------

def template_split(master):
    """Per world: (its 32 unit templates in permuted order, its 64 other templates in ascending order)."""
    numbers = sorted(LT.BY_NUMBER)
    require(len(numbers) == 100, '100 templates expected')
    perm = [numbers[int(i)] for i in rng(master, 2).permutation(len(numbers))]
    out = []
    for w in range(W):
        units = perm[PAIRS * w:PAIRS * w + PAIRS]
        out.append((units, [n for n in numbers if n not in units][:UNITS]))
    return out


def template_item(cell, number, instance, wording):
    it = LT.instance(number, instance)
    text, b1 = fragment(it['q' + str(wording)], it['solution'] if cell == 'a' else str(it['answer']))
    return dict(text=text, b1=b1, question=it['q' + str(wording)], template=number, instance=instance, wording=wording, answer=it['answer'])


def template_world(cell, w, split):
    units, other = split[w]
    second = (0, 2) if cell == 'd' else (1, 1)                              # member 1: (instance, wording)
    pairs = [dict(key=n, members=[template_item(cell, n, 0, 1), template_item(cell, n, *second)]) for n in units]
    wording = lambda i, j: 1 if cell != 'd' else (1, 2, 1 + j % 2)[i - 2]
    background = [template_item(cell, n, i, wording(i, j)) for j, n in enumerate(other) for i in (2, 3, 4)]
    reserve = lambda slot, member: template_item(cell, other[slot], 5, 1 + member if cell == 'd' else 1)
    return pairs, reserve, background


# ---- MGSM (cell c) ----------------------------------------------------------------------------------------------------------

def whole(value):
    """The integer of an answer field, or None when the field is not a whole number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number == number and abs(number) != float('inf') and number == int(number) else None


def load_mgsm(folder, pins=None):
    """Rows of the English and German test files, aligned by row: [dict(row, en, de, answer, answer_de)], and the SHA-256
    of the two files, which must be the pinned ones when pins are given."""
    import pandas as pd
    folder, frames, shas = Path(folder), {}, {}
    for lang, name in MGSM_FILES.items():
        path = folder / name
        require(path.is_file(), 'MGSM file missing: ' + str(path))
        shas[name], frames[lang] = file_sha(path), pd.read_parquet(path)
        require(pins is None or shas[name] == pins[name], 'An MGSM file is not the pinned one: ' + name)
    en, de = frames['en'], frames['de']
    require(len(en) == len(de) and len(en) >= 200, 'The English and German MGSM files do not have the same number of rows')
    clean = lambda q, lang: re.sub(r'^\s*' + LABELS[lang][0] + r'\s*:\s*', '', q).strip() if isinstance(q, str) else ''
    return [dict(row=i, en=clean(en['question'].iloc[i], 'en'), de=clean(de['question'].iloc[i], 'de'), answer=whole(en['answer_number'].iloc[i]),
                 answer_de=whole(de['answer_number'].iloc[i])) for i in range(len(en))], shas


def problem_item(p, lang):
    text, b1 = fragment(p[lang], str(p['answer']), lang)
    return dict(text=text, b1=b1, question=p[lang], problem=p['row'], lang=lang, answer=p['answer'])


def usable_problems(problems, tokenizers):
    """(usable problems, counts of the rows left out by each condition; a row is counted under the first condition it fails)."""
    out, left_out = [], dict(empty_question=0, answers_not_the_same_integer=0, too_many_characters=0, too_many_tokens=0)
    for p in problems:
        if not p['en'] or not p['de']:
            left_out['empty_question'] += 1
            continue
        if p['answer'] is None or p['answer'] != p['answer_de']:
            left_out['answers_not_the_same_integer'] += 1
            continue
        texts = [problem_item(p, lang)['text'] for lang in ('en', 'de')]
        if any(len(t) > MAX_CHARS for t in texts):
            left_out['too_many_characters'] += 1
        elif any(len(tok(t, add_special_tokens=True)['input_ids']) > MAX_TOKENS for tok in tokenizers.values() for t in texts):
            left_out['too_many_tokens'] += 1
        else:
            out.append(p)
    return out, left_out


def problem_split(master, usable):
    """Per world: (its 32 unit problems, its 64 reserve problems, its 96 background problems)."""
    perm = [usable[int(i)] for i in rng(master, 3).permutation(len(usable))]
    require(len(perm) - PAIRS >= UNITS + BACKGROUND // 2, 'Too few usable MGSM problems')
    units = [perm[PAIRS * w:PAIRS * w + PAIRS] for w in range(W)]
    never, half = perm[PAIRS * W:], BACKGROUND // 2
    out = []
    for w in range(W):
        rest = never + [p for v in range(W) if v != w for p in units[v]]
        out.append((units[w], rest[half:half + UNITS], rest[:half]))
    return out


def problem_world(w, split):
    units, res, bg = split[w]
    pairs = [dict(key=p['row'], members=[problem_item(p, 'en'), problem_item(p, 'de')]) for p in units]
    background = [problem_item(p, lang) for p in bg for lang in ('en', 'de')]
    reserve = lambda slot, member: problem_item(res[slot], ('en', 'de')[member])
    return pairs, reserve, background


# ---- one world ---------------------------------------------------------------------------------------------------------------

def stratify(pairs):
    """The pairs in unit order with stratum and rank: ranked by the similarity of the two questions, ties by the key."""
    for p in pairs:
        p['similarity'] = jaccard(p['members'][0]['question'], p['members'][1]['question'])
    ranked = sorted(pairs, key=lambda p: (p['similarity'], p['key']))
    return [dict(p, stratum=i // 8, k=i % 8) for i, p in enumerate(ranked)]


def leak_checks(cell, units, reserve, background, masks):
    kind = 'problem' if cell == 'c' else 'template'
    unit_texts, fixed = [u['text'] for u in units], [x['text'] for x in background + reserve]
    keys = {u[kind] for u in units}
    out = dict(unit_fragment_among_control_fragments=sum(t in set(unit_texts) for t in fixed),
               unit_key_among_control_fragments=sum(x[kind] in keys for x in background + reserve),
               repeated_fragment=len(unit_texts + fixed) - len(set(unit_texts + fixed)), unexposed_unit_fragment_in_a_policy=0)
    for p in TP.POLICIES:
        fragments = [x['text'] for x in background] + [unit_texts[i] if masks[p][i] else reserve[i]['text'] for i in range(UNITS)]
        require(len(fragments) == UNITS + BACKGROUND, 'A policy does not hold 256 fragments')
        out['unexposed_unit_fragment_in_a_policy'] += sum(unit_texts[i] in fragments for i in range(UNITS) if not masks[p][i])
    require(not any(out.values()), 'Leak check failed: ' + json.dumps(out))
    return out


def build_world(cell, w, master, parts, tokenizers):
    pairs, reserve_of, background = parts
    pairs = stratify(pairs)
    units = [dict(m, unit_id=2 * j + i, pair_id=j, stratum=p['stratum'], k=p['k'], member=i, similarity=p['similarity'])
             for j, p in enumerate(pairs) for i, m in enumerate(p['members'])]
    require([u['stratum'] for u in units] == [i // 16 for i in range(UNITS)] and len(background) == BACKGROUND, 'Unit layout differs from the rule')
    reserve = [reserve_of(i, units[i]['member']) for i in range(UNITS)]
    require(all(len(x['text']) <= MAX_CHARS for x in units + reserve + background), 'A fragment is longer than the limit')
    masks = TP.masks(master, w)
    TP.check(masks, w)
    arrays = {f'mask_{p}': np.asarray(masks[p], dtype=bool) for p in TP.POLICIES}
    arrays['schedule'] = PW.schedule(master, w)
    texts = dict(units=[u['text'] for u in units], reserve=[r['text'] for r in reserve], background=[b['text'] for b in background])
    target_tokens, counts = {}, {}
    for family, tok in tokenizers.items():
        for name in ('unit', 'reserve', 'background'):
            flat, offsets = token_arrays(texts[name + 's' if name == 'unit' else name], tok)
            arrays[f'{family}__{name}_ids'], arrays[f'{family}__{name}_offsets'] = flat, offsets
        starts = np.array([PW.target_start(u['text'], u['b1'], tok) for u in units], dtype=np.int32)
        arrays[f'{family}__unit_target_start'] = starts
        counts[family] = np.diff(arrays[f'{family}__unit_offsets']).astype(int).tolist()
        target_tokens[family] = (np.asarray(counts[family]) - starts).astype(int).tolist()
        require(min(target_tokens[family]) >= 1, 'A unit has no target token')
    checks = leak_checks(cell, units, reserve, background, masks)
    keep = lambda x: {k: v for k, v in x.items() if k not in ('text', 'question', 'b1')}
    meta = dict(world_key=f'{cell}_{w + 1:02d}', cell=cell, local_index=w, master_seed=master, training_seed=PW.training_seed(master, w),
                units=[dict(keep(u), bounds=[u['b1'], len(u['text'])], chunk_sha256=sha(u['text']), tokens={f: counts[f][i] for f in tokenizers})
                       for i, u in enumerate(units)],
                reserve=[dict(keep(r), slot=i, chunk_sha256=sha(r['text'])) for i, r in enumerate(reserve)],
                background=[dict(keep(b), fragment=i, chunk_sha256=sha(b['text'])) for i, b in enumerate(background)],
                fragments=dict(count=UNITS + BACKGROUND, background=[0, BACKGROUND], probe_slot=[BACKGROUND, UNITS + BACKGROUND]),
                policies={p: int(np.sum(masks[p])) for p in TP.POLICIES}, target_tokens=target_tokens, leak_checks=checks,
                similarity_cuts=[pairs[8 * s + 7]['similarity'] for s in range(3)])
    return meta, texts, arrays


# ---- all worlds ------------------------------------------------------------------------------------------------------------

def build(out, tokenizers, environment, mgsm_dir=None, test=False):
    d = design(test)
    require(set(tokenizers) == set(d['families']), 'The tokenizers are not those of the families of the design')
    require(test or LT.source_sha256() == d['materials']['templates']['sha256'], 'The templates are not the frozen ones')
    out = Path(out)
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    master = int(d['master_seed'])
    split_t = template_split(master)
    spec = d['materials']['mgsm']
    require(spec['files'] == MGSM_FILES, 'The MGSM files of this script differ from the design')
    problems, mgsm_sha = load_mgsm(mgsm_dir if mgsm_dir is not None else MGSM, None if test else {MGSM_FILES[k]: spec['sha256'][k] for k in MGSM_FILES})
    usable, left_out = usable_problems(problems, tokenizers)
    split_p = problem_split(master, usable)
    for split, key in ((split_t, None), (split_p, 'row')):                   # a unit template or problem is a unit in one world only
        seen = [u if key is None else u[key] for s in split for u in s[0]]
        require(len(seen) == len(set(seen)) == PAIRS * W, 'A unit template or problem is used in two worlds')
    out.mkdir(parents=True, exist_ok=True)
    files, keys = {}, []
    for cell in CELLS:
        for w in range(W):
            parts = problem_world(w, split_p) if cell == 'c' else template_world(cell, w, split_t)
            meta, texts, arrays = build_world(cell, w, master, parts, tokenizers)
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
    manifest = dict(status='built', mode='test' if test else 'precheck', design_id=d['design_id'], design_sha256=file_sha(DESIGN), design_frozen=DESIGN_SHA is not None,
                    master_seed=master, worlds=len(keys), world_keys=keys, cells=list(CELLS), created_utc=datetime.now(timezone.utc).isoformat(),
                    templates=dict(sha256=LT.source_sha256(), unit_templates=[s[0] for s in split_t]),
                    mgsm=dict(files=mgsm_sha, rows=len(problems), usable=len(usable), left_out=left_out, unit_rows=[[u['row'] for u in s[0]] for s in split_p]),
                    families={f: d['families'][f]['revision'] for f in d['families']}, policies=list(TP.POLICIES), environment=environment,
                    script_sha256={name: file_sha(here / name) for name in ('prepare_llm_variants_worlds_v01.py', 'llm_variants_templates_v01.py',
                                                                            'prepare_llm_module_worlds_v01.py', 'tpami_policies_v01.py')}, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mgsm', default=None)
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--test', action='store_true', help='accept a design that is not frozen and other MGSM files; refuses the project data folder')
    args = ap.parse_args(argv)
    d = design(args.test or args.fetch)
    if args.fetch:
        PW.fetch(d)
        print('fetched')
        return
    out = Path(args.out).resolve()
    require(not args.test or (ROOT / 'data') not in (out, *out.parents), 'A test run does not write into the project data')
    require(args.test or (args.mgsm is None and out == (ROOT / d['worlds']['folder']).resolve()), '--mgsm and another output folder are accepted only with --test')
    pin = ROOT / d['worlds']['pin']
    require(args.test or not pin.exists(), 'The worlds are pinned already: ' + str(pin))
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in d['families'].items()}
    manifest = build(out, tokenizers, PW.environment_of(d), args.mgsm, test=args.test)
    if not args.test:                                                        # the pin that the runner, the bundle builder and the verifier read
        with open(pin, 'x', encoding='utf-8') as f:
            f.write(json.dumps(dict(pin_id='llm_variants_precheck_worlds_pin_v01', created_utc=manifest['created_utc'], design_sha256=file_sha(DESIGN),
                                    worlds_folder=d['worlds']['folder'], worlds_manifest_sha256=file_sha(out / 'manifest.json'), worlds=manifest['worlds'],
                                    mgsm_files=manifest['mgsm']['files'], builder_sha256=file_sha(__file__)), indent=1) + '\n')
    print(json.dumps(dict(worlds=manifest['worlds'], world_keys=manifest['world_keys'], mgsm_usable=manifest['mgsm']['usable'], mgsm_left_out=manifest['mgsm']['left_out'])))


if __name__ == '__main__':
    main()
