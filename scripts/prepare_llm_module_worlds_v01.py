"""Worlds of the pilot of the language-model module (protocol/llm_module_pilot_worlds_design_v01.json): split, similarity, strata,
worlds, reserve and background pages, policy masks, schedule, token ids of every fragment for every model family.

Input: the acquisition folder written by scripts/acquire_llm_module_pilot_v01.py (pairs.json, background.json, chunks.jsonl,
manifest.json, report.json) and the similarity file written by scripts/compute_llm_module_similarity_v01.py. Nothing is
requested from Wikipedia; the tokenizers are loaded from local files (HF_HOME; --fetch downloads the tokenizer files at the
pinned revisions and does nothing else).

Rules (keys as in Block 1, scripts/tpami_wiki_worlds_v01.py):
  W           min(8, accepted pairs // 64); below 4 the pilot stops
  split       the first 64*W accepted pairs permuted with [master, 2]; first half evaluation, second half reserve
  similarity  target coverage of every pair, read from the similarity file (same acquisition, model of the design)
  strata      quartiles of the target coverage over the evaluation pairs (ties by the order of pairs.json)
  worlds      within stratum s the pairs permuted with [master, 3, s]; world w gets positions 8w..8w+7;
              unit 16s+2k = English version, 16s+2k+1 = German version of the k-th pair of stratum s
  reserve     reserve pairs permuted with [master, 4]; world w gets 32w..32w+31; slot i holds member i%2 of pair i//2
  background  per language the first 96*W accepted pages permuted with [master, 5, language]; world w gets 96w..96w+95;
              fragment 2j = j-th English page, fragment 2j+1 = j-th German page
  policies    scripts/tpami_policies_v01.py masks(master, w), unchanged; schedule and training seed as Block 1
  tokens      every chunk under each family's tokenizer with its default special tokens; the first target token of a
              unit is the first token whose character span starts at or after the boundary b_1

Output per world: world_metadata.json, texts.json, arrays.npz (masks, schedule, token arrays); manifest.json for all.
Usage: HF_HOME=... python3 scripts/prepare_llm_module_worlds_v01.py [--fetch] [--acquisition DIR --similarity FILE --out DIR --test]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, io, json, zipfile

import numpy as np

import llm_module_text_v01 as T
import tpami_policies_v01 as TP

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/llm_module_pilot_worlds_design_v01.json'
DESIGN_SHA = '955999806f7391346c36198abe3f4ab55b014675f745e620242e3c975308aced'      # frozen worlds design (protocol/llm_module_pilot_worlds_freeze_record_v01.json)
ACQUISITION = ROOT / 'data/llm_module_v01/pilot/acquisition'
SIMILARITY = ROOT / 'data/llm_module_v01/pilot/similarity_v01.json'
OUT = ROOT / 'data/llm_module_v01/pilot/worlds'
LANG = ('en', 'de')                      # language index of the seed keys and member index of a pair: 0 = en, 1 = de
PAIRS_PER_WORLD, BACKGROUND_PER_WORLD, MAX_WORLDS, MIN_WORLDS = 64, 96, 8, 4
INPUT_FILES = ('pairs.json', 'background.json', 'chunks.jsonl', 'report.json')
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'tokenizer.model')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design():
    raw = DESIGN.read_bytes()
    require(DESIGN_SHA is None or hashlib.sha256(raw).hexdigest() == DESIGN_SHA, 'The worlds design differs from the frozen one')
    return json.loads(raw)


def npz_bytes(arrays):
    """An .npz file with fixed entry times, so that equal arrays give equal bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            entry = io.BytesIO()
            np.lib.format.write_array(entry, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(name + '.npy', date_time=(1980, 1, 1, 0, 0, 0)), entry.getvalue())
    return buf.getvalue()


# ---- inputs -------------------------------------------------------------------------------------------------------------

def load_acquisition(folder, test):
    """The accepted pairs and background pages with their chunks; the files must be those of the acquisition manifest."""
    folder = Path(folder)
    man = json.loads((folder / 'manifest.json').read_text())
    for name in INPUT_FILES:
        require(file_sha(folder / name) == man['files'][name]['sha256'], f'{name} differs from the acquisition manifest')
    report = json.loads((folder / 'report.json').read_text())
    require(test or (report['design_frozen'] and not report['test']), 'The acquisition is a test run or was made before its design was frozen')
    pairs = json.loads((folder / 'pairs.json').read_text())
    background = json.loads((folder / 'background.json').read_text())
    chunks = {}
    for line in (folder / 'chunks.jsonl').read_text().splitlines():
        c = json.loads(line)
        again = T.chunk(c['chunk'] + ' ' + 'x' * (T.SEGMENT * T.SEGMENTS))       # the chunk followed by one more word gives the chunk again
        require((c['lang'], c['pageid']) not in chunks and again == (c['chunk'], c['bounds']), 'A chunk is listed twice or is not a chunk under the text rule')
        chunks[(c['lang'], c['pageid'])] = c
    require([p['pair'] for p in pairs] == list(range(len(pairs))), 'pairs.json is not in the order of acceptance')
    for p in pairs:
        for lang in LANG:
            require(T.sha(chunks[(lang, p[lang]['pageid'])]['chunk']) == p[lang]['chunk_sha256'], 'A chunk differs from pairs.json')
    for lang in LANG:
        for b in background[lang]:
            require(T.sha(chunks[(lang, b['pageid'])]['chunk']) == b['chunk_sha256'], 'A chunk differs from background.json')
    return dict(folder=folder, manifest_sha256=file_sha(folder / 'manifest.json'), acquisition_design_sha256=man['design_sha256'], report=report,
                pairs=pairs, background=background, chunks=chunks)


def world_count(acq):
    W = min(MAX_WORLDS, len(acq['pairs']) // PAIRS_PER_WORLD)
    require(W >= MIN_WORLDS, f"Only {len(acq['pairs'])} accepted pairs: fewer than {MIN_WORLDS} worlds; the pilot stops here")
    for lang in LANG:
        require(len(acq['background'][lang]) >= BACKGROUND_PER_WORLD * W, f'Too few background pages ({lang}) for {W} worlds')
    return W


def split(master, pairs, W):
    n = PAIRS_PER_WORLD * W
    perm = rng(master, 2).permutation(n)
    return [pairs[int(i)] for i in perm[:n // 2]], [pairs[int(i)] for i in perm[n // 2:]]


# ---- similarity and strata ------------------------------------------------------------------------------------------------

def load_similarity(path, acq, d, test):
    """{pair: row} of the similarity file, which must belong to this acquisition and to the model of the design."""
    sim = json.loads(Path(path).read_text())
    require(sim['acquisition_manifest_sha256'] == acq['manifest_sha256'], 'The similarity file belongs to another acquisition')
    require(sim['model']['spec'] == d['similarity']['model'], 'The similarity file was computed with another model than the design names')
    require(test or (sim['design_frozen'] and not sim['test']), 'The similarity file is a test result')
    rows = {r['pair']: r for r in sim['pairs']}
    require(sorted(rows) == [p['pair'] for p in acq['pairs']], 'The similarity file does not hold every accepted pair once')
    require(all(rows[p['pair']]['en'] == p['en']['pageid'] and rows[p['pair']]['de'] == p['de']['pageid'] for p in acq['pairs']),
            'The similarity file names other pages')
    return rows, file_sha(path), sim['model']


def similarity(evaluation, rows):
    """Adds to every evaluation pair its target_coverage (stratification) and target_cosine."""
    for p in evaluation:
        r = rows[p['pair']]
        require(-1.0001 <= r['target_coverage'] <= 1.0001, 'A similarity value is not a cosine')
        p.update(target_coverage=float(r['target_coverage']), target_cosine=float(r['target_cosine']))
    return evaluation


def stratify(master, evaluation, W):
    """(strata cuts, world_pairs): world_pairs[w][8s+k] = the k-th pair of stratum s in world w."""
    ranked = sorted(evaluation, key=lambda p: (p['target_coverage'], p['pair']))
    per = 8 * W
    strata = [ranked[per * s:per * s + per] for s in range(4)]
    cut = [strata[s][-1]['target_coverage'] for s in range(3)]
    world_pairs = [[None] * 32 for _ in range(W)]
    for s in range(4):
        perm = rng(master, 3, s).permutation(per)
        for w in range(W):
            for k in range(8):
                world_pairs[w][8 * s + k] = dict(strata[s][int(perm[8 * w + k])], stratum=s, k=k)
    return cut, world_pairs


def reserve_pages(master, reserve, W, w):
    perm = rng(master, 4).permutation(32 * W)
    pairs = [reserve[int(i)] for i in perm[32 * w:32 * w + 32]]
    return [dict(slot=i, lang=LANG[i % 2], pair=pairs[i // 2]['pair'], **pairs[i // 2][LANG[i % 2]]) for i in range(64)]


def background_pages(master, background, W, w):
    n = BACKGROUND_PER_WORLD
    per_lang = []
    for li, lang in enumerate(LANG):
        perm = rng(master, 5, li).permutation(n * W)
        per_lang.append([background[lang][int(i)] for i in perm[n * w:n * w + n]])
    return [dict(fragment=2 * j + li, lang=LANG[li], **{k: per_lang[li][j][k] for k in ('pageid', 'title', 'revid', 'bounds', 'chunk_sha256', 'tokens')})
            for j in range(n) for li in range(2)]


def schedule(master, w):
    """[96, 8] fragment ids: three rounds of 32 batches (key [master, 11, w, round]), as Block 1."""
    return np.array([rng(master, 11, w, r).permutation(256).reshape(32, 8) for r in range(3)], dtype=np.int16).reshape(96, 8)


def training_seed(master, w):
    return int(np.random.SeedSequence([master, 10, w]).generate_state(1)[0])


# ---- tokens ---------------------------------------------------------------------------------------------------------------

def token_arrays(texts, tok, recorded=None):
    """Flat token ids and offsets of a list of chunks; recorded = the token counts of the acquisition, which must agree."""
    ids = [np.asarray(tok(t, add_special_tokens=True)['input_ids'], dtype=np.int32) for t in texts]
    require(all(1 < len(x) <= T.MAX_TOKENS for x in ids), 'A chunk has too many tokens')
    require(recorded is None or [len(x) for x in ids] == list(recorded), 'Token counts differ from the acquisition')
    return np.concatenate(ids), np.cumsum([0] + [len(x) for x in ids]).astype(np.int64)


def target_start(text, b1, tok):
    """Index of the first token whose character span starts at or after b1 (tokens without a span are special tokens)."""
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    spans = enc['offset_mapping']
    first = next((i for i, (a, b) in enumerate(spans) if b > a and a >= b1), None)
    require(first is not None and first >= 1 and all(a >= b1 for a, b in spans[first:] if b > a), 'No clean target start for a unit')
    return first


# ---- one world --------------------------------------------------------------------------------------------------------------

def build_world(master, w, pairs_w, reserve, background, chunks, tokenizers):
    units = []
    for j, p in enumerate(pairs_w):
        for m, lang in enumerate(LANG):
            page = p[lang]
            units.append(dict(unit_id=2 * j + m, pair_id=j, stratum=p['stratum'], k=p['k'], member=m, lang=lang, pair=p['pair'],
                              target_coverage=p['target_coverage'], target_cosine=p['target_cosine'],
                              **{k: page[k] for k in ('pageid', 'title', 'revid', 'bounds', 'chunk_sha256', 'tokens')}))
    require([u['stratum'] for u in units] == [i // 16 for i in range(64)] and [u['k'] for u in units] == [(i % 16) // 2 for i in range(64)],
            'Unit layout differs from the rule')
    text = lambda rows: [chunks[(r['lang'], r['pageid'])]['chunk'] for r in rows]
    texts = dict(units=text(units), reserve=text(reserve), background=text(background))
    masks = TP.masks(master, w)
    TP.check(masks, w)
    arrays = {f'mask_{p}': np.asarray(masks[p], dtype=bool) for p in TP.POLICIES}
    arrays['schedule'] = schedule(master, w)
    target_tokens = {}
    for family, tok in tokenizers.items():
        for name, rows, chunk_texts in (('unit', units, texts['units']), ('reserve', reserve, texts['reserve']), ('background', background, texts['background'])):
            flat, offsets = token_arrays(chunk_texts, tok, [r['tokens'][family] for r in rows])
            arrays[f'{family}__{name}_ids'], arrays[f'{family}__{name}_offsets'] = flat, offsets
        starts = np.array([target_start(t, u['bounds'][0], tok) for t, u in zip(texts['units'], units)], dtype=np.int32)
        arrays[f'{family}__unit_target_start'] = starts
        target_tokens[family] = (np.diff(arrays[f'{family}__unit_offsets']) - starts).astype(int).tolist()
        require(min(target_tokens[family]) >= 1, 'A unit has no target token')
    checks = leak_checks(texts, units, reserve, masks)
    meta = dict(world=w + 1, world_key=f'pilot_{w + 1:02d}', local_index=w, master_seed=master, training_seed=training_seed(master, w),
                t_strata=list(TP.t_strata(w)), units=units, reserve=[{k: r[k] for k in ('slot', 'lang', 'pair', 'pageid', 'title', 'revid', 'chunk_sha256')}
                                                                     for r in reserve],
                background=[{k: b[k] for k in ('fragment', 'lang', 'pageid', 'title', 'revid', 'chunk_sha256')} for b in background],
                fragments=dict(count=256, background=[0, 192], probe_slot=[192, 256]),
                policies={p: int(np.sum(masks[p])) for p in TP.POLICIES}, target_tokens=target_tokens, leak_checks=checks)
    return meta, texts, arrays


def leak_checks(texts, units, reserve, masks):
    """The checks of the design; each must be empty. Also: the language of every slot's reserve page is that of its unit."""
    require(all(r['lang'] == u['lang'] for r, u in zip(reserve, units)), 'A reserve page has another language than its unit')
    unit_set = set(texts['units'])
    fixed = texts['background'] + texts['reserve']
    out = dict(unit_chunk_among_control_fragments=sum(t in unit_set for t in fixed), unexposed_unit_chunk_in_a_policy=0, shared_window=0)
    for p in TP.POLICIES:
        fragments = texts['background'] + [texts['units'][i] if masks[p][i] else texts['reserve'][i] for i in range(64)]
        require(len(fragments) == 256, 'A policy does not hold 256 fragments')
        out['unexposed_unit_chunk_in_a_policy'] += sum(texts['units'][i] in fragments for i in range(64) if not masks[p][i])
    for li, lang in enumerate(LANG):                      # L4 again, over all chunks of the world, per language
        seen = set()
        group = [t for t, u in zip(texts['units'], units) if u['lang'] == lang] + [t for t, r in zip(texts['reserve'], reserve) if r['lang'] == lang] \
            + texts['background'][li::2]
        for t in group:
            win = T.windows(t)
            out['shared_window'] += not win.isdisjoint(seen)
            seen |= win
    out['shared_window'] += sum(T.shares_window(texts['units'][2 * j], texts['units'][2 * j + 1]) for j in range(32))
    require(not any(out.values()), 'Leak check failed: ' + json.dumps(out))
    return out


# ---- all worlds -------------------------------------------------------------------------------------------------------------

def build(acquisition, similarity_file, out, tokenizers, environment, test=False):
    d = design()
    require(set(tokenizers) == set(d['families']), 'The tokenizers are not those of the families of the design')
    acq = load_acquisition(acquisition, test)
    require(acq['report']['master_seed'] == d['master_seed'], 'The acquisition used another master seed')
    require(test or acq['acquisition_design_sha256'] == d['acquisition']['design_sha256'], 'The acquisition was not made with the acquisition design that the worlds design names')
    require(test or acq['manifest_sha256'] == d['acquisition'].get('manifest_sha256'), 'The acquisition manifest differs from the pin of the worlds design')
    out = Path(out)
    require(not out.exists() or not any(out.iterdir()), 'The output folder is not empty')
    master, W = int(d['master_seed']), world_count(acq)
    evaluation, reserve = split(master, acq['pairs'], W)
    rows, similarity_sha, similarity_model = load_similarity(similarity_file, acq, d, test)
    similarity(evaluation, rows)
    cut, world_pairs = stratify(master, evaluation, W)
    out.mkdir(parents=True, exist_ok=True)
    files, used = {}, set()
    for w in range(W):
        res, bg = reserve_pages(master, reserve, W, w), background_pages(master, acq['background'], W, w)
        meta, texts, arrays = build_world(master, w, world_pairs[w], res, bg, acq['chunks'], tokenizers)
        pages = [(r['lang'], r['pageid']) for r in meta['units'] + meta['reserve'] + meta['background']]
        require(len(set(pages)) == 256 + 64 and used.isdisjoint(pages), 'A page is used twice')
        used |= set(pages)
        folder = out / meta['world_key']
        folder.mkdir()
        blob = npz_bytes(arrays)
        (folder / 'arrays.npz').write_bytes(blob)
        (folder / 'texts.json').write_text(json.dumps(texts, ensure_ascii=False) + '\n')
        meta.update(arrays_sha256=hashlib.sha256(blob).hexdigest(), texts_sha256=file_sha(folder / 'texts.json'))
        (folder / 'world_metadata.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n')
        for name in ('arrays.npz', 'texts.json', 'world_metadata.json'):
            files[f"{meta['world_key']}/{name}"] = file_sha(folder / name)
    coverage = sorted(p['target_coverage'] for p in evaluation)
    manifest = dict(status='built', mode='test' if test else 'pilot', design_id=d['design_id'], design_sha256=file_sha(DESIGN), design_frozen=DESIGN_SHA is not None,
                    master_seed=master, worlds=W, world_keys=[f'pilot_{w + 1:02d}' for w in range(W)], created_utc=datetime.now(timezone.utc).isoformat(),
                    acquisition=dict(manifest_sha256=acq['manifest_sha256'], design_sha256=acq['acquisition_design_sha256'],
                                     accepted_pairs=len(acq['pairs']), pairs_used=PAIRS_PER_WORLD * W,
                                     background_used={lang: BACKGROUND_PER_WORLD * W for lang in LANG}),
                    similarity=dict(file_sha256=similarity_sha, model=similarity_model, strata_cut=cut,
                                    target_coverage_quantiles={q: float(np.quantile(coverage, float(q))) for q in ('0', '0.25', '0.5', '0.75', '1')},
                                    pairs=[dict(pair=p['pair'], target_coverage=p['target_coverage'], target_cosine=p['target_cosine']) for p in evaluation]),
                    families={f: d['families'][f]['revision'] for f in d['families']}, policies=list(TP.POLICIES), environment=environment,
                    script_sha256={name: file_sha(Path(__file__).resolve().parent / name) for name in
                                   ('prepare_llm_module_worlds_v01.py', 'llm_module_text_v01.py', 'tpami_policies_v01.py')}, files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    return manifest


# ---- models from local files -----------------------------------------------------------------------------------------------

def fetch(d):
    """Download the tokenizer files of the families at the pinned revisions (nothing else)."""
    from huggingface_hub import snapshot_download
    for f in d['families'].values():
        snapshot_download(f['repo'], revision=f['revision'], allow_patterns=list(TOKENIZER_FILES))


def local_files(repo, revision, names):
    from huggingface_hub import hf_hub_download
    out = {}
    for name in names:
        try:
            out[name] = file_sha(hf_hub_download(repo, name, revision=revision, local_files_only=True))
        except Exception:
            pass
    require(len(out) > 0, 'No local file of ' + repo)
    return out


def environment_of(d):
    import sys, tokenizers, transformers
    try:
        import sentencepiece
        sp = sentencepiece.__version__
    except ImportError:
        sp = None
    return dict(python=sys.version.split()[0], numpy=np.__version__, transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                sentencepiece=sp, tokenizer_files={f: local_files(v['repo'], v['revision'], TOKENIZER_FILES) for f, v in d['families'].items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--acquisition', default=str(ACQUISITION))
    ap.add_argument('--similarity', default=str(SIMILARITY))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--test', action='store_true', help='accept a test acquisition and a design that is not frozen; refuses the project data folder')
    args = ap.parse_args(argv)
    d = design()
    if args.fetch:
        fetch(d)
        print('fetched')
        return
    out = Path(args.out).resolve()
    require(DESIGN_SHA is not None or args.test, 'The worlds design is not frozen (a run with --test is not evidence)')
    require(not args.test or (ROOT / 'data') not in (out, *out.parents), 'A test run does not write into the project data')
    from transformers import AutoTokenizer
    tokenizers = {f: AutoTokenizer.from_pretrained(v['repo'], revision=v['revision'], local_files_only=True) for f, v in d['families'].items()}
    manifest = build(args.acquisition, args.similarity, out, tokenizers, environment_of(d), test=args.test)
    print(json.dumps(dict(worlds=manifest['worlds'], strata_cut=manifest['similarity']['strata_cut'],
                          quantiles=manifest['similarity']['target_coverage_quantiles'])))


if __name__ == '__main__':
    main()
