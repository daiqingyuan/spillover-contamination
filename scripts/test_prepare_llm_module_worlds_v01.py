"""Tests of scripts/prepare_llm_module_worlds_v01.py on a synthetic acquisition folder (no network, no model)."""
from contextlib import contextmanager
import hashlib, json, random, zlib

import numpy as np
import pytest

import llm_module_text_v01 as T
import prepare_llm_module_worlds_v01 as P
import tpami_policies_v01 as TP

REAL_DESIGN = P.DESIGN


class Tok:
    """Whitespace tokens whose spans include the space before the word; bos adds a first token without a span."""

    def __init__(self, bos):
        self.bos = bos

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        spans, pos = [], 0
        for word in text.split(' '):
            if word:
                spans.append((max(0, pos - 1), pos + len(word)))
            pos += len(word) + 1
        if self.bos:
            spans = [(0, 0)] + spans
        out = dict(input_ids=[zlib.crc32(text[a:b].encode()) % 30000 for a, b in spans])
        if return_offsets_mapping:
            out['offset_mapping'] = spans
        return out


TOKS = dict(qwen3_17b=Tok(False), eurollm_17b=Tok(True), granite4_1b=Tok(False))


@contextmanager
def design_for(folder, module=P):
    """The worlds design with the manifest of this acquisition pinned, as the freeze writes it, and not pinned in the script."""
    d = json.loads(REAL_DESIGN.read_text())
    d['acquisition']['manifest_sha256'] = P.file_sha(folder / 'manifest.json') if (folder / 'manifest.json').is_file() else None
    path = folder / 'worlds_design_of_the_test.json'
    path.write_text(json.dumps(d))
    saved = module.DESIGN, module.DESIGN_SHA
    module.DESIGN, module.DESIGN_SHA = path, None
    try:
        yield d
    finally:
        module.DESIGN, module.DESIGN_SHA = saved


def build(folder, similarity, out, tokenizers=None, environment=None, test=False):
    with design_for(folder):
        return P.build(folder, similarity, out, TOKS if tokenizers is None else tokenizers, environment or {}, test=test)


def words(seed, chars=700):
    rng, out = random.Random(seed), []
    while sum(len(w) + 1 for w in out) < chars:
        out.append(''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.randint(2, 9))))
    return ' '.join(out)


def page(lang, pageid):
    chunk, bounds = T.chunk(words(f'{lang}{pageid}'))
    return dict(pageid=pageid, title=f'{lang} {pageid}', revid=pageid * 10, html_sha256='0' * 64, prose_chars=700, bounds=bounds,
                chunk_sha256=T.sha(chunk), tokens=T.token_counts(chunk, TOKS)), dict(lang=lang, pageid=pageid, bounds=bounds, chunk=chunk)


def acquisition(folder, n_pairs=270, n_background=400, design_frozen=True, test=False):
    folder.mkdir(parents=True)
    pairs, background, chunks = [], dict(en=[], de=[]), []
    for k in range(n_pairs):
        row = dict(pair=k, candidate=3 * k, created=dict(de='2025-08-01T00:00:00Z', en='2025-08-02T00:00:00Z'))
        for lang, base in (('de', 100000), ('en', 200000)):
            row[lang], c = page(lang, base + k)
            chunks.append(c)
        pairs.append(row)
    for lang, base in (('en', 300000), ('de', 400000)):
        for k in range(n_background):
            info, c = page(lang, base + k)
            background[lang].append(dict(index=k, candidate=2 * k, created='2025-09-01T00:00:00Z', **info))
            chunks.append(c)
    d = json.loads(REAL_DESIGN.read_text())
    (folder / 'pairs.json').write_text(json.dumps(pairs))
    (folder / 'background.json').write_text(json.dumps(background))
    (folder / 'chunks.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in chunks))
    (folder / 'report.json').write_text(json.dumps(dict(design_frozen=design_frozen, test=test, master_seed=d['master_seed'])))
    write_manifest(folder)
    return folder


def write_manifest(folder):
    files = {n: dict(sha256=P.file_sha(folder / n)) for n in P.INPUT_FILES}
    design_sha = json.loads(REAL_DESIGN.read_text())['acquisition']['design_sha256']
    (folder / 'manifest.json').write_text(json.dumps(dict(design_sha256=design_sha, files=files)))


def similarity_file(folder, **change):
    """A similarity file for the acquisition in folder, with values that depend on the pair number only."""
    pairs = json.loads((folder / 'pairs.json').read_text())
    d = json.loads(REAL_DESIGN.read_text())
    rows = [dict(pair=p['pair'], en=p['en']['pageid'], de=p['de']['pageid'], target_cosine=0.1,
                 target_coverage=float(np.random.default_rng(p['pair']).uniform(0.2, 0.9))) for p in pairs]
    sim = dict(acquisition_manifest_sha256=P.file_sha(folder / 'manifest.json'), design_frozen=True, test=False,
               model=dict(spec=d['similarity']['model'], files_sha256=dict(x='y')), pairs=rows)
    sim.update(change)
    path = folder / 'similarity.json'
    path.write_text(json.dumps(sim))
    return path


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_worlds')
    acq = acquisition(tmp / 'acq')
    manifest = build(acq, similarity_file(acq), tmp / 'worlds', environment=dict(test='environment'))
    return dict(tmp=tmp, acq=acq, out=tmp / 'worlds', manifest=manifest, design=json.loads(REAL_DESIGN.read_text()))


def load(built, w):
    folder = built['out'] / f'pilot_{w + 1:02d}'
    meta = json.loads((folder / 'world_metadata.json').read_text())
    texts = json.loads((folder / 'texts.json').read_text())
    with np.load(folder / 'arrays.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, texts, arrays


def test_world_count_split_and_strata(built):
    man, master = built['manifest'], built['design']['master_seed']
    assert man['worlds'] == 4 and man['world_keys'] == ['pilot_01', 'pilot_02', 'pilot_03', 'pilot_04'] and man['mode'] == 'pilot'
    assert man['acquisition']['accepted_pairs'] == 270 and man['acquisition']['pairs_used'] == 256
    perm = np.random.default_rng(np.random.SeedSequence([master, 2])).permutation(256)
    evaluation = [int(i) for i in perm[:128]]
    sims = {r['pair']: r for r in man['similarity']['pairs']}
    assert sorted(sims) == sorted(evaluation)
    ranked = sorted(evaluation, key=lambda k: (sims[k]['target_coverage'], k))
    assert man['similarity']['strata_cut'] == [sims[ranked[32 * s + 31]]['target_coverage'] for s in range(3)]
    seen = []
    for w in range(4):
        meta, _, _ = load(built, w)
        for s in range(4):
            order = np.random.default_rng(np.random.SeedSequence([master, 3, s])).permutation(32)
            expect = [ranked[32 * s + int(order[8 * w + k])] for k in range(8)]
            assert [meta['units'][16 * s + 2 * k]['pair'] for k in range(8)] == expect
        for i, u in enumerate(meta['units']):
            assert (u['unit_id'], u['pair_id'], u['stratum'], u['member'], u['lang']) == (i, i // 2, i // 16, i % 2, ('en', 'de')[i % 2])
            assert u['pageid'] == (200000 if i % 2 == 0 else 100000) + u['pair'] and u['target_coverage'] == sims[u['pair']]['target_coverage']
        seen += [u['pair'] for u in meta['units'][::2]]
    assert sorted(seen) == sorted(evaluation)


def test_reserve_background_schedule_and_seed(built):
    master = built['design']['master_seed']
    perm = np.random.default_rng(np.random.SeedSequence([master, 2])).permutation(256)
    reserve = [int(i) for i in perm[128:]]
    rperm = np.random.default_rng(np.random.SeedSequence([master, 4])).permutation(128)
    pages = set()
    for w in range(4):
        meta, texts, arrays = load(built, w)
        pairs = [reserve[int(i)] for i in rperm[32 * w:32 * w + 32]]
        for i, r in enumerate(meta['reserve']):
            assert (r['slot'], r['lang'], r['pair']) == (i, ('en', 'de')[i % 2], pairs[i // 2])
            assert r['pageid'] == (200000 if i % 2 == 0 else 100000) + pairs[i // 2]
        for li, (lang, base) in enumerate((('en', 300000), ('de', 400000))):
            order = np.random.default_rng(np.random.SeedSequence([master, 5, li])).permutation(96 * 4)
            assert [b['pageid'] for b in meta['background'][li::2]] == [base + int(i) for i in order[96 * w:96 * w + 96]]
        assert [b['fragment'] for b in meta['background']] == list(range(192))
        import tpami_wiki_worlds_v01 as WW                                        # the Block-1 functions
        batches = WW.schedule_batches(master, w)
        assert arrays['schedule'].tolist() == [b['fragment_ids'] for b in batches] and arrays['schedule'].shape == (96, 8)
        assert all(sorted(arrays['schedule'][32 * r:32 * r + 32].ravel().tolist()) == list(range(256)) for r in range(3))
        assert meta['training_seed'] == WW.training_seed(master, w) and meta['t_strata'] == list(TP.t_strata(w))
        reference = TP.masks(master, w)
        assert all(np.array_equal(arrays[f'mask_{p}'], reference[p]) for p in TP.POLICIES)
        assert meta['policies'] == dict(C=0, Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)
        pages |= {(x['lang'], x['pageid']) for x in meta['units'] + meta['reserve'] + meta['background']}
        assert meta['leak_checks'] == dict(unit_chunk_among_control_fragments=0, unexposed_unit_chunk_in_a_policy=0, shared_window=0)
    assert len(pages) == 4 * 320


def test_texts_and_tokens(built):
    acq_chunks = {(c['lang'], c['pageid']): c for c in map(json.loads, (built['acq'] / 'chunks.jsonl').read_text().splitlines())}
    for w in (0, 3):
        meta, texts, arrays = load(built, w)
        assert [len(texts[k]) for k in ('units', 'reserve', 'background')] == [64, 64, 192]
        for kind, rows in (('units', meta['units']), ('reserve', meta['reserve']), ('background', meta['background'])):
            assert all(texts[kind][i] == acq_chunks[(r['lang'], r['pageid'])]['chunk'] and T.sha(texts[kind][i]) == r['chunk_sha256'] for i, r in enumerate(rows))
        for family, tok in TOKS.items():
            for kind, name in (('units', 'unit'), ('reserve', 'reserve'), ('background', 'background')):
                flat, off = arrays[f'{family}__{name}_ids'], arrays[f'{family}__{name}_offsets']
                assert flat.dtype == np.int32 and off.dtype == np.int64 and off[0] == 0 and off[-1] == len(flat) and len(off) == len(texts[kind]) + 1
                for i in (0, 17, len(texts[kind]) - 1):
                    assert flat[off[i]:off[i + 1]].tolist() == tok(texts[kind][i])['input_ids']
            starts = arrays[f'{family}__unit_target_start']
            for i, u in enumerate(meta['units']):
                spans = tok(texts['units'][i], return_offsets_mapping=True)['offset_mapping']
                b1 = u['bounds'][0]
                assert spans[starts[i]][0] == b1 and all(a < b1 for a, b in spans[:starts[i]]) and all(a >= b1 for a, b in spans[starts[i]:])
                assert meta['target_tokens'][family][i] == len(spans) - starts[i] == len(texts['units'][i][b1:].split())
        assert arrays['eurollm_17b__unit_target_start'].tolist() == (arrays['qwen3_17b__unit_target_start'] + 1).tolist()      # the first token


def test_manifest_and_equal_bytes(built):
    man = built['manifest']
    assert json.loads((built['out'] / 'manifest.json').read_text()) == man and len(man['files']) == 12
    assert all(P.file_sha(built['out'] / rel) == digest for rel, digest in man['files'].items())
    assert man['acquisition']['manifest_sha256'] == P.file_sha(built['acq'] / 'manifest.json') and man['design_sha256'] == P.file_sha(built['acq'] / 'worlds_design_of_the_test.json')
    assert man['similarity']['file_sha256'] == P.file_sha(built['acq'] / 'similarity.json') and man['similarity']['model']['files_sha256'] == dict(x='y')
    assert man['families'] == {f: v['revision'] for f, v in built['design']['families'].items()} and man['design_frozen'] is False
    again = build(built['acq'], built['acq'] / 'similarity.json', built['tmp'] / 'again', environment=dict(test='environment'))
    assert again['files'] == man['files']                                         # equal inputs give equal bytes
    a = P.npz_bytes(dict(x=np.arange(5), y=np.ones((2, 2), dtype=bool)))
    assert a == P.npz_bytes(dict(y=np.ones((2, 2), dtype=bool), x=np.arange(5))) and hashlib.sha256(a).hexdigest() == hashlib.sha256(a).hexdigest()


def test_refusals(built, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='not empty'):
        build(built['acq'], similarity_file(built['acq']), built['out'])
    with pytest.raises(RuntimeError, match='tokenizers are not those'):
        build(built['acq'], similarity_file(built['acq']), tmp_path / 'o1', tokenizers=dict(a=Tok(False)))
    few = acquisition(tmp_path / 'few', n_pairs=255)
    with pytest.raises(RuntimeError, match='fewer than 4 worlds'):
        build(few, similarity_file(few), tmp_path / 'o2')
    thin = acquisition(tmp_path / 'thin', n_background=383)
    with pytest.raises(RuntimeError, match='Too few background pages'):
        build(thin, similarity_file(thin), tmp_path / 'o3')
    draft = acquisition(tmp_path / 'draft', design_frozen=False)
    with pytest.raises(RuntimeError, match='test run or was made before'):
        build(draft, similarity_file(draft), tmp_path / 'o4')
    assert build(draft, similarity_file(draft, test=True), tmp_path / 'o4', test=True)['mode'] == 'test'
    changed = acquisition(tmp_path / 'changed')
    (changed / 'pairs.json').write_text((changed / 'pairs.json').read_text() + ' ')
    with pytest.raises(RuntimeError, match='differs from the acquisition manifest'):
        build(changed, similarity_file(changed), tmp_path / 'o5')
    cut = acquisition(tmp_path / 'cut')
    lines = (cut / 'chunks.jsonl').read_text().splitlines()
    c = json.loads(lines[0])
    c['chunk'] = c['chunk'][:-3]
    (cut / 'chunks.jsonl').write_text('\n'.join([json.dumps(c)] + lines[1:]) + '\n')
    write_manifest(cut)
    with pytest.raises(RuntimeError, match='not a chunk under the text rule'):
        build(cut, similarity_file(cut), tmp_path / 'o6')
    other = dict(TOKS, granite4_1b=Tok(True))                                     # another tokenizer than the acquisition used
    with pytest.raises(RuntimeError, match='Token counts differ'):
        build(built['acq'], similarity_file(built['acq']), tmp_path / 'o7', tokenizers=other)
    twin = acquisition(tmp_path / 'twin')
    pairs = json.loads((twin / 'pairs.json').read_text())
    lines = [json.loads(x) for x in (twin / 'chunks.jsonl').read_text().splitlines()]
    by_page = {(c['lang'], c['pageid']): c for c in lines}
    by_page[('en', 200001)].update(chunk=by_page[('en', 200000)]['chunk'], bounds=by_page[('en', 200000)]['bounds'])   # two pairs with one text
    pairs[1]['en'].update(chunk_sha256=pairs[0]['en']['chunk_sha256'], bounds=pairs[0]['en']['bounds'], tokens=pairs[0]['en']['tokens'])
    (twin / 'pairs.json').write_text(json.dumps(pairs))
    (twin / 'chunks.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in lines))
    write_manifest(twin)
    with pytest.raises(RuntimeError, match='Leak check failed|used twice'):
        build(twin, similarity_file(twin), tmp_path / 'o8')
    acq = built['acq']
    for change, message in ((dict(acquisition_manifest_sha256='0' * 64), 'belongs to another acquisition'), (dict(model=dict(spec='other')), 'another model'),
                            (dict(test=True), 'is a test result'), (dict(design_frozen=False), 'is a test result')):
        with pytest.raises(RuntimeError, match=message):
            build(acq, similarity_file(acq, **change), tmp_path / 'o9')
    rows = json.loads(similarity_file(acq).read_text())['pairs']
    for bad, message in ((rows[1:], 'every accepted pair once'), ([dict(rows[0], en=1)] + rows[1:], 'names other pages'),
                         ([dict(rows[0], target_coverage=1.5)] + rows[1:], 'not a cosine|every accepted')):
        if 'cosine' in message:
            bad = [dict(r, target_coverage=1.5) for r in rows]
        with pytest.raises(RuntimeError, match=message):
            build(acq, similarity_file(acq, pairs=bad), tmp_path / 'o9')
    similarity_file(acq)                                                          # the file of the fixture again
    other_design = acquisition(tmp_path / 'other_design')
    man = json.loads((other_design / 'manifest.json').read_text())
    (other_design / 'manifest.json').write_text(json.dumps(dict(man, design_sha256='b' * 64)))
    with pytest.raises(RuntimeError, match='not made with the acquisition design'):
        build(other_design, similarity_file(other_design), tmp_path / 'o10')
    with design_for(few):                                                         # the design pins another acquisition
        with pytest.raises(RuntimeError, match='differs from the pin of the worlds design'):
            P.build(acq, similarity_file(acq), tmp_path / 'o11', TOKS, {})
    monkeypatch.setattr(P, 'load_acquisition', lambda *a: (_ for _ in ()).throw(AssertionError('not reached')))
    monkeypatch.setattr(P, 'DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen'):
        P.main([])
    with pytest.raises(RuntimeError, match='does not write into the project data'):
        P.main(['--test'])
