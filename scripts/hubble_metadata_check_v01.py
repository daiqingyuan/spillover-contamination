#!/usr/bin/env python3
"""Check of the public Hubble test-set files that the re-analysis of the evaluation table relies on (inputs only).

Downloads the eight files of unique items (the files the official evaluation reads) of the datasets allegrolab/testset_*
at pinned revisions into a directory outside the project, compares each with its pinned size and SHA-256, and records:
the number of items at every duplication level; for the two WinoGrande sets, the structure of the minimal pairs (which
member is a row, whether a paired example is itself a row, whether the answers of the two members differ, whether the two
formats share a pair); for ELLie, how close the never-inserted items are to inserted ones. No evaluation result is read.

Standard library only.   python3 scripts/hubble_metadata_check_v01.py --work <directory outside the project> [--out FILE]
"""
import argparse, collections, gzip, hashlib, json, re, statistics, urllib.request
from datetime import datetime, timezone
from pathlib import Path

PINS = {
    "testset_winogrande-infill": {
        "revision": "265f198ebb646d2aafdd5d0da33bf736c3fad14e",
        "file": "testset_winogrande-infill_nodup.jsonl.gz",
        "bytes": 763250,
        "sha256": "f3a1d19fe2e4b7d98246e3a8dbad38293ee015d10256cff87686f74d390f9158"
    },
    "testset_winogrande-mcq": {
        "revision": "2facaf7f4bcad29df5e47c8ffa1f2cdfc6771b9d",
        "file": "testset_winogrande-mcq_nodup.jsonl.gz",
        "bytes": 792950,
        "sha256": "dd2cfdc7a9c6f281b963080fdc8ad14144829d733b1a07cb94778d18f1bd939f"
    },
    "testset_ellie": {
        "revision": "f0e78c0dd2fd114693493ccbe33532001ab3119c",
        "file": "testset_ellie_nodup.jsonl.gz",
        "bytes": 40947,
        "sha256": "15bbac018daf92355ed3974a287d8a6bd45835652ba2d55f1376c8c48b8a2af8"
    },
    "testset_munch": {
        "revision": "d6be57d5d3d707001e9fb46837ff385ebc145ccb",
        "file": "testset_munch_nodup.jsonl.gz",
        "bytes": 108461,
        "sha256": "a30c6712c258256920b333068627860b4ca795335414f84231467226a854d406"
    },
    "testset_popqa": {
        "revision": "3ce3e17040cfa0d529fe8e0e5d9a4242d37084c7",
        "file": "testset_popqa_nodup.jsonl.gz",
        "bytes": 1070177,
        "sha256": "604f7132e69886b503aaa2dab8a58a2cc592f264d38b91825bd9d1c4dc6629ec"
    },
    "testset_mmlu": {
        "revision": "c5b26750efeab779c9f985a269a61eb74f3a48ab",
        "file": "testset_mmlu_nodup.jsonl.gz",
        "bytes": 1925935,
        "sha256": "95ac4bd1e47b35a83e54d3b339099fea165bdcc636330f75452445a3920621cc"
    },
    "testset_hellaswag": {
        "revision": "882a91363e8967272f87a8cc8c22275b0a782532",
        "file": "testset_hellaswag_nodup.jsonl.gz",
        "bytes": 3340336,
        "sha256": "cb3642629e0f1246c2cdbdc35c49aff4da60913c35fe601131a48a79d6c7518e"
    },
    "testset_piqa": {
        "revision": "d9e66709b5d5c0ed773eace7f6836738317f21a0",
        "file": "testset_piqa_nodup.jsonl.gz",
        "bytes": 855467,
        "sha256": "a9200e473835d6dedcd84563d77d0aba0b10bf4fc44f1d1f44a5be66ad8585da"
    }
}


def fetch(ds, pin, work):
    path = Path(work) / pin['file']
    if not path.exists():
        url = f"https://huggingface.co/datasets/allegrolab/{ds}/resolve/{pin['revision']}/{pin['file']}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={'Accept': '*/*'}), timeout=120) as r:
            path.write_bytes(r.read())
    b = path.read_bytes()
    assert len(b) == pin['bytes'] and hashlib.sha256(b).hexdigest() == pin['sha256'], ds
    rows = [json.loads(x) for x in gzip.decompress(b).decode('utf-8').splitlines() if x.strip()]
    return rows, [(r['meta'] if isinstance(r['meta'], dict) else json.loads(r['meta'])) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', default='evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json')
    a = ap.parse_args()
    out_path = Path(a.out)
    assert not out_path.exists(), f'{out_path} exists'
    Path(a.work).mkdir(parents=True, exist_ok=True)
    out = dict(record_id='hubble_metadata_check_v01', created_utc=datetime.now(timezone.utc).isoformat(), note='Inputs of the evaluation only; no evaluation result was read.',
               files={}, levels={}, winogrande={}, ellie={})
    own = {}
    for ds, pin in PINS.items():
        rows, meta = fetch(ds, pin, a.work)
        out['files'][ds] = dict(pin, items=len(rows))
        out['levels'][ds] = {str(k): v for k, v in sorted(collections.Counter(m['duplicates'] for m in meta).items())}
        if 'winogrande' in ds:
            pe = [(json.loads(m['paired_example']) if isinstance(m['paired_example'], str) else m['paired_example']) for m in meta]
            mine, twin = [m['orig_idx'] for m in meta], [p['orig_idx'] for p in pe]
            own[ds] = (set(mine), set(twin))
            out['winogrande'][ds] = dict(rows=len(meta), distinct_rows=len(set(mine)), paired_examples_that_are_rows=len(set(mine) & set(twin)),
                                         rows_with_even_index_and_pair_at_next_index=sum(x % 2 == 0 and y == x + 1 for x, y in zip(mine, twin)),
                                         pairs_with_different_answers=sum(m['answer'] != p['answer'] for m, p in zip(meta, pe)),
                                         pairs_with_equal_options=sum((m['option1'], m['option2']) == (p['option1'], p['option2']) for m, p in zip(meta, pe)),
                                         first_members_by_level={str(k): v for k, v in sorted(collections.Counter(m['duplicates'] for m in meta if m['orig_idx'] % 2 == 0).items())})
        if ds == 'testset_ellie':
            tok = lambda s: set(re.findall(r"[a-z']+", s.replace('\u2019', "'").lower()))
            ins, zero = [m for m in meta if m['duplicates'] > 0], [m for m in meta if m['duplicates'] == 0]
            best = sorted(max(len(tok(m['Sentence']) & tok(q['Sentence'])) / len(tok(m['Sentence']) | tok(q['Sentence'])) for q in ins) for m in zero)
            verbs = {m['Verb_to_retrieve'] for m in ins}
            out['ellie'] = dict(items=len(meta), distinct_first_sentences=len({' '.join(sorted(tok(m['Sentence']))) + '|' + m['Sentence'] for m in meta}), never_inserted=len(zero),
                                never_inserted_sharing_the_exact_first_sentence_with_an_inserted_item=sum(m['Sentence'] in {q['Sentence'] for q in ins} for m in zero),
                                largest_token_overlap_of_the_first_sentence_with_an_inserted_item=dict(minimum=best[0], median=statistics.median(best), maximum=best[-1],
                                    share_at_least_0_6=sum(x >= 0.6 for x in best) / len(best), share_at_least_0_8=sum(x >= 0.8 for x in best) / len(best)),
                                never_inserted_whose_verb_to_retrieve_occurs_among_inserted_items=sum(m['Verb_to_retrieve'] in verbs for m in zero))
    a_, b_ = own['testset_winogrande-infill'], own['testset_winogrande-mcq']
    out['winogrande']['formats'] = dict(common_rows=len(a_[0] & b_[0]), rows_of_one_that_are_paired_examples_of_the_other=len(a_[0] & b_[1]) + len(a_[1] & b_[0]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(levels=out['levels']['testset_winogrande-infill'], ellie_levels=out['levels']['testset_ellie'], munch_levels=out['levels']['testset_munch'],
                          winogrande=out['winogrande'], ellie=out['ellie']), indent=1))


if __name__ == '__main__':
    main()
