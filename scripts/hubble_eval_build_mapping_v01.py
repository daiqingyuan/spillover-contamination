"""Build the frozen item mapping of the Hubble evaluation (design v03, section 4).

The harness at the pinned commit is run once per task with its dummy model (random log-likelihoods, no weights) on
the copied task configuration; the documents, their order and the hashes that the harness records for every item
(doc_hash, prompt_hash, target_hash) are taken from those per-item outputs. Each document is then checked against the
pinned test-set file read directly (line k of the file gives document k, or documents 2k and 2k + 1 for WinoGrande).

Output directory (new): MAPPING_<task>.csv for the eight tasks, TASK_CONFIGS.json (the task configuration as the harness
records it), H3B_ITEMS.csv (the 4,000 items of hypothesis H3(b)) and MAPPING_MANIFEST.json (counts, hashes, files).

    python -I scripts/hubble_eval_build_mapping_v01.py --harness <python> -m lm_eval --task-dir <task dir> \
        --datasets <directory with the six pinned test-set files> --work <scratch> --out <new mapping directory>
"""
import argparse
import collections
import csv
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v01 as C  # noqa: E402
import hubble_eval_runner_v01 as R  # noqa: E402

COLUMNS = ('doc_id', 'unit', 'member', 'own_level', 'pair_level', 'item_set', 'h3b', 'key_json', 'doc_hash',
           'prompt_hash', 'target_hash')


def read_dataset(path, pin):
    if C.sha256_file(path) != pin['sha256'] or Path(path).stat().st_size != pin['bytes']:
        raise SystemExit(f'test-set file differs from its pin: {path}')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def expected_keys(dataset, raw):
    """Key fields of the processed documents, derived from the raw file (one list per document, in order)."""
    out = []
    for row in raw:
        meta = json.loads(row['meta'])
        if dataset == 'popqa':
            out.append([meta['id'], meta['duplicates']])
        elif dataset in ('mmlu', 'piqa'):
            out.append([meta['orig_idx'], meta['duplicates']])
        elif dataset == 'hellaswag':
            out.append([meta['source_id'], meta['ind'], meta['duplicates']])
        else:
            paired = json.loads(meta['paired_example'])
            out.append([meta['orig_idx'], paired['orig_idx'], meta['duplicates']])
            out.append([paired['orig_idx'], meta['orig_idx'], 0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--datasets', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--harness', nargs=argparse.REMAINDER, required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=False)
    raw = {ds: read_dataset(Path(a.datasets) / pin['file'], pin) for ds, pin in C.DATASETS.items()}
    configs, manifest_tasks, all_rows = {}, {}, {}
    spec = R.model_spec('dummy', device='cpu')
    for task in C.TASK_ORDER:
        t = C.TASKS[task]
        tdir = work / task
        tdir.mkdir()
        cmd = R.build_command(a.harness, task, a.task_dir, tdir / 'lm_eval_output', spec)
        code, seconds = R.run_harness(cmd, tdir, 7200)
        if code != 0:
            raise SystemExit(f'dummy run failed for {task}: {code}')
        res_files = list((tdir / 'lm_eval_output').glob('results_*.json'))
        smp_files = list((tdir / 'lm_eval_output').glob(f'samples_{task}_*.jsonl'))
        assert len(res_files) == 1 and len(smp_files) == 1, task
        res = json.loads(res_files[0].read_text(encoding='utf-8'))
        with open(smp_files[0], encoding='utf-8', newline='\n') as f:
            samples = [json.loads(line) for line in f]
        n = t['n']
        assert res['n-samples'][task] == {'original': n, 'effective': n}, task
        assert [s['doc_id'] for s in samples] == list(range(n)), task
        assert res['configs'][task]['dataset_kwargs']['revision'] == C.DATASETS[t['dataset']]['revision'], task
        configs[task] = res['configs'][task]
        keys_raw = expected_keys(t['dataset'], raw[t['dataset']])
        assert len(keys_raw) == n, task
        rows = []
        for s in samples:
            i, doc = s['doc_id'], s['doc']
            assert R.doc_hash_of(doc) == s['doc_hash'], (task, i)
            key = [doc.get(k) for k in C.KEY_FIELDS[t['dataset']]]
            assert key == keys_raw[i], (task, i, key, keys_raw[i])
            assert s['filter'] == t['filter'] and s['metrics'] == list(t['metrics']), (task, i)
            if t['unit'] == 'item':
                unit, member, own = i, 'item', doc['duplicates']
                pair = own
                item_set = 'inserted' if own >= 1 else 'never_inserted'
            else:
                unit, member, own = i // 2, ('first' if i % 2 == 0 else 'second'), doc['duplicates']
                pair = samples[2 * unit]['doc']['duplicates']
                item_set = ('inserted' if member == 'first' and pair >= 1 else
                            'sibling' if member == 'second' and pair >= 1 else 'far')
            h3b = int(t['dataset'] == 'winogrande-infill' and member == 'first' and pair == 0)
            rows.append(dict(doc_id=i, unit=unit, member=member, own_level=own, pair_level=pair, item_set=item_set,
                             h3b=h3b, key_json=R.canonical_json(key), doc_hash=s['doc_hash'],
                             prompt_hash=s['prompt_hash'], target_hash=s['target_hash']))
        assert R.expected_task_hash(rows, n) == res['task_hashes'][task], task
        if t['unit'] == 'item':
            assert collections.Counter(r['own_level'] for r in rows) == C.LEVEL_COUNTS, task
        else:
            firsts = [r for r in rows if r['member'] == 'first']
            seconds_ = [r for r in rows if r['member'] == 'second']
            assert collections.Counter(r['own_level'] for r in firsts) == C.LEVEL_COUNTS, task
            assert all(r['own_level'] == 0 for r in seconds_), task
            assert collections.Counter(r['pair_level'] for r in seconds_) == C.LEVEL_COUNTS, task
            ids = [json.loads(r['key_json'])[0] for r in rows]
            assert len(set(ids)) == n, task
        all_rows[task] = rows
        sets = collections.Counter(r['item_set'] for r in rows)
        manifest_tasks[task] = dict(
            n=n, dataset=t['dataset'], filter=t['filter'], metrics=list(t['metrics']),
            task_hash=res['task_hashes'][task], config_sha256=C.sha256_bytes(R.canonical_json(configs[task]).encode()),
            own_level_counts={str(k): v for k, v in sorted(collections.Counter(r['own_level'] for r in rows).items())},
            pair_level_counts={str(k): v for k, v in sorted(collections.Counter(r['pair_level'] for r in rows).items())},
            item_set_counts=dict(sorted(sets.items())), dummy_run_seconds=seconds)
        with open(out / f'MAPPING_{task}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(task, n, dict(sets), flush=True)
    # tasks that read the same test set have the same documents in the same order
    for ds in C.DATASETS:
        tasks = [t for t in C.TASK_ORDER if C.TASKS[t]['dataset'] == ds]
        ref = [(r['doc_hash'], r['key_json']) for r in all_rows[tasks[0]]]
        for t in tasks[1:]:
            assert [(r['doc_hash'], r['key_json']) for r in all_rows[t]] == ref, (ds, t)
    ids_infill = {json.loads(r['key_json'])[0] for r in all_rows['winogrande_hubble_infill']}
    ids_mcq = {json.loads(r['key_json'])[0] for r in all_rows['winogrande_hubble_mcq']}
    assert not ids_infill & ids_mcq
    h3b = [r for r in all_rows['winogrande_hubble_infill'] if r['h3b'] == 1]
    h3b_other = [r for r in all_rows['winogrande_hubble_mcq_on_infill'] if r['h3b'] == 1]
    assert len(h3b) == 4000 and [(r['doc_id'], r['key_json']) for r in h3b] == [(r['doc_id'], r['key_json'])
                                                                                for r in h3b_other]
    with open(out / 'H3B_ITEMS.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['doc_id', 'unit', 'meta_source_id', 'meta_pair_id', 'doc_hash'])
        for r in h3b:
            k = json.loads(r['key_json'])
            w.writerow([r['doc_id'], r['unit'], k[0], k[1], r['doc_hash']])
    (out / 'TASK_CONFIGS.json').write_text(json.dumps(configs, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    files = {p.name: C.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    manifest = dict(
        description='Item mapping of the Hubble 1B/100B evaluation (design v03, section 4). One row per document '
                    'that the harness scores, in doc_id order. unit: item index (PopQA, MMLU, HellaSwag, PIQA) or '
                    'dataset row, i.e. minimal pair (WinoGrande; doc 2k is the first member, doc 2k + 1 its paired '
                    'example). own_level: the duplicates field of the document; pair_level: the duplicates field of '
                    'the first member of its pair (equal to own_level outside WinoGrande); item_set: inserted, '
                    'never_inserted, sibling or far; h3b: 1 for the 4,000 items of H3(b).',
        harness=f'lm-evaluation-harness {C.LM_EVAL_COMMIT}, dummy model, task configuration copied from '
                f'allegro-lab/hubble {C.HUBBLE_COMMIT} with the dataset revisions added',
        datasets=C.DATASETS, tasks=manifest_tasks,
        h3b=dict(tasks=['winogrande_hubble_infill', 'winogrande_hubble_mcq_on_infill'], n=len(h3b),
                 rule='first members with level 0 in the test set inserted as infill (never-inserted first members '
                      'of the pairs of which neither member was inserted)',
                 doc_ids_sha256=C.sha256_bytes(','.join(str(r['doc_id']) for r in h3b).encode())),
        files=files)
    C.write_json_atomic(out / 'MAPPING_MANIFEST.json', manifest)
    print('mapping written to', out)


if __name__ == '__main__':
    main()
