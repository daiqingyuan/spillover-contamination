"""Stand-in for `python -m lm_eval`, used only by the simulation tests of the runner (no model, no network).

Writes, for one task, an aggregated results file and a per-item samples file in the format of the pinned harness,
from a test mapping directory. Environment:
  FAKE_LM_EVAL_MAPPING  test mapping directory (MAPPING_<task>.csv, TASK_CONFIGS.json)
  FAKE_LM_EVAL_SCORES   optional JSON file {task: {metric: [value per doc_id]}}; default 0 for every item
  FAKE_LM_EVAL_FAULT    optional comma-separated faults:
      exit1            exit with code 1 after writing the outputs
      sleep:<s>        sleep before writing (to be interrupted or timed out)
      pidfile:<path>   write the process id to <path> at start
      no_files         write nothing and exit 0 (the harness swallows exceptions while saving)
      no_results       write only the samples file
      truncate         write only the first half of the samples
      missing_doc      leave out one item
      duplicate_doc    write one item twice
      wrong_doc_hash   change the recorded doc_hash of one item
      wrong_key        change a key field of one saved document (its recorded doc_hash follows the change)
      wrong_revision   record another dataset revision in the task configuration
      wrong_model_args record other model arguments
      wrong_aggregate  record an aggregate that differs from the item mean
      wrong_task_hash  record another task hash
      extra_file       write one more file in the output directory
      nonbinary        write 0.5 as the score of one item
      wrong_batch_size, wrong_seed, set_limit   other run settings in the aggregated results
      wrong_version, wrong_shots                another task version or number of shots
      extra_task       a second task in the aggregated results
      wrong_n_samples  another item count in the aggregated results
      wrong_filter     another filter name on one item
      doc_altered      one saved document changed while its recorded doc_hash is kept
      extra_item       one more item with doc_id N
      leak_token       write the value of HF_TOKEN into one saved item and into the standard error
It reports on the standard error whether HF_TOKEN reached it and whether implicit tokens are disabled (never the value).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v02 as C  # noqa: E402
import hubble_eval_runner_v02 as R  # noqa: E402


def doc_hash_of(doc):
    return hashlib.sha256(json.dumps(doc, indent=2, ensure_ascii=False).encode('utf-8')).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for name in ('--model', '--model_args', '--tasks', '--include_path', '--device', '--batch_size', '--seed',
                 '--output_path', '--limit'):
        ap.add_argument(name, default=None)
    for name in ('--write_out', '--show_config', '--log_samples'):
        ap.add_argument(name, action='store_true')
    a = ap.parse_args()
    faults = [f for f in os.environ.get('FAKE_LM_EVAL_FAULT', '').split(',') if f]
    token = os.environ.get('HF_TOKEN', '')
    print('HF_TOKEN present' if token else 'HF_TOKEN absent', file=sys.stderr)
    if os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN') == '1':
        print('implicit token disabled', file=sys.stderr)
    if 'leak_token' in faults:
        print('request headers: Authorization: Bearer ' + token, file=sys.stderr)
    for f in faults:
        if f.startswith('pidfile:'):
            Path(f.split(':', 1)[1]).write_text(str(os.getpid()))
    for f in faults:
        if f.startswith('sleep:'):
            time.sleep(float(f.split(':', 1)[1]))
    if 'no_files' in faults:
        print('Could not save results aggregated', file=sys.stderr)
        return 0
    task = a.tasks
    t = C.TASKS[task]
    mdir = Path(os.environ['FAKE_LM_EVAL_MAPPING'])
    with open(mdir / f'MAPPING_{task}.csv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    configs = json.loads((mdir / 'TASK_CONFIGS.json').read_text(encoding='utf-8'))
    scores = {}
    if os.environ.get('FAKE_LM_EVAL_SCORES'):
        scores = json.loads(Path(os.environ['FAKE_LM_EVAL_SCORES']).read_text()).get(task, {})
    n_total = t['n']
    n = n_total if a.limit is None else int(float(a.limit))
    model_args = a.model_args or ''
    if 'wrong_model_args' in faults:
        model_args += ',extra=1'
    name = ''
    for prefix in ('peft=', 'delta=', 'pretrained=', 'model=', 'path=', 'engine='):
        if prefix in model_args:
            name = model_args.split(prefix)[1].split(',')[0]
            break
    out = Path(a.output_path) / C.sanitize_model_name(name)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(n):
        r = rows[i]
        doc = dict(zip(C.KEY_FIELDS[t['dataset']], json.loads(r['key_json'])))
        if 'wrong_key' in faults and i == 3:
            doc[C.KEY_FIELDS[t['dataset']][0]] = 'changed'
        s = dict(doc_id=i, doc=doc, target='', arguments={}, resps=[], filtered_resps=[], filter=t['filter'],
                 metrics=list(t['metrics']), doc_hash=doc_hash_of(doc) if 'wrong_key' in faults and i == 3
                 else r['doc_hash'], prompt_hash=r['prompt_hash'], target_hash=r['target_hash'])
        for m in t['metrics']:
            s[m] = float(scores.get(m, [0.0] * n_total)[i])
        samples.append(s)
    if 'nonbinary' in faults:
        samples[5][t['metric']] = 0.5
    if 'wrong_filter' in faults:
        samples[6]['filter'] = 'other'
    if 'doc_altered' in faults:
        samples[8]['doc'] = dict(samples[8]['doc'], note='changed')
    if 'extra_item' in faults:
        samples.append(dict(samples[0], doc_id=n))
    if 'leak_token' in faults:
        samples[2]['resps'] = [[token]]
    if 'wrong_doc_hash' in faults:
        samples[7]['doc_hash'] = '0' * 64
    if 'duplicate_doc' in faults:
        samples.insert(10, dict(samples[9]))
    if 'missing_doc' in faults:
        del samples[11]
    if 'truncate' in faults:
        samples = samples[:len(samples) // 2]
    task_hash = hashlib.sha256(''.join(s['doc_hash'] + s['prompt_hash'] + s['target_hash']
                                       for s in samples).encode()).hexdigest()
    if 'wrong_task_hash' in faults:
        task_hash = '1' * 64
    config = json.loads(json.dumps(configs[task]))
    config['metadata'] = (config.get('metadata') or {}) | R.parse_model_args(model_args)  # as the harness does
    if 'wrong_revision' in faults:
        config['dataset_kwargs']['revision'] = 'main'
    agg = {'alias': task}
    for m in t['metrics']:
        vals = [s[m] for s in samples]
        agg[f"{m},{t['filter']}"] = sum(vals) / len(vals) if vals else 0.0
        agg[f"{m}_stderr,{t['filter']}"] = 0.0
    if 'wrong_aggregate' in faults:
        agg[f"{t['metric']},{t['filter']}"] += 0.01
    seeds = [int(x) for x in (a.seed or '0,1234,1234,1234').split(',')]
    if 'wrong_seed' in faults:
        seeds[0] = 1
    res = {'results': {task: agg}, 'group_subtasks': {task: []}, 'configs': {task: config},
           'versions': {task: 3.0}, 'n-shot': {task: 0}, 'higher_is_better': {task: {m: True for m in t['metrics']}},
           'n-samples': {task: {'original': n_total, 'effective': n}},
           'config': {'model': a.model, 'model_args': model_args, 'batch_size': a.batch_size, 'batch_sizes': [],
                      'device': a.device, 'use_cache': None, 'limit': None if a.limit is None else float(a.limit),
                      'bootstrap_iters': 100000, 'gen_kwargs': None, 'random_seed': seeds[0], 'numpy_seed': seeds[1],
                      'torch_seed': seeds[2], 'fewshot_seed': seeds[3]},
           'git_hash': None, 'task_hashes': {task: task_hash}, 'model_name': name,
           'model_name_sanitized': C.sanitize_model_name(name)}
    if 'wrong_batch_size' in faults:
        res['config']['batch_size'] = '16'
    if 'set_limit' in faults:
        res['config']['limit'] = 100.0
    if 'wrong_version' in faults:
        res['versions'][task] = 2.0
    if 'wrong_shots' in faults:
        res['n-shot'][task] = 5
    if 'extra_task' in faults:
        res['results']['other_task'] = dict(agg)
    if 'wrong_n_samples' in faults:
        res['n-samples'][task] = {'original': n_total + 1, 'effective': n}
    stamp = datetime.datetime.now().isoformat().replace(':', '-')
    if 'no_results' not in faults:
        (out / f'results_{stamp}.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    with open(out / f'samples_{task}_{stamp}.jsonl', 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    if 'extra_file' in faults:
        (out / 'notes.txt').write_text('extra')
    if a.show_config:
        print(json.dumps(res['config'], indent=2))
    return 1 if 'exit1' in faults else 0


if __name__ == '__main__':
    sys.exit(main())
