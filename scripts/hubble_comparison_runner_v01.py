"""Run one model-task pair of the Hubble comparison evaluation, check its outputs and keep a manifest.

Design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 3: the runner of the registered evaluation
(scripts/hubble_eval_runner_v02.py, design osf.io/c9y82, section 3), unchanged except that it reads the models of
the comparison design and their files (scripts/hubble_comparison_common_v01.py).

One call of the harness per model and task. Each call writes to a new local directory; after the call the runner
checks the outputs (completion check, section 3 of the design), copies them to a new attempt directory on persistent
storage, reads every copied file back and compares its SHA-256, and only then writes the manifest beside the attempt
directory. A pair counts as done when exactly one attempt has a manifest with status "complete", the files on disk are
exactly the files of that manifest with the same SHA-256, and the completion check passes again on them. A manifest that
is not a JSON object of the expected structure (null, a list, a missing or mistyped field, an unsafe file name) makes
its attempt invalid. Before a new attempt, every other attempt directory, manifest or stray file of the pair is moved
aside, never overwritten or deleted. When the process runs with a Hugging Face token (environment variable HF_TOKEN),
every file of a call is searched for the token before anything is copied; an occurrence is replaced by a placeholder and
the call fails its completion check.

    python -I scripts/hubble_comparison_runner_v01.py run --root <persistent root> --work <local scratch> --role 1b500b_p \
        --task popqa_hubble --harness <python> -m lm_eval --task-dir <copied task directory> --mapping <mapping directory>
    python -I scripts/hubble_comparison_runner_v01.py status --root <persistent root> --mapping <mapping directory>

Standard library only.
"""
import argparse
import datetime
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402

MANIFEST_VERSION = 'hubble_comparison_runner_v01'
DEFAULT_TIMEOUT_S = 43200
ATTEMPT_RE = re.compile(r'attempt_\d{8}T\d{6}_\d{6}Z_[0-9a-f]{6}')
HEX64 = re.compile(r'[0-9a-f]{64}')


class SaveError(RuntimeError):
    """The copy on persistent storage differs from the local outputs."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='microseconds')


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


# ----------------------------------------------------------------------------------------------------------- models
def model_spec(kind, role=None, path=None, dtype='bfloat16', device=C.DEVICE, limit=None):
    """kind 'hubble': one of the pinned models of the comparison design; 'dummy': the harness's dummy model (no network weights);
    'local': a model directory on disk (used only for the format check with a randomly initialised model)."""
    if kind == 'hubble':
        m = C.MODELS[role]
        return dict(kind=kind, role=role, model='hf', model_args=C.model_args(role), device=device, limit=limit,
                    repo=m['repo'], commit=m['commit'], weights_sha256=C.weights_sha256(role))
    if kind == 'dummy':
        return dict(kind=kind, role=role, model='dummy', model_args='', device=device, limit=limit)
    if kind == 'local':
        return dict(kind=kind, role=role, model='hf', model_args=f'pretrained={path},dtype={dtype}', device=device,
                    limit=limit)
    raise ValueError(kind)


def model_name_from_args(model_args):
    """Same rule as GeneralConfigTracker._get_model_name of the pinned harness."""
    for prefix in ('peft=', 'delta=', 'pretrained=', 'model=', 'path=', 'engine='):
        if prefix in model_args:
            return model_args.split(prefix)[1].split(',')[0]
    return ''


def build_command(harness, task, task_dir, out_dir, spec):
    cmd = list(harness) + ['--model', spec['model']]
    if spec['model_args']:
        cmd += ['--model_args', spec['model_args']]
    cmd += ['--tasks', task, '--include_path', str(task_dir), '--device', spec['device'],
            '--batch_size', C.BATCH_SIZE, '--seed', C.SEED_ARG, '--output_path', str(out_dir),
            '--write_out', '--show_config', '--log_samples']
    if spec['limit'] is not None:
        cmd += ['--limit', str(spec['limit'])]
    return cmd


# ---------------------------------------------------------------------------------------------------------- mapping
def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def doc_hash_of(doc):
    """lm_eval.evaluator: hash_string(json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False))."""
    def handle(o):
        if isinstance(o, set):
            return list(o)
        return str(o)
    return C.sha256_bytes(json.dumps(doc, indent=2, default=handle, ensure_ascii=False).encode('utf-8'))


def handle_arg_string(arg):
    """Same rule as lm_eval.utils.handle_arg_string at the pinned commit."""
    if arg.lower() == 'true':
        return True
    if arg.lower() == 'false':
        return False
    if arg.isnumeric():
        return int(arg)
    try:
        return float(arg)
    except ValueError:
        return arg


def parse_model_args(model_args):
    """Same rule as lm_eval.utils.simple_parse_args_string at the pinned commit."""
    model_args = (model_args or '').strip()
    if not model_args:
        return {}
    return {kv[0]: handle_arg_string('='.join(kv[1:])) for kv in [a.split('=') for a in model_args.split(',') if a]}


def expected_task_config(frozen_config, model_args):
    """The harness merges the parsed model arguments into the metadata of every task configuration
    (lm_eval/__main__.py and lm_eval/tasks/__init__.py at the pinned commit); the rest is the frozen configuration."""
    cfg = json.loads(json.dumps(frozen_config))
    cfg['metadata'] = (cfg.get('metadata') or {}) | parse_model_args(model_args)
    return cfg


def load_mapping(mapping_dir):
    """Read the frozen item mapping and check every file against MAPPING_MANIFEST.json."""
    mapping_dir = Path(mapping_dir)
    manifest = json.loads((mapping_dir / 'MAPPING_MANIFEST.json').read_text(encoding='utf-8'))
    for name, digest in manifest['files'].items():
        if C.sha256_file(mapping_dir / name) != digest:
            raise RuntimeError(f'mapping file differs from its manifest: {name}')
    import csv
    rows = {}
    for task in C.TASK_ORDER:
        with open(mapping_dir / f'MAPPING_{task}.csv', newline='', encoding='utf-8') as f:
            task_rows = list(csv.DictReader(f))
        for i, r in enumerate(task_rows):
            if int(r['doc_id']) != i:
                raise RuntimeError(f'mapping of {task} is not in doc_id order')
            for k in ('doc_id', 'unit', 'own_level', 'pair_level', 'h3b'):
                r[k] = int(r[k])
        if len(task_rows) != C.TASKS[task]['n']:
            raise RuntimeError(f'mapping of {task} has {len(task_rows)} rows')
        rows[task] = task_rows
    configs = json.loads((mapping_dir / 'TASK_CONFIGS.json').read_text(encoding='utf-8'))
    return dict(manifest=manifest, rows=rows, configs=configs)


def expected_task_hash(task_rows, n):
    return C.sha256_bytes(''.join(r['doc_hash'] + r['prompt_hash'] + r['target_hash'] for r in task_rows[:n]).encode())


# --------------------------------------------------------------------------------------------------- completion check
def check_outputs(out_dir, task, spec, mapping, exit_code):
    """Completion check of one call. Returns dict(passed, criteria=[{name, passed, detail}])."""
    crit = []

    def add(name, ok, detail=''):
        crit.append(dict(name=name, passed=bool(ok), detail=str(detail)[:600]))
        return bool(ok)

    def done():
        return dict(passed=all(c['passed'] for c in crit) and len(crit) > 0, criteria=crit)

    t = C.TASKS[task]
    n_total = t['n']
    n = n_total if spec['limit'] is None else min(int(spec['limit']), n_total)
    task_rows = mapping['rows'][task]
    add('exit_code_zero', exit_code == 0, exit_code)
    out_dir = Path(out_dir)
    base = out_dir / C.sanitize_model_name(model_name_from_args(spec['model_args']))
    files = sorted(p for p in out_dir.rglob('*') if p.is_file()) if out_dir.exists() else []
    results = [p for p in files if p.parent == base and re.fullmatch(r'results_.+\.json', p.name)]
    samples = [p for p in files if p.parent == base and re.fullmatch(r'samples_' + re.escape(task) + r'_.+\.jsonl',
                                                                     p.name)]
    others = [p for p in files if p not in results and p not in samples]
    ok = add('one_aggregated_results_file', len(results) == 1, [p.name for p in results])
    ok &= add('one_per_item_samples_file', len(samples) == 1, [p.name for p in samples])
    add('no_other_output_files', not others, [str(p.relative_to(out_dir)) for p in others])
    if not ok:
        return done()
    try:
        res = json.loads(results[0].read_text(encoding='utf-8'))
    except Exception as exc:  # noqa: BLE001
        add('aggregated_results_readable', False, repr(exc))
        return done()
    add('aggregated_results_readable', True)
    cfg = res.get('config', {})
    add('model_and_model_args', cfg.get('model') == spec['model'] and cfg.get('model_args') == spec['model_args'],
        (cfg.get('model'), cfg.get('model_args')))
    lim = cfg.get('limit')
    settings_ok = (cfg.get('batch_size') == C.BATCH_SIZE and cfg.get('device') == spec['device']
                   and (cfg.get('random_seed'), cfg.get('numpy_seed'), cfg.get('torch_seed'), cfg.get('fewshot_seed'))
                   == (0, 1234, 1234, 1234) and cfg.get('gen_kwargs') is None and cfg.get('use_cache') is None
                   and ((spec['limit'] is None and lim is None) or
                        (spec['limit'] is not None and lim is not None and float(lim) == float(spec['limit']))))
    add('run_settings', settings_ok, {k: cfg.get(k) for k in ('batch_size', 'device', 'random_seed', 'numpy_seed',
                                                              'torch_seed', 'fewshot_seed', 'gen_kwargs', 'limit')})
    add('only_this_task', set(res.get('results', {})) == {task} and set(res.get('configs', {})) == {task},
        sorted(res.get('results', {})))
    add('task_config_identical', canonical_json(res.get('configs', {}).get(task)) ==
        canonical_json(expected_task_config(mapping['configs'][task], spec['model_args'])),
        'configs[task] compared with TASK_CONFIGS.json, metadata merged with the model arguments')
    add('dataset_revision', ((res.get('configs', {}).get(task) or {}).get('dataset_kwargs') or {}).get('revision') ==
        C.DATASETS[t['dataset']]['revision'])
    add('version_and_shots', res.get('versions', {}).get(task) == 3.0 and res.get('n-shot', {}).get(task) == 0,
        (res.get('versions', {}).get(task), res.get('n-shot', {}).get(task)))
    add('item_count_in_results', res.get('n-samples', {}).get(task) == {'original': n_total, 'effective': n},
        res.get('n-samples', {}).get(task))
    add('task_hash', res.get('task_hashes', {}).get(task) == expected_task_hash(task_rows, n),
        res.get('task_hashes', {}).get(task))
    # per-item samples
    metric_names = list(t['metrics'])
    sums = {m: 0.0 for m in metric_names}
    seen = set()
    problems = []
    n_lines = 0
    try:
        with open(samples[0], encoding='utf-8', newline='\n') as f:
            for line in f:
                n_lines += 1
                s = json.loads(line)
                i = s.get('doc_id')
                if not isinstance(i, int) or i < 0 or i >= n:
                    problems.append(f'doc_id out of range: {i}')
                    continue
                if i in seen:
                    problems.append(f'duplicate doc_id {i}')
                    continue
                seen.add(i)
                row = task_rows[i]
                if (s.get('doc_hash'), s.get('prompt_hash'), s.get('target_hash')) != (
                        row['doc_hash'], row['prompt_hash'], row['target_hash']):
                    problems.append(f'hashes differ from the mapping at doc_id {i}')
                doc = s.get('doc')
                if not isinstance(doc, dict) or doc_hash_of(doc) != s.get('doc_hash'):
                    problems.append(f'saved document does not reproduce its doc_hash at doc_id {i}')
                elif canonical_json([doc.get(k) for k in C.KEY_FIELDS[t['dataset']]]) != row['key_json']:
                    problems.append(f'key fields differ from the mapping at doc_id {i}')
                if s.get('filter') != t['filter'] or s.get('metrics') != metric_names:
                    problems.append(f'filter or metric list differs at doc_id {i}')
                for m in metric_names:
                    v = s.get(m)
                    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                        problems.append(f'metric {m} missing or not finite at doc_id {i}')
                        continue
                    if m in ('acc', 'acc_norm', 'acc_mutual_info', 'exact_match') and v not in (0, 1):
                        problems.append(f'metric {m} not 0 or 1 at doc_id {i}')
                    sums[m] += float(v)
                if len(problems) > 50:
                    break
    except Exception as exc:  # noqa: BLE001
        problems.append('samples file unreadable: ' + repr(exc))
    add('item_count_in_samples', n_lines == n, n_lines)
    add('doc_ids_complete_and_unique', len(seen) == n and seen == set(range(n)), f'{len(seen)} distinct of {n}')
    add('items_match_mapping', not problems, problems[:10])
    agg = res.get('results', {}).get(task, {})
    diffs = {}
    for m in metric_names:
        key = f"{m},{t['filter']}"
        if key not in agg or len(seen) != n or n == 0:
            diffs[m] = None
        else:
            diffs[m] = abs(float(agg[key]) - sums[m] / n)
    add('aggregates_equal_item_means', all(d is not None and d <= 1e-9 for d in diffs.values()), diffs)
    return done()


# ---------------------------------------------------------------------------------------------------- persistence
def pair_dir(root, role, task):
    return Path(root) / 'outputs' / role / task


def aside_dir(root, role, task):
    return Path(root) / 'moved_aside' / role / task


def file_table(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): dict(bytes=p.stat().st_size, sha256=C.sha256_file(p))
            for p in sorted(directory.rglob('*')) if p.is_file()}


def persist(local_dir, dest_dir, copy_file=shutil.copyfile):
    """Copy every file to a new directory and read each copy back; raise SaveError on any difference."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=False)
    table = file_table(local_dir)
    for rel, entry in table.items():
        d = dest_dir / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        copy_file(Path(local_dir) / rel, d)
        if not d.is_file() or d.stat().st_size != entry['bytes'] or C.sha256_file(d) != entry['sha256']:
            raise SaveError(f'read-back of the persistent copy differs: {rel}')
    if file_table(dest_dir) != table:
        raise SaveError('the persistent copy holds other files than the local outputs')
    return table


def safe_relative(name):
    """A plain relative POSIX path below the attempt directory."""
    if not isinstance(name, str) or not name or '\\' in name or '\x00' in name:
        return False
    parts = PurePosixPath(name).parts
    return not name.startswith('/') and all(x not in ('', '.', '..') for x in parts) and '/'.join(parts) == name


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def manifest_problem(m, role, task, attempt, mapping):
    """None for a manifest of the expected structure that names this pair, attempt and item mapping; else the reason."""
    if not isinstance(m, dict):
        return f'manifest malformed: {type(m).__name__} instead of an object'
    fields = dict(manifest_version=str, role=str, task=str, attempt=str, model_spec=dict, command=list, started_utc=str,
                  ended_utc=str, completion_check=dict, files=dict, status=str, runner_sha256=str,
                  mapping_manifest_sha256=str, written_utc=str)
    for key, typ in fields.items():
        if key not in m:
            return f'manifest malformed: {key} missing'
        if not isinstance(m[key], typ):
            return f'manifest malformed: {key} is {type(m[key]).__name__}'
    if not (isinstance(m.get('seconds'), (int, float)) and not isinstance(m.get('seconds'), bool)):
        return 'manifest malformed: seconds'
    if not (is_int(m.get('exit_code')) or m.get('exit_code') == 'timeout'):
        return 'manifest malformed: exit_code'
    if 'bundle_sha256' not in m or not (m['bundle_sha256'] is None or isinstance(m['bundle_sha256'], str)):
        return 'manifest malformed: bundle_sha256'
    if 'context' in m and not isinstance(m['context'], dict):
        return 'manifest malformed: context'
    if not all(isinstance(x, str) for x in m['command']):
        return 'manifest malformed: command'
    cc = m['completion_check']
    if not isinstance(cc.get('passed'), bool) or not isinstance(cc.get('criteria'), list) or not all(
            isinstance(c, dict) and isinstance(c.get('name'), str) and isinstance(c.get('passed'), bool)
            for c in cc['criteria']):
        return 'manifest malformed: completion_check'
    for name, entry in m['files'].items():
        if not safe_relative(name):
            return f'manifest malformed: file name {name!r}'
        if not (isinstance(entry, dict) and set(entry) == {'bytes', 'sha256'} and is_int(entry['bytes'])
                and entry['bytes'] >= 0 and isinstance(entry['sha256'], str) and HEX64.fullmatch(entry['sha256'])):
            return f'manifest malformed: entry of {name!r}'
    for key in ('runner_sha256', 'mapping_manifest_sha256'):
        if not HEX64.fullmatch(m[key]):
            return f'manifest malformed: {key}'
    if m['status'] not in ('complete', 'failed'):
        return f"manifest malformed: status {m['status']!r}"
    if m['status'] == 'complete' and not (m['exit_code'] == 0 and cc['passed'] is True):
        return 'manifest malformed: status complete without exit code 0 and a passed completion check'
    if (m['manifest_version'], m['role'], m['task'], m['attempt']) != (MANIFEST_VERSION, role, task, attempt):
        return 'manifest names another pair or attempt'
    if m['mapping_manifest_sha256'] != mapping['manifest_sha256']:
        return 'manifest names another item mapping'
    return None


def inspect_pair(root, role, task, mapping, expected_spec):
    """Classify every entry of a pair directory. Valid: manifest complete, files identical, check passes again."""
    pdir = pair_dir(root, role, task)
    report = dict(valid=[], invalid=[], stray=[])
    if not pdir.exists():
        return report
    entries = sorted(pdir.iterdir())
    attempt_dirs = [p for p in entries if p.is_dir() and ATTEMPT_RE.fullmatch(p.name)]
    manifests = {p.name[:-len('.manifest.json')]: p for p in entries
                 if p.is_file() and p.name.endswith('.manifest.json') and ATTEMPT_RE.fullmatch(
                     p.name[:-len('.manifest.json')])}
    known = set(attempt_dirs) | set(manifests.values())
    report['stray'] = [p.name for p in entries if p not in known]
    for d in attempt_dirs:
        reason = None
        m_path = manifests.get(d.name)
        if m_path is None:
            reason = 'no manifest'
        else:
            try:
                m = json.loads(m_path.read_text(encoding='utf-8'))
                readable = True
            except Exception as exc:  # noqa: BLE001
                readable, reason = False, 'manifest unreadable: ' + repr(exc)[:300]
            if readable:
                reason = manifest_problem(m, role, task, d.name, mapping)
                if reason is not None:
                    pass
                elif m['status'] != 'complete':
                    reason = f"status {m['status']}"
                elif m['model_spec'] != expected_spec:
                    reason = 'model or settings differ from the expected ones'
                elif file_table(d) != m['files']:
                    reason = 'files on disk differ from the manifest (missing, extra or changed)'
                else:
                    chk = check_outputs(d / 'lm_eval_output', task, expected_spec, mapping, m['exit_code'])
                    if not chk['passed']:
                        reason = 'completion check fails on the stored outputs'
        (report['invalid'] if reason else report['valid']).append(dict(attempt=d.name, reason=reason or ''))
    for name, p in manifests.items():
        if not (pdir / name).is_dir():
            report['invalid'].append(dict(attempt=name, reason='manifest without attempt directory'))
    return report


def move_aside(root, role, task, names):
    """Move the named entries of a pair directory to moved_aside/, under a new time-stamped directory."""
    pdir = pair_dir(root, role, task)
    dest = aside_dir(root, role, task) / ('moved_' + utc_stamp())
    moved = []
    for name in names:
        for p in (pdir / name, pdir / (name + '.manifest.json')):
            if p.exists():
                dest.mkdir(parents=True, exist_ok=True)
                os.replace(p, dest / p.name)
                moved.append(p.name)
    return moved


def run_harness(cmd, log_dir, timeout_s, env=None):
    """Run the harness in its own process group; stdout and stderr go to files. Returns (exit code, seconds)."""
    t0 = time.monotonic()
    with open(Path(log_dir) / 'stdout.log', 'wb') as out, open(Path(log_dir) / 'stderr.log', 'wb') as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, start_new_session=True, env=env)
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = 'timeout'
    return code, round(time.monotonic() - t0, 3)


def run_pair(root, work, role, task, spec, harness, task_dir, mapping, timeout_s=DEFAULT_TIMEOUT_S, env=None,
             copy_file=shutil.copyfile, before_manifest=None, extra_record=None):
    """Run one model-task pair unless it is already done. Returns a dict with the outcome."""
    rep = inspect_pair(root, role, task, mapping, spec)
    if len(rep['valid']) > 1:
        raise RuntimeError(f'{role}/{task}: more than one complete attempt; resolve by hand: {rep["valid"]}')
    if rep['valid']:
        other = [e['attempt'] for e in rep['invalid']] + rep['stray']
        moved = move_aside(root, role, task, other) if other else []
        return dict(role=role, task=task, outcome='already_done', attempt=rep['valid'][0]['attempt'], moved_aside=moved)
    moved = move_aside(root, role, task, [e['attempt'] for e in rep['invalid']] + rep['stray'])
    attempt = 'attempt_' + utc_stamp() + '_' + secrets.token_hex(3)
    local = Path(work) / role / task / attempt
    local.mkdir(parents=True, exist_ok=False)
    out_dir = local / 'lm_eval_output'
    cmd = build_command(harness, task, task_dir, out_dir, spec)
    started = utc_now()
    exit_code, seconds = run_harness(cmd, local, timeout_s, env=env)
    ended = utc_now()
    token = C.credential_from_env(env if env is not None else os.environ)
    held_token = C.remove_credential_tree(local, token)  # before any check, record or copy
    check = check_outputs(out_dir, task, spec, mapping, exit_code)
    check['criteria'].append(dict(name='no_credential_in_outputs', passed=not held_token,
                                  detail=str(held_token)[:600]))
    check['passed'] = check['passed'] and not held_token
    call = dict(role=role, task=task, attempt=attempt, command=cmd, started_utc=started, ended_utc=ended,
                seconds=seconds, exit_code=exit_code, completion_check=check)
    C.write_json_atomic(local / 'CALL.json', call)
    C.remove_credential(local / 'CALL.json', token)
    dest = pair_dir(root, role, task) / attempt
    files = persist(local, dest, copy_file=copy_file)
    if before_manifest is not None:
        before_manifest(dest)
    manifest = dict(manifest_version=MANIFEST_VERSION, role=role, task=task, attempt=attempt, model_spec=spec,
                    command=cmd, started_utc=started, ended_utc=ended, seconds=seconds, exit_code=exit_code,
                    completion_check=check, files=files, hugging_face_token=bool(token),
                    status='complete' if (exit_code == 0 and check['passed']) else 'failed',
                    runner_sha256=C.sha256_file(Path(__file__)),
                    mapping_manifest_sha256=mapping['manifest_sha256'],
                    bundle_sha256=os.environ.get('BUNDLE_SHA256'), written_utc=utc_now())
    if extra_record:
        manifest['context'] = extra_record
    m_path = pair_dir(root, role, task) / (attempt + '.manifest.json')
    if token and token in json.dumps(manifest):
        raise SaveError('the manifest would hold the Hugging Face token; it was not written')
    C.write_json_atomic(m_path, manifest)
    if json.loads(m_path.read_text(encoding='utf-8')) != json.loads(json.dumps(manifest)):
        raise SaveError('manifest read-back differs')
    shutil.rmtree(local)
    return dict(role=role, task=task, outcome=manifest['status'], attempt=attempt, moved_aside=moved,
                failed_criteria=[c for c in check['criteria'] if not c['passed']], exit_code=exit_code)


def load_mapping_with_hash(mapping_dir):
    mp = load_mapping(mapping_dir)
    mp['manifest_sha256'] = C.sha256_file(Path(mapping_dir) / 'MAPPING_MANIFEST.json')
    return mp


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--root', required=True)
    r.add_argument('--work', required=True)
    r.add_argument('--role', required=True)
    r.add_argument('--task', required=True, choices=C.TASK_ORDER)
    r.add_argument('--kind', default='hubble', choices=('hubble', 'dummy', 'local'))
    r.add_argument('--model-path')
    r.add_argument('--dtype', default='bfloat16')
    r.add_argument('--device', default=C.DEVICE)
    r.add_argument('--limit', type=int)
    r.add_argument('--task-dir', required=True)
    r.add_argument('--mapping', required=True)
    r.add_argument('--timeout-s', type=int, default=DEFAULT_TIMEOUT_S)
    r.add_argument('--harness', nargs=argparse.REMAINDER, required=True,
                   help='the harness command, e.g. <python> -m lm_eval (must come last)')
    s = sub.add_parser('status')
    s.add_argument('--root', required=True)
    s.add_argument('--mapping', required=True)
    s.add_argument('--roles', default=','.join(C.ROLE_ORDER))
    a = ap.parse_args()
    mapping = load_mapping_with_hash(a.mapping)
    if a.cmd == 'run':
        if a.kind == 'hubble' and a.role not in C.MODELS:
            raise SystemExit('unknown role ' + a.role)
        spec = model_spec(a.kind, role=a.role, path=a.model_path, dtype=a.dtype, device=a.device, limit=a.limit)
        if a.kind == 'hubble' and (a.limit is not None or a.device != C.DEVICE or a.dtype != 'bfloat16'):
            raise SystemExit('the models run on all items, on cuda:0, in bfloat16')
        out = run_pair(a.root, a.work, a.role, a.task, spec, a.harness, a.task_dir, mapping, timeout_s=a.timeout_s)
        print('RUNNER_RESULT ' + json.dumps(out))
        if out['outcome'] not in ('complete', 'already_done'):
            sys.exit(3)
    else:
        status = {}
        for role in a.roles.split(','):
            for task in C.TASK_ORDER:
                rep = inspect_pair(a.root, role, task, mapping, model_spec('hubble', role=role))
                status[f'{role}/{task}'] = dict(done=len(rep['valid']) == 1, **rep)
        print(json.dumps(status, indent=1))


if __name__ == '__main__':
    main()
