#!/usr/bin/env python3
"""Run the engineering gate of every candidate family on CPU and write the record of the runs.

For each candidate, in the interpreter of its environment (one environment per package set), this runs the self-test of
the station adapters and the family's forecast-setting check through scripts/blind_families_adapters_v02.py, on synthetic
series only, offline, from a Hugging Face cache that holds the pinned model files. Before the runs, the model files in the
cache are compared with the sizes and SHA-256 values of the design, and the packages of each environment with the
package lists of the design (every package but torch, whose CPU build of the same version stands in for the CUDA build).
The record holds the output of both runs, the six checks of the gate, the full package list of each environment, and
the hashes of the two adapter modules.

    python3 -I -B scripts/collect_blind_families_cpu_gates_v02.py --hf-home DIR \
        --env tmoe=/path/to/python --env flow=/path/to/python --env t0=/path/to/python --out RECORD.json
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = ROOT / 'scripts/blind_families_adapters_v02.py'
BASE = ROOT / 'scripts/tpami_model_adapters_v01.py'
DESIGN = ROOT / 'protocol/blind_families_design_v02.json'
REL_TOL = 1e-5
LIST_PACKAGES = ("import importlib.metadata as m, json, platform, sys\n"
                 "print(json.dumps(dict(python=platform.python_version(), packages=sorted({d.metadata['Name'].lower().replace('_', '-') + '==' + d.version "
                 "for d in m.distributions()}))))")


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def run(py, args, env):
    r = subprocess.run([str(py), '-B', *args], capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit('a run failed: ' + ' '.join(args) + '\n' + r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hf-home', type=Path, required=True)
    ap.add_argument('--env', action='append', required=True, help='NAME=INTERPRETER, once per environment')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit('the record exists already')
    pys = dict(x.split('=', 1) for x in a.env)
    d = json.loads(DESIGN.read_text())
    FAMILY_ENV = {f: name for name, spec in d['environments'].items() for f in spec['families']}
    PINS = {f: (d['pins'][f]['repo'], d['pins'][f]['revision']) for f in d['candidates']}
    if sorted(pys) != sorted(d['environments']) or sorted(FAMILY_ENV) != sorted(PINS):
        raise SystemExit('give one interpreter for each of: ' + ', '.join(sorted(d['environments'])))
    expected = d['model_files']
    checked = {}
    for fam, (repo, rev) in PINS.items():
        snap = a.hf_home / 'hub' / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
        checked[fam] = {}
        for name, (size, digest) in expected[fam].items():
            path = snap / name
            if not path.is_file() or path.stat().st_size != size or sha(path) != digest:
                raise SystemExit(f'model file differs from its pin: {fam} {name}')
            checked[fam][name] = [size, digest]
    env = dict(os.environ, HF_HOME=str(a.hf_home), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'scripts'))
    environments = {name: run(py, ['-c', LIST_PACKAGES], env) for name, py in sorted(pys.items())}
    torch_version = d['torch']['pin'].split('==')[1].split('+')[0]
    for name, spec in d['environments'].items():
        have = {p for p in environments[name]['packages'] if p.split('==')[0] not in ('torch', 'pip')}
        torch_here = [p for p in environments[name]['packages'] if p.split('==')[0] == 'torch']
        if have != set(spec['packages']) | set(spec['no_deps']) or len(torch_here) != 1 or torch_here[0].split('==')[1].split('+')[0] != torch_version:
            raise SystemExit(f'the packages of environment {name} differ from the design: ' + ', '.join(sorted(have ^ (set(spec['packages']) | set(spec['no_deps'])))[:8]))
    families = {}
    for fam in PINS:
        py = pys[FAMILY_ENV[fam]]
        st = run(py, [str(ADAPTERS), fam, '--device', 'cpu'], env)
        ck = run(py, [str(ADAPTERS), fam, '--device', 'cpu', '--check'], env)
        checks = dict(equivalence_within_tolerance=bool(st['equivalence']['max_rel'] <= REL_TOL),
                      losses_finite=bool(all(isinstance(x, float) and x == x and abs(x) != float('inf') for x in st['losses']) and len(st['losses']) == 6),
                      bitwise_repeat=bool(st['bitwise_repeat'] is True),
                      loss_after_six_steps_below_the_first=bool(st['losses'][-1] < st['losses'][0]),
                      official_forecast_changed=bool(st['median_change_max_rel'] > 0),
                      forecast_setting_check=bool(ck['ok'] and ck['finite']))
        families[fam] = dict(environment=FAMILY_ENV[fam], repo=PINS[fam][0], revision=PINS[fam][1], selftest=st, forecast_setting_check=ck,
                             checks=checks, gate_passed=all(checks.values()))
    record = dict(id='blind_families_engineering_gates_cpu_v02', created_utc=datetime.now(timezone.utc).isoformat(),
                  device='cpu', machine=platform.machine(), system=platform.system(),
                  data='synthetic series only (tpami_model_adapters_v01.synthetic); six steps at learning rate 1e-5, batch 8',
                  equivalence_tolerance=REL_TOL, adapters=dict(path='scripts/blind_families_adapters_v02.py', sha256=sha(ADAPTERS)),
                  base_adapters=dict(path='scripts/tpami_model_adapters_v01.py', sha256=sha(BASE)),
                  model_files=checked, environments=environments, families=families, all_gates_passed=all(f['gate_passed'] for f in families.values()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({f: dict(gate_passed=v['gate_passed'], max_rel=v['selftest']['equivalence']['max_rel'], losses=[v['selftest']['losses'][0], v['selftest']['losses'][-1]],
                              change=v['selftest']['median_change_max_rel']) for f, v in families.items()}, indent=1))
    print({k: len(v['packages']) for k, v in environments.items()})


if __name__ == '__main__':
    main()
