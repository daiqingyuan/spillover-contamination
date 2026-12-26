#!/usr/bin/env python3
"""Projection scenarios of the prevalence study (design, projection.scenarios; design text v06, section 6): one scenario per
measurement of this study that produced the sibling spillover ratio by similarity stratum, labelled by domain, model
family, training policy and batch, never combined. A measurement is a cell bins.scaled_mae.<policy>.<batch> of the frozen
descriptive analyses: the Wikipedia main grid (evidence/tpami_main_wiki_v01/<family>/RESULT.json) and the station domains
(evidence/tpami_domain_v01/<domain>/<family>/RESULT.json); the metric is the primary one of those analyses (scaled_mae);
every policy and every batch set the result holds is taken. The strata are the bins of the base analysis plan, the same as
the prevalence design's (r < 0.3, 0.3 <= r < 0.6, r >= 0.6, same measure); lambda_sib of a stratum is its 95% world-bootstrap
interval [lower, upper], signed; a stratum whose ratio is undefined has no coefficient (null).

Usage (project root): python3 scripts/make_prevalence_projection_scenarios_v01.py OUT.json
OUT.json holds the list the aggregation reads (domain, family, policy, batch, lambda_sib) and, per scenario, its source file
with SHA-256; created exclusively."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
SOURCES = (('wikipedia', 'evidence/tpami_main_wiki_v01/{family}/RESULT.json', 'passed_tpami_main_wiki_descriptive_analysis'),
           ('usgs', 'evidence/tpami_domain_v01/usgs/{family}/RESULT.json', 'passed_tpami_domain_descriptive_analysis'),
           ('ghcn', 'evidence/tpami_domain_v01/ghcn/{family}/RESULT.json', 'passed_tpami_domain_descriptive_analysis'))
METRIC = 'scaled_mae'
BINS = ('r<0.3', '0.3<=r<0.6', 'r>=0.6')


class ScenarioError(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise ScenarioError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coefficient(cell):
    ls = (cell or {}).get('lambda_sib') or {}
    iv = ls.get('interval')
    if ls.get('point') is None or iv is None or any(v is None for v in iv):
        return None
    lo, hi = float(iv[0]), float(iv[1])
    require(lo <= hi, 'Interval ends out of order')
    return [lo, hi]


def scenarios(root=ROOT, sources=SOURCES, families=FAMILIES):
    out, files = [], {}
    for domain, pattern, status in sources:
        for family in families:
            rel = pattern.format(family=family)
            r = json.loads((Path(root) / rel).read_text(encoding='utf-8'))
            require(r.get('status') == status, f'{rel}: status {r.get("status")}')
            require(r.get('family') in (None, family), f'{rel}: family {r.get("family")}')
            files[rel] = sha(Path(root) / rel)
            for policy, by_batch in r['bins'][METRIC].items():
                for batch, cell in by_batch.items():
                    bins = cell['bins']
                    require(tuple(bins) == BINS, f'{rel} {policy} {batch}: bins {tuple(bins)}')
                    out.append(dict(domain=domain, family=family, policy=policy, batch=batch,
                                    lambda_sib={str(k): coefficient(bins[b]) for k, b in enumerate(BINS)},
                                    source=dict(path=rel, cell=f'bins.{METRIC}.{policy}.{batch}')))
    return out, files


def main(out, root=ROOT):
    require(not Path(out).exists(), f'{out} exists')
    sc, files = scenarios(root)
    rec = dict(record_id='prevalence_projection_scenarios_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               files=files, scenarios=len(sc))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(sc, ensure_ascii=False, indent=1) + '\n')
    meta = Path(out).with_name(Path(out).stem + '_SOURCES.json')
    with open(meta, 'x', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    return sc, rec


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 1:
        sc, rec = main(a[0])
        print(rec['scenarios'], 'scenarios from', len(rec['files']), 'results')
    else:
        print(__doc__)
