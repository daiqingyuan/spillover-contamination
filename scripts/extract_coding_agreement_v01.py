"""Writes the agreement statistics of the first round of the two codings of the prevalence study as a record of its own.

scripts/compare_prevalence_coding_v01.py compared the two codings of round 1 (dataset level) and wrote
evidence/prevalence_v01/coding_v01/comparison_round1_v01/COMPARE_round1_v01.json: the agreement statistics and, item by
item, every disagreement with the evidence and notes of both coders. This script copies the statistics unchanged, with the
SHA-256 of the comparison and the names and SHA-256 of the files it compared, into
evidence/prevalence_v01/coding_agreement_v01/AGREEMENT_round1_v01.json. Appendix H of the JMLR manuscript reports three of
the statistics: entries that share a source (partition_pairs_of_entries), the status of a source in a model's corpus per
entry and model (status_per_entry_and_model) and the class of the measured variable per entry (variable_class_per_entry).

Usage (project root): python3 -I -B scripts/extract_coding_agreement_v01.py [--source FILE] [--out FILE]
Refuses to write over an existing output.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'evidence/prevalence_v01/coding_v01/comparison_round1_v01/COMPARE_round1_v01.json'
OUT = 'evidence/prevalence_v01/coding_agreement_v01/AGREEMENT_round1_v01.json'
REPORTED = {
    'partition_pairs_of_entries': 'pairs of the 178 benchmark entries: whether the two entries share a source',
    'status_per_entry_and_model': "per entry and model: the status of the entry's source in the model's training corpus",
    'variable_class_per_entry': 'per entry: the class of the measured variable',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, default=ROOT / SOURCE)
    ap.add_argument('--out', type=Path, default=ROOT / OUT)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f'The output exists and is not written again: {a.out}')
    comp = json.loads(a.source.read_text(encoding='utf-8'))
    stats = comp['stats']
    for key in REPORTED:
        if not {'n', 'agreement', 'kappa'} <= set(stats.get(key, {})):
            sys.exit(f'The comparison has no complete statistic {key}')
    try:
        source = a.source.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        source = a.source.name
    record = dict(
        record='prevalence_coding_agreement_round1_v01',
        created_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        script='scripts/extract_coding_agreement_v01.py', script_sha256=sha256(__file__),
        source=source, source_sha256=sha256(a.source),
        source_script='scripts/compare_prevalence_coding_v01.py', source_script_sha256=comp.get('script_sha256'),
        compared={k: comp[k] for k in ('first', 'second', 'blank') if k in comp},
        reported_in_appendix_h=REPORTED,
        note=('Percent agreement and Cohen kappa, as the comparison computed them (descriptive). The item-by-item lists '
              'of the comparison and the two codings are not part of this record.'),
        stats=stats,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    for key in REPORTED:
        s = stats[key]
        print(f"{key}: n {s['n']}, agreement {s['agreement']}, kappa {s['kappa']}")
    print('written:', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
