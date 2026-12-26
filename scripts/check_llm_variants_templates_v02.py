"""Comparison of the problem templates of the confirmatory experiment of the language-model variants study with GSM8K, with
the 100 templates of the first module and among themselves (draft; frozen with the design of the confirmatory experiment).

The question of every template (instance 0, scripts/llm_variants_templates_v02.py) is compared with every GSM8K problem
(train.jsonl and test.jsonl of the repository grade-school-math, the data of Cobbe et al. 2021), with both wordings of the 100
templates of the first module (instance 0) and with the question of every other template of this module. The comparison is
that of scripts/check_llm_variants_templates_v01.py, whose functions and limits are used unchanged: texts are lower-cased,
numbers are replaced by one symbol and the first names of the name lists by another; per pair, the share of the word 4-grams
of the question that occur in the other text and the longest run of consecutive tokens common to both. A template passes when,
against every single text, the share is at most MAX_SHARE and the run at most MAX_RUN tokens.

Usage: python3 scripts/check_llm_variants_templates_v02.py --gsm8k DIR --out FILE
DIR holds train.jsonl and test.jsonl; FILE is written once.
"""
from difflib import SequenceMatcher
from pathlib import Path
import argparse, hashlib, json, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_llm_variants_templates_v01 as CK
import llm_variants_templates_v01 as T1
import llm_variants_templates_v02 as T2

MAX_SHARE, MAX_RUN = CK.MAX_SHARE, CK.MAX_RUN


def pair(a, b):
    """(share of the 4-grams of a that occur in b, longest common run; 3 when no 4-gram is shared)."""
    ga, gb = CK.grams(a), CK.grams(b)
    run = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size if ga & gb else 3
    return len(ga & gb) / max(1, len(ga)), run


def compare(folder):
    folder, questions, shas = Path(folder), [], {}
    for name in CK.FILES:
        data = (folder / name).read_bytes()
        shas[name] = hashlib.sha256(data).hexdigest()
        questions += [json.loads(line)['question'] for line in data.decode().splitlines() if line.strip()]
    problems = [CK.tokens(q) for q in questions]
    problem_grams = [CK.grams(p) for p in problems]
    new = {n: CK.tokens(T2.instance(n, 0)['q1']) for n in sorted(T2.BY_NUMBER)}
    old = {f'{m}/{w}': CK.tokens(T1.instance(m, 0)[w]) for m in sorted(T1.BY_NUMBER) for w in ('q1', 'q2')}
    rows = []
    for n, toks in new.items():
        share, run = CK.closest(toks, problems, problem_grams)
        others = [pair(toks, t) for t in old.values()] + [pair(toks, t) for m, t in new.items() if m != n]
        own_share, own_run = max(s for s, _ in others), max(r for _, r in others)
        rows.append(dict(template=n, gsm8k_share=round(share, 4), gsm8k_run=run, templates_share=round(own_share, 4), templates_run=own_run,
                         passed=bool(max(share, own_share) <= MAX_SHARE and max(run, own_run) <= MAX_RUN)))
    return dict(record_id='llm_variants_templates_comparison_v02', templates_sha256=T2.source_sha256(), first_module_sha256=T1.source_sha256(), gsm8k_files=shas,
                gsm8k_questions=len(questions), templates=len(rows), max_share_allowed=MAX_SHARE, max_run_allowed=MAX_RUN,
                largest_share_with_gsm8k=max(r['gsm8k_share'] for r in rows), longest_run_with_gsm8k=max(r['gsm8k_run'] for r in rows),
                largest_share_with_another_template=max(r['templates_share'] for r in rows), longest_run_with_another_template=max(r['templates_run'] for r in rows),
                failed=[r for r in rows if not r['passed']], all_passed=all(r['passed'] for r in rows), rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--gsm8k', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit('Output exists: ' + str(out))
    result = compare(a.gsm8k)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
