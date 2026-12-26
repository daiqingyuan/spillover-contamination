"""Comparison of the problem templates of the language-model variants study with GSM8K (draft; frozen with the design of
the calculation without training).

Every wording of every template (instance 0, scripts/llm_variants_templates_v01.py) is compared with every GSM8K problem
(train.jsonl and test.jsonl of the repository grade-school-math on GitHub, the data of Cobbe et al. 2021; 8,792 questions). Texts are lower-cased, numbers are
replaced by one symbol and the first names of the name lists by another. Per wording and GSM8K problem: the share of the
word 4-grams of the wording that occur in the problem, and the longest run of consecutive tokens common to both. A wording
passes when, against every single problem, the share is at most MAX_SHARE and the run at most MAX_RUN tokens. The limits
allow the stock phrases of the genre ("what is the total cost of the", "how much change does she get") and no more.

Usage: python3 scripts/check_llm_variants_templates_v01.py --gsm8k DIR --out FILE
DIR holds train.jsonl and test.jsonl; FILE is written once.
"""
from difflib import SequenceMatcher
from pathlib import Path
import argparse, hashlib, json, re, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_variants_templates_v01 as T

MAX_SHARE, MAX_RUN = 0.25, 8
FILES = ('train.jsonl', 'test.jsonl')
NAMES = {n.lower() for n in T.FEMALE + T.MALE}


def tokens(text):
    return ['#' if w.isdigit() else ('@' if w in NAMES else w) for w in re.findall(r'[a-z]+|\d+', text.lower())]


def grams(toks, n=4):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def closest(toks, problems, problem_grams):
    """(largest share of the 4-grams in one problem, longest common run with any of the problems that share a 4-gram)."""
    mine = grams(toks)
    shared = [len(mine & g) for g in problem_grams]
    run = max((SequenceMatcher(None, toks, problems[i], autojunk=False).find_longest_match(0, len(toks), 0, len(problems[i])).size
               for i, s in enumerate(shared) if s), default=3)
    return max(shared) / max(1, len(mine)), run


def compare(folder):
    folder, questions, shas = Path(folder), [], {}
    for name in FILES:
        data = (folder / name).read_bytes()
        shas[name] = hashlib.sha256(data).hexdigest()
        questions += [json.loads(line)['question'] for line in data.decode().splitlines() if line.strip()]
    problems = [tokens(q) for q in questions]
    problem_grams = [grams(p) for p in problems]
    rows = []
    for number in sorted(T.BY_NUMBER):
        item = T.instance(number, 0)
        for wording in ('q1', 'q2'):
            share, run = closest(tokens(item[wording]), problems, problem_grams)
            rows.append(dict(template=number, wording=wording, share=round(share, 4), run=run, passed=bool(share <= MAX_SHARE and run <= MAX_RUN)))
    return dict(record_id='llm_variants_templates_gsm8k_comparison_v01', templates_sha256=T.source_sha256(), gsm8k_files=shas,
                gsm8k_questions=len(questions), max_share_allowed=MAX_SHARE, max_run_allowed=MAX_RUN,
                largest_share=max(r['share'] for r in rows), longest_run=max(r['run'] for r in rows),
                wordings=len(rows), failed=[r for r in rows if not r['passed']], all_passed=all(r['passed'] for r in rows), rows=rows)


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
