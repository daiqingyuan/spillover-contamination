"""Tests of the problem templates of the confirmatory experiment of the language-model variants study
(scripts/llm_variants_templates_v02.py)."""
import itertools
import re
from fractions import Fraction

import pytest

import llm_variants_templates_v01 as T1
import llm_variants_templates_v02 as T

NUMBERS = [t[0] for t in T.TEMPLATES]
N = 6
ANNOTATION = re.compile(r'<<([^<>=]+)=([^<>=]+)>>')
STOP = set('a an the of to in on at for and is are was were does do did how many much what each every per with that this it be has have had by from as into than then after their there'.split())


def content(text):
    """Words of a question without numbers and names (lower case)."""
    names = {n.lower() for n in T1.FEMALE + T1.MALE}
    return {w for w in re.findall(r'[a-z]+', text.lower()) if w not in names and w not in STOP}


def jaccard(a, b):
    return len(a & b) / len(a | b)


@pytest.fixture(scope='module')
def drawn():
    return {n: T.instances(n, N) for n in NUMBERS}


def test_256_templates_with_one_wording_and_two_to_four_steps():
    assert NUMBERS == list(range(T.FIRST, T.FIRST + T.COUNT)) == list(range(101, 357)) and not set(NUMBERS) & set(T1.BY_NUMBER)
    assert T.MASTER_SEED != T1.MASTER_SEED and T.T1 is T1
    for t in T.BY_NUMBER.values():
        assert t['persons'] in (1, 2) and t['q2'] == t['q1'] and t['q1'].rstrip().endswith('?')
        assert 2 <= len(t['solution']) <= 4 and all(len(T1.STEP.findall(s)) == 1 for s in t['solution']), t['number']      # one calculation per step
        slots = set(re.findall(r'\{(\w+)\}', t['q1']))
        assert set(t['integers']) <= slots and set(T1.PERSONS[:t['persons']]) <= slots, t['number']                       # every integer and person is in the question
        assert not re.search(r'\{t\d\}', t['q1']), t['number']                                                              # no computed value in a question
        used = set(re.findall(r'[a-z]\w*', ' '.join(e for s in t['solution'] for e, _ in T1.STEP.findall(s))))
        assert set(t['integers']) <= used, t['number']                                                                      # every integer enters the solution
        for spec in t['integers'].values():
            values = spec if isinstance(spec, list) else range(spec[0], spec[1] + 1, spec[2] if len(spec) > 2 else 1)
            assert len(values) >= 3 and min(values) >= 2, t['number']


def test_every_calculation_of_every_instance_is_right(drawn):
    for n, items in drawn.items():
        for it in items:
            found = ANNOTATION.findall(it['solution'])
            assert found, n
            for lhs, rhs in found:
                assert T1.evaluate(lhs) == Fraction(int(rhs)) and int(rhs) > 0, (n, lhs, rhs)
            assert it['solution'].splitlines()[-1] == f"#### {it['answer']}" and int(found[-1][1]) == it['answer']
            for text in (it['q1'], it['solution']):
                assert not re.search(r'[{}\[\]]', text), (n, text)
            tokens = re.findall(r'\d+', it['q1'])
            assert all(str(v) in tokens for v in it['integers'].values()), (n, it['q1'])
            assert all(name in it['q1'] for name in it['names']), (n, it['q1'])


def test_instances_of_a_template_differ_in_names_numbers_and_answer(drawn):
    for n, items in drawn.items():
        assert len({tuple(sorted(it['integers'].items())) for it in items}) == N
        for a, b in zip(items, items[1:]):
            assert not set(a['names']) & set(b['names']) and a['answer'] != b['answer'], n
            assert all(a['integers'][s] != b['integers'][s] for s in a['integers']), n      # another value in every number slot
            assert a['q1'] != b['q1'] and a['solution'] != b['solution']


def test_the_sibling_pair_has_no_value_one(drawn):
    for n, items in drawn.items():
        for it in items[:2]:                                                                # instances 0 and 1 are the units of the experiment
            assert all(int(rhs) > 1 for _, rhs in ANNOTATION.findall(it['solution'])), n
            assert all(v > 1 for v in it['integers'].values()), n


def test_templates_are_not_close_to_one_another_or_to_the_first_module(drawn):
    words = {n: content(items[0]['q1']) for n, items in drawn.items()}
    worst = max((jaccard(words[a], words[b]), a, b) for a, b in itertools.combinations(NUMBERS, 2))
    assert worst[0] < 0.5, worst
    old = {m: content(T1.instance(m, 0)['q1']) | content(T1.instance(m, 0)['q2']) for m in T1.BY_NUMBER}
    worst = max((jaccard(words[a], old[b]), a, b) for a in NUMBERS for b in old)
    assert worst[0] < 0.5, worst


def test_instances_are_reproducible_and_short_enough(drawn):
    assert T.instances(117, 3) == drawn[117][:3] and T.instance(264, 2) == drawn[264][2]
    longest = max(len(f"Question: {it['q1']} Answer: {it['solution']}") for items in drawn.values() for it in items)
    assert longest <= 1200, longest
