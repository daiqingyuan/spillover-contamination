"""Tests of the problem templates of the language-model variants study (scripts/llm_variants_templates_v01.py)."""
import itertools
import re
from fractions import Fraction

import pytest

import llm_variants_templates_v01 as T

NUMBERS = [t[0] for t in T.TEMPLATES]
N = 6
ANNOTATION = re.compile(r'<<([^<>=]+)=([^<>=]+)>>')
STOP = set('a an the of to in on at for and is are was were does do did how many much what each every per with that this it be has have had by from as into than then after their there'.split())


def content(text):
    """Words of a question without numbers and names (lower case)."""
    names = {n.lower() for n in T.FEMALE + T.MALE}
    return {w for w in re.findall(r'[a-z]+', text.lower()) if w not in names and w not in STOP}


def jaccard(a, b):
    return len(a & b) / len(a | b)


@pytest.fixture(scope='module')
def drawn():
    return {n: T.instances(n, N) for n in NUMBERS}


def test_one_hundred_templates_with_two_wordings_and_two_to_four_steps():
    assert NUMBERS == list(range(1, 101))
    for t in T.BY_NUMBER.values():
        assert t['persons'] in (1, 2) and t['q1'] != t['q2'] and 1 <= len(t['solution']) <= 4
        steps = sum(len(T.STEP.findall(s)) for s in t['solution'])
        assert 2 <= steps <= 4, t['number']
        used = set(re.findall(r'\{(\w+)\}', t['q1'])) | set(re.findall(r'\{(\w+)\}', t['q2']))
        assert set(t['integers']) <= used, t['number']                       # every integer is in the question
        for q in (t['q1'], t['q2']):                                         # both wordings carry every integer and person
            slots = set(re.findall(r'\{(\w+)\}', q))
            assert set(t['integers']) <= slots and set(T.PERSONS[:t['persons']]) <= slots, t['number']
            assert not re.search(r'\{t\d\}', q), t['number']                 # no computed value in a question


def test_every_calculation_of_every_instance_is_right(drawn):
    for n, items in drawn.items():
        for it in items:
            found = ANNOTATION.findall(it['solution'])
            assert found, n
            for lhs, rhs in found:
                assert T.evaluate(lhs) == Fraction(int(rhs)) and int(rhs) > 0, (n, lhs, rhs)
            assert it['solution'].splitlines()[-1] == f"#### {it['answer']}" and int(found[-1][1]) == it['answer']
            for text in (it['q1'], it['q2'], it['solution']):
                assert not re.search(r'[{}\[\]]', text), (n, text)
            for q in (it['q1'], it['q2']):
                tokens = re.findall(r'\d+', q)
                assert all(str(v) in tokens for v in it['integers'].values()), (n, q)
                assert all(name in q for name in it['names']), (n, q)


def test_instances_of_a_template_differ_in_names_numbers_and_answer(drawn):
    for n, items in drawn.items():
        assert len({tuple(sorted(it['integers'].items())) for it in items}) == N
        for a, b in zip(items, items[1:]):
            assert not set(a['names']) & set(b['names']) and a['answer'] != b['answer'], n
            assert all(a['integers'][s] != b['integers'][s] for s in a['integers']), n      # another value in every number slot
            assert a['q1'] != b['q1'] and a['solution'] != b['solution']


def test_the_two_wordings_are_the_same_problem_in_other_words(drawn):
    for n, items in drawn.items():
        it = items[0]
        assert it['q1'] != it['q2']
        assert jaccard(content(it['q1']), content(it['q2'])) <= 0.85, n
        a, b = it['q1'].split(), it['q2'].split()
        same_start = sum(1 for x, y in zip(a, b) if x == y)
        assert same_start < 0.5 * min(len(a), len(b)), n                     # not the same sentence with a changed ending


def test_templates_are_not_close_to_one_another(drawn):
    words = {n: content(items[0]['q1']) | content(items[0]['q2']) for n, items in drawn.items()}
    worst = max((jaccard(words[a], words[b]), a, b) for a, b in itertools.combinations(NUMBERS, 2))
    assert worst[0] < 0.5, worst


def test_instances_are_reproducible_and_short_enough(drawn):
    assert T.instances(17, 3) == drawn[17][:3] and T.instance(64, 2) == drawn[64][2]
    longest = max(len(f"Question: {it['q1']} Answer: {it['solution']}") for items in drawn.values() for it in items)
    assert longest <= 1200, longest


def test_expressions_outside_the_small_grammar_are_refused():
    for bad in ('__import__("os")', 'a.b', 'a**2', '1 if 2 else 3', 'a and b', 'f(1)'):
        with pytest.raises((ValueError, SyntaxError)):
            T.evaluate(bad, dict(a=1, b=2))
    assert T.evaluate('2*(3+4)/7') == 2 and T.evaluate('7 % 3 == 1') is True
