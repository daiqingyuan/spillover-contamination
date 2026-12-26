"""Generated answers of the pilot with training of the language-model variants study (E9;
protocol/llm_variants_pilot_design_v01.json): the text of a generation, the stop rule, the scoring and the token classes.
Pure functions; no model and no tokenizer is loaded here. Draft; frozen with that design.

Token pieces. A table per family gives the text piece of every token id (scripts/build_llm_variants_token_pieces_v01.py,
from the pinned tokenizer; special tokens have an empty piece). The text of a list of token ids is the concatenation of
their pieces; an id outside the table has an empty piece.

A number is an optional minus sign, digits with commas as thousands separators, and an optional decimal part.

Stop rule of the greedy generation, checked after every new token in this order:
  eos      the new token is an end-of-sequence token of the family
  answer   cell a: the text holds '####', a number after it (spaces or tabs between them allowed) and one more character
           that cannot continue the number; cell b: the text holds a number and one more such character
  limit    the number of new tokens reached the limit of the cell
Scoring. Cell a: the number that follows the first '####' of the text; cell b: the first number of the text. The answer is
correct when that number, commas removed, equals the answer of the unit (a decimal part of zeros is allowed). No number at
that place: wrong. A second reading is reported beside the first: the digits of that number begin with the digits of the
answer (the answer followed by further digits counts). The fragments of the worlds end with the last digit of the answer,
so training does not show a model what follows the answer, and a model may go on writing digits.
Token classes of a target (a token belongs to a class when at least one of its characters lies in a span of the class):
  results   cell a: the value of every calculation where it first appears, the digits after '=' inside <<expression=value>>
  answer    cell a: the digits after '####'; cell b: the digits of the answer
  other     every other token of the target
"""
from pathlib import Path
import hashlib, json, re

CELLS = ('a', 'b')
REASONS = ('eos', 'answer', 'limit')
CLASSES = ('results', 'answer', 'other')
NUMBER = r'-?[0-9][0-9,]*(?:\.[0-9]+)?'
AFTER = r'(?:[^0-9,.]|\.[^0-9])'                                   # a character that cannot continue the number
STOP = dict(a=re.compile(r'####[ \t]*' + NUMBER + AFTER), b=re.compile(NUMBER + AFTER))
READ = dict(a=re.compile(r'[ \t]*(' + NUMBER + ')'), b=re.compile('(' + NUMBER + ')'))
RESULT = re.compile(r'<<[^<>=]*=(-?[0-9]+)>>')
TARGET = dict(a=re.compile(r'####[ \t]*(-?[0-9]+)\s*$'), b=re.compile(r'^\s*(-?[0-9]+)\s*$'))
TEST_VOCAB, TEST_EOS = 4096, 4095


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_pieces(path, sha256=None):
    """The table of a family: a JSON list of strings, the piece of token id i at index i."""
    raw = Path(path).read_bytes()
    require(sha256 is None or hashlib.sha256(raw).hexdigest() == sha256, 'A token-piece table differs from its pin: ' + str(path))
    table = json.loads(raw)
    require(isinstance(table, list) and len(table) > 0 and all(isinstance(p, str) for p in table), 'Malformed token-piece table: ' + str(path))
    return table


def text_of(pieces, ids):
    n = len(pieces)
    return ''.join(pieces[i] if 0 <= i < n else '' for i in (int(t) for t in ids))


def stop_reason(cell, is_eos, text, new_tokens, limit):
    """The reason why the generation stops after the token that completed `text`, or None when it goes on."""
    if is_eos:
        return 'eos'
    if STOP[cell].search(text):
        return 'answer'
    if new_tokens >= limit:
        return 'limit'
    return None


def replay(cell, pieces, ids, eos, limit):
    """The step (number of new tokens) at which the stop rule ends a generation that produces `ids`, and the reason; (None,
    None) when the rule does not stop within `ids`."""
    text = ''
    for k, t in enumerate((int(t) for t in ids), 1):
        text += pieces[t] if 0 <= t < len(pieces) else ''
        reason = stop_reason(cell, t in eos, text, k, limit)
        if reason is not None:
            return k, reason
    return None, None


def answer_of(cell, text):
    """The number that the scoring reads from a generated text, commas removed (a string), or None."""
    if cell == 'a':
        k = text.find('####')
        m = None if k < 0 else READ['a'].match(text, k + 4)
    else:
        m = READ['b'].search(text)
    return None if m is None else m.group(1).replace(',', '')


def correct(cell, text, answer):
    s = answer_of(cell, text)
    if s is None:
        return False
    whole, _, fraction = s.partition('.')
    return fraction.strip('0') == '' and int(whole) == int(answer)


def begins_with_answer(cell, text, answer):
    """The second reading: the whole part of the number that the scoring reads begins with the digits of the answer."""
    s = answer_of(cell, text)
    if s is None:
        return False
    whole, answer = s.partition('.')[0], int(answer)
    return (whole.startswith('-')) == (answer < 0) and (whole.lstrip('-').lstrip('0') or '0').startswith(str(abs(answer)))


def class_spans(cell, target):
    """Character spans of the classes results and answer in the target text of a unit."""
    m = TARGET[cell].search(target)
    require(m is not None and (cell == 'b' or target.count('####') == 1), 'A target does not end with its answer: ' + repr(target[-40:]))
    results = [x.span(1) for x in RESULT.finditer(target)] if cell == 'a' else []
    require(all(e <= m.start() for _, e in results), 'A calculation follows the answer of a target')
    return dict(results=results, answer=[m.span(1)])


def token_classes(cell, target, pieces):
    """The class of every token of a target as indices into CLASSES; `pieces` are the pieces of its tokens in order."""
    require(''.join(pieces) == target, 'The pieces of the target tokens do not give the target text')
    spans, out, pos = class_spans(cell, target), [], 0
    for p in pieces:
        a, b = pos, pos + len(p)
        pos = b
        hit = [c for c in ('results', 'answer') if any(a < e and s < b for s, e in spans[c])]
        require(len(hit) <= 1, 'A token lies in two classes')
        out.append(CLASSES.index(hit[0]) if hit else CLASSES.index('other'))
    return out


def test_pieces(n=TEST_VOCAB):
    """A table for the CPU test mode of the runner when no table is given (not evidence): short pieces that let every stop
    reason occur with a small random model."""
    kinds = (' 7', '####', '\n', ' and', 'x', ' 12', '.', ' = ')
    return [kinds[i % len(kinds)] for i in range(n)]
