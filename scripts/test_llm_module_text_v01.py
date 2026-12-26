"""Tests of scripts/llm_module_text_v01.py (text rules of the language-model module)."""
import unicodedata

import pytest

import llm_module_text_v01 as T

LONG = 'Ein Satz mit genau so vielen Wörtern, dass der Absatz gezählt wird. '


def page(body):
    return f'<div class="mw-content-ltr mw-parser-output" lang="de" dir="ltr">{body}</div>'


def test_paragraph_rules():
    html = page(
        '<div class="hatnote"><p>' + LONG + 'Hinweis im Kasten.</p></div>'
        '<table><tr><td><p>' + LONG + 'In einer Tabelle.</p></td></tr></table>'
        '<p>Erster <b>Absatz</b><sup class="reference"><a href="#x"><span class="cite-bracket">[</span>1<span class="cite-bracket">]</span></a></sup> mit'
        ' geschütztem   Leerzeichen,<br>einem Umbruch<style>.x{color:red}</style>, einer <span class="noprint">nicht gedruckten</span> Stelle,'
        ' <span style="display: none">versteckt</span> <span class="coordinates">52° N</span><span id="coordinates">13° O</span>'
        ' <span class="mwe-math-element"><span>x^2</span></span> und CO<sub>2</sub>.</p>'
        '<p>Zu kurz.</p>'
        '<ul><li><p>' + LONG + 'In einer Liste.</p></li></ul>'
        '<blockquote><p>' + LONG + 'Ein Zitat.</p></blockquote>'
        '<section><section><p>' + LONG + 'In Abschnitten.</p></section></section>'
        '<p><span class="noexcerpt">' + LONG + '</span></p>')
    assert T.paragraphs(html) == ['Erster Absatz mit geschütztem Leerzeichen, einem Umbruch, einer Stelle, und CO2.', LONG + 'In Abschnitten.']
    assert T.prose(html) == 'Erster Absatz mit geschütztem Leerzeichen, einem Umbruch, einer Stelle, und CO2. ' + LONG + 'In Abschnitten.'


def test_nfc_and_missing_root():
    decomposed = unicodedata.normalize('NFD', 'Sobierańska-Grenda übernahm das Amt der Gesundheitsministerin')
    out = T.paragraphs(page(f'<p>{decomposed}</p>'))
    assert out == [unicodedata.normalize('NFC', decomposed)] and out[0] != decomposed
    with pytest.raises(RuntimeError, match='No article root'):
        T.prose('<div><p>' + LONG + '</p></div>')


def text_of(n, word=7):
    words = []
    while sum(len(w) + 1 for w in words) < n:
        words.append(chr(97 + len(words) % 26) * (1 + len(words) % word))
    return ' '.join(words)[:n]


def test_chunk_bounds():
    text = text_of(3000)
    chunk, bounds = T.chunk(text)
    assert chunk == text[:bounds[-1]] and len(chunk) <= 512 and len(bounds) == 2
    for k, b in enumerate(bounds, 1):
        assert text[b] == ' ' and b <= 256 * k and ' ' not in text[b + 1:256 * k + 1]
    segs = T.segments(chunk, bounds)
    assert ''.join(segs) == chunk and not segs[0].startswith(' ') and all(s.startswith(' ') for s in segs[1:])
    assert not any(s.endswith(' ') for s in segs) and all(len(s) >= T.MIN_SEGMENT for s in segs)
    assert T.target_start(bounds) == bounds[0] and chunk[T.target_start(bounds):] == segs[1]
    assert T.chunk(chunk + text[bounds[-1]:1400]) == (chunk, bounds)        # the text after the chunk does not matter
    with pytest.raises(RuntimeError):
        T.segments(chunk + 'x', bounds)


def test_chunk_refusals():
    text = text_of(3000)
    assert T.chunk(text[:512]) is None and T.chunk(text[:513]) is not None
    assert T.chunk('x' * 3000) is None
    gap = text[:200] + 'y' * 100 + text[300:]                              # an unbroken run over character 256: the first segment is too short
    assert T.chunk(gap) is not None and T.chunk(text[:120] + 'y' * 180 + text[300:]) is None
    gap = text[:300] + 'y' * 300 + text[600:]                              # an unbroken run over character 512: the second segment is too short
    assert T.chunk(gap) is None
    exact = ('a' * 255 + ' ') * 3                                           # spaces exactly at 255, 511, 767
    assert T.chunk(exact)[1] == [255, 511]
    at_edge = 'a' * 256 + ' ' + ('b' * 255 + ' ') * 4                       # a space exactly at character 256 is the boundary
    assert T.chunk(at_edge)[1][0] == 256


def test_windows_and_overlap():
    a, b = text_of(1000, word=7), text_of(1000, word=11)
    assert len(T.windows(a)) <= len(a) - T.WINDOW + 1 and T.windows(a) == T.windows(a[:])
    assert not T.shares_window(a, b)
    assert T.shares_window(a, b[:400] + a[300:400] + b[500:]) and not T.shares_window(a, b[:400] + a[300:399] + b[499:])
    o = T.Overlap()
    assert not o.shared('de', a)
    o.add('de', a)
    assert o.shared('de', 'x' + a[100:250]) and not o.shared('en', a) and not o.shared('de', b)
    assert T.windows('ä' * 100) != T.windows('a' * 100) and len(T.windows('a' * 99)) == 0


def test_token_counts():
    class Tok:
        def __init__(self, extra):
            self.extra = extra

        def __call__(self, text, add_special_tokens):
            assert add_special_tokens is True
            return dict(input_ids=[0] * (len(text.split()) + self.extra))
    text = ' '.join(['w'] * (T.MAX_TOKENS - 1))
    counts = T.token_counts(text, dict(a=Tok(0), b=Tok(1)))
    assert counts == dict(a=T.MAX_TOKENS - 1, b=T.MAX_TOKENS) and T.passes_tokens(counts) and T.MAX_TOKENS == 256
    assert not T.passes_tokens(T.token_counts(text, dict(a=Tok(0), b=Tok(2))))


def test_versions_and_sha():
    v = T.versions()
    assert set(v) == {'python', 'unicodedata', 'lxml', 'libxml2'} and all(v.values())
    assert T.sha('abc') == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
