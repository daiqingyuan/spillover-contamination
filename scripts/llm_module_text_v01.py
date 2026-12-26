"""Text rules of the language-model module (protocol/llm_module_pilot_design_v01.json, sections text and screening).

Pure functions on strings; no network, no model. The rules read the text only.
  prose(html)            the paragraph text of an article from the HTML that action=parse returns
  chunk(text)            the opening passage: two segments of about 256 characters cut at spaces (None when too short)
  segments(chunk, bounds), target_start(bounds)
  token_counts(...)      L3, with tokenizers passed in by the caller
  windows(chunk), Overlap  L4: no window of 100 consecutive characters shared with an accepted chunk of the same language
"""
import hashlib
import re
import unicodedata

import lxml.etree
import lxml.html

REMOVED_TAGS = ('style', 'script', 'sup', 'table', 'figure')
REMOVED_CLASSES = ('reference', 'noprint', 'noexcerpt', 'error', 'coordinates', 'sortkey', 'ext-phonos', 'mwe-math-element', 'mw-empty-elt')
REMOVED_IDS = ('coordinates',)
HIDDEN = re.compile(r'display\s*:\s*none')
MIN_PARAGRAPH = 40
SEGMENT, SEGMENTS = 256, 2          # the context segment and the target segment
MIN_SEGMENT = 128
MAX_TOKENS = 256
WINDOW = 100


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def versions():
    import sys
    return dict(python=sys.version.split()[0], unicodedata=unicodedata.unidata_version,
                lxml='.'.join(map(str, lxml.etree.LXML_VERSION)), libxml2='.'.join(map(str, lxml.etree.LIBXML_VERSION)))


def top_level(p, root):
    """A paragraph counts when it is a child of the article root, directly or through section elements only."""
    node = p.getparent()
    while node is not root:
        if node is None or node.tag != 'section':
            return False
        node = node.getparent()
    return True


def removed(e):
    return (e.tag in REMOVED_TAGS or e.get('id') in REMOVED_IDS or any(c in REMOVED_CLASSES for c in (e.get('class') or '').split())
            or HIDDEN.search(e.get('style') or '') is not None)


def paragraph_text(p):
    for e in [e for e in p.iterdescendants() if isinstance(e.tag, str)]:
        if e.tag == 'br':
            e.tail = ' ' + (e.tail or '')
            e.drop_tree()
        elif removed(e):
            e.drop_tree()                      # the element and its content go; the text that follows it stays
    return unicodedata.normalize('NFC', ' '.join(str(p.text_content()).split()))


def paragraphs(html):
    """The paragraphs of the article in document order (the extraction rule of the acquisition design)."""
    doc = lxml.html.document_fromstring(html)
    root = next((d for d in doc.iter('div') if 'mw-parser-output' in (d.get('class') or '').split()), None)
    require(root is not None, 'No article root (div.mw-parser-output) in the HTML')
    texts = [paragraph_text(p) for p in [p for p in root.iter('p') if top_level(p, root)]]
    return [t for t in texts if len(t) >= MIN_PARAGRAPH]


def prose(html):
    return ' '.join(paragraphs(html))


def chunk(text):
    """(chunk, bounds) with bounds = [b_1, b_2], or None when L2 fails.

    b_k is the position of the last space at or before character 256*k; segment k is text[b_(k-1):b_k] with b_0 = 0; the
    chunk is text[0:b_2]. L2: the text has more than 512 characters and every segment has at least 128 characters."""
    if len(text) <= SEGMENT * SEGMENTS:
        return None
    bounds = [text.rfind(' ', 0, SEGMENT * k + 1) for k in range(1, SEGMENTS + 1)]
    edges = [0] + bounds
    if any(b - a < MIN_SEGMENT for a, b in zip(edges, edges[1:])):
        return None
    return text[:bounds[-1]], bounds


def segments(chunk_text, bounds):
    require(len(bounds) == SEGMENTS and bounds[-1] == len(chunk_text), 'Bounds do not belong to the chunk')
    edges = [0] + list(bounds)
    return [chunk_text[a:b] for a, b in zip(edges, edges[1:])]


def target_start(bounds):
    return bounds[SEGMENTS - 2]


def token_counts(chunk_text, tokenizers):
    """Number of tokens of the chunk (special tokens included) under every tokenizer of the mapping family -> tokenizer."""
    return {family: len(tok(chunk_text, add_special_tokens=True)['input_ids']) for family, tok in tokenizers.items()}


def passes_tokens(counts):
    return all(n <= MAX_TOKENS for n in counts.values())


def windows(chunk_text):
    """The set of all windows of WINDOW consecutive characters of the chunk, as 8-byte hashes."""
    data = chunk_text.encode('utf-32-le')
    return {hashlib.blake2b(data[4 * i:4 * (i + WINDOW)], digest_size=8).digest() for i in range(len(chunk_text) - WINDOW + 1)}


class Overlap:
    """L4. accepted[language] holds the windows of the accepted chunks of that language."""

    def __init__(self):
        self.accepted = {}

    def shared(self, language, chunk_text):
        return not windows(chunk_text).isdisjoint(self.accepted.get(language, ()))

    def add(self, language, chunk_text):
        self.accepted.setdefault(language, set()).update(windows(chunk_text))


def shares_window(a, b):
    return not windows(a).isdisjoint(windows(b))


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
