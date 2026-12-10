import re
from dataclasses import dataclass

from .ingest import find_headers

SENTENCE_BREAK = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z(\"])|\n")
NOT_AN_END = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Ave|Apt|No|Inc|Co|Sec|e\.g|i\.e)\.|^\(?\d{1,2}(?:\.\d{1,2})*[.)]|^[A-Z][.)]|(?<=\s)[A-Z]\.)$"
)

NUMBER_ONLY = re.compile(r"\d{1,2}(?:\.\d{1,2})*[.)]?")


@dataclass
class Chunk:
    start: int
    end: int
    text: str


def make_chunks(text, spans, keep_headers):
    headers = [] if keep_headers else find_headers(text)
    chunks = []
    for start, end in spans:
        pieces = []
        position = start
        for header_start, header_end in headers:
            if header_end <= start or header_start >= end:
                continue
            pieces.append(text[position:max(position, header_start)])
            position = min(end, header_end)
        pieces.append(text[position:end])

        body = " ".join(" ".join(pieces).split())
        if body:
            chunks.append(Chunk(start, end, body))
    return chunks


def only_header(text, start, end, headers):
    for h_start, h_end in headers:
        if h_start < end <= h_end:
            before = text[start:max(start, h_start)]
            return not before.strip() or bool(NUMBER_ONLY.fullmatch(before.strip()))
    return False


def attach_headers(text, spans):
    headers = find_headers(text)
    merged = []
    pending = None
    for start, end in spans:
        if pending is not None:
            start = pending
        if only_header(text, start, end, headers):
            pending = start
            continue
        merged.append((start, end))
        pending = None
    if pending is not None:
        merged.append((pending, len(text)))
    return merged


def split_sentences(text, start=0, end=None):
    end = len(text) if end is None else end
    spans = []
    left = start
    for match in SENTENCE_BREAK.finditer(text, start, end):
        line_start = max(text.rfind("\n", 0, match.start()) + 1, left)
        if match.group() != "\n" and NOT_AN_END.search(text[line_start:match.start()]):
            continue
        spans.append((left, match.start()))
        left = match.end()
    spans.append((left, end))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def group(spans, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    grouped = []
    for i in range(0, len(spans), size - overlap):
        window = spans[i:i + size]
        grouped.append((window[0][0], window[-1][1]))
        if i + size >= len(spans):
            break
    return grouped


def fixed_chunks(text, size=100, overlap=20, keep_headers=False):
    words = [match.span() for match in re.finditer(r"\S+", text)]
    return make_chunks(text, group(words, size, overlap), keep_headers)


def sentence_chunks(text, size=3, overlap=1, keep_headers=False):
    sentences = attach_headers(text, split_sentences(text))
    return make_chunks(text, group(sentences, size, overlap), keep_headers)


def clause_chunks(text, max_words=150, keep_headers=False):
    paragraphs = [match.span() for match in re.finditer(r"[^\n]+", text)]

    spans = []
    for start, end in attach_headers(text, paragraphs):
        if len(text[start:end].split()) <= max_words:
            spans.append((start, end))
            continue

        left = right = None
        for a, b in split_sentences(text, start, end):
            if left is not None and len(text[left:b].split()) > max_words:
                spans.append((left, right))
                left = None
            left = a if left is None else left
            right = b
        spans.append((left, right))

    return make_chunks(text, spans, keep_headers)


CHUNKERS = {
    "fixed": fixed_chunks,
    "sentence": sentence_chunks,
    "clause": clause_chunks,
}
