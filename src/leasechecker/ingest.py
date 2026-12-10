import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader

CLAUSE_START = re.compile(
    r"^(?:\d{1,2}\.(?:\d{1,2}\.?)*|\d{1,2}\)|\([a-z0-9]{1,3}\)|[A-Z][.)]|"
    r"(?:Section|SECTION|Article|ARTICLE)\s+[\dIVX]+[.:]?|[•*\-])\s+(?=[A-Z(\"])"
)
PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)
INLINE_HEADER = re.compile(
    r"^\d{1,2}(?:\.\d{1,2})*[.)]?[ \t]+([A-Z][A-Za-z&/'\-]*(?:[ \t]+(?:[A-Z&][A-Za-z&/'\-]*|and|of|or|the|to|in|for)){0,3}[.:])(?=[ \t]+\S)",
    re.MULTILINE,
)
SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
NEGATIONS = {"no", "not", "never"}
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def read_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        text = "\n".join(pages)
        if not text.strip():
            raise ValueError(f"No text found in {path.name}. Scanned PDFs are not supported.")
        return text
    raise ValueError(f"Unsupported file type: {suffix}")


def is_header(line):
    line = CLAUSE_START.sub("", line.strip())
    words = re.findall(r"[A-Za-z']+", line)
    if not words or len(words) > 6 or line[-1] in ".;,!?" or "_" in line or "$" in line:
        return False
    if NEGATIONS & {word.lower() for word in words}:
        return False
    return all(word[0].isupper() or word.lower() in SMALL_WORDS for word in words)


def clean(raw):
    text = unicodedata.normalize("NFKC", raw).translate(QUOTES)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)

    paragraphs = []
    start_new = True
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line:
            start_new = True
            continue
        if PAGE_NUMBER.match(line):
            continue

        header = is_header(line)
        if start_new or header or CLAUSE_START.match(line):
            paragraphs.append(line)
        else:
            paragraphs[-1] += " " + line
        start_new = header

    return "\n".join(paragraphs)


def find_headers(text):
    spans = []
    position = 0
    for line in text.split("\n"):
        if is_header(line):
            spans.append((position, position + len(line)))
        position += len(line) + 1

    spans += [
        match.span(1)
        for match in INLINE_HEADER.finditer(text)
        if not NEGATIONS & set(re.findall(r"[a-z]+", match.group(1).lower()))
    ]
    return sorted(spans)


def load_lease(path):
    return clean(read_file(path))
