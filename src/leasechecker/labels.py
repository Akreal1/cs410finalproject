import hashlib
import json
from pathlib import Path

from .chunk import attach_headers, split_sentences


def sentences(text):
    return attach_headers(text, split_sentences(text))


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def parse_selection(answer, count):
    picked = set()
    for part in answer.replace(" ", "").split(","):
        first, dash, last = part.partition("-")
        first = int(first)
        last = int(last) if dash else first
        if not 1 <= first <= last <= count:
            raise ValueError(f"{part} is out of range")
        picked.update(range(first - 1, last))
    return sorted(picked)


def to_spans(spans, picked):
    merged = []
    previous = None
    for i in picked:
        start, end = spans[i]
        if previous == i - 1:
            merged[-1][1] = end
        else:
            merged.append([start, end])
        previous = i
    return merged


def load_labels(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def save_labels(path, labels):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(labels, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
