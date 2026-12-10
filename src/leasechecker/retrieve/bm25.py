import re

import snowballstemmer
from rank_bm25 import BM25Okapi

from .base import top_k

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it may me my of on or "
    "that the this to what when will with".split()
)


STEMMER = snowballstemmer.stemmer("english")


def tokenize(text, stem=False):
    words = [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]
    return STEMMER.stemWords(words) if stem else words


class BM25Retriever:
    def __init__(self, chunks, k1=1.5, b=0.75, stem=False):
        self.chunks = chunks
        self.stem = stem
        self.tokens = [tokenize(chunk.text, stem) for chunk in chunks]
        self.index = BM25Okapi(self.tokens, k1=k1, b=b) if any(self.tokens) else None

    def search(self, query, k=5):
        words = set(tokenize(query, self.stem))
        if self.index is None or not words:
            return []

        scores = self.index.get_scores(list(words))
        matches = [i for i, tokens in enumerate(self.tokens) if words & set(tokens)]
        return top_k([self.chunks[i] for i in matches], scores[matches], k)
