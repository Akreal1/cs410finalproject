from functools import partial

from ..expand import Expanded
from .base import Result
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever
from .rerank import RerankRetriever

RETRIEVERS = {
    "bm25": BM25Retriever,
    "dense": DenseRetriever,
}

STEMMED = partial(BM25Retriever, stem=True)


def expanded(factory):
    return lambda chunks: Expanded(factory(chunks))


VARIANTS = {
    "bm25": BM25Retriever,
    "bm25 + stemming": STEMMED,
    "bm25 + stemming + expansion": expanded(STEMMED),
    "dense": DenseRetriever,
    "dense + expansion": expanded(DenseRetriever),
    "hybrid": HybridRetriever,
    "hybrid + expansion": expanded(HybridRetriever),
    "rerank": RerankRetriever,
    "rerank + expansion": expanded(RerankRetriever),
}
