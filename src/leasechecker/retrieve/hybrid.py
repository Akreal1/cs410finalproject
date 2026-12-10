from .base import top_k
from .bm25 import BM25Retriever
from .dense import DenseRetriever


class HybridRetriever:
    def __init__(self, chunks, constant=60):
        self.chunks = chunks
        self.constant = constant
        self.retrievers = [BM25Retriever(chunks, stem=True), DenseRetriever(chunks)]

    def search(self, query, k=5):
        scores = {}
        for retriever in self.retrievers:
            for rank, result in enumerate(retriever.search(query, len(self.chunks)), 1):
                key = (result.chunk.start, result.chunk.end)
                scores[key] = scores.get(key, 0) + 1 / (self.constant + rank)

        found = [chunk for chunk in self.chunks if (chunk.start, chunk.end) in scores]
        return top_k(found, [scores[chunk.start, chunk.end] for chunk in found], k)
