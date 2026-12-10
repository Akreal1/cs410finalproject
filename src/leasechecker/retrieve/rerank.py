from functools import lru_cache

from .base import top_k
from .hybrid import HybridRetriever

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=None)
def load_reranker(name):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


class RerankRetriever:
    def __init__(self, chunks, candidates=10, model_name=MODEL_NAME):
        self.first_stage = HybridRetriever(chunks)
        self.candidates = candidates
        self.model = load_reranker(model_name)

    def search(self, query, k=5):
        found = [r.chunk for r in self.first_stage.search(query, self.candidates)]
        if not found:
            return []

        scores = self.model.predict([(query, chunk.text) for chunk in found], show_progress_bar=False)
        return top_k(found, scores, k)
