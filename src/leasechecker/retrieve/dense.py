from functools import lru_cache

from .base import top_k

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=None)
def load_model(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


class DenseRetriever:
    def __init__(self, chunks, model_name=MODEL_NAME):
        self.chunks = chunks
        self.model = load_model(model_name)
        self.vectors = self.embed([chunk.text for chunk in chunks]) if chunks else None

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query, k=5):
        if self.vectors is None or not query.strip():
            return []

        scores = self.vectors @ self.embed([query])[0]
        return top_k(self.chunks, scores, k)
