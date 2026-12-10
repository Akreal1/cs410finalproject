from dataclasses import dataclass

import numpy as np

from ..chunk import Chunk


@dataclass
class Result:
    chunk: Chunk
    score: float


def top_k(chunks, scores, k):
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [Result(chunks[i], float(scores[i])) for i in order]
