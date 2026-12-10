from leasechecker.chunk import split_sentences
from leasechecker.ingest import find_headers


def gold_sentences(text, spans):
    headers = {i for start, end in find_headers(text) for i in range(start, end)}
    gold = []
    for start, end in split_sentences(text):
        chars = {i for i in range(start, end) if text[i].isalnum() and i not in headers}
        if not any(text[i].isalpha() for i in chars):
            continue
        if any(sum(a <= i < b for i in chars) * 2 >= len(chars) for a, b in spans):
            gold.append(chars)
    return gold


def covers(chunk, sentence):
    return sum(chunk.start <= i < chunk.end for i in sentence) * 2 >= len(sentence)


def recall_at(ranked, gold, k):
    found = sum(any(covers(chunk, sentence) for chunk in ranked[:k]) for sentence in gold)
    return found / len(gold)


def precision_at(ranked, gold, k):
    return sum(any(covers(chunk, sentence) for sentence in gold) for chunk in ranked[:k]) / k


def f1_at(ranked, gold, k):
    precision = precision_at(ranked, gold, k)
    recall = recall_at(ranked, gold, k)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def reciprocal_rank(ranked, gold):
    for rank, chunk in enumerate(ranked, 1):
        if any(covers(chunk, sentence) for sentence in gold):
            return 1 / rank
    return 0.0


def detection_scores(trials, cutoff):
    raised = [t for t in trials if t["score"] is not None and t["score"] >= cutoff]
    correct = sum(t["hit"] for t in raised)
    present = sum(t["present"] for t in trials)
    precision = correct / len(raised) if raised else 0.0
    recall = correct / present if present else 0.0
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return precision, recall, f1


def best_cutoff(trials):
    scores = sorted({t["score"] for t in trials if t["score"] is not None})
    return max(scores, key=lambda cutoff: detection_scores(trials, cutoff)[2])
