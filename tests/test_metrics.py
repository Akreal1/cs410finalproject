from leasechecker.chunk import clause_chunks
from metrics import (
    best_cutoff,
    detection_scores,
    f1_at,
    gold_sentences,
    precision_at,
    recall_at,
    reciprocal_rank,
)

TEXT = "1. PETS\nNo pets allowed. Fines apply.\n2. RENT\nRent is due monthly."


def test_headers_are_not_gold():
    gold = gold_sentences(TEXT, [[0, TEXT.index(" Fines")]])
    assert len(gold) == 1


def test_recall_and_reciprocal_rank():
    chunks = clause_chunks(TEXT)
    gold = gold_sentences(TEXT, [[TEXT.index("Rent is"), len(TEXT)]])
    assert recall_at(chunks, gold, 1) == 0
    assert recall_at(chunks, gold, 2) == 1
    assert reciprocal_rank(chunks, gold) == 0.5
    assert reciprocal_rank([], gold) == 0


def test_detection():
    trials = [
        {"score": 0.9, "present": True, "hit": True},
        {"score": 0.4, "present": False, "hit": False},
        {"score": None, "present": True, "hit": False},
    ]
    assert best_cutoff(trials) == 0.9
    assert detection_scores(trials, 0.9) == (1.0, 0.5, 2 / 3)


def test_precision_and_f1():
    chunks = clause_chunks(TEXT)
    gold = gold_sentences(TEXT, [[TEXT.index("Rent is"), len(TEXT)]])
    assert precision_at(chunks, gold, 1) == 0
    assert precision_at(chunks, gold, 2) == 0.5
    assert f1_at(chunks, gold, 2) == 2 / 3
    assert f1_at([], gold, 3) == 0
