import pytest

from leasechecker.chunk import clause_chunks
from leasechecker.expand import expand
from leasechecker.retrieve import RETRIEVERS, VARIANTS, BM25Retriever, DenseRetriever

TEXT = "\n".join([
    "1. Rent is due on the first day of each month.",
    "2. Tenant shall not sublet the premises without written consent.",
    "3. No animals of any kind are permitted in the unit.",
    "4. Landlord may enter the unit with 24 hours notice.",
])


@pytest.fixture(scope="module")
def chunks():
    return clause_chunks(TEXT)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_best_match_comes_first(name, chunks):
    results = RETRIEVERS[name](chunks).search("can I sublet the premises", k=2)
    assert results[0].chunk.text.startswith("2.")
    assert results == sorted(results, key=lambda r: -r.score)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_empty_inputs(name, chunks):
    assert RETRIEVERS[name]([]).search("rent") == []
    assert RETRIEVERS[name](chunks).search("  ") == []


def test_bm25_returns_nothing_without_shared_words(chunks):
    assert BM25Retriever(chunks).search("may I keep a dog") == []


def test_dense_matches_meaning(chunks):
    results = DenseRetriever(chunks).search("may I keep a dog", k=1)
    assert results[0].chunk.text.startswith("3.")


@pytest.mark.parametrize("name", VARIANTS)
def test_every_variant_finds_an_obvious_match(name, chunks):
    results = VARIANTS[name](chunks).search("can I sublet the premises", k=1)
    assert results[0].chunk.text.startswith("2.")
    assert VARIANTS[name]([]).search("rent") == []


def test_stemming_matches_word_forms(chunks):
    assert BM25Retriever(chunks).search("subletting") == []
    assert BM25Retriever(chunks, stem=True).search("subletting")[0].chunk.text.startswith("2.")


def test_expansion_adds_legal_terms():
    assert "terminate" in expand("i need to move out early")
    assert expand("hello") == "hello"


def test_rent_amount_questions_are_expanded():
    for question in ["what will my rent be", "how much is rent", "what's the rent"]:
        assert "remit" in expand(question)
    assert "remit" not in expand("can they raise my rent")
