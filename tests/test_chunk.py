import pytest

from leasechecker.chunk import CHUNKERS, clause_chunks, fixed_chunks, sentence_chunks

TEXT = "\n".join([
    "1. RENT",
    "Rent is due on the 1st. A late fee of $50 applies. Notices go to 12 Main St. Apt. 4.",
    "2. SUBLETTING. Tenant shall not sublet. Any attempt is void.",
])


@pytest.mark.parametrize("name", CHUNKERS)
def test_every_word_is_covered(name):
    chunks = CHUNKERS[name](TEXT, keep_headers=True)
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    assert all(i in covered for i, char in enumerate(TEXT) if not char.isspace())


@pytest.mark.parametrize("name", CHUNKERS)
def test_header_setting_changes_text_but_not_offsets(name):
    with_headers = CHUNKERS[name](TEXT, keep_headers=True)
    without = CHUNKERS[name](TEXT, keep_headers=False)
    assert [(c.start, c.end) for c in with_headers] == [(c.start, c.end) for c in without]
    assert "SUBLETTING" in " ".join(c.text for c in with_headers)
    assert "SUBLETTING" not in " ".join(c.text for c in without)


@pytest.mark.parametrize("name", CHUNKERS)
def test_empty_text(name):
    assert CHUNKERS[name]("") == []


def test_fixed_windows_overlap():
    chunks = fixed_chunks("a b c d e f g", size=4, overlap=2)
    assert [c.text for c in chunks] == ["a b c d", "c d e f", "e f g"]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        fixed_chunks("a b c", size=2, overlap=2)


def test_abbreviations_do_not_end_sentences():
    chunks = sentence_chunks(TEXT, size=1, overlap=0)
    assert "Notices go to 12 Main St. Apt. 4." in [c.text for c in chunks]


def test_one_chunk_per_clause():
    chunks = clause_chunks(TEXT)
    assert len(chunks) == 2
    assert chunks[1].text == "2. Tenant shall not sublet. Any attempt is void."


def test_long_clause_is_split_on_sentences():
    chunks = clause_chunks(TEXT, max_words=10)
    assert len(chunks) > 2
    assert all(c.text.endswith(".") for c in chunks)


def test_inline_header_is_not_its_own_sentence():
    chunks = sentence_chunks("1. RENT. The Owner, R. Alvarez, collects rent.", size=1, overlap=0, keep_headers=True)
    assert [c.text for c in chunks] == ["1. RENT. The Owner, R. Alvarez, collects rent."]
