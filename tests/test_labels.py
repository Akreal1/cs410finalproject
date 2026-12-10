import pytest

from leasechecker.labels import load_labels, parse_selection, save_labels, sentences, to_spans

TEXT = "1. Rent is due monthly. Late fees apply.\n2. No pets."


def test_parse_selection():
    assert parse_selection("1, 3-4", 5) == [0, 2, 3]


@pytest.mark.parametrize("answer", ["0", "6", "3-2", "x", ""])
def test_bad_selection(answer):
    with pytest.raises(ValueError):
        parse_selection(answer, 5)


def test_neighbors_are_merged():
    spans = sentences(TEXT)
    assert [TEXT[a:b] for a, b in to_spans(spans, [0, 1])] == ["1. Rent is due monthly. Late fees apply."]
    assert len(to_spans(spans, [0, 2])) == 2


def test_save_and_load(tmp_path):
    path = tmp_path / "labels.json"
    assert load_labels(path) == {}
    save_labels(path, {"a": {"answers": {"q01": [[0, 5]]}}})
    assert load_labels(path)["a"]["answers"]["q01"] == [[0, 5]]
