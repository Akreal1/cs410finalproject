import json
from pathlib import Path

from leasechecker.ingest import load_lease
from leasechecker.labels import fingerprint

ROOT = Path(__file__).resolve().parent.parent


def test_split_leases_load_and_do_not_overlap():
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    assert not set(splits["tune"]) & set(splits["held_out"])
    for name in splits["tune"] + splits["held_out"]:
        assert load_lease(ROOT / name)


def test_ids_are_unique():
    for path in ["tests/data/queries.json", "data/redflags.json"]:
        ids = [item["id"] for item in json.loads((ROOT / path).read_text())]
        assert len(ids) == len(set(ids))


def test_labels_cover_every_item_and_match_the_text():
    labels = json.loads((ROOT / "data" / "labels.json").read_text())
    items = set()
    for path in ["tests/data/queries.json", "data/redflags.json"]:
        items |= {item["id"] for item in json.loads((ROOT / path).read_text())}

    for name, entry in labels.items():
        text = load_lease(ROOT / name)
        assert entry["fingerprint"] == fingerprint(text)
        assert set(entry["answers"]) == items
        for spans in entry["answers"].values():
            assert all(0 <= start < end <= len(text) for start, end in spans)
