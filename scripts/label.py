import argparse
import json
from pathlib import Path

from leasechecker.ingest import load_lease
from leasechecker.labels import (
    fingerprint,
    load_labels,
    parse_selection,
    save_labels,
    sentences,
    to_spans,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
QUERIES = ROOT / "tests" / "data" / "queries.json"
HELP = "numbers like 4 or 4,7-9 | n = not in this lease | s = skip | p = show lease | q = quit"


def load_items():
    items = [(q["id"], q["question"]) for q in json.loads(QUERIES.read_text())]
    flags = json.loads((DATA / "redflags.json").read_text())
    return items + [(f["id"], f["query"]) for f in flags]


def show(text, spans):
    for number, (start, end) in enumerate(spans, 1):
        print(f"[{number}] {text[start:end]}")


def ask(text, spans, extra=()):
    while True:
        answer = input("> ").strip().lower()
        if answer in ("s", "q", *extra):
            return answer
        if answer == "n":
            return []
        if answer == "p":
            show(text, spans)
            continue
        try:
            return to_spans(spans, parse_selection(answer, len(spans)))
        except ValueError:
            print(HELP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lease", help="like data/leases/generated/g01.txt")
    args = parser.parse_args()

    lease = Path(args.lease).resolve()
    name = lease.relative_to(ROOT).as_posix()
    text = load_lease(lease)
    spans = sentences(text)
    path = DATA / "labels.json"
    labels = load_labels(path)
    entry = labels.setdefault(name, {"fingerprint": fingerprint(text), "answers": {}})
    if entry["fingerprint"] != fingerprint(text):
        raise SystemExit("This lease's text changed since it was labeled. Remove its entry and relabel.")

    todo = [item for item in load_items() if item[0] not in entry["answers"]]
    show(text, spans)
    print(f"\n{len(todo)} left to label\n{HELP}")

    for item_id, wording in todo:
        print(f"\n{item_id}: {wording}")
        answer = ask(text, spans)
        if answer == "q":
            break
        if answer == "s":
            continue
        entry["answers"][item_id] = answer
        save_labels(path, labels)


if __name__ == "__main__":
    main()
