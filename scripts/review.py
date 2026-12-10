import argparse
import random

from label import DATA, HELP, ROOT, ask, load_items
from leasechecker.ingest import load_lease
from leasechecker.labels import fingerprint, load_labels, save_labels, sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=410)
    args = parser.parse_args()

    path = DATA / "labels.json"
    labels = load_labels(path)
    wording = dict(load_items())
    pairs = sorted((name, item) for name, entry in labels.items() for item in entry["answers"])
    sample = random.Random(args.seed).sample(pairs, min(args.n, len(pairs)))

    print(f"y = correct | {HELP}")
    for name, item in sorted(sample):
        entry = labels[name]
        if item in entry.get("reviewed", []):
            continue

        text = load_lease(ROOT / name)
        if entry["fingerprint"] != fingerprint(text):
            raise SystemExit(f"{name} changed since it was labeled")

        print(f"\n{name}\n{item}: {wording[item]}")
        for start, end in entry["answers"][item]:
            print(f"  * {text[start:end]}")
        if not entry["answers"][item]:
            print("  marked as not in this lease (p shows the lease)")

        answer = ask(text, sentences(text), extra=("y",))
        if answer == "q":
            break
        if answer == "s":
            continue
        if answer != "y" and answer != entry["answers"][item]:
            entry["answers"][item] = answer
            entry.setdefault("changed", []).append(item)
        entry.setdefault("reviewed", []).append(item)
        save_labels(path, labels)

    checked = sum(len(entry.get("reviewed", [])) for entry in labels.values())
    changed = sum(len(entry.get("changed", [])) for entry in labels.values())
    print(f"\nchecked {checked} of {len(pairs)}, changed {changed}")


if __name__ == "__main__":
    main()
