import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from leasechecker.chunk import CHUNKERS
from leasechecker.ingest import load_lease
from leasechecker.labels import fingerprint
from leasechecker.redflags import top_matches
from leasechecker.retrieve import RETRIEVERS, VARIANTS
from metrics import (
    best_cutoff,
    detection_scores,
    f1_at,
    gold_sentences,
    precision_at,
    recall_at,
    reciprocal_rank,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
KS = (1, 3, 5)
AT_K = {"precision": precision_at, "recall": recall_at, "f1": f1_at}
COLUMNS = [f"{name}@{k}" for name in AT_K for k in KS]
DEFAULT = ("clause", False)


def read_json(path):
    return json.loads((ROOT / path).read_text())


def load_split(split):
    labels = read_json("data/labels.json")
    leases = []
    for name in read_json("data/splits.json")[split]:
        text = load_lease(ROOT / name)
        if labels[name]["fingerprint"] != fingerprint(text):
            raise SystemExit(f"{name} changed since it was labeled")
        gold = {item: gold_sentences(text, spans) for item, spans in labels[name]["answers"].items()}
        leases.append((name, text, gold))
    return leases


def run_config(leases, items, method, chunker, keep_headers):
    rows, index_times, query_times = [], [], []
    for name, text, gold in leases:
        start = time.perf_counter()
        chunks = CHUNKERS[chunker](text, keep_headers=keep_headers)
        retriever = VARIANTS[method](chunks)
        index_times.append(time.perf_counter() - start)

        for item, wording in items.items():
            start = time.perf_counter()
            results = retriever.search(wording, k=len(chunks))
            query_times.append(time.perf_counter() - start)
            rows.append({
                "lease": name,
                "item": item,
                "ranked": [r.chunk for r in results],
                "score": results[0].score if results else None,
                "gold": gold[item],
                "chunks": chunks,
            })
    return rows, index_times, query_times


def ranking_summary(rows):
    answerable = [r for r in rows if r["gold"]]
    summary = {
        f"{name}@{k}": np.mean([metric(r["ranked"], r["gold"], k) for r in answerable])
        for name, metric in AT_K.items()
        for k in KS
    }
    summary["mrr"] = np.mean([reciprocal_rank(r["ranked"], r["gold"]) for r in answerable])
    summary["words@3"] = np.mean([sum(len(c.text.split()) for c in r["ranked"][:3]) for r in answerable])
    summary["n"] = len(answerable)
    return summary


def random_summary(rows, repeats=200):
    rng = random.Random(410)
    answerable = [r for r in rows if r["gold"]]
    totals = np.zeros(len(COLUMNS) + 1)
    for _ in range(repeats):
        for r in answerable:
            ranked = rng.sample(r["chunks"], len(r["chunks"]))
            scores = [metric(ranked, r["gold"], k) for metric in AT_K.values() for k in KS]
            totals += [*scores, reciprocal_rank(ranked, r["gold"])]
    return totals / (repeats * len(answerable))


def difference_interval(first, second, repeats=5000):
    differences = np.array([
        reciprocal_rank(a["ranked"], a["gold"]) - reciprocal_rank(b["ranked"], b["gold"])
        for a, b in zip(first, second)
        if a["gold"]
    ])
    rng = np.random.default_rng(410)
    means = rng.choice(differences, (repeats, len(differences))).mean(axis=1)
    return differences.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def detection_trials(rows):
    return [
        {
            "score": r["score"],
            "present": bool(r["gold"]),
            "hit": bool(r["gold"]) and bool(r["ranked"]) and recall_at(r["ranked"], r["gold"], 1) > 0,
        }
        for r in rows
    ]


def compare_variants(leases, queries, flags, cutoffs, split):
    items = {**queries, **flags}
    rows_out = []
    for name, factory in VARIANTS.items():
        factory(CHUNKERS["clause"](leases[0][1])).search("warm up")
        for keep_headers in (False, True):
            rows, _, query_times = run_config(leases, items, name, "clause", keep_headers)
            asked = ranking_summary([r for r in rows if r["item"] in queries])
            flagged = [r for r in rows if r["item"] in flags]

            key = f"{name}, headers {'yes' if keep_headers else 'no'}"
            trials = detection_trials(flagged)
            if split == "tune":
                cutoffs[key] = best_cutoff(trials)
            precision, recall, f1 = detection_scores(trials, cutoffs[key])

            early = [r for r in rows if r["item"] == "q01" and r["gold"]]
            hits = [sum(recall_at(r["ranked"], r["gold"], k) > 0 for r in early) for k in (1, 3)]

            rows_out.append([
                name, "yes" if keep_headers else "no",
                f"{asked['precision@1']:.2f}", f"{asked['recall@1']:.2f}", f"{asked['f1@1']:.2f}",
                f"{asked['precision@3']:.2f}", f"{asked['recall@3']:.2f}", f"{asked['f1@3']:.2f}",
                f"{asked['mrr']:.2f}", f"{ranking_summary(flagged)['mrr']:.2f}",
                f"{precision:.2f}", f"{recall:.2f}", f"{f1:.2f}",
                f"{hits[0]}/{len(early)}", f"{hits[1]}/{len(early)}",
                f"{1000 * np.median(query_times):.2f}",
            ])
    return table(["variant", "headers", "precision@1", "recall@1", "F1@1", "precision@3", "recall@3", "F1@3",
                  "MRR", "flag MRR", "flag precision", "flag recall", "flag F1",
                  "move-out @1", "move-out @3", "query ms"], rows_out)


def scan_summary(leases, limit=8):
    final = read_json("data/final.json")
    flags = read_json("data/redflags.json")
    shown = correct = present = 0
    for _, text, gold in leases:
        chunks = CHUNKERS[final["chunker"]](text, keep_headers=final["keep_headers"])
        retriever = VARIANTS[final["variant"]](chunks)
        present += sum(bool(gold[flag["id"]]) for flag in flags)
        for flag, result in top_matches(retriever, flags, limit):
            shown += 1
            correct += bool(gold[flag["id"]]) and recall_at([result.chunk], gold[flag["id"]], 1) > 0
    precision, recall = correct / shown, correct / present
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return table(["shown", "correct", "precision", "recall", "F1"],
                 [[shown, correct, f"{precision:.2f}", f"{recall:.2f}", f"{f1:.2f}"]])


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def failures(runs, texts, items):
    lines = ["# Misses at rank 1 (clause chunks, no headers)"]
    for pair in zip(*runs.values()):
        gold = pair[0]["gold"]
        if not gold or all(r["ranked"] and recall_at(r["ranked"], gold, 1) > 0 for r in pair):
            continue
        text = texts[pair[0]["lease"]]
        expected = " / ".join(text[min(s):max(s) + 1] for s in gold)
        lines.append(f"\n## {pair[0]['item']}: {items[pair[0]['item']]}\n\n{pair[0]['lease']}\n\n- expected: {expected}")
        for method, row in zip(runs, pair):
            top = row["ranked"][0].text if row["ranked"] else "no matches"
            lines.append(f"- {method}: {top}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "held_out"], default="tune")
    split = parser.parse_args().split

    queries = {q["id"]: q["question"] for q in read_json("tests/data/queries.json")}
    flags = {f["id"]: f["query"] for f in read_json("data/redflags.json")}
    items = {**queries, **flags}
    leases = load_split(split)

    for retriever in RETRIEVERS.values():
        retriever(CHUNKERS["clause"](leases[0][1])).search("warm up")

    cutoff_path = RESULTS / "cutoffs.json"
    cutoffs = json.loads(cutoff_path.read_text()) if split == "held_out" else {}

    ranking, speed, detection, default_runs = [], [], [], {}
    for chunker in CHUNKERS:
        for keep_headers in (False, True):
            headers = "yes" if keep_headers else "no"
            for method in RETRIEVERS:
                rows, index_times, query_times = run_config(leases, items, method, chunker, keep_headers)
                asked = [r for r in rows if r["item"] in queries]
                flagged = [r for r in rows if r["item"] in flags]

                for kind, subset in (("questions", asked), ("red flags", flagged)):
                    s = ranking_summary(subset)
                    ranking.append([kind, method, chunker, headers, s["n"]]
                                   + [f"{s[column]:.2f}" for column in COLUMNS]
                                   + [f"{s['mrr']:.2f}", f"{s['words@3']:.0f}"])

                speed.append([method, chunker, headers,
                              f"{1000 * np.mean(index_times):.1f}",
                              f"{1000 * np.median(query_times):.2f}",
                              f"{1000 * np.percentile(query_times, 95):.2f}"])

                if (chunker, keep_headers) == DEFAULT:
                    default_runs[method] = rows
                    trials = detection_trials(flagged)
                    if split == "tune":
                        cutoffs[method] = best_cutoff(trials)
                    precision, recall, f1 = detection_scores(trials, cutoffs[method])
                    detection.append([method, f"{cutoffs[method]:.3f}", f"{precision:.2f}",
                                      f"{recall:.2f}", f"{f1:.2f}"])

        rows = default_runs["bm25"] if chunker == DEFAULT[0] else run_config(leases, items, "bm25", chunker, False)[0]
        for kind, ids in (("questions", queries), ("red flags", flags)):
            values = random_summary([r for r in rows if r["item"] in ids])
            ranking.append([kind, "random", chunker, "no", "-"] + [f"{v:.2f}" for v in values] + ["-"])

    variants = compare_variants(leases, queries, flags, cutoffs, split)
    ranking.sort(key=lambda row: row[0])
    mean, low, high = difference_interval(default_runs["dense"], default_runs["bm25"])

    report = "\n\n".join([
        f"# Results: {split} split ({len(leases)} synthetic leases)",
        "## Ranking",
        table(["items", "method", "chunker", "headers", "n", *COLUMNS, "MRR", "words@3"], ranking),
        f"MRR difference, dense minus bm25 (clause, no headers, all items): {mean:+.3f}, "
        f"95% bootstrap interval {low:+.3f} to {high:+.3f}",
        "## Red-flag detection (top result per flag, clause, no headers)",
        table(["method", "cutoff", "precision", "recall", "F1"], detection),
        "## Improvements (clause chunks)",
        variants,
        "## Demo scan (8 highest-scoring flag matches per lease)",
        scan_summary(leases),
        "## Speed in milliseconds",
        table(["method", "chunker", "headers", "index per lease", "query median", "query p95"], speed),
    ])

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{split}.md").write_text(report + "\n")
    if split == "tune":
        cutoff_path.write_text(json.dumps(cutoffs, indent=2) + "\n")
        texts = {name: text for name, text, _ in leases}
        (RESULTS / "tune_failures.md").write_text(failures(default_runs, texts, items))
    print(report)


if __name__ == "__main__":
    main()
