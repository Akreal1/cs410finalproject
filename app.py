import argparse
import json
import textwrap
from pathlib import Path

from huggingface_hub.utils import logging as hub_logging
from transformers.utils import logging

from leasechecker.chunk import CHUNKERS
from leasechecker.ingest import load_lease
from leasechecker.redflags import group_by_clause, top_matches
from leasechecker.retrieve import VARIANTS

DATA = Path(__file__).resolve().parent / "data"


def read_json(name):
    return json.loads((DATA / name).read_text())


def wrap(text):
    return textwrap.fill(text, width=88, initial_indent="    ", subsequent_indent="    ")


def build_retriever(path):
    final = read_json("final.json")
    chunks = CHUNKERS[final["chunker"]](load_lease(path), keep_headers=final["keep_headers"])
    return VARIANTS[final["variant"]](chunks)


def answer(retriever, question):
    results = retriever.search(question, k=3)
    if not results:
        print("\nNothing found.")
        return

    print("\nClosest clauses. The lease may not answer your question, so read them.")
    for number, result in enumerate(results, 1):
        print(f"\n{number}.\n{wrap(result.chunk.text)}")


def scan(retriever, limit):
    print("\nClauses worth checking. These are search matches, not confirmed problems,")
    print("and the scan can miss things.")
    for chunk, names in group_by_clause(top_matches(retriever, read_json("redflags.json"), limit)):
        print(f"\nCheck for: {', '.join(names)}\n{wrap(chunk.text)}")


def interactive(retriever, limit):
    print("\nAsk a question, type 'flags' to scan the lease, or 'quit'.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in ("quit", "exit", "q"):
            return
        if question.lower() == "flags":
            scan(retriever, limit)
        elif question:
            answer(retriever, question)


def main():
    parser = argparse.ArgumentParser(description="Search a lease before you sign it.")
    parser.add_argument("lease", help="a .txt or .pdf lease")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    parser.add_argument("--flags", action="store_true", help="scan for red flags and exit")
    parser.add_argument("--limit", type=int, default=8, help="number of red-flag matches to show")
    args = parser.parse_args()

    hub_logging.set_verbosity_error()
    logging.set_verbosity_error()
    logging.disable_progress_bar()

    try:
        retriever = build_retriever(args.lease)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not open the lease: {error}")

    print("Lease Checker (not legal advice)")
    if args.question:
        answer(retriever, args.question)
    if args.flags:
        scan(retriever, args.limit)
    if not args.question and not args.flags:
        interactive(retriever, args.limit)


if __name__ == "__main__":
    main()
