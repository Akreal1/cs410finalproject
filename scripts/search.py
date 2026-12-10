import argparse

from leasechecker.chunk import CHUNKERS
from leasechecker.ingest import load_lease
from leasechecker.retrieve import RETRIEVERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lease")
    parser.add_argument("question")
    parser.add_argument("--chunker", choices=CHUNKERS, default="clause")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    chunks = CHUNKERS[args.chunker](load_lease(args.lease))
    for name, retriever in RETRIEVERS.items():
        print(f"\n{name}")
        results = retriever(chunks).search(args.question, args.k)
        if not results:
            print("  no matches")
        for result in results:
            print(f"  {result.score:6.3f}  {result.chunk.text}")


if __name__ == "__main__":
    main()
