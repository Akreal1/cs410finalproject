import subprocess
import sys
from pathlib import Path

from leasechecker.chunk import Chunk
from leasechecker.redflags import group_by_clause, top_matches
from leasechecker.retrieve import Result

ROOT = Path(__file__).resolve().parent.parent


class FakeRetriever:
    def search(self, query, k=1):
        scores = {"low": 1.0, "high": 3.0, "also high": 2.0}
        return [Result(Chunk(0, 4, "text"), scores[query])] if query in scores else []


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "app.py"), *args], capture_output=True, text=True)


def test_scan_sorts_limits_and_groups():
    flags = [{"name": q, "query": q} for q in ["low", "high", "also high", "missing"]]
    matches = top_matches(FakeRetriever(), flags, limit=2)
    assert [flag["name"] for flag, _ in matches] == ["high", "also high"]
    assert group_by_clause(matches)[0][1] == ["high", "also high"]


def test_cli_answers_a_question():
    result = run(str(ROOT / "tests/data/leases/s01.pdf"), "-q", "can i get a dog")
    assert result.returncode == 0
    assert "Pets are prohibited" in result.stdout


def test_cli_reports_a_missing_file():
    result = run("nope.pdf", "-q", "rent")
    assert result.returncode != 0
    assert "Could not open the lease" in result.stderr
