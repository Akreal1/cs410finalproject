# Lease Checker

Search a lease for answers and clauses worth checking before you sign it.
This is a course project, not legal advice.

## Setup

Needs Python 3.12. The first run downloads two small models from Hugging Face
(about 90 MB each). Lease text is processed on your own computer.

Tested on macOS. Linux should work but has not been tried.

```bash
git clone https://github.com/Akreal1/cs410finalproject.git
cd cs410finalproject
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py tests/data/leases/s03.pdf
```

Type a question, `flags` to scan the lease, or `quit`.

```bash
python app.py tests/data/leases/s01.pdf -q "can i get a dog"
```

```bash
python app.py tests/data/leases/s01.pdf --flags
```

For the dog question, the first result should be:

```
1.
    7. PETS Pets are prohibited, including visiting pets. Assistance animals are
    permitted as required by law.
```

Leases can be `.txt` or `.pdf`. Scanned PDFs without a text layer are not supported.

## How it works

A question goes through these steps:

lease file → clean text → clause chunks → BM25 and embeddings → combined
ranking → reranker → top 3 clauses

### Reading the lease (`ingest.py`)

Text files are read directly and PDFs with `pypdf`. The text is cleaned by
normalizing characters, removing page numbers, and rejoining wrapped and
hyphenated lines. Headings are found with rules on numbering, capitalization and
line length.

### Chunking (`chunk.py`)

Three chunkers are implemented:

| Chunker | Chunk |
|---|---|
| fixed | 100 words, overlapping by 20 |
| sentence | 3 sentences, overlapping by 1 |
| clause | one clause, split by sentences if over 150 words |

The app uses clause chunks with headings kept. They are readable on their own.
Fixed windows give so few chunks on short leases that random order already scores
well.

### Search (`retrieve/`)

- **BM25:** keyword scoring with `rank-bm25`, with common words removed. The
  improved version also stems words, so "subletting" matches "sublet".
- **Embeddings:** cosine similarity using `all-MiniLM-L6-v2`.
- **Hybrid:** reciprocal rank fusion of the two, adding `1 / (60 + rank)` from
  each.
- **Reranker:** `ms-marco-MiniLM-L-6-v2`, a cross-encoder, rescores the top 10
  hybrid results.

### Query expansion (`expand.py`)

Renters and leases use different words. A short list of rules adds legal terms to
a question, so "move out early" also searches for "terminate" and "surrender".

### Red-flag scan (`redflags.py`)

Each of the 25 descriptions in `data/redflags.json` is run as a search. The 8
highest-scoring matches are shown. About half are wrong, so treat them as places
to look. A score cutoff for raising alerts was also tried, but its F1 fell from
0.66 on the tuning leases to 0.25 on the held-out leases.

### Main files

| File | Purpose |
|---|---|
| `app.py` | command-line interface |
| `data/final.json` | chunker and search method used by the app |
| `data/labels.json` | answer key: which text answers each question and red flag |
| `eval/run_eval.py` | runs every comparison |
| `eval/metrics.py` | precision, recall, F1 and MRR |

## Evaluation

There are 12 leases, 30 questions and 25 red flags. The final method was chosen
on 6 leases and the table below is from the other 6, using clause chunks with
headings kept. A result counts as correct if it covers at least half of a labeled
sentence.

| Method | Precision@1 | Recall@3 | F1@3 | MRR | Median query |
|---|---|---|---|---|---|
| BM25 | 0.32 | 0.39 | 0.20 | 0.36 | 0.02 ms |
| BM25 + stemming + expansion | 0.67 | 0.81 | 0.42 | 0.74 | 0.1 ms |
| Embeddings | 0.65 | 0.78 | 0.40 | 0.76 | 3.3 ms |
| Embeddings + expansion | 0.79 | 0.83 | 0.43 | 0.85 | 3.3 ms |
| Hybrid + expansion | 0.74 | 0.88 | 0.45 | 0.83 | 3.5 ms |
| Reranker + expansion (used) | 0.80 | 0.91 | 0.47 | 0.87 | 11 ms |

F1@3 is low for every method because most questions have only one or two correct
sentences, so some of the three results are always wrong.

Query times were measured on an Apple M4 Pro and do not include loading the
models. Embedding a lease takes about 8 ms and building the BM25 index under 1 ms.

The expansion rules were written after seeing the test questions and leases, so
the gains from expansion are probably larger than they would be on new questions.

### Tuning and held-out leases

The final method, on the leases used to choose it and on the leases kept aside:

| Measure (questions) | Tuning | Held-out |
|---|---|---|
| Precision@1 | 0.93 | 0.80 |
| Recall@3 | 0.97 | 0.91 |
| F1@3 | 0.50 | 0.47 |
| MRR | 0.95 | 0.87 |

### Chunking

Held-out questions, headings removed:

| Chunker | Random recall@3 | BM25 recall@3 | Embeddings recall@3 | Embeddings MRR |
|---|---|---|---|---|
| fixed | 0.87 | 0.43 | 0.97 | 0.83 |
| sentence | 0.47 | 0.35 | 0.79 | 0.75 |
| clause | 0.27 | 0.35 | 0.74 | 0.71 |

Fixed windows score highest, but random order gets close because each lease has
only a few of them.

### Headings

Held-out MRR on questions with clause chunks:

| Method | Headings removed | Headings kept |
|---|---|---|
| BM25 | 0.33 | 0.36 |
| Embeddings | 0.71 | 0.76 |
| Reranker + expansion | 0.82 | 0.87 |

### "I need to move out early"

Number of leases where the right clause was ranked first, headings kept:

| Method | Tuning | Held-out |
|---|---|---|
| BM25 | 3 of 5 | 2 of 6 |
| Embeddings | 1 of 5 | 2 of 6 |
| Reranker + expansion | 5 of 5 | 4 of 6 |

### Red flags

| Approach | Leases | Precision | Recall | F1 |
|---|---|---|---|---|
| Score cutoff | tuning | 0.67 | 0.65 | 0.66 |
| Score cutoff | held-out | 0.41 | 0.17 | 0.25 |
| Top 8 matches (used) | tuning | 0.56 | 0.63 | 0.59 |
| Top 8 matches (used) | held-out | 0.44 | 0.53 | 0.48 |

The cutoff was chosen on the tuning leases. The top 8 approach was picked after
seeing how badly the cutoff did on the held-out leases, so its held-out scores are
not a blind test.

### Running it

```bash
python eval/run_eval.py
```

```bash
python eval/run_eval.py --split held_out
```

These rerun every comparison and write the full tables to `eval/results/`.

### Conclusion

Embedding search beat BM25, mostly because renters and leases use different words,
and both were fast enough to feel instant. The best scores are flattering, though.
Query expansion did the heavy lifting, and its rules were written after seeing the
test questions. Without it, the hybrid and reranker did no better than plain
embeddings. The leases are also short and synthetic. The red-flag scan is the
weakest part, wrong about half the time.

## Data

All data is synthetic and was generated for this project. No real leases are
used. This covers the leases in `data/leases/generated/` and `tests/data/leases/`,
the questions, the red-flag descriptions and the labels. Names, addresses and
companies are made up.

Because the data is synthetic and the leases are short, scores are probably higher
than they would be on real leases.

## Labeling

```bash
python scripts/label.py data/leases/generated/g01.txt
```

```bash
python scripts/review.py
```

The first command labels items that have no label yet. The second spot-checks a
random sample of existing labels.

## Tests

```bash
python -m pytest
```

## Layout

| Path | Contents |
|---|---|
| `src/leasechecker/` | ingestion, chunking, retrieval, expansion, red-flag scan |
| `app.py` | command-line interface |
| `data/` | generated leases, red flags, labels, splits, chosen settings |
| `tests/` | unit tests, sample leases and questions |
| `eval/` | metrics, experiment runner, results |
| `scripts/` | search comparison and labeling tools |

## AI usage
I used ai as a pair programmer to help me speed up implementation as well as debugging + testing. It also generated all of the leases/test data since that was the simplest way to get leases. I also used it to help write the setup instructions
