# Lease Checker

Search a lease for answers and clauses worth checking before you sign it.
This is a course project, not legal advice.

## Setup

Needs Python 3.12. The first run downloads two small models from Hugging Face
(about 90 MB each). Lease text is processed on your own computer.

```bash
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

Leases can be `.txt` or `.pdf`. Scanned PDFs without a text layer are not supported.

## How it works

1. The text is extracted, wrapped lines are rejoined and headings are detected.
2. The lease is split into one chunk per clause.
3. Everyday words in the question are expanded with legal terms.
4. BM25 and embedding search are combined with reciprocal rank fusion.
5. A cross-encoder reranks the top 10.

The red-flag scan searches for 25 common problems and shows the 8 strongest
matches. About half of them are wrong, so treat them as places to look.

## Evaluation

```bash
python eval/run_eval.py
```

```bash
python eval/run_eval.py --split held_out
```

Results are written to `eval/results/`.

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
pytest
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
I used ai as a pair programmer to help me speed up writing some files as well as debugging. It also generated all of the leases/test data as i was having formatting issues using pdfs initially and it was simpler to generate txts.
