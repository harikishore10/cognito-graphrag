# Evaluation

How Cognito measures retrieval and answers. The goal is to compare retrieval strategies (vector-only, BM25-only and hybrid) on the same questions and the same corpus, one question category at a time.

## Architecture

```
eval/dataset.jsonl ──► dataset.py ──► runner.py ──► /search (per mode) ──► metrics.py
  (questions)         load + validate     │                                   │
                                          └─► /ask + judge.py (optional)      ▼
                                                                    summary per category
                                                                              │
                     report.py: run ID, dataset hash, corpus snapshot,  ◄─────┘
                     retrieval config ──► eval/results/<label>.json ──► compare_runs.py
```

| Module | Role |
|---|---|
| `app/evaluation/dataset.py` | Schema, loading and validation. Reads schema v1 and v2. |
| `app/evaluation/metrics.py` | Page-level ranking metrics with graded relevance and evidence groups. |
| `app/evaluation/runner.py` | Calls the API over HTTP, scores each question, summarises per category. |
| `app/evaluation/judge.py` | LLM judge for answers: faithfulness, correctness, refusal. |
| `app/evaluation/report.py` | Run metadata, corpus snapshot, JSON export and run comparison. |
| `scripts/evaluate.py` | Command-line entry point. |
| `scripts/compare_runs.py` | Compares modes within a run, or one mode across two runs. |

The evaluation is a client of the running API: it uses `/documents`, `/search` and `/ask` like any other caller, so it measures the deployed configuration.

## Dataset schema

A dataset is a JSONL file with one question per line.

### Schema v2

```json
{"id": "m01", "category": "multi_hop",
 "question": "...", "reference": "...",
 "evidence_groups": [["https://a"], ["https://b", "https://b-mirror"]],
 "required_urls": ["https://a"], "acceptable_urls": ["https://b", "https://b-mirror"],
 "evidence": [{"url": "https://a", "quote": "..."}]}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique, non-empty string with no surrounding whitespace. |
| `category` | yes | One of `single`, `identifier`, `multi_hop`, `synthesis`, `unanswerable`, `off_topic`. |
| `question` | yes | At least 8 characters. |
| `reference` | depends on category | Non-empty for answerable categories. `null` for `unanswerable` and `off_topic`. |
| `evidence_groups` | answerable categories | A list of groups. Every group is needed. Any one URL in a group satisfies it. |
| `required_urls` | no | Must be a subset of the group URLs. |
| `acceptable_urls` | no | Any URL here that is in no group is a *supporting* page: relevant, but it satisfies no group. |
| `answerable` | no | If present, must agree with the category. |
| `evidence` | no | Each entry's `url` must be a group URL, and a `quote` must not be empty. |
| anything else | no | Kept unchanged in `EvalQuestion.extra`, for example `key_facts` or `hop`. |

Number of evidence groups per category:

| Category | Groups |
|---|---|
| `single`, `identifier` | exactly 1 |
| `multi_hop` | 2 or more |
| `synthesis` | 1 or more |
| `unanswerable`, `off_topic` | none, and no relevant URLs |

URLs must be `http` or `https`, with a host and no whitespace or fragment. A URL may belong to only one group, and a group may not repeat a URL. When a list of corpus URLs is given (`--corpus-urls`, by default `scripts/demo_urls.txt`), every evidence URL must be in it.

Validation reads the whole file and raises a single `DatasetValidationError` that lists every problem with its line number and question ID. `scripts/evaluate.py` prints these errors and exits with status 2.

### Schema v1 (still accepted)

The original format, used by the shipped 43-question `eval/dataset.jsonl`: `kind` (`single` / `multi` / `unanswerable`) plus a flat `relevant_urls` list. Rows are converted on load:
- `single` stays `single`.
- `multi` becomes `multi_hop`, with each URL as its own group, because the v1 definition was that the answer needs every listed page.
- `unanswerable` stays `unanswerable`.

A file may not mix the two schemas.

## Metrics

All retrieval metrics are at **page level**. `/search` returns parent chunks, so several results can come from one page. Each page counts once, at the rank of its first chunk. The runner fetches `depth` results (default 20, the API maximum), so ranks beyond k are still known.

Relevance grades:

| Grade | Page |
|---|---|
| 2 | in an evidence group (required evidence, or an accepted alternative for it) |
| 1 | supporting: in `acceptable_urls` but in no group |
| 0 | anything else |

Definitions, for one question with groups G₁…Gₙ:

| Metric | Definition |
|---|---|
| **Hit@k** | 1 if at least one group is satisfied in the top k. |
| **Recall@k** | Satisfied groups ÷ n. Recall counts groups, not pages, so a group with three interchangeable pages is fully recalled by any one of them. For multi-hop questions, one retrieved hop out of two gives 0.5, not a hit. |
| **Precision@k** | Pages with grade > 0 in the top k, divided by k. The denominator stays k even when fewer pages came back, so returning nothing is not rewarded. A question with one relevant page can score at most 1/k, so compare precision between retrievers, not against 1. |
| **MRR** | 1 / rank of the first page with grade > 0, over the whole fetched ranking (not cut at k). 0 if none. |
| **nDCG@k** | Gain is 2^grade − 1 and the discount is log₂(rank + 1). Each group earns its grade-2 gain once, at its first page; a second page from the same group adds nothing. Supporting pages earn the grade-1 gain. The ideal ranking is one page per group, then every supporting page, cut at k, so the score lies in [0, 1]. |
| **All-required@k** | 1 if every group is satisfied in the top k. This is the multi-hop completion rate. |
| **Last-required rank** | The rank at which the last group is satisfied: how deep a reader must go to have all the evidence. `None` if some group never appears in the fetched results. |

Category summaries average these metrics over questions (rounded to 4 places). For categories where some question has more than one group, the summary adds:
- `all_required@k`
- `all_required_found_rate`: share of questions whose every group appears anywhere in the fetched results
- `mean_last_required_rank`: averaged over the questions where all groups were found
- `n_multi_group`

## Category-specific scoring

Results are reported **per category and never pooled**. There is no "all questions" score: a mean over single-page lookups and multi-hop questions would hide the differences the evaluation exists to measure.

- **Answerable categories** (`single`, `identifier`, `multi_hop`, `synthesis`): retrieval metrics as above. With answers enabled, also faithfulness, correctness, citation rate and p50 latency from the judge.
- **Unanswerable and off-topic**: nothing is relevant, so ranking metrics do not apply.
  - Retrieval reports `empty_retrieval_rate`, the share of questions where search returned nothing. Those questions take `/ask`'s no-sources path without a model call.
  - Answers are classified per question as:
    - `abstained`: no sources were returned, or the judge says the answer declined
    - `answered`: the judge says it gave an answer, which is a false answer here
    - undetermined: no judge verdict, or an error
  - The summary reports `abstention_rate` and `false_answer_rate` over the decided questions, and the `undetermined` count. No answer-quality score is computed for these categories.

## Running an evaluation

Start the API and seed the demo corpus (see the README), then from `backend/`:

```bash
python scripts/evaluate.py --no-answers --label baseline-retrieval   # retrieval only: no model calls
python scripts/evaluate.py --label baseline                          # + answers graded by the judge
python scripts/evaluate.py --dataset eval/other.jsonl --k 10 --modes hybrid,vector
```

Options:
- `--k`: cut-off for the @k metrics. Default 5.
- `--depth`: results fetched per query, up to 20.
- `--modes`: any of `hybrid`, `vector`, `bm25`.
- `--corpus-urls`: the seeded URL list that evidence must come from. Pass `''` to skip this check.

Answers and judging call Amazon Bedrock. Retrieval-only runs need no credentials.

Outputs in `backend/eval/results/`:
- `<label>.json`: the run record (below)
- `<label>.md`: the tables
- `<label>.ragas.jsonl`: answered questions in RAGAS field names, only when answers were collected

### The run record

```json
{
  "run": {
    "format": 2, "run_id": "…", "label": "baseline", "timestamp": "2026-12-15T09:30:00+00:00",
    "api": "http://127.0.0.1:8000",
    "dataset": {"source": "dataset.jsonl", "sha256": "…", "schema": "v1", "questions": 43,
                "categories": {"single": 31, "multi_hop": 9, "unanswerable": 3}},
    "corpus": {"snapshot_id": "…", "ready_documents": 18, "other_documents": 0,
               "content_hashes_known": true},
    "retrieval": {"modes": ["hybrid", "vector", "bm25"], "k": 5, "depth": 20,
                  "embedding_model": "BAAI/bge-small-en-v1.5", "embedding_dim": 384,
                  "search_candidates": 30, "rrf_k": 60, "vector_min_similarity": null,
                  "config_source": "…"},
    "judge": {"model": "…", "input_tokens": 0, "output_tokens": 0}
  },
  "summary": {"k": 5, "retrieval": {"<mode>": {"<category>": {…}}}, "answers": {"<category>": {…}}},
  "retrieval": [{"id": "q01", "category": "single", "mode": "hybrid", "returned": 12,
                 "ranked": [{"url": "…", "grade": 2}, …], "hit": 1.0, "recall": 1.0, …}],
  "answers": [{"id": "q01", "answer": "…", "sources": […], "verdict": {…}, …}]
}
```

Fields:
- `dataset.sha256`: hash of the dataset file's bytes.
- `corpus.snapshot_id`: hashes each ready page's URL together with the `content_hash` of the text that was chunked. `GET /documents` exposes `content_hash` for this. Re-ingesting a page whose text changed gives a new snapshot ID.
- `judge`: present only when answers are judged.

## Comparing retrieval strategies

```bash
python scripts/compare_runs.py eval/results/baseline.json                    # hybrid and bm25 vs vector
python scripts/compare_runs.py eval/results/baseline.json --baseline bm25
python scripts/compare_runs.py eval/results/a.json eval/results/b.json --mode hybrid
```

The script prints a table per category with each metric for side a, side b, and the difference b − a.
- For `mean_last_required_rank`, lower is better.
- Two runs are compared only if their dataset hash, corpus snapshot, k and embedding model all match. Otherwise the script lists the differences and exits with status 1, unless `--force` is given.
- Modes within one run always share these, so they are always comparable.

No comparison results are published yet. The README's baseline item is still open.

## Known limitations

- **Retrieval configuration comes from the evaluation's environment.** The API does not report its settings, so `run.retrieval` (embedding model, `rrf_k`, candidates, minimum similarity) is read from the environment running `evaluate.py`. `config_source` says so. If the API runs with different settings, the record is wrong.
- **The corpus snapshot identifies indexed text, not source revisions.** It changes when a page's extracted text changes. It does not record which Wikipedia revision was fetched, and live pages drift over time. Pin revisions in the seed list if runs must be exactly repeatable.
- **The shipped dataset is v1.** Its 43 questions include no identifier, synthesis or on-topic unanswerable questions. Of its 9 multi-page questions, an audit found only 2 that genuinely need both pages. Those categories have no numbers until a v2 dataset is approved and added.
- **Small samples.** Per-category counts are small, and no confidence intervals or significance tests are computed. Treat differences of a few questions as noise.
- **Precision@k has a low ceiling** on questions with one relevant page (1/k). Read it comparatively.
- **Abstention needs the judge** whenever sources were returned. Without it, those unanswerable questions are counted as undetermined.
- **Answers are only evaluated for hybrid retrieval**, because `/ask` always uses hybrid.
- **Unit tests use fakes.** The tests cover dataset validation, metrics, summaries and the run record with deterministic fixtures, without real embeddings or Bedrock. They do not show how any retrieval mode performs.
