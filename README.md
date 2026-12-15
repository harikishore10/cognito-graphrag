# Cognito

[![CI](https://github.com/harikishore10/cognito-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/harikishore10/cognito-graphrag/actions/workflows/ci.yml)

A personal knowledge system built on GraphRAG. Save webpages from a Chrome extension, then search them and ask questions. Answers draw on keyword search, vector search and a knowledge graph together.

> **Status: early development.** The architecture is settled and the build has started. See [Progress](#progress) for what works today.

## Why a graph?

Vector search finds passages that sound like the question. It struggles when the answer depends on how things in different documents are connected. Cognito extracts entities and relations from each saved page into Neo4j, so retrieval can follow those links as well as match text.

## Architecture

```mermaid
flowchart LR
    EXT[Chrome extension<br/>Manifest V3] -->|save| API[FastAPI backend]
    EXT -->|ask| API
    API --> NLP[spaCy NER +<br/>relation extraction]
    API --> EMB[bge-small-en-v1.5<br/>embeddings]
    NLP --> NEO[(Neo4j Aura)]
    EMB --> PGV[(Postgres + pgvector<br/>Amazon RDS)]
    API --> BM25[BM25 index<br/>in memory, per user]
    NEO --> RRF[Reciprocal Rank Fusion]
    PGV --> RRF
    BM25 --> RRF
    RRF --> LLM[Amazon Bedrock]
    LLM -->|streamed answer| EXT
```

## Design decisions

| Decision | Reason |
|---|---|
| Reciprocal Rank Fusion, k = 60 | BM25, cosine and graph scores are on different scales. RRF needs only ranks. |
| spaCy first, LLM as fallback for relations | Most pages are processed without an LLM call. |
| CPU-bound NLP in a process pool | Saving a page should not block the API. |
| Answers streamed over SSE | The first words appear before generation finishes. |
| Bedrock Converse API, model id in config | Claude Haiku 4.5 (India inference profile) by default; switching to Nova Lite is a config change. |
| Context packed to a hard token budget | Whole parents in rank order, skipping any that overflow for smaller ones further down. Cost per answer is bounded. |
| No model call when nothing matches | An empty source list gets a fixed "not in your pages" reply, so ungrounded answers are impossible and cost nothing. |
| Answer cache keyed by a per-user corpus version | Saving or deleting a page bumps the version, which invalidates that user's cached answers. |
| Parent-child chunks | ~128-token children are embedded and ranked; their ~384-token parents go to the LLM. Precise matching, enough context, and three parents fit the ~1,100-token budget. |
| Title and section prefixed before embedding | A chunk like "It was released in 2019" stays findable. The stored text is unchanged. |
| fastembed (ONNX) instead of sentence-transformers | Same bge-small model without PyTorch, so the API runs on a small instance. |
| BM25 in process memory, Postgres as source of truth | Postgres `ts_rank` is not BM25. Per-user postings are small at this scale and are rebuilt at startup. |
| The extension sends page HTML, the backend never fetches URLs | Pages behind the user's logins work, and the server makes no outbound requests on a user's behalf. |
| Save returns 202 at once; processing runs in the background | The raw HTML is stored first, so a crash mid-job is retried at the next startup. A revision number stops a stale job from overwriting a newer save. |

## Progress

- [x] Rank fusion (`backend/app/retrieval/fusion.py`), with tests
- [x] API skeleton with `/health`
- [x] Save a webpage: extract, chunk, embed, store (`POST /documents`)
- [x] Hybrid search: vector + BM25 in parallel, fused with RRF, grouped to parent chunks (`POST /search`)
- [x] List and delete documents; demo corpus seeder (`scripts/seed_demo.py`)
- [ ] Entity and relation extraction into Neo4j
- [ ] Graph retrieval
- [x] Streamed, cited answers from Amazon Bedrock over SSE (`POST /ask`), with answer and query-embedding caches
- [ ] Chrome extension: Ask, Graph, Gaps and Stats tabs
- [ ] JWT auth
- [x] Evaluation harness: 43-question set, retrieval metrics per mode, LLM-judged answers, RAGAS export (`scripts/evaluate.py`)
- [x] Evaluation framework: validated v2 dataset schema with evidence groups, graded metrics (precision, nDCG, multi-hop completion), per-category results, reproducible run records, run comparison ([docs/evaluation.md](docs/evaluation.md))
- [ ] Baseline numbers on real embeddings and Bedrock, then hybrid + graph against them

## Run it

Requires Python 3.11+ and, for Postgres, Docker.

```bash
docker compose up -d postgres         # optional: without it the API uses an in-memory store
cd backend
python -m venv .venv
.venv\Scripts\activate                # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                # macOS/Linux: cp .env.example .env
python -m pytest
python -m uvicorn app.main:app --reload
```

The first start downloads bge-small-en-v1.5 (about 70 MB). Then open http://127.0.0.1:8000/docs.

To run the Postgres integration tests too, set `COGNITO_TEST_DATABASE_URL` to a throwaway database. The tests drop its tables.

### Saving a page

```bash
curl -X POST http://127.0.0.1:8000/documents -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/post", "html": "<html>...</html>"}'
# 202 {"id": "...", "status": "pending", ...}
curl http://127.0.0.1:8000/documents/<id>
# {"status": "ready", "chunk_count": 14, ...}
curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"query": "how does HNSW work?", "limit": 3}'
# {"results": [{"title": ..., "section": ..., "text": <parent chunk>, "score": 0.0328,
#               "matched": [{"text": <child chunk>, "ranks": {"vector": 1, "bm25": 1}}]}]}
```

### Asking a question

Needs Bedrock access; see [docs/bedrock-setup.md](docs/bedrock-setup.md).

```bash
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Who introduced the transformer architecture?"}'
# event: sources  data: {"sources": [{"n": 1, "title": ..., "url": ..., "text": ...}]}
# event: token    data: {"text": "The transformer was introduced"}
# ...
# event: done     data: {"citations": [1], "cached": false, "usage": {...}, "latency_ms": 1840}
```

### Evaluation

`backend/eval/dataset.jsonl` holds 43 questions over the demo corpus, in the original v1 format:
- 31 single-page questions
- 9 multi-page questions, whose answer needs two or more pages (where the graph should help)
- 3 off-topic questions that should be declined

The loader also reads a v2 format with six categories: single, identifier, multi-hop, synthesis, unanswerable and off-topic. In v2, evidence groups say which pages a question needs. Every dataset is validated before a run.

```bash
python scripts/evaluate.py --no-answers --label baseline-retrieval   # free: no model calls
python scripts/evaluate.py --label baseline                          # + answers graded by an LLM judge
python scripts/compare_runs.py eval/results/baseline-retrieval.json  # hybrid and BM25 vs vector
```

The script reports, **per question category** (never pooled across categories):
- **Retrieval,** for hybrid, vector-only and BM25-only, at page level:
  - hit@5, recall@5 over evidence groups, precision@5, MRR and graded nDCG@5
  - for multi-hop questions: all-required@5 and the rank at which the last needed page appears
- **Answers:** faithfulness to the sources, correctness against the reference, citation rate and latency. For unanswerable and off-topic questions it reports abstention and false-answer rates instead.
- **A suggested vector similarity threshold.**

Each run writes a JSON record to `backend/eval/results/`, with a run ID, the dataset hash, a corpus snapshot ID and the retrieval settings, so runs can be compared. With answers, it also writes a `.ragas.jsonl` file for scoring with RAGAS. Schema, metric definitions and limitations: [docs/evaluation.md](docs/evaluation.md).

### Demo corpus

With the API running, `python scripts/seed_demo.py` saves the 18 linked Wikipedia pages in `scripts/demo_urls.txt`.

## Author

Hari Kishore, B.Tech Artificial Intelligence and Data Science, Bannari Amman Institute of Technology
