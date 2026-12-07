# Cognito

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
    EMB --> PGV[(Supabase pgvector)]
    API --> BM25[BM25 index]
    NEO --> RRF[Reciprocal Rank Fusion]
    PGV --> RRF
    BM25 --> RRF
    RRF --> LLM[Gemini Flash]
    LLM -->|streamed answer| EXT
```

## Design decisions

| Decision | Reason |
|---|---|
| Reciprocal Rank Fusion, k = 60 | BM25, cosine and graph scores are on different scales. RRF needs only ranks. |
| spaCy first, LLM as fallback for relations | Most pages are processed without an LLM call. |
| CPU-bound NLP in a process pool | Saving a page should not block the API. |
| Answers streamed over SSE | The first words appear before generation finishes. |

## Progress

- [x] Rank fusion (`backend/app/retrieval/fusion.py`), with tests
- [x] API skeleton with `/health`
- [ ] Save a webpage: extract, chunk, embed
- [ ] Vector and BM25 retrieval
- [ ] Entity and relation extraction into Neo4j
- [ ] Graph retrieval
- [ ] Streamed answers with sources
- [ ] Chrome extension: Ask, Graph, Gaps and Stats tabs
- [ ] JWT auth
- [ ] Evaluation with RAGAS: vector-only against hybrid with graph

## Run it

Requires Python 3.11+.

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python -m uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs.

## Author

Hari Kishore, B.Tech Artificial Intelligence and Data Science, Bannari Amman Institute of Technology
