# Phase 4 — knowledge graph

Build entity and relation extraction into Neo4j, and make graph traversal a third
retriever alongside vector and BM25. This is the core of the project: it is what makes
Cognito GraphRAG rather than hybrid RAG, and the evaluation has to show whether it helps.

**Before writing any code, capture the baseline** (Phase 3). Without it there is nothing
to compare against:

```bash
docker compose up -d postgres
cd backend && python -m uvicorn app.main:app --reload     # leave running
python scripts/seed_demo.py
python scripts/evaluate.py --no-answers --label baseline-retrieval
python scripts/evaluate.py --label baseline                # needs Bedrock
git add eval/results/baseline* && git commit -m "Record Phase 3 baseline results"
```

Check the reference answers in `eval/dataset.jsonl` against the real pages while you are
there. They were written from knowledge of those articles, not from the fetched text.

---

## 1. Extraction — `app/graph/extract.py`

spaCy `en_core_web_sm` over each **parent** chunk (not children: SVO needs whole
sentences, and children overlap, which would duplicate relations).

**Entities.** Keep `PERSON, ORG, GPE, LOC, NORP, FAC, PRODUCT, WORK_OF_ART, EVENT,
LANGUAGE`. Drop `DATE, TIME, CARDINAL, ORDINAL, QUANTITY, PERCENT, MONEY` — they are
noise as graph nodes, and "2017" linking twenty pages is worse than useless.

**Relations.** Subject-verb-object from the dependency parse:
- subject: a token with dep `nsubj` or `nsubjpass` whose head is a verb
- predicate: the verb's lemma, plus any particle (`dep_ == "prt"`), so "acquired" and
  "made up" both come out sensibly
- object: from the same verb, a token with dep `dobj`, `attr`, `oprd`, or `pobj` through a
  `prep` child — keep the preposition in the predicate (`"work at"`, `"founded in"`)
- keep a triple only when both ends overlap a kept entity span; map each side to the
  entity whose span contains it. Drop triples where subject and object resolve to the
  same entity.
- carry the `chunk_id` (the parent's id) on every relation, so results can be traced back
  and a relation can be shown as evidence

**Passive voice.** With `nsubjpass`, the grammatical subject is the semantic object:
"DeepMind was acquired by Google" must come out as Google → acquired → DeepMind, using
the `agent`/`pobj` as the subject. Test this explicitly; getting it backwards silently
inverts a chunk of the graph.

**Coreference is out of scope.** spaCy has no built-in coref, and adding one is not worth
the dependency now. Note the limitation in the README: pronoun subjects are lost.

**Performance.** Use `nlp.pipe(texts, batch_size=…)` over a document's parents, and
disable pipes you do not need (`lemmatizer` is needed for predicates; `ner` and `parser`
both are; nothing else is). Load the model **once per process**, not per call.

**LLM fallback.** When spaCy yields fewer than `COGNITO_GRAPH_MIN_RELATIONS` relations for
a chunk, optionally ask Bedrock for triples as JSON. Gate it behind
`COGNITO_GRAPH_LLM_FALLBACK` (default **off** — it multiplies ingest cost) and reuse the
`LLM` protocol so it is testable with a scripted fake. Treat its output as untrusted:
validate the JSON shape and drop any triple whose ends are not in the chunk's text.

## 2. Entity resolution — `app/graph/resolve.py`

Normalise to a key: casefold, strip accents, drop possessives (`'s`), strip leading
articles, collapse whitespace and internal punctuation. `"Neo4j, Inc."`, `"Neo4j Inc"` and
`"neo4j"` must land on one key; `"Google"` and `"Google DeepMind"` must not.

- Keep a per-entity surface-form counter; the most frequent form becomes the display name.
- Store the other forms as aliases so the query side matches them.
- Resolution is per user. Do not share keys across users.

Where exactly two entities differ only by a suffix like `Inc`, `Ltd`, `Corp`,
`University`, decide deliberately and write the decision in a comment. Over-merging is
worse than under-merging: it creates false graph paths that retrieval will trust.

## 3. Graph store — `app/graph/store.py`

A `GraphStore` Protocol with `Neo4jGraphStore` and `MemoryGraphStore`, matching the
pattern in `app/storage/base.py`.

```
(:Entity {user_id, key, name, type})
(:Chunk  {user_id, id, document_id})
(:Chunk)-[:MENTIONS]->(:Entity)
(:Entity)-[:RELATED {type, chunk_id}]->(:Entity)
```

- Constraints: unique on `(user_id, key)` for `Entity` and `(user_id, id)` for `Chunk`.
  Index `Entity(user_id)`. Create them idempotently at startup, like the SQL migrations.
- **Aura Free is a single database**, so `user_id` is a property on every node and must
  appear in every `MATCH`. There is no database-per-user option.
- `replace_document(user_id, document_id, entities, relations, mentions)` must be
  idempotent: delete that document's chunks and relations first, then insert, in one
  transaction. Re-saving a page must not double its edges. Delete entities that are left
  with no mentions.
- `delete_document` for the `DELETE /documents/{id}` path.
- Use parameterised Cypher only. Never interpolate a user id, key or label into a query
  string.

Driver: the official `neo4j` package, async driver, one driver instance for the app.

## 4. Graph retrieval — `app/retrieval/graph.py`

Return a ranked list of chunk ids, so it drops straight into RRF as a third source:

1. Run NER over the question and resolve the entities against the user's graph. Also match
   on aliases. If the question names no known entity, return `[]` — that is the honest
   answer and keeps RRF unaffected.
2. Expand 1–2 hops over `RELATED` (make the depth a setting, default 2, and cap the
   fan-out per node so a hub entity like "Google" cannot pull in the whole graph).
3. Collect chunks via `MENTIONS` from the matched and neighbouring entities.
4. Rank by: how many distinct query entities a chunk mentions, then shortest hop distance,
   then mention count. Ties break on chunk id, as elsewhere.

Then extend `SearchService` (`app/retrieval/search.py`): add `"graph"` to `Retriever` and
`ALL_RETRIEVERS`, and run it inside the existing `asyncio.gather`. The existing
single-retriever modes already give you `mode=graph` in `/search` and the evaluation for
free — check that `app/api/search.py` passes the new mode through.

**This is where the project's claim gets tested.** The multi-page questions in the dataset
are the ones graph traversal should win: an answer that needs two pages linked by a shared
entity. Expect vector and BM25 to already handle most single-page questions.

## 5. Pipeline integration — `app/ingest/pipeline.py`

Extraction runs in the existing background job, after `store.complete()` succeeds, inside
the same revision guard. Then bump `CorpusVersions` (the graph changes what retrieval can
find, so cached answers must go).

- spaCy is CPU-bound and the model is large, so move the ingest executor from
  `ThreadPoolExecutor` to **`ProcessPoolExecutor` with an `initializer`** that loads the
  model once per worker. Keep `max_workers=1` by default.
- A crash between the Postgres write and the graph write leaves them inconsistent. Add
  reconciliation at startup: find documents that are `ready` in Postgres but have no
  chunks in the graph, and re-queue their extraction. This is the "startup reconciliation
  hook" from the design doc — do not skip it.
- Failing extraction must not fail a save. The page is still searchable by vector and
  BM25. Log it, mark the document, and carry on.

## 6. CI and tests

- `MemoryGraphStore` gets full coverage: extraction, resolution, idempotent re-save,
  delete, user isolation, the 1–2 hop ranking, and the no-known-entity path.
- Neo4j integration tests gated on `COGNITO_TEST_NEO4J_URI`, mirroring the Postgres ones
  (`tests/test_postgres.py`). Clear the test database between tests.
- Extraction tests on fixed sentences, asserting exact triples — including the passive
  case and at least one list or table chunk.
- Add a `neo4j:5-community` service to `.github/workflows/ci.yml` next to pgvector, with
  `NEO4J_AUTH` set and a health check, and set `COGNITO_TEST_NEO4J_URI` for the test job.

Local Neo4j for development:

```bash
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/cognito-dev -e NEO4J_PLUGINS='["apoc"]' neo4j:5-community
```

## 7. Measure it

Rerun the evaluation with the new modes and commit the results next to the baseline:

```bash
python scripts/evaluate.py --no-answers --modes hybrid,vector,bm25,graph --label graph-retrieval
python scripts/evaluate.py --label graph
```

Put both tables in the README. **If the graph does not beat hybrid, say so and explain
why** — a measured negative result with an analysis is a stronger portfolio artifact than
an unmeasured claim. Likely causes to check before concluding: lost pronoun subjects from
no coreference, over-merged entities, or hub entities dominating the expansion.

## Suggested order

Extraction and resolution with tests → `MemoryGraphStore` → graph retriever and the RRF
wiring → `Neo4jGraphStore` against local Docker → pipeline integration and reconciliation
→ CI service → evaluation. Keep extraction and the store in separate commits; they fail
for different reasons.
