# Cognito — working notes for Claude Code

GraphRAG personal knowledge system: a Chrome extension saves pages, a FastAPI backend
chunks and embeds them, and hybrid retrieval over Postgres/pgvector, BM25 and (from
Phase 4) a Neo4j knowledge graph feeds a Bedrock model that answers with citations.

## Commands

All Python commands run from `backend/`.

```bash
docker compose up -d postgres            # from the repo root
python -m pytest                         # unit + API tests
COGNITO_TEST_DATABASE_URL=postgresql://cognito:cognito@localhost:5432/cognito python -m pytest
ruff check . && ruff format --check .    # must both pass before committing
python -m uvicorn app.main:app --reload
python scripts/seed_demo.py              # save the 18 demo pages through the API
python scripts/evaluate.py --no-answers --label <label>   # retrieval only, no model cost
```

Integration tests skip themselves unless their env var is set. Postgres tests drop and
recreate every table in the database the URL points at, so point it at a throwaway one.

## Conventions

- Python 3.11+, `from __future__ import annotations`, modern typing (`str | None`).
- ruff with `line-length = 100`; config in `ruff.toml` at the repo root.
- Storage and model access sit behind `typing.Protocol` interfaces with a real
  implementation and an in-memory one: `DocumentStore` (`app/storage/base.py`),
  `Embedder` (`app/ingest/embedding.py`), `LLM` (`app/generation/llm.py`). Tests use the
  in-memory versions plus the fakes in `tests/conftest.py`; keep that possible.
- Every row the user can reach is filtered by `user_id`. There is no auth yet:
  `get_user_id` in `app/api/documents.py` returns `COGNITO_DEV_USER_ID`. Never widen a
  query to all users for convenience.
- Settings live in `app/config.py`, read from `COGNITO_`-prefixed env vars. Document any
  new one in `backend/.env.example`.
- Errors shown to a user must not leak ARNs, account ids, paths or stack traces. Log the
  detail, return a short safe message (see `_user_message` in `app/generation/llm.py`).

## Testing expectations

- New behaviour needs tests in the same change. Prefer tests through the real app with
  fakes (see `tests/test_ask.py`) over mocking internals.
- Anything with an external service gets both: full coverage against the in-memory
  implementation, plus integration tests gated on an env var.
- Run the Postgres suite before pushing, not just the default one.

## Git

- Do not add `Co-Authored-By` or `Claude-Session` trailers to commits, and no
  "Generated with Claude Code" line in pull requests. The repo's history has none.
- Commit subject in the imperative, under ~70 characters. Body explains why, not what.
- Branch per phase (`feat/graph`, `feat/extension`), PR into the branch it builds on.

## Architecture notes worth knowing before changing things

- **Parent-child chunks.** ~128-token children are embedded and ranked; their ~384-token
  parents are what the LLM reads. Every child is a verbatim substring of its parent —
  citation highlighting will rely on that, so don't break it.
- **BM25 is in process memory**, one index per user, rebuilt from Postgres at startup
  (`app/retrieval/bm25.py`). Postgres is the source of truth. This assumes a single API
  instance, which also covers the answer cache and corpus versions.
- **Revision guard.** Every save bumps `documents.revision`. A background job writes only
  if the revision still matches, so a slow job cannot overwrite a newer save. Any new
  write path from a background job needs the same guard.
- **Crash recovery.** Raw HTML stays in `documents.source_html` until processing finishes;
  unfinished documents are re-queued at startup (`IngestService.resume_unfinished`).
- **Corpus versions.** `CorpusVersions` is bumped by every completed save and delete, and
  is part of the answer cache key. Anything that changes what retrieval can find must
  bump it.
