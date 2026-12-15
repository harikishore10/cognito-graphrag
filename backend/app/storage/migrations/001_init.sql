CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id            uuid PRIMARY KEY,
    user_id       text NOT NULL,
    url           text NOT NULL,
    title         text,
    status        text NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    error         text,
    -- Raw HTML waits here until processing finishes, so a crash mid-job can be retried.
    source_html   text,
    -- Extracted Markdown, kept so documents can be re-chunked without the original page.
    content       text,
    content_hash  text,
    revision      integer NOT NULL DEFAULT 1,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, url)
);

CREATE INDEX documents_unfinished_idx ON documents (status)
    WHERE status IN ('pending', 'processing');

CREATE TABLE parent_chunks (
    id           uuid PRIMARY KEY,
    document_id  uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position     integer NOT NULL,
    section      text,
    text         text NOT NULL,
    token_count  integer NOT NULL
);

CREATE INDEX parent_chunks_document_idx ON parent_chunks (document_id);

CREATE TABLE chunks (
    id           uuid PRIMARY KEY,
    document_id  uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    parent_id    uuid NOT NULL REFERENCES parent_chunks (id) ON DELETE CASCADE,
    -- Denormalised from documents so vector search filters by user without a join.
    user_id      text NOT NULL,
    position     integer NOT NULL,
    text         text NOT NULL,
    token_count  integer NOT NULL,
    embedding    vector(384) NOT NULL
);

CREATE INDEX chunks_document_idx ON chunks (document_id);
CREATE INDEX chunks_user_idx ON chunks (user_id);
-- bge embeddings are unit length, so cosine and inner product rank identically.
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
