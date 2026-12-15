import hashlib
import math

import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeEmbedder:
    """Deterministic bag-of-words vectors: shared words give a positive cosine."""

    dim = 384

    def __init__(self):
        self.passage_calls = 0

    def embed_passages(self, texts):
        self.passage_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)

    def count_tokens(self, text):
        return len(text.split())

    def _vector(self, text):
        v = [0.0] * self.dim
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


@pytest.fixture
def embedder():
    return FakeEmbedder()


def article_html(body_paragraphs, title="Graph databases"):
    paras = "\n".join(f"<p>{p}</p>" for p in body_paragraphs)
    return f"""<html><head><title>{title}</title></head><body>
    <nav><a href="/">Home</a> | <a href="/about">About</a> | Subscribe to our newsletter</nav>
    <article><h1>{title}</h1>{paras}</article>
    <footer>Copyright 2026 Example Corp. All rights reserved.</footer>
    </body></html>"""


ARTICLE = [
    "Neo4j is a graph database that stores data as nodes and relationships. "
    "It was first released in 2007 and is written in Java.",
    "Queries are written in Cypher, a declarative language inspired by SQL. "
    "Cypher uses ASCII-art patterns to describe paths through the graph.",
    "Graph databases suit connected data such as social networks, fraud rings and "
    "knowledge graphs, where joins in a relational database would be expensive.",
]


class FakeLLM:
    """Streams a canned answer that cites [1]; records each prompt it was given."""

    model_id = "fake-model"

    def __init__(self, answer="Neo4j stores data as nodes and relationships [1].", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    async def stream(self, system, prompt, usage):
        self.calls.append((system, prompt))
        for word in self.answer.split(" "):
            yield word + " "
        if self.error:
            raise self.error
        usage.input_tokens, usage.output_tokens = len(prompt.split()), len(self.answer.split())
        usage.stop_reason = "end_turn"


@pytest.fixture
def llm():
    return FakeLLM()


def parse_sse(body):
    """[(event, data), ...] from a text/event-stream body."""
    import json

    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events
