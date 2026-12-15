import time

from app.config import Settings
from app.main import create_app
from app.storage.memory import MemoryStore
from fastapi.testclient import TestClient

from tests.conftest import ARTICLE, article_html


def client(embedder, **settings):
    app = create_app(Settings(**settings), store=MemoryStore(), embedder=embedder)
    return TestClient(app)


def wait_until_done(c, doc_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = c.get(f"/documents/{doc_id}").json()
        if body["status"] not in ("pending", "processing"):
            return body
        time.sleep(0.02)
    raise AssertionError("document still processing")


def test_save_then_poll_until_ready(embedder):
    with client(embedder) as c:
        r = c.post(
            "/documents",
            json={"url": "https://example.com/a", "title": "  ", "html": article_html(ARTICLE)},
        )
        assert r.status_code == 202
        assert r.json()["status"] == "pending"
        body = wait_until_done(c, r.json()["id"])
        assert body["status"] == "ready"
        assert body["title"] == "Graph databases"
        assert body["chunk_count"] > 0


def test_validation_and_limits(embedder):
    with client(embedder, max_html_bytes=100) as c:
        assert c.post("/documents", json={"url": "not a url", "html": "x"}).status_code == 422
        assert c.post("/documents", json={"url": "https://e.com", "html": ""}).status_code == 422
        big = {"url": "https://e.com", "html": "x" * 101}
        assert c.post("/documents", json=big).status_code == 413


def test_unknown_document_is_404(embedder):
    with client(embedder) as c:
        assert c.get("/documents/does-not-exist").status_code == 404


def test_health(embedder):
    with client(embedder) as c:
        assert c.get("/health").json() == {"status": "ok"}
