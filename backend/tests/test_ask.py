import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.generation.ask import NO_SOURCES_ANSWER
from app.generation.llm import LLMError
from app.main import create_app
from app.storage.memory import MemoryStore
from tests.conftest import ARTICLE, FakeLLM, article_html, parse_sse


def make_client(embedder, llm, **settings):
    app = create_app(Settings(**settings), store=MemoryStore(), embedder=embedder, llm=llm)
    return TestClient(app)


def save(c, url, paras, title="Graph databases"):
    doc_id = c.post("/documents", json={"url": url, "html": article_html(paras, title)}).json()[
        "id"
    ]
    deadline = time.monotonic() + 5
    while c.get(f"/documents/{doc_id}").json()["status"] != "ready":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return doc_id


def ask(c, question):
    r = c.post("/ask", json={"question": question})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    return parse_sse(r.text)


def test_streams_sources_tokens_then_done(embedder, llm):
    with make_client(embedder, llm) as c:
        doc_id = save(c, "https://e.com/neo4j", ARTICLE)
        events = ask(c, "How does Neo4j store data?")

    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done"
    assert set(names[1:-1]) == {"token"}

    sources = events[0][1]["sources"]
    assert sources[0]["n"] == 1 and sources[0]["document_id"] == doc_id
    assert sources[0]["url"] == "https://e.com/neo4j" and "Neo4j" in sources[0]["text"]

    answer = "".join(d["text"] for e, d in events if e == "token")
    assert answer.strip() == llm.answer
    done = events[-1][1]
    assert done["citations"] == [1] and done["cached"] is False
    assert done["model"] == "fake-model" and done["usage"]["output_tokens"] > 0

    system, prompt = llm.calls[0]
    assert "Use only facts stated in the sources" in system
    assert "[1] Graph databases" in prompt and prompt.endswith("How does Neo4j store data?")


def test_no_matching_pages_skips_the_model(embedder, llm):
    with make_client(embedder, llm) as c:
        events = ask(c, "anything at all")
    assert events[0] == ("sources", {"sources": []})
    assert events[1] == ("token", {"text": NO_SOURCES_ANSWER})
    assert events[-1][0] == "done" and llm.calls == []


def test_repeat_question_is_cached_until_the_corpus_changes(embedder, llm):
    with make_client(embedder, llm) as c:
        save(c, "https://e.com/neo4j", ARTICLE)
        first = ask(c, "How does Neo4j store data?")
        second = ask(c, "  how does neo4j store DATA ")  # same after normalising
        assert len(llm.calls) == 1
        assert second[-1][1]["cached"] is True
        assert second[0] == first[0]  # same sources
        assert second[1][1]["text"].strip() == llm.answer

        save(c, "https://e.com/other", ["Kuzu is an embedded graph database written in C++."] * 3)
        third = ask(c, "How does Neo4j store data?")
        assert len(llm.calls) == 2 and third[-1][1]["cached"] is False


def test_model_failure_ends_with_error_and_is_not_cached(embedder):
    llm = FakeLLM(error=LLMError("The answer service is busy. Try again in a moment."))
    with make_client(embedder, llm) as c:
        save(c, "https://e.com/neo4j", ARTICLE)
        events = ask(c, "How does Neo4j store data?")
        assert events[-1] == (
            "error",
            {"message": "The answer service is busy. Try again in a moment."},
        )
        ask(c, "How does Neo4j store data?")
        assert len(llm.calls) == 2


def test_unexpected_failure_still_closes_the_stream_cleanly(embedder):
    llm = FakeLLM(error=RuntimeError("bug"))
    with make_client(embedder, llm) as c:
        save(c, "https://e.com/neo4j", ARTICLE)
        events = ask(c, "How does Neo4j store data?")
    assert events[-1] == ("error", {"message": "Something went wrong while answering."})


def test_context_budget_is_respected(embedder, llm):
    with make_client(embedder, llm, context_token_budget=40) as c:
        save(c, "https://e.com/neo4j", ARTICLE)
        ask(c, "How does Neo4j store data?")
    _, prompt = llm.calls[0]
    sources_part = prompt.split("<sources>\n", 1)[1].split("\n</sources>", 1)[0]
    assert len(sources_part.split()) <= 40


def test_question_validation(embedder, llm):
    with make_client(embedder, llm) as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
        assert c.post("/ask", json={"question": "x" * 1001}).status_code == 422
