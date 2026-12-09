import pytest

from app.cache import CorpusVersions, TTLCache
from app.generation.context import build_prompt, cited_numbers, pack_sources
from app.generation.llm import BedrockLLM, LLMError, Usage
from app.retrieval.search import SearchHit

pytestmark = pytest.mark.anyio


def words(text):
    return len(text.split())


def hit(n, length, title="T"):
    return SearchHit(
        f"p{n}", f"d{n}", f"https://e.com/{n}", title, None, " ".join(["w"] * length), 0.0
    )


# ---- context packing


def test_whole_parents_in_rank_order_within_budget():
    sources = pack_sources([hit(1, 40), hit(2, 40), hit(3, 40)], words, budget=100)
    assert [s.hit.parent_id for s in sources] == ["p1", "p2"]
    assert [s.number for s in sources] == [1, 2]
    assert sum(words(f"[{s.number}] T\n{s.text}") for s in sources) <= 100


def test_overflowing_parent_is_skipped_for_a_smaller_one():
    sources = pack_sources([hit(1, 60), hit(2, 60), hit(3, 20)], words, budget=100)
    assert [s.hit.parent_id for s in sources] == ["p1", "p3"]
    assert [s.number for s in sources] == [1, 2]  # numbering stays contiguous


def test_only_an_oversized_top_hit_is_truncated():
    [source] = pack_sources([hit(1, 500)], words, budget=50)
    assert source.text.endswith("…")
    assert words(f"[1] T\n{source.text}") <= 50


def test_prompt_and_citations():
    sources = pack_sources([hit(1, 5), hit(2, 5)], words, budget=100)
    prompt = build_prompt("What is w?", sources)
    assert prompt.startswith("<sources>\n[1] T\n") and prompt.endswith("Question: What is w?")
    assert cited_numbers("A [2]. B [1, 2]. C [7]. D [1]", sources) == [2, 1]


# ---- caches


def test_ttl_cache_expires_and_evicts():
    now = [0.0]
    cache = TTLCache(maxsize=2, ttl_seconds=10, clock=lambda: now[0])
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")  # a is now most recent
    cache.set("c", 3)  # evicts b
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)
    now[0] = 11
    assert cache.get("a") is None and len(cache) == 1


def test_corpus_versions_are_per_user():
    versions = CorpusVersions()
    versions.bump("u1")
    assert (versions.get("u1"), versions.get("u2")) == (1, 0)


# ---- Bedrock adapter, against synthetic ConverseStream events


class FakeBedrockClient:
    def __init__(self, events=None, raise_on_call=None):
        self.events = events or []
        self.raise_on_call = raise_on_call
        self.kwargs = None

    def converse_stream(self, **kwargs):
        self.kwargs = kwargs
        if self.raise_on_call:
            raise self.raise_on_call
        return {"stream": iter(self.events)}


GOOD_EVENTS = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"delta": {"text": "Hello"}, "contentBlockIndex": 0}},
    {"contentBlockDelta": {"delta": {"text": " world [1]."}, "contentBlockIndex": 0}},
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {"messageStop": {"stopReason": "end_turn"}},
    {"metadata": {"usage": {"inputTokens": 120, "outputTokens": 7}, "metrics": {"latencyMs": 300}}},
]


async def collect(llm, usage):
    return [t async for t in llm.stream("sys", "prompt", usage)]


async def test_bedrock_streams_text_and_usage():
    client = FakeBedrockClient(GOOD_EVENTS)
    llm = BedrockLLM("in.anthropic.claude-haiku-4-5-20251001-v1:0", "ap-south-1", client=client)
    usage = Usage()
    assert "".join(await collect(llm, usage)) == "Hello world [1]."
    assert (usage.input_tokens, usage.output_tokens, usage.stop_reason) == (120, 7, "end_turn")
    assert client.kwargs["modelId"] == "in.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert client.kwargs["system"] == [{"text": "sys"}]
    assert client.kwargs["messages"][0]["content"] == [{"text": "prompt"}]
    assert client.kwargs["inferenceConfig"] == {"maxTokens": 512, "temperature": 0.2}


async def test_bedrock_mid_stream_error_becomes_llm_error():
    events = GOOD_EVENTS[:2] + [{"throttlingException": {"message": "slow down"}}]
    llm = BedrockLLM("m", "ap-south-1", client=FakeBedrockClient(events))
    with pytest.raises(LLMError, match="busy"):
        await collect(llm, Usage())


async def test_bedrock_client_errors_are_mapped_without_details():
    from botocore.exceptions import ClientError, NoCredentialsError

    denied = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "arn:aws:iam::123:secret"}},
        "ConverseStream",
    )
    llm = BedrockLLM("m", "ap-south-1", client=FakeBedrockClient(raise_on_call=denied))
    with pytest.raises(LLMError, match="not authorised") as exc:
        await collect(llm, Usage())
    assert "123" not in str(exc.value)

    llm = BedrockLLM(
        "m", "ap-south-1", client=FakeBedrockClient(raise_on_call=NoCredentialsError())
    )
    with pytest.raises(LLMError, match="not configured"):
        await collect(llm, Usage())
