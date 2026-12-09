"""LLM access. Amazon Bedrock's Converse API in deployment, a fake in tests.

Converse takes the same request shape for every Bedrock model, so moving between
Claude Haiku and Amazon Nova is a change of model id, not of code.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

log = logging.getLogger(__name__)

_STREAM_ERRORS = (
    "internalServerException",
    "modelStreamErrorException",
    "validationException",
    "throttlingException",
    "serviceUnavailableException",
)


class LLMError(RuntimeError):
    """Generation failed. The message is safe to show to the user."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None


class LLM(Protocol):
    model_id: str

    def stream(self, system: str, prompt: str, usage: Usage) -> AsyncIterator[str]:
        """Yield the answer text as it is generated; fill `usage` when the stream ends."""
        ...


class BedrockLLM:
    def __init__(
        self,
        model_id: str,
        region: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        client: Any = None,
    ) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        if client is None:
            import boto3
            from botocore.config import Config

            # Credentials come from the default chain: env vars or a profile locally,
            # the instance role on EC2. None are needed for the app to start.
            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(
                    retries={"mode": "adaptive", "max_attempts": 3},
                    connect_timeout=5,
                    read_timeout=60,
                ),
            )
        self._client = client

    async def stream(self, system: str, prompt: str, usage: Usage) -> AsyncIterator[str]:
        response = await asyncio.to_thread(self._start, system, prompt)
        events: Iterator[dict] = iter(response["stream"])
        done = object()
        try:
            while True:
                # boto3 is blocking; read each event off the event loop.
                event = await asyncio.to_thread(next, events, done)
                if event is done:
                    break
                text = _handle(event, usage)
                if text:
                    yield text
        finally:
            close = getattr(response["stream"], "close", None)
            if close:
                close()  # stop reading if the client disconnected mid-answer

    def _start(self, system: str, prompt: str) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return self._client.converse_stream(
                modelId=self.model_id,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": self.max_tokens, "temperature": self.temperature},
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            log.error("Bedrock %s for %s: %s", code, self.model_id, exc)
            raise LLMError(_user_message(code)) from exc
        except BotoCoreError as exc:  # no credentials, endpoint unreachable, ...
            log.error("Bedrock unavailable: %s", exc)
            raise LLMError("The answer service is not configured or unreachable.") from exc


def _handle(event: dict, usage: Usage) -> str | None:
    if "contentBlockDelta" in event:
        return event["contentBlockDelta"].get("delta", {}).get("text")
    if "messageStop" in event:
        usage.stop_reason = event["messageStop"].get("stopReason")
    elif "metadata" in event:
        tokens = event["metadata"].get("usage", {})
        usage.input_tokens = tokens.get("inputTokens", 0)
        usage.output_tokens = tokens.get("outputTokens", 0)
    else:
        for name in _STREAM_ERRORS:
            if name in event:
                log.error("Bedrock stream error %s: %s", name, event[name])
                raise LLMError(_user_message(name))
    return None


def _user_message(code: str) -> str:
    code = code.lower()
    if "throttl" in code or "toomanyrequests" in code:
        return "The answer service is busy. Try again in a moment."
    if "accessdenied" in code:
        return "The answer service is not authorised to use this model."
    return "The answer service failed. Try again."
