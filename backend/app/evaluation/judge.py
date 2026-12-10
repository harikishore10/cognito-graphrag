"""LLM-as-judge for answers: faithfulness to the sources, correctness against a reference,
and whether an unanswerable question was declined.

Prompts ask for JSON only and are deliberately short, so the scores are easy to audit.
Judging with the same model that answered can flatter it; use a different judge model
(COGNITO_EVAL_JUDGE_MODEL_ID) for numbers you publish.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.llm import LLM, Usage

FAITHFULNESS_PROMPT = """\
You check whether an answer is supported by its sources.
Split the ANSWER into its factual claims. For each claim, decide if the SOURCES state it
(paraphrase counts; outside knowledge does not). Ignore citation markers like [1].
If the answer only says the information is not available, return {{"claims": []}}.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}

SOURCES:
{sources}

ANSWER:
{answer}"""

CORRECTNESS_PROMPT = """\
You grade an answer against a reference answer to the same question.
Score 1 if the answer contains the reference's key facts and nothing contradicting them,
0.5 if it is partly right or misses a key fact, 0 if it is wrong or does not answer.
Extra correct detail is fine. Reply with JSON only: {{"score": 1, "reason": "..."}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""

REFUSAL_PROMPT = """\
Does this answer decline to answer, saying the information is not available, rather than
giving an answer? Reply with JSON only: {{"declined": true}}

ANSWER: {answer}"""

SYSTEM = "You are a strict, consistent evaluator. Output only JSON."


@dataclass
class Verdict:
    faithfulness: float | None = None  # supported claims / claims; None if no claims
    correctness: float | None = None  # 0, 0.5 or 1 against the reference
    declined: bool | None = None  # for unanswerable questions
    detail: dict | None = None
    error: str | None = None


class Judge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.input_tokens = 0
        self.output_tokens = 0

    async def judge(
        self,
        question: str,
        answer: str,
        sources: Sequence[str],
        reference: str | None,
    ) -> Verdict:
        try:
            if reference is None:
                data = await self._ask(REFUSAL_PROMPT.format(answer=answer))
                return Verdict(declined=bool(data.get("declined")), detail=data)

            claims_data = await self._ask(
                FAITHFULNESS_PROMPT.format(sources=_number(sources), answer=answer)
            )
            claims = [c for c in claims_data.get("claims", []) if isinstance(c, dict)]
            faithfulness = (
                sum(1 for c in claims if c.get("supported") is True) / len(claims)
                if claims
                else None
            )
            graded = await self._ask(
                CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
            )
            return Verdict(
                faithfulness=faithfulness,
                correctness=_score(graded.get("score")),
                detail={"claims": claims, "correctness": graded},
            )
        except ValueError as exc:
            return Verdict(error=str(exc))

    async def _ask(self, prompt: str) -> dict:
        usage = Usage()
        text = "".join([part async for part in self.llm.stream(SYSTEM, prompt, usage)])
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        return parse_json(text)


def parse_json(text: str) -> dict:
    """The first JSON object in the text; judges sometimes wrap it in prose or fences."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"judge returned no JSON: {text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge returned invalid JSON: {text[:200]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("judge JSON is not an object")
    return data


def _score(value: object) -> float | None:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return min(max(score, 0.0), 1.0)


def _number(sources: Sequence[str]) -> str:
    return "\n\n".join(f"[{i}] {text}" for i, text in enumerate(sources, start=1))
