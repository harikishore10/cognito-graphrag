"""Settings, read from environment variables prefixed with COGNITO_ (or a .env file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COGNITO_", env_file=".env", extra="ignore")

    # Unset means an in-memory store: fine for local work, lost on restart.
    database_url: str | None = None
    db_pool_max_size: int = 5

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # Children are what gets embedded and ranked; parents are what the LLM reads.
    # Three parents of ~350 tokens stay inside the ~1100-1200 token context budget.
    child_max_tokens: int = 128
    child_overlap_sentences: int = 1
    parent_max_tokens: int = 384

    max_html_bytes: int = 5_000_000

    # How many chunks each retriever returns before fusion.
    search_candidates: int = 30
    rrf_k: int = 60
    # Drop vector hits below this cosine similarity. Off until calibrated on real
    # embeddings: scripts/evaluate.py prints a suggested value.
    vector_min_similarity: float | None = None

    # Generation (Amazon Bedrock). The model id must be an inference profile for models
    # that require one, e.g. Claude Haiku 4.5. Nova Lite from Mumbai: apac.amazon.nova-lite-v1:0
    bedrock_region: str = "ap-south-1"
    bedrock_model_id: str = "in.anthropic.claude-haiku-4-5-20251001-v1:0"
    max_output_tokens: int = 512
    temperature: float = 0.2
    # Hard ceiling on source text sent to the model, counted with the bge tokenizer.
    context_token_budget: int = 1100
    ask_candidate_parents: int = 6
    answer_cache_size: int = 256
    answer_cache_ttl_seconds: int = 3600
    query_embedding_cache_size: int = 512

    # Evaluation judge. Defaults to the answering model; a different one avoids self-grading bias.
    eval_judge_model_id: str | None = None

    # Stand-in for JWT auth until it lands: every request acts as this user.
    dev_user_id: str = "dev"

    @model_validator(mode="after")
    def _check_chunk_sizes(self) -> Settings:
        if not 0 < self.child_max_tokens <= self.parent_max_tokens:
            raise ValueError("need 0 < child_max_tokens <= parent_max_tokens")
        if self.child_overlap_sentences < 0:
            raise ValueError("child_overlap_sentences must be non-negative")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
