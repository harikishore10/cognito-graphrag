"""Text embeddings.

fastembed runs bge-small-en-v1.5 on ONNX Runtime, so the API image needs no PyTorch.
That keeps it to a few hundred MB and lets it run on a small instance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

# BAAI's recommended instruction for short queries against passages. Passages get no prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def count_tokens(self, text: str) -> int: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dim: int, batch_size: int = 32) -> None:
        from fastembed import TextEmbedding  # heavy import, only when actually used

        self._model = TextEmbedding(model_name)
        self._batch_size = batch_size
        self.dim = dim
        model_tokenizer = getattr(self._model.model, "tokenizer", None)
        if model_tokenizer is None:
            raise RuntimeError(f"no tokenizer exposed for {model_name}")
        # A copy, so counting sees full length while the model keeps its own
        # 512-token truncation and batch padding.
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_str(model_tokenizer.to_str())
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.embed(list(texts), batch_size=self._batch_size)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([BGE_QUERY_INSTRUCTION + text]))).tolist()

    def count_tokens(self, text: str) -> int:
        # Excludes [CLS]/[SEP], which the model adds once per chunk.
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
