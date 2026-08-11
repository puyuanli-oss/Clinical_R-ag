from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .core import query_for_embedding


_EMBEDDING_CACHE: Dict[Tuple[str, bool], "EmbeddingBackend"] = {}
_RERANKER_CACHE: Dict[Tuple[str, bool, str], "CrossEncoderReranker"] = {}


@dataclass(frozen=True)
class TokenWindow:
    text: str
    start: int
    end: int


class EmbeddingBackend:
    """SentenceTransformer wrapper with model-aware token windows."""

    def __init__(self, model_name: str, local_files_only: bool = False):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required. Run: pip install -r requirements.txt"
            ) from error
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)
        self.tokenizer = self.model.tokenizer
        reported_limit = getattr(self.model, "max_seq_length", None)
        if not isinstance(reported_limit, int) or reported_limit <= 0:
            reported_limit = getattr(self.tokenizer, "model_max_length", 512)
        # Some tokenizers expose an effectively infinite sentinel.
        if not isinstance(reported_limit, int) or reported_limit <= 0 or reported_limit > 32768:
            reported_limit = 512
        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.max_content_tokens = max(32, reported_limit - special_tokens - 8)

    def token_ids(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

    def bounded_size(self, requested_tokens: int) -> int:
        if requested_tokens <= 0:
            raise ValueError("Requested token window size must be positive.")
        return min(requested_tokens, self.max_content_tokens)

    def windows(self, text: str, size: int, overlap: int) -> List[TokenWindow]:
        size = self.bounded_size(size)
        if overlap < 0:
            raise ValueError("Token overlap cannot be negative.")
        overlap = min(overlap, size - 1)
        ids = self.token_ids(text)
        if not ids:
            return []
        windows: List[TokenWindow] = []
        start = 0
        while start < len(ids):
            end = min(start + size, len(ids))
            decoded = self.decode(ids[start:end])
            if decoded:
                windows.append(TokenWindow(decoded, start, end))
            if end == len(ids):
                break
            start = end - overlap
        return windows

    def sampled_segments(self, text: str, size: int, count: int = 4) -> List[TokenWindow]:
        size = self.bounded_size(size)
        ids = self.token_ids(text)
        if not ids:
            return []
        if len(ids) <= size:
            return [TokenWindow(self.decode(ids), 0, len(ids))]
        count = max(1, count)
        last_start = len(ids) - size
        starts = sorted(
            {
                round(index * last_start / max(1, count - 1))
                for index in range(count)
            }
        )
        return [
            TokenWindow(self.decode(ids[start:start + size]), start, start + size)
            for start in starts
        ]

    def encode_passages(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        materialized = list(texts)
        return self.model.encode(
            materialized,
            batch_size=batch_size,
            show_progress_bar=len(materialized) > batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

    def encode_queries(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        prepared = [query_for_embedding(text, self.model_name) for text in texts]
        return self.model.encode(
            prepared,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)


class CrossEncoderReranker:
    """Pairwise query/passage reranker; scores are used directly, never mixed with distances."""

    def __init__(
        self,
        model_name: str,
        local_files_only: bool = False,
        device: str = "auto",
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required. Run: pip install -r requirements.txt"
            ) from error
        selected_device = None if device == "auto" else device
        self.model_name = model_name
        self.model = CrossEncoder(
            model_name,
            local_files_only=local_files_only,
            device=selected_device,
        )

    def score(self, question: str, passages: Sequence[str], batch_size: int = 16) -> np.ndarray:
        if not passages:
            return np.asarray([], dtype=np.float32)
        pairs = [(question, passage) for passage in passages]
        scores = np.asarray(
            self.model.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if scores.ndim == 2:
            if scores.shape[1] != 1:
                raise RuntimeError(
                    f"Reranker '{self.model_name}' returned {scores.shape[1]} labels; "
                    "use a single-score relevance reranker."
                )
            scores = scores[:, 0]
        return scores.reshape(-1)


def get_embedding_backend(model_name: str, local_files_only: bool = False) -> EmbeddingBackend:
    key = (model_name, local_files_only)
    if key not in _EMBEDDING_CACHE:
        _EMBEDDING_CACHE[key] = EmbeddingBackend(model_name, local_files_only)
    return _EMBEDDING_CACHE[key]


def get_reranker(
    model_name: str,
    local_files_only: bool = False,
    device: str = "auto",
) -> CrossEncoderReranker:
    key = (model_name, local_files_only, device)
    if key not in _RERANKER_CACHE:
        _RERANKER_CACHE[key] = CrossEncoderReranker(
            model_name,
            local_files_only=local_files_only,
            device=device,
        )
    return _RERANKER_CACHE[key]

