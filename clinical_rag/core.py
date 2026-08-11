from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional


SCHEMA_VERSION = 5
EXPECTED_VECTOR_SPACE = "cosine"
DEFAULT_COLLECTION = "documents"
DEFAULT_LIBRARY_DIR = "rag_library"

ENGLISH_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHINESE_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"

# These are conservative bootstrap values, not claims of universal calibration.
# A library-specific value produced by `calibrate-threshold` takes precedence.
BOOTSTRAP_MAX_DISTANCE = {
    CHINESE_EMBEDDING_MODEL: 0.20,
    ENGLISH_EMBEDDING_MODEL: 0.42,
}
DEFAULT_BOOTSTRAP_MAX_DISTANCE = 0.30


@dataclass(frozen=True)
class PageText:
    text: str
    page: Optional[int]


@dataclass(frozen=True)
class Node:
    id: str
    text: str
    source: str
    page: Optional[int]
    doc_id: str
    file_hash: str
    file_mtime: float
    node_type: str
    patient_id: str = ""
    encounter_id: str = ""
    event_time: str = ""
    source_kind: str = "clinical_document"
    division_code: str = ""
    document_status: str = "active"
    chunk_index: int = -1
    parent_id: str = ""
    parent_index: int = -1
    section: str = ""
    router_index: int = -1

    def metadata(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("id")
        payload.pop("text")
        payload["page"] = self.page if self.page is not None else -1
        return payload


@dataclass
class Candidate:
    child_id: str
    child_text: str
    child_metadata: Dict[str, Any]
    child_distance: float
    parent_id: str = ""
    parent_text: str = ""
    parent_metadata: Optional[Dict[str, Any]] = None
    reranker_score: Optional[float] = None
    found_by_parent_route: bool = False
    found_by_document_fallback: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    text: str
    metadata: Dict[str, Any]
    child_distance: float
    reranker_score: Optional[float]


def stable_hash(text: str, length: int = 24) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def detect_language(text: str) -> str:
    chinese = sum("\u4e00" <= char <= "\u9fff" for char in text)
    latin = sum(char.isascii() and char.isalpha() for char in text)
    return "chinese" if chinese > latin else "english"


def choose_embedding_model(texts: Iterable[str], requested_model: str = "auto") -> str:
    aliases = {
        "chinese": CHINESE_EMBEDDING_MODEL,
        "english": ENGLISH_EMBEDDING_MODEL,
    }
    if requested_model != "auto":
        return aliases.get(requested_model.lower(), requested_model)

    materialized = list(texts)
    if not materialized:
        return ENGLISH_EMBEDDING_MODEL
    sample_count = min(20, len(materialized))
    indexes = {
        round(index * (len(materialized) - 1) / max(1, sample_count - 1))
        for index in range(sample_count)
    }
    sample = "\n".join(materialized[index] for index in sorted(indexes))
    return CHINESE_EMBEDDING_MODEL if detect_language(sample) == "chinese" else ENGLISH_EMBEDDING_MODEL


def query_for_embedding(question: str, model_name: str) -> str:
    """Apply a retrieval instruction only to BGE queries, never to passages."""
    if "bge" in model_name.lower() and "zh" in model_name.lower():
        return "为这个句子生成表示以用于检索相关文章：" + question
    return question


def bootstrap_max_distance(model_name: str) -> float:
    return BOOTSTRAP_MAX_DISTANCE.get(model_name, DEFAULT_BOOTSTRAP_MAX_DISTANCE)


def normalize_quote_text(text: str) -> str:
    """Normalize layout differences while retaining clinically meaningful punctuation."""
    text = text.casefold()
    text = re.sub(r"\s+", "", text)
    return text.replace("，", ",").replace("。", ".").replace("：", ":")


def numeric_tokens(text: str) -> List[str]:
    # Do not use ``\w`` boundaries here: Unicode Chinese characters count as
    # word characters, which would hide values in phrases such as ``第7天``.
    return re.findall(r"\d+(?:\.\d+)?%?", text)


def lexical_units(text: str) -> set[str]:
    """Return coarse English terms and Chinese bigrams for grounding checks."""
    english = {
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text)
        if token.casefold() not in {"the", "and", "with", "from", "that", "this"}
    }
    chinese_chars = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    chinese = {
        chinese_chars[index:index + 2]
        for index in range(max(0, len(chinese_chars) - 1))
    }
    return english | chinese


def page_from_metadata(metadata: Dict[str, Any]) -> Optional[int]:
    page = metadata.get("page", -1)
    return None if page in (-1, None) else int(page)
