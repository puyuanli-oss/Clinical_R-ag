from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import Candidate, RetrievalResult, normalize_quote_text
from .embeddings import CrossEncoderReranker, EmbeddingBackend
from .storage import fetch_rows


def expand_medical_query(question: str) -> str:
    hints = []
    if re.search(r"手术|术式|开刀|operation|surgery|procedure", question, re.IGNORECASE):
        hints.append("手术名称 手术方式 术式 治疗方法 在麻醉下行何种手术 procedure performed")
    if re.search(r"诊断|diagnos", question, re.IGNORECASE):
        hints.append("临床诊断 入院诊断 护理诊断 diagnosis")
    if re.search(r"护理|nurs", question, re.IGNORECASE):
        hints.append("护理措施 术前护理 术后护理 护理计划 nursing intervention")
    if re.search(r"康复|锻炼|训练|rehab", question, re.IGNORECASE):
        hints.append("康复治疗 康复计划 功能锻炼 rehabilitation exercise")
    return question if not hints else question + "\n检索提示：" + "；".join(hints)


def choose_context_mode(question: str, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    broad = re.compile(
        r"报告|总结|概述|全面|详细|经过|措施|计划|记录|变化|趋势|所有|列出|有哪些|"
        r"report|summary|summarize|overview|course|plan",
        re.IGNORECASE,
    )
    return "parent" if broad.search(question) else "child"


def _query_layer(
    collection,
    query_vector: np.ndarray,
    node_type: str,
    n_results: int,
    candidate_field: Optional[str] = None,
    candidate_ids: Optional[Sequence[str]] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str, Dict[str, Any], float]]:
    if candidate_field and not candidate_ids:
        return []
    conditions: List[Dict[str, Any]] = [{"node_type": node_type}]
    if candidate_field:
        conditions.append({candidate_field: {"$in": list(dict.fromkeys(candidate_ids or []))}})
    for field, value in (metadata_filters or {}).items():
        if value not in (None, ""):
            conditions.append({field: value})
    where: Dict[str, Any] = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=max(1, n_results),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        (node_id, document, metadata, float(distance))
        for node_id, document, metadata, distance in zip(
            (result.get("ids") or [[]])[0],
            (result.get("documents") or [[]])[0],
            (result.get("metadatas") or [[]])[0],
            (result.get("distances") or [[]])[0],
        )
    ]


def _merge_child_rows(
    primary: Sequence[Tuple[str, str, Dict[str, Any], float]],
    fallback: Sequence[Tuple[str, str, Dict[str, Any], float]],
) -> List[Candidate]:
    by_id: Dict[str, Candidate] = {}
    for route_name, rows in (("primary", primary), ("fallback", fallback)):
        for node_id, text, metadata, distance in rows:
            candidate = by_id.get(node_id)
            if candidate is None:
                candidate = Candidate(
                    child_id=node_id,
                    child_text=text,
                    child_metadata=dict(metadata),
                    child_distance=distance,
                    parent_id=metadata.get("parent_id", ""),
                )
                by_id[node_id] = candidate
            else:
                candidate.child_distance = min(candidate.child_distance, distance)
            if route_name == "primary":
                candidate.found_by_parent_route = True
            else:
                candidate.found_by_document_fallback = True
    return list(by_id.values())


def _attach_parents(collection, candidates: Sequence[Candidate]) -> List[Candidate]:
    parent_ids = [candidate.parent_id for candidate in candidates if candidate.parent_id]
    parent_rows = fetch_rows(collection, parent_ids)
    attached = []
    for candidate in candidates:
        parent = parent_rows.get(candidate.parent_id)
        if not parent:
            continue
        candidate.parent_text = parent["document"]
        candidate.parent_metadata = dict(parent["metadata"])
        attached.append(candidate)
    return attached


def _rerank(
    question: str,
    candidates: Sequence[Candidate],
    reranker: Optional[CrossEncoderReranker],
) -> List[Candidate]:
    materialized = list(candidates)
    if reranker is None:
        return sorted(materialized, key=lambda item: item.child_distance)
    passages = []
    for candidate in materialized:
        section = candidate.child_metadata.get("section", "")
        passages.append(
            f"Section: {section}\n{candidate.child_text}" if section else candidate.child_text
        )
    scores = reranker.score(question, passages)
    if len(scores) != len(materialized):
        raise RuntimeError("Reranker returned a different number of scores than candidates.")
    for candidate, score in zip(materialized, scores):
        candidate.reranker_score = float(score)
    return sorted(
        materialized,
        key=lambda item: (
            -(item.reranker_score if item.reranker_score is not None else float("-inf")),
            item.child_distance,
        ),
    )


def _select_results(
    ranked: Sequence[Candidate],
    top_k: int,
    context_mode: str,
    max_child_distance: float,
    uncalibrated_reranker_recovery: bool,
) -> List[RetrievalResult]:
    results: List[RetrievalResult] = []
    seen = set()
    for candidate in ranked:
        metadata = dict(candidate.parent_metadata or candidate.child_metadata)
        metadata.update(
            {
                "matched_child_id": candidate.child_id,
                "matched_child_text": candidate.child_text,
                "child_distance": candidate.child_distance,
                "reranker_score": candidate.reranker_score,
                "found_by_parent_route": candidate.found_by_parent_route,
                "found_by_document_fallback": candidate.found_by_document_fallback,
                "context_mode": context_mode,
                "distance_threshold_passed": candidate.child_distance <= max_child_distance,
                "uncalibrated_reranker_recovery": (
                    uncalibrated_reranker_recovery
                    and candidate.child_distance > max_child_distance
                ),
            }
        )
        text = candidate.parent_text if context_mode == "parent" else candidate.child_text
        key = candidate.parent_id if context_mode == "parent" else normalize_quote_text(text)
        if key in seen:
            continue
        seen.add(key)
        results.append(
            RetrievalResult(
                text=text,
                metadata=metadata,
                child_distance=candidate.child_distance,
                reranker_score=candidate.reranker_score,
            )
        )
        if len(results) >= top_k:
            break
    return results


def retrieve(
    question: str,
    collection,
    manifest: Dict[str, Any],
    backend: EmbeddingBackend,
    reranker: Optional[CrossEncoderReranker],
    top_k: int = 3,
    document_top_k: int = 4,
    parent_top_k: int = 12,
    parent_child_k: int = 40,
    fallback_child_k: int = 40,
    max_child_distance: Optional[float] = None,
    context_mode: str = "auto",
    metadata_filters: Optional[Dict[str, Any]] = None,
) -> Tuple[List[RetrievalResult], Dict[str, Any]]:
    counts = (top_k, document_top_k, parent_top_k, parent_child_k, fallback_child_k)
    if min(counts) <= 0:
        raise ValueError("All retrieval counts must be positive.")
    if context_mode not in {"auto", "child", "parent"}:
        raise ValueError("context_mode must be auto, child or parent.")

    retrieval_settings = manifest.get("retrieval", {})
    threshold_overridden = max_child_distance is not None
    threshold_calibrated = bool(retrieval_settings.get("threshold_calibrated", False))
    if max_child_distance is None:
        max_child_distance = retrieval_settings.get("max_child_distance")
    if max_child_distance is None or not 0 <= float(max_child_distance) <= 2:
        raise RuntimeError(
            "The library has no valid child-distance threshold. Re-ingest or pass "
            "--max-child-distance explicitly."
        )
    max_child_distance = float(max_child_distance)

    expanded_question = expand_medical_query(question)
    relevance_vector = backend.encode_queries([question])[0]
    routing_vector = backend.encode_queries([expanded_question])[0]

    # Multiple token-safe router segments exist per document, so request extra
    # rows and then keep the best segment per document.
    document_rows = _query_layer(
        collection,
        routing_vector,
        "document",
        max(document_top_k * 4, document_top_k),
        metadata_filters=metadata_filters,
    )
    best_document_rows: Dict[str, Tuple[str, str, Dict[str, Any], float]] = {}
    for row in document_rows:
        doc_id = row[2].get("doc_id", "")
        previous = best_document_rows.get(doc_id)
        if doc_id and (previous is None or row[3] < previous[3]):
            best_document_rows[doc_id] = row
    routed_documents = sorted(best_document_rows.values(), key=lambda row: row[3])[:document_top_k]
    routed_doc_ids = [row[2]["doc_id"] for row in routed_documents]
    if not routed_doc_ids:
        return [], {"rejection_reason": "No document router nodes were found."}

    parent_rows = _query_layer(
        collection,
        routing_vector,
        "parent",
        parent_top_k,
        candidate_field="doc_id",
        candidate_ids=routed_doc_ids,
        metadata_filters=metadata_filters,
    )
    routed_parent_ids = [row[0] for row in parent_rows]

    primary_rows = _query_layer(
        collection,
        relevance_vector,
        "child",
        parent_child_k,
        candidate_field="parent_id",
        candidate_ids=routed_parent_ids,
        metadata_filters=metadata_filters,
    )
    # Always run this fallback. A mediocre primary result must never suppress a
    # much better child that was hidden by coarse parent routing.
    fallback_rows = _query_layer(
        collection,
        relevance_vector,
        "child",
        fallback_child_k,
        candidate_field="doc_id",
        candidate_ids=routed_doc_ids,
        metadata_filters=metadata_filters,
    )
    merged = _merge_child_rows(primary_rows, fallback_rows)
    distance_accepted = [
        item for item in merged if item.child_distance <= max_child_distance
    ]

    # A bootstrap threshold is an unvalidated starting point, not a production
    # rejection boundary. During explicitly uncalibrated testing, let the
    # cross-encoder inspect a small nearest-neighbor pool so an over-conservative
    # bootstrap value cannot reject every result before reranking. Calibrated
    # thresholds and explicit command-line overrides remain hard fail-closed
    # gates. Recovery is unavailable when reranking is disabled.
    recovery_allowed = (
        not threshold_calibrated
        and not threshold_overridden
        and reranker is not None
    )
    uncalibrated_reranker_recovery = False
    reranker_candidates = distance_accepted
    if recovery_allowed:
        recovery_limit = min(len(merged), max(top_k * 4, top_k))
        reranker_candidates = sorted(
            merged,
            key=lambda item: item.child_distance,
        )[:recovery_limit]
        uncalibrated_reranker_recovery = any(
            item.child_distance > max_child_distance
            for item in reranker_candidates
        )

    attached = _attach_parents(collection, reranker_candidates)
    ranked = _rerank(question, attached, reranker)
    effective_mode = choose_context_mode(question, context_mode)
    results = _select_results(
        ranked,
        top_k,
        effective_mode,
        max_child_distance,
        uncalibrated_reranker_recovery,
    )

    if results:
        rejection_reason = ""
    elif threshold_calibrated or threshold_overridden:
        rejection_reason = "No candidate passed the hard distance threshold."
    elif reranker is None:
        rejection_reason = (
            "No candidate passed the uncalibrated bootstrap threshold, and "
            "reranker recovery was unavailable."
        )
    else:
        rejection_reason = "No candidate remained after uncalibrated reranker recovery."

    trace = {
        "documents": [
            {
                "source": row[2].get("source", "unknown"),
                "doc_id": row[2].get("doc_id", ""),
                "distance": row[3],
            }
            for row in routed_documents
        ],
        "parent_candidates": len(parent_rows),
        "parent_routed_child_candidates": len(primary_rows),
        "document_fallback_child_candidates": len(fallback_rows),
        "merged_child_candidates": len(merged),
        "accepted_after_distance_threshold": len(distance_accepted),
        "reranker_candidate_count": len(attached),
        "max_child_distance": max_child_distance,
        "threshold_calibrated": threshold_calibrated,
        "threshold_overridden": threshold_overridden,
        "uncalibrated_reranker_recovery": uncalibrated_reranker_recovery,
        "reranker": reranker.model_name if reranker is not None else None,
        "context_mode": effective_mode,
        "returned": len(results),
        "metadata_filters": dict(metadata_filters or {}),
        "rejection_reason": rejection_reason,
    }
    return results, trace


def format_context(results: Sequence[RetrievalResult]) -> str:
    blocks = []
    for number, result in enumerate(results, start=1):
        metadata = result.metadata
        location = metadata.get("source", "unknown source")
        page = metadata.get("page", -1)
        section = metadata.get("section", "")
        if page not in (-1, None):
            location += f", page {page}"
        if section:
            location += f", section {section}"
        score = (
            f"distance={result.child_distance:.4f}; "
            f"reranker={result.reranker_score:.4f}"
            if result.reranker_score is not None
            else f"distance={result.child_distance:.4f}; reranker=disabled"
        )
        blocks.append(f"[Source {number}: {location}; {score}]\n{result.text}")
    return "\n\n".join(blocks)


def format_trace(trace: Dict[str, Any]) -> str:
    lines = ["Document routes:"]
    for index, item in enumerate(trace.get("documents", []), start=1):
        lines.append(
            f"  {index}. {item['source']} (distance={item['distance']:.4f}, doc_id={item['doc_id']})"
        )
    lines.extend(
        [
            f"Parent candidates: {trace.get('parent_candidates', 0)}",
            f"Children from parent route: {trace.get('parent_routed_child_candidates', 0)}",
            f"Children from always-on document fallback: {trace.get('document_fallback_child_candidates', 0)}",
            f"Merged unique children: {trace.get('merged_child_candidates', 0)}",
            f"Accepted after distance threshold: {trace.get('accepted_after_distance_threshold', 0)}",
            f"Candidates sent to reranker: {trace.get('reranker_candidate_count', 0)}",
            f"Maximum child distance: {trace.get('max_child_distance', 0):.4f}",
            f"Library-calibrated threshold: {trace.get('threshold_calibrated', False)}",
            f"Command-line threshold override: {trace.get('threshold_overridden', False)}",
            f"Uncalibrated reranker recovery: {trace.get('uncalibrated_reranker_recovery', False)}",
            f"Reranker: {trace.get('reranker') or 'disabled'}",
            f"Context mode: {trace.get('context_mode', 'unknown')}",
            f"Results returned: {trace.get('returned', 0)}",
        ]
    )
    if trace.get("rejection_reason"):
        lines.append(f"Rejected: {trace['rejection_reason']}")
    return "\n".join(lines)
