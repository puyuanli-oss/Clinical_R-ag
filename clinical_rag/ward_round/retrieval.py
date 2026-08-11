from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Sequence, Tuple

from ..core import RetrievalResult, normalize_quote_text
from .models import DivisionProfile


RetrieveOne = Callable[[str, int, str], Tuple[Sequence[RetrievalResult], Dict[str, Any]]]


def facet_query(profile: DivisionProfile, facet: str) -> str:
    explicit = profile.retrieval_hints.get(facet, "")
    human_facet = facet.replace("_", " ")
    local_names = " ".join(profile.aliases[:3])
    components = [
        profile.canonical_name,
        local_names,
        "ward round 查房 病程记录",
        human_facet,
        "current status trend documented plan 当前情况 变化趋势 医嘱 计划",
    ]
    if explicit:
        components.append(explicit)
    return " | ".join(component for component in components if component)


def collect_division_evidence(
    profile: DivisionProfile,
    retrieve_one: RetrieveOne,
    *,
    candidates_per_facet: int = 4,
    final_per_facet: int = 1,
    max_total_sources: int = 16,
    as_of: str | None = None,
) -> Tuple[List[RetrievalResult], Dict[str, Any]]:
    """Retrieve per required facet, then pack evidence by coverage.

    This prevents a single broad global top-k from consuming the full context
    while clinically important division facets receive no evidence.
    """
    if min(candidates_per_facet, final_per_facet, max_total_sources) <= 0:
        raise ValueError("Ward-round retrieval counts must be positive.")
    selected: List[RetrievalResult] = []
    seen: Dict[str, int] = {}
    cutoff = datetime.fromisoformat(as_of.replace("Z", "+00:00")) if as_of else None
    facet_trace: Dict[str, Any] = {}
    for facet in profile.required_facets:
        query = facet_query(profile, facet)
        results, trace = retrieve_one(query, candidates_per_facet, "child")
        accepted = 0
        scope_rejected = 0
        for result in results:
            if cutoff is not None:
                event_time = str(result.metadata.get("event_time", "")).strip()
                if not event_time:
                    scope_rejected += 1
                    continue
                try:
                    event = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
                except ValueError:
                    scope_rejected += 1
                    continue
                comparable_cutoff = cutoff
                if event.tzinfo is None and comparable_cutoff.tzinfo is not None:
                    event = event.replace(tzinfo=comparable_cutoff.tzinfo)
                elif event.tzinfo is not None and comparable_cutoff.tzinfo is None:
                    comparable_cutoff = comparable_cutoff.replace(tzinfo=event.tzinfo)
                if event > comparable_cutoff:
                    scope_rejected += 1
                    continue
            key = normalize_quote_text(result.text)
            if not key:
                continue
            if key in seen:
                selected_index = seen[key]
                existing = selected[selected_index]
                metadata = dict(existing.metadata)
                facets = list(metadata.get("ward_round_facets", []))
                if not facets and metadata.get("ward_round_facet"):
                    facets.append(metadata["ward_round_facet"])
                if facet not in facets:
                    facets.append(facet)
                    metadata["ward_round_facets"] = facets
                    selected[selected_index] = replace(existing, metadata=metadata)
                accepted += 1
                break
            metadata = dict(result.metadata)
            metadata["ward_round_facet"] = facet
            metadata["ward_round_facets"] = [facet]
            selected.append(replace(result, metadata=metadata))
            seen[key] = len(selected) - 1
            accepted += 1
            if accepted >= final_per_facet or len(selected) >= max_total_sources:
                break
        facet_trace[facet] = {
            "query": query,
            "retrieved": len(results),
            "selected": accepted,
            "scope_rejected": scope_rejected,
            "rejection_reason": trace.get("rejection_reason", ""),
        }
        if len(selected) >= max_total_sources:
            break
    trace = {
        "division_code": profile.canonical_code,
        "division_name": profile.canonical_name,
        "facet_count": len(profile.required_facets),
        "selected_sources": len(selected),
        "max_total_sources": max_total_sources,
        "facets": facet_trace,
    }
    return selected, trace
