from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Sequence, Set

from ..core import RetrievalResult, lexical_units, normalize_quote_text, numeric_tokens
from ..generation import GeneratedDraft, GroundingError, parse_json_payload
from .models import WARD_ROUND_SCHEMA_VERSION, DivisionProfile, WardRoundRequest


DOCUMENTED_PLAN_SOURCE_KINDS = {
    "clinical_document",
    "patient_record",
    "progress_note",
    "operative_note",
    "orders",
    "consultation_note",
}

NON_PATIENT_SOURCE_KINDS = {"guideline", "medical_guideline", "reference", "textbook"}


def _parse_timestamp(value: str, field_name: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise GroundingError(f"Invalid ISO-8601 {field_name}: {value}") from error


def _event_after_cutoff(event_time: str, cutoff: datetime) -> bool:
    event = _parse_timestamp(event_time, "event_time")
    if event.tzinfo is None and cutoff.tzinfo is not None:
        event = event.replace(tzinfo=cutoff.tzinfo)
    elif event.tzinfo is not None and cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=event.tzinfo)
    return event > cutoff


def _validate_claim_support(text: str, quotes: Sequence[str]) -> None:
    combined = " ".join(quotes)
    missing_numbers = sorted(set(numeric_tokens(text)) - set(numeric_tokens(combined)))
    if missing_numbers:
        raise GroundingError(
            "A ward-round statement contains numeric facts absent from its evidence: "
            + ", ".join(missing_numbers)
        )
    statement_units = lexical_units(text)
    quote_units = lexical_units(combined)
    if statement_units and not statement_units.intersection(quote_units):
        raise GroundingError("A ward-round statement has no lexical/entity overlap with its evidence.")


def _validate_report_meta(payload: Dict[str, Any], request: WardRoundRequest, profile: DivisionProfile) -> None:
    meta = payload.get("report_meta")
    if not isinstance(meta, dict):
        raise GroundingError("report_meta must be an object.")
    expected = {
        "patient_id": request.patient_id,
        "encounter_id": request.encounter_id,
        "division_code": profile.canonical_code,
        "as_of": request.as_of,
        "report_type": request.report_type,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise GroundingError(f"report_meta.{key} must equal the request value.")


def apply_application_owned_report_fields(
    payload: Dict[str, Any],
    request: WardRoundRequest,
    profile: DivisionProfile,
) -> Dict[str, Any]:
    """Inject deterministic envelope fields that must not depend on model copying.

    These values come from the validated request and selected division profile,
    not from patient evidence or model inference. All model-authored clinical
    sections, missing-data declarations, conflicts and citations remain subject
    to the unchanged fail-closed validator.
    """
    if not isinstance(payload, dict):
        raise GroundingError("Ward-round output must be a JSON object.")
    normalized = dict(payload)
    normalized["schema_version"] = WARD_ROUND_SCHEMA_VERSION
    normalized["report_meta"] = {
        "patient_id": request.patient_id,
        "encounter_id": request.encounter_id,
        "division_code": profile.canonical_code,
        "as_of": request.as_of,
        "report_type": request.report_type,
    }
    return normalized


def _validate_evidence_item(
    statement_text: str,
    claim_type: str,
    item: Dict[str, Any],
    results: Sequence[RetrievalResult],
    request: WardRoundRequest,
) -> tuple[int, str]:
    source = item.get("source")
    quote = item.get("quote")
    if not isinstance(source, int) or not 1 <= source <= len(results):
        raise GroundingError(f"A ward-round statement cites nonexistent Source {source}.")
    if not isinstance(quote, str) or len(normalize_quote_text(quote)) < 6:
        raise GroundingError("Every ward-round evidence quote must be substantive.")
    result = results[source - 1]
    if normalize_quote_text(quote) not in normalize_quote_text(result.text):
        raise GroundingError(f"A quote was not found in Source {source}.")
    metadata = result.metadata
    patient_id = str(metadata.get("patient_id", ""))
    encounter_id = str(metadata.get("encounter_id", ""))
    if patient_id and patient_id != request.patient_id:
        raise GroundingError(f"Source {source} belongs to a different patient.")
    if encounter_id and encounter_id != request.encounter_id:
        raise GroundingError(f"Source {source} belongs to a different encounter.")
    event_time = str(metadata.get("event_time", "")).strip()
    if event_time and _event_after_cutoff(event_time, _parse_timestamp(request.as_of, "as_of")):
        raise GroundingError(f"Source {source} occurs after the report cutoff.")
    source_kind = str(metadata.get("source_kind", "clinical_document"))
    if claim_type in {"chart_fact", "derived_fact"} and source_kind in NON_PATIENT_SOURCE_KINDS:
        raise GroundingError(
            f"A patient-specific {claim_type} cannot be supported by source_kind '{source_kind}'."
        )
    if claim_type == "documented_plan" and source_kind not in DOCUMENTED_PLAN_SOURCE_KINDS:
        raise GroundingError(
            f"A documented plan cannot be supported by source_kind '{source_kind}'."
        )
    return source, quote


def validate_and_render_ward_round_report(
    payload: Dict[str, Any],
    results: Sequence[RetrievalResult],
    request: WardRoundRequest,
    profile: DivisionProfile,
) -> str:
    request.validate()
    if payload.get("schema_version") != WARD_ROUND_SCHEMA_VERSION:
        raise GroundingError(f"schema_version must be {WARD_ROUND_SCHEMA_VERSION}.")
    _validate_report_meta(payload, request, profile)
    sections = payload.get("sections")
    missing = payload.get("missing_critical_data")
    conflicts = payload.get("conflicts")
    if not isinstance(sections, list) or not isinstance(missing, list) or not isinstance(conflicts, list):
        raise GroundingError("sections, missing_critical_data and conflicts must be arrays.")

    if payload.get("abstain") is True:
        if sections:
            raise GroundingError("An abstaining report must have no factual sections.")
        reason = payload.get("abstain_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise GroundingError("An abstaining report requires abstain_reason.")
        return reason.strip()
    if payload.get("abstain") is not False or payload.get("abstain_reason") not in (None, ""):
        raise GroundingError("A non-abstaining report must set abstain=false and abstain_reason=null.")

    rendered: List[str] = []
    covered_facets: Set[str] = set()
    grounded_count = 0
    for section_index, section in enumerate(sections, start=1):
        if not isinstance(section, dict):
            raise GroundingError(f"Section {section_index} must be an object.")
        section_id = section.get("section_id")
        title = section.get("title")
        items = section.get("items")
        if not isinstance(section_id, str) or not section_id.strip():
            raise GroundingError(f"Section {section_index} needs section_id.")
        if not isinstance(title, str) or not title.strip() or not isinstance(items, list):
            raise GroundingError(f"Section {section_index} needs a title and items array.")
        covered_facets.add(section_id)
        section_lines: List[str] = []
        for item_index, grounded in enumerate(items, start=1):
            if not isinstance(grounded, dict):
                raise GroundingError(f"Section {section_index}, item {item_index} must be an object.")
            text = grounded.get("text")
            claim_type = grounded.get("claim_type")
            status = grounded.get("status")
            evidence = grounded.get("evidence")
            if not isinstance(text, str) or not text.strip():
                raise GroundingError("Every ward-round item requires text.")
            if claim_type not in {"chart_fact", "derived_fact", "documented_plan"}:
                raise GroundingError("Invalid ward-round claim_type.")
            if status not in {"current", "improving", "worsening", "unchanged", "historical", "planned"}:
                raise GroundingError("Invalid ward-round status.")
            if not isinstance(evidence, list) or not evidence:
                raise GroundingError("Every ward-round item requires evidence.")
            sources: Set[int] = set()
            quotes: List[str] = []
            for evidence_item in evidence:
                if not isinstance(evidence_item, dict):
                    raise GroundingError("Ward-round evidence must be an object.")
                source, quote = _validate_evidence_item(
                    text, claim_type, evidence_item, results, request
                )
                sources.add(source)
                quotes.append(quote)
            _validate_claim_support(text, quotes)
            citations = "".join(f"[Source {source}]" for source in sorted(sources))
            section_lines.append(f"- {text.strip()} {citations}")
            grounded_count += 1
        if section_lines:
            rendered.append(f"## {title.strip()}\n" + "\n".join(section_lines))

    missing_facets: Set[str] = set()
    missing_lines: List[str] = []
    for item in missing:
        if not isinstance(item, dict):
            raise GroundingError("Each missing_critical_data item must be an object.")
        facet = item.get("facet")
        reason = item.get("reason")
        if not isinstance(facet, str) or not facet.strip() or not isinstance(reason, str) or not reason.strip():
            raise GroundingError("Missing-data items require facet and reason.")
        missing_facets.add(facet)
        missing_lines.append(f"- {facet}: {reason.strip()}")

    for conflict in conflicts:
        if not isinstance(conflict, dict):
            raise GroundingError("Each conflict must be an object.")
        sources = conflict.get("sources")
        if not isinstance(sources, list) or not sources:
            raise GroundingError("Each conflict requires source numbers.")
        if any(not isinstance(source, int) or not 1 <= source <= len(results) for source in sources):
            raise GroundingError("A conflict cites a nonexistent source.")

    unresolved = set(profile.required_facets) - covered_facets - missing_facets
    if unresolved:
        raise GroundingError(
            "Required division facets were neither reported nor declared missing: "
            + ", ".join(sorted(unresolved))
        )
    if grounded_count == 0:
        raise GroundingError("A non-abstaining ward-round report needs at least one grounded item.")
    if missing_lines:
        rendered.append("## Missing critical data\n" + "\n".join(missing_lines))
    return "\n\n".join(rendered)


def generate_and_validate_ward_round(
    generate_once,
    request: WardRoundRequest,
    profile: DivisionProfile,
    attempts: int = 2,
) -> str:
    if attempts <= 0:
        raise ValueError("attempts must be positive.")
    repair_error = None
    last_error: Exception | None = None
    for _ in range(attempts):
        draft: GeneratedDraft = generate_once(repair_error)
        try:
            payload = parse_json_payload(draft.raw_text)
            payload = apply_application_owned_report_fields(payload, request, profile)
            return validate_and_render_ward_round_report(
                payload, draft.included_results, request, profile
            )
        except GroundingError as error:
            repair_error = str(error)
            last_error = error
    raise GroundingError(
        f"Ward-round report was withheld after {attempts} validation attempts: {last_error}"
    )
