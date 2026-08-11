from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Mapping, Sequence, Tuple

from ..core import RetrievalResult


WARD_ROUND_SCHEMA_VERSION = "ward_round_report.v1"


@dataclass(frozen=True)
class DivisionProfile:
    canonical_code: str
    canonical_name: str
    family: str
    required_facets: Tuple[str, ...]
    aliases: Tuple[str, ...] = ()
    parent_code: str = ""
    report_mode: str = "ward_round"
    retrieval_hints: Mapping[str, str] = field(default_factory=dict)
    prohibited_inferences: Tuple[str, ...] = ()
    version: str = "1.0.0"


@dataclass(frozen=True)
class WardRoundRequest:
    patient_id: str
    encounter_id: str
    division_code: str
    as_of: str
    report_type: str = "morning_round"
    local_ward_name: str = ""
    language: str = "English"

    def validate(self) -> None:
        for field_name in ("patient_id", "encounter_id", "division_code", "as_of"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} is required for a ward-round request.")
        try:
            datetime.fromisoformat(self.as_of.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("as_of must be an ISO-8601 timestamp.") from error
        if self.report_type not in {
            "morning_round",
            "evening_round",
            "postoperative_round",
            "icu_round",
            "consultation",
            "diagnostic_summary",
        }:
            raise ValueError(f"Unsupported report_type: {self.report_type}")


@dataclass(frozen=True)
class PromptBundle:
    system_prompt: str
    user_prompt: str
    output_schema: Dict[str, Any]
    trace: Dict[str, Any]
    included_results: Sequence[RetrievalResult]
