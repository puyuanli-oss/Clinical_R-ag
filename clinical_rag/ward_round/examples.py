from __future__ import annotations

from typing import Tuple

from .models import DivisionProfile


COMMON_BOUNDARY_EXAMPLE = """<example id="required-facet-missing">
Input pattern: a required division facet has no patient-scoped evidence.
Required output behavior: do not create a factual section for that facet; add
{"facet":"the_required_facet","reason":"No patient-scoped evidence was supplied by the report cutoff."}
to missing_critical_data.
</example>"""

ORTHOPEDICS_BOUNDARY_EXAMPLE = """<example id="orthopedics-weight-bearing-missing">
Evidence: "Weight-bearing order not documented."
Incorrect: "The patient is non-weight-bearing."
Required output behavior: do not infer a restriction; add
{"facet":"weight_bearing_status","reason":"The available record states that the weight-bearing order is not documented."}
to missing_critical_data.
</example>"""

DIAGNOSTIC_BOUNDARY_EXAMPLE = """<example id="diagnostic-no-management-plan">
Input pattern: a diagnostic source reports findings but contains no treatment order.
Required output behavior: summarize the documented findings and limitations; do not generate an inpatient treatment plan.
</example>"""


def fixed_examples(profile: DivisionProfile) -> Tuple[str, ...]:
    """Return a small, cache-stable boundary set rather than dynamic examples."""
    examples = [COMMON_BOUNDARY_EXAMPLE]
    if profile.canonical_code == "04.03":
        examples.append(ORTHOPEDICS_BOUNDARY_EXAMPLE)
    if profile.report_mode == "diagnostic_summary":
        examples.append(DIAGNOSTIC_BOUNDARY_EXAMPLE)
    return tuple(examples)
