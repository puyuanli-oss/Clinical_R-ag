import json
import unittest

from clinical_rag.core import RetrievalResult
from clinical_rag.generation import GeneratedDraft, GroundingError
from clinical_rag.ward_round.compiler import compile_prompt
from clinical_rag.ward_round.models import DivisionProfile, WardRoundRequest
from clinical_rag.ward_round.profiles import CANONICAL_FIRST_LEVEL, resolve_division
from clinical_rag.ward_round.retrieval import collect_division_evidence
from clinical_rag.ward_round.validation import (
    generate_and_validate_ward_round,
    validate_and_render_ward_round_report,
)


def request():
    return WardRoundRequest(
        patient_id="P-001",
        encounter_id="E-001",
        division_code="04.03",
        as_of="2026-08-05T08:00:00-04:00",
    )


def result(text, facet="distal_neurovascular_status"):
    return RetrievalResult(
        text=text,
        metadata={
            "source": "note.txt",
            "patient_id": "P-001",
            "encounter_id": "E-001",
            "event_time": "2026-08-05T06:00:00-04:00",
            "source_kind": "progress_note",
            "ward_round_facet": facet,
        },
        child_distance=0.05,
        reranker_score=8.0,
    )


class DivisionRegistryTests(unittest.TestCase):
    def test_all_authoritative_first_level_codes_have_profiles(self):
        self.assertEqual(len(CANONICAL_FIRST_LEVEL), 34)
        for code, name in CANONICAL_FIRST_LEVEL.items():
            self.assertEqual(resolve_division(code).canonical_name, name)

    def test_orthopedics_is_a_surgical_subprofile(self):
        profile = resolve_division("骨科")
        self.assertEqual(profile.canonical_code, "04.03")
        self.assertEqual(profile.parent_code, "04")
        self.assertEqual(profile.family, "surgical_family")
        self.assertIn("weight_bearing_status", profile.required_facets)


class PromptCompilerTests(unittest.TestCase):
    def test_runtime_patient_data_stays_out_of_system_prompt(self):
        bundle = compile_prompt(request(), [result("Left pedal pulse palpable.")])
        self.assertNotIn("P-001", bundle.system_prompt)
        self.assertIn("P-001", bundle.user_prompt)
        self.assertIn("Step 1:", bundle.system_prompt)
        self.assertIn('code="04.03"', bundle.system_prompt)
        self.assertIn("orthopedics-weight-bearing-missing", bundle.system_prompt)
        self.assertEqual(bundle.trace["division_code"], "04.03")


class FacetRetrievalTests(unittest.TestCase):
    def test_selects_evidence_by_required_facet(self):
        profile = DivisionProfile(
            canonical_code="test",
            canonical_name="Test Division",
            family="medical_family",
            required_facets=("facet_a", "facet_b"),
        )

        def retrieve_one(query, top_k, context_mode):
            facet = "facet_a" if "facet a" in query else "facet_b"
            return [result(f"Evidence for {facet}", facet)], {}

        selected, trace = collect_division_evidence(profile, retrieve_one)
        self.assertEqual(len(selected), 2)
        self.assertEqual({item.metadata["ward_round_facet"] for item in selected}, {"facet_a", "facet_b"})
        self.assertEqual(trace["selected_sources"], 2)

    def test_rejects_undated_and_post_cutoff_evidence_before_prompting(self):
        profile = DivisionProfile(
            canonical_code="test",
            canonical_name="Test Division",
            family="medical_family",
            required_facets=("facet_a",),
        )
        undated = result("Undated evidence", "facet_a")
        undated.metadata["event_time"] = ""
        future = result("Future evidence", "facet_a")
        future.metadata["event_time"] = "2026-08-05T09:00:00-04:00"

        def retrieve_one(query, top_k, context_mode):
            return [undated, future], {}

        selected, trace = collect_division_evidence(
            profile,
            retrieve_one,
            as_of="2026-08-05T08:00:00-04:00",
        )
        self.assertEqual(selected, [])
        self.assertEqual(trace["facets"]["facet_a"]["scope_rejected"], 2)


class WardRoundValidationTests(unittest.TestCase):
    def setUp(self):
        self.profile = DivisionProfile(
            canonical_code="04.03",
            canonical_name="Orthopedics",
            family="surgical_family",
            required_facets=("distal_neurovascular_status",),
        )
        self.results = [result("Left foot warm; pedal pulse palpable; sensation intact.")]

    def payload(self):
        return {
            "schema_version": "ward_round_report.v1",
            "report_meta": {
                "patient_id": "P-001",
                "encounter_id": "E-001",
                "division_code": "04.03",
                "as_of": "2026-08-05T08:00:00-04:00",
                "report_type": "morning_round",
            },
            "sections": [
                {
                    "section_id": "distal_neurovascular_status",
                    "title": "Distal neurovascular status",
                    "items": [
                        {
                            "text": "The left pedal pulse is palpable and sensation is intact.",
                            "claim_type": "chart_fact",
                            "status": "current",
                            "evidence": [
                                {
                                    "source": 1,
                                    "quote": "pedal pulse palpable; sensation intact",
                                }
                            ],
                        }
                    ],
                }
            ],
            "missing_critical_data": [],
            "conflicts": [],
            "abstain": False,
            "abstain_reason": None,
        }

    def test_accepts_grounded_division_report(self):
        rendered = validate_and_render_ward_round_report(
            self.payload(), self.results, request(), self.profile
        )
        self.assertIn("[Source 1]", rendered)

    def test_rejects_evidence_after_cutoff(self):
        future = result("Left pedal pulse palpable.")
        future.metadata["event_time"] = "2026-08-05T09:00:00-04:00"
        with self.assertRaises(GroundingError):
            validate_and_render_ward_round_report(
                self.payload(), [future], request(), self.profile
            )

    def test_direct_validator_still_rejects_wrong_schema_version(self):
        payload = self.payload()
        payload["schema_version"] = "wrong-version"
        with self.assertRaisesRegex(GroundingError, "schema_version must be"):
            validate_and_render_ward_round_report(
                payload, self.results, request(), self.profile
            )

    def test_generation_pipeline_injects_application_owned_envelope(self):
        payload = self.payload()
        payload["schema_version"] = "wrong-version"
        payload["report_meta"] = {
            "patient_id": "hallucinated-patient",
            "encounter_id": "hallucinated-encounter",
        }

        def generate_once(_repair_error):
            return GeneratedDraft(json.dumps(payload), self.results)

        rendered = generate_and_validate_ward_round(
            generate_once,
            request(),
            self.profile,
            attempts=1,
        )
        self.assertIn("[Source 1]", rendered)


if __name__ == "__main__":
    unittest.main()
