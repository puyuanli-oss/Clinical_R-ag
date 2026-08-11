import unittest

from clinical_rag.core import RetrievalResult
from clinical_rag.generation import (
    GroundingError,
    generate_with_gpt,
    validate_and_render_grounded_answer,
)


def result(text):
    return RetrievalResult(
        text=text,
        metadata={"source": "case.pdf", "page": 2},
        child_distance=0.08,
        reranker_score=8.0,
    )


class GroundingValidationTests(unittest.TestCase):
    def test_accepts_claim_with_exact_quote_and_valid_source(self):
        results = [result("患者于入院后接受机器人辅助全髋关节置换术，术后恢复良好。")]
        payload = {
            "abstain": False,
            "claims": [
                {
                    "text": "患者接受了机器人辅助全髋关节置换术。",
                    "evidence": [
                        {"source": 1, "quote": "接受机器人辅助全髋关节置换术"}
                    ],
                }
            ],
        }
        answer = validate_and_render_grounded_answer(payload, results)
        self.assertIn("[Source 1]", answer)

    def test_rejects_quote_not_present_in_source(self):
        results = [result("患者接受保守治疗。")]
        payload = {
            "abstain": False,
            "claims": [
                {
                    "text": "患者接受手术治疗。",
                    "evidence": [{"source": 1, "quote": "接受手术治疗"}],
                }
            ],
        }
        with self.assertRaises(GroundingError):
            validate_and_render_grounded_answer(payload, results)

    def test_rejects_numeric_fact_absent_from_quote(self):
        results = [result("患者术后恢复良好，无明显并发症。")]
        payload = {
            "abstain": False,
            "claims": [
                {
                    "text": "患者在术后第7天恢复良好。",
                    "evidence": [{"source": 1, "quote": "患者术后恢复良好"}],
                }
            ],
        }
        with self.assertRaises(GroundingError):
            validate_and_render_grounded_answer(payload, results)

    def test_accepts_clear_abstention_without_citation(self):
        payload = {"abstain": True, "reason": "现有证据不足，无法确定。", "claims": []}
        self.assertEqual(
            validate_and_render_grounded_answer(payload, []),
            "现有证据不足，无法确定。",
        )

    def test_gpt_requires_explicit_external_authorization(self):
        with self.assertRaises(RuntimeError):
            generate_with_gpt(
                "question",
                [result("private clinical context")],
                "test-model",
                allow_external_generation=False,
            )


if __name__ == "__main__":
    unittest.main()
