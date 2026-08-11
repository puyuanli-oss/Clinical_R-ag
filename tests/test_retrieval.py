import unittest

import numpy as np

from clinical_rag.retrieval import retrieve


class FakeBackend:
    model_name = "fake"

    def encode_queries(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class FakeReranker:
    model_name = "fake-reranker"

    def score(self, question, passages, batch_size=16):
        return np.asarray([10.0 if "correct surgery" in text else 0.0 for text in passages])


class FakeCollection:
    def query(self, query_embeddings, n_results, where, include):
        node_type = where.get("node_type")
        candidate_field = None
        if "$and" in where:
            node_type = where["$and"][0]["node_type"]
            candidate_field = next(iter(where["$and"][1]))
        if node_type == "document":
            rows = [
                ("router-1", "router", {"node_type": "document", "doc_id": "doc-1", "source": "case.pdf"}, 0.05)
            ]
        elif node_type == "parent":
            rows = [
                ("parent-bad", "weak parent", {"node_type": "parent", "doc_id": "doc-1", "source": "case.pdf"}, 0.10)
            ]
        elif candidate_field == "parent_id":
            # This mediocre candidate passes the threshold. In the old code it
            # prevented document fallback from running.
            rows = [
                (
                    "child-bad",
                    "unrelated but barely accepted",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-bad", "source": "case.pdf"},
                    0.19,
                )
            ]
        else:
            rows = [
                (
                    "child-good",
                    "the correct surgery was performed",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-good", "source": "case.pdf"},
                    0.05,
                ),
                (
                    "child-bad",
                    "unrelated but barely accepted",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-bad", "source": "case.pdf"},
                    0.19,
                ),
            ]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [[row[3] for row in rows]],
        }

    def get(self, ids, include):
        mapping = {
            "parent-good": ("full correct surgery context", {"node_type": "parent", "doc_id": "doc-1", "source": "case.pdf", "page": 2}),
            "parent-bad": ("weak parent", {"node_type": "parent", "doc_id": "doc-1", "source": "case.pdf", "page": 1}),
        }
        rows = [(node_id, *mapping[node_id]) for node_id in ids if node_id in mapping]
        return {
            "ids": [row[0] for row in rows],
            "documents": [row[1] for row in rows],
            "metadatas": [row[2] for row in rows],
        }


class AboveBootstrapCollection(FakeCollection):
    """All child candidates are outside the deliberately strict bootstrap gate."""

    def query(self, query_embeddings, n_results, where, include):
        node_type = where.get("node_type")
        candidate_field = None
        if "$and" in where:
            node_type = where["$and"][0]["node_type"]
            candidate_field = next(iter(where["$and"][1]))
        if node_type == "document":
            rows = [
                (
                    "router-1",
                    "router",
                    {"node_type": "document", "doc_id": "doc-1", "source": "case.pdf"},
                    0.46,
                )
            ]
        elif node_type == "parent":
            rows = [
                (
                    "parent-good",
                    "full correct surgery context",
                    {"node_type": "parent", "doc_id": "doc-1", "source": "case.pdf"},
                    0.40,
                ),
                (
                    "parent-bad",
                    "weak parent",
                    {"node_type": "parent", "doc_id": "doc-1", "source": "case.pdf"},
                    0.35,
                ),
            ]
        elif candidate_field == "parent_id":
            rows = [
                (
                    "child-bad",
                    "unrelated but closer by embedding distance",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-bad", "source": "case.pdf"},
                    0.35,
                ),
                (
                    "child-good",
                    "the correct surgery was performed",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-good", "source": "case.pdf"},
                    0.46,
                ),
            ]
        else:
            rows = [
                (
                    "child-bad",
                    "unrelated but closer by embedding distance",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-bad", "source": "case.pdf"},
                    0.35,
                ),
                (
                    "child-good",
                    "the correct surgery was performed",
                    {"node_type": "child", "doc_id": "doc-1", "parent_id": "parent-good", "source": "case.pdf"},
                    0.46,
                ),
            ]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1] for row in rows]],
            "metadatas": [[row[2] for row in rows]],
            "distances": [[row[3] for row in rows]],
        }


class MergedFallbackTests(unittest.TestCase):
    def test_strong_fallback_is_not_suppressed_by_weak_primary(self):
        results, trace = retrieve(
            "what surgery?",
            FakeCollection(),
            {
                "retrieval": {
                    "max_child_distance": 0.20,
                    "threshold_calibrated": True,
                }
            },
            FakeBackend(),
            FakeReranker(),
            top_k=1,
            context_mode="child",
        )
        self.assertEqual(results[0].text, "the correct surgery was performed")
        self.assertEqual(trace["document_fallback_child_candidates"], 2)
        self.assertEqual(trace["merged_child_candidates"], 2)
        self.assertTrue(results[0].metadata["found_by_document_fallback"])

    def test_uncalibrated_bootstrap_uses_small_reranker_recovery_pool(self):
        results, trace = retrieve(
            "what surgery?",
            AboveBootstrapCollection(),
            {
                "retrieval": {
                    "max_child_distance": 0.20,
                    "threshold_calibrated": False,
                }
            },
            FakeBackend(),
            FakeReranker(),
            top_k=1,
            context_mode="child",
        )
        self.assertEqual(results[0].text, "the correct surgery was performed")
        self.assertEqual(trace["accepted_after_distance_threshold"], 0)
        self.assertEqual(trace["reranker_candidate_count"], 2)
        self.assertTrue(trace["uncalibrated_reranker_recovery"])
        self.assertFalse(results[0].metadata["distance_threshold_passed"])
        self.assertTrue(results[0].metadata["uncalibrated_reranker_recovery"])

    def test_calibrated_threshold_remains_fail_closed(self):
        results, trace = retrieve(
            "what surgery?",
            AboveBootstrapCollection(),
            {
                "retrieval": {
                    "max_child_distance": 0.20,
                    "threshold_calibrated": True,
                }
            },
            FakeBackend(),
            FakeReranker(),
            top_k=1,
            context_mode="child",
        )
        self.assertEqual(results, [])
        self.assertEqual(trace["reranker_candidate_count"], 0)
        self.assertFalse(trace["uncalibrated_reranker_recovery"])

    def test_explicit_threshold_override_remains_fail_closed(self):
        results, trace = retrieve(
            "what surgery?",
            AboveBootstrapCollection(),
            {
                "retrieval": {
                    "max_child_distance": 0.60,
                    "threshold_calibrated": False,
                }
            },
            FakeBackend(),
            FakeReranker(),
            top_k=1,
            max_child_distance=0.20,
            context_mode="child",
        )
        self.assertEqual(results, [])
        self.assertTrue(trace["threshold_overridden"])
        self.assertFalse(trace["uncalibrated_reranker_recovery"])


if __name__ == "__main__":
    unittest.main()
