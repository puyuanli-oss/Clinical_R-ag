import unittest
from pathlib import Path

from clinical_rag.core import PageText
from clinical_rag.documents import LoadedDocument, build_nodes
from clinical_rag.embeddings import EmbeddingBackend


class FakeTokenizer:
    model_max_length = 12

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=True):
        return " ".join(f"t{item}" for item in ids)


class FakeModel:
    max_seq_length = 12
    tokenizer = FakeTokenizer()


class TokenWindowTests(unittest.TestCase):
    def test_requested_size_is_clamped_below_model_limit(self):
        backend = object.__new__(EmbeddingBackend)
        backend.model_name = "fake"
        backend.model = FakeModel()
        backend.tokenizer = backend.model.tokenizer
        backend.max_content_tokens = 8
        windows = backend.windows("one two three four five six seven eight nine ten", 100, 2)
        self.assertEqual(windows[0].end - windows[0].start, 8)
        self.assertLessEqual(max(window.end - window.start for window in windows), 8)

    def test_router_sampling_includes_end_of_document(self):
        backend = object.__new__(EmbeddingBackend)
        backend.model_name = "fake"
        backend.model = FakeModel()
        backend.tokenizer = backend.model.tokenizer
        backend.max_content_tokens = 8
        segments = backend.sampled_segments(" ".join(str(i) for i in range(30)), 6, count=4)
        self.assertEqual(segments[0].start, 0)
        self.assertEqual(segments[-1].end, 30)

    def test_built_hierarchy_never_exceeds_embedding_content_limit(self):
        backend = object.__new__(EmbeddingBackend)
        backend.model_name = "fake"
        backend.model = FakeModel()
        backend.tokenizer = backend.model.tokenizer
        backend.max_content_tokens = 32
        document = LoadedDocument(
            path=Path("case.txt"),
            source="case.txt",
            doc_id="doc",
            file_hash="hash",
            file_mtime=1.0,
            pages=[PageText(" ".join(f"word{i}" for i in range(100)), None)],
        )
        nodes = build_nodes(
            document,
            backend,
            child_tokens=12,
            child_overlap=2,
            parent_tokens=28,
            parent_overlap=4,
            router_tokens=24,
        )
        self.assertTrue(nodes)
        self.assertLessEqual(
            max(len(backend.token_ids(node.text)) for node in nodes),
            backend.max_content_tokens,
        )
        parent_ids = {node.id for node in nodes if node.node_type == "parent"}
        self.assertTrue(
            all(node.parent_id in parent_ids for node in nodes if node.node_type == "child")
        )


if __name__ == "__main__":
    unittest.main()
