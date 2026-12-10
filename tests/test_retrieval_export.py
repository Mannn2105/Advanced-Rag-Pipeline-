import unittest
from types import SimpleNamespace

from evaluation.run_retrieval import serialize_corpus_nodes, serialize_ranked_nodes


class RetrievalExportTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            SimpleNamespace(
                node_id="chunk-1",
                metadata={"file_name": "guide.md", "page_label": "2"},
                text="First passage.",
            ),
            SimpleNamespace(
                node_id="chunk-2",
                metadata={"file_name": "faq.md"},
                text="Second passage.",
            ),
        ]

    def test_serializes_stable_ids_and_chunk_metadata(self):
        scored = [SimpleNamespace(node=node, score=0.91) for node in self.nodes]
        ids, chunks = serialize_ranked_nodes(scored)

        self.assertEqual(ids, ["chunk-1", "chunk-2"])
        self.assertEqual(chunks["chunk-1"]["rank"], 1)
        self.assertEqual(chunks["chunk-1"]["file_name"], "guide.md")
        self.assertEqual(chunks["chunk-1"]["page_label"], "2")
        self.assertEqual(chunks["chunk-1"]["text"], "First passage.")
        self.assertEqual(chunks["chunk-2"]["page_label"], "?")

    def test_serializes_all_corpus_chunks_for_complete_qrels(self):
        chunks = serialize_corpus_nodes(self.nodes)

        self.assertEqual(set(chunks), {"chunk-1", "chunk-2"})
        self.assertEqual(chunks["chunk-2"]["file_name"], "faq.md")
        self.assertEqual(chunks["chunk-2"]["text"], "Second passage.")

    def test_empty_results_are_serialized_as_empty_collections(self):
        self.assertEqual(serialize_ranked_nodes([]), ([], {}))
        self.assertEqual(serialize_corpus_nodes([]), {})


if __name__ == "__main__":
    unittest.main()
