import unittest
from types import SimpleNamespace

from evaluation.run_retrieval import serialize_ranked_nodes


class RetrievalExportTests(unittest.TestCase):
    def test_serializes_stable_ids_and_chunk_metadata(self):
        nodes = [
            SimpleNamespace(
                node=SimpleNamespace(
                    node_id="chunk-1",
                    metadata={"file_name": "guide.md", "page_label": "2"},
                    text="First retrieved passage.",
                ),
                score=0.91,
            ),
            SimpleNamespace(
                node=SimpleNamespace(
                    node_id="chunk-2",
                    metadata={"file_name": "faq.md"},
                    text="Second retrieved passage.",
                ),
                score=0.72,
            ),
        ]

        ids, chunks = serialize_ranked_nodes(nodes)

        self.assertEqual(ids, ["chunk-1", "chunk-2"])
        self.assertEqual(chunks["chunk-1"]["rank"], 1)
        self.assertEqual(chunks["chunk-1"]["file_name"], "guide.md")
        self.assertEqual(chunks["chunk-1"]["page_label"], "2")
        self.assertEqual(chunks["chunk-1"]["text"], "First retrieved passage.")
        self.assertEqual(chunks["chunk-2"]["page_label"], "?")

    def test_empty_results_are_serialized_as_empty_collections(self):
        ids, chunks = serialize_ranked_nodes([])
        self.assertEqual(ids, [])
        self.assertEqual(chunks, {})


if __name__ == "__main__":
    unittest.main()
