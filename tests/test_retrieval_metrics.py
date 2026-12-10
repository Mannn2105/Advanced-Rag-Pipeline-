import unittest

from evaluation.metrics import evaluate_retrieval


class RetrievalMetricsTests(unittest.TestCase):
    def test_recall_mrr_and_hit_rate(self):
        result = evaluate_retrieval(
            {"q1": ["a", "b"], "q2": ["c"]},
            {"q1": ["x", "a", "b"], "q2": ["c", "z"]},
            k=2,
        )
        self.assertEqual(result["questions_evaluated"], 2)
        self.assertEqual(result["recall@2"], 0.75)
        self.assertEqual(result["mrr"], 0.75)
        self.assertEqual(result["hit_rate@2"], 1.0)
        self.assertEqual(result["per_query"]["q1"]["first_relevant_rank"], 2)

    def test_missing_ranking_counts_as_zero(self):
        result = evaluate_retrieval({"q1": ["a"]}, {}, k=3)
        self.assertEqual(result["recall@3"], 0.0)
        self.assertEqual(result["mrr"], 0.0)
        self.assertEqual(result["hit_rate@3"], 0.0)

    def test_duplicate_retrieved_items_do_not_inflate_recall(self):
        result = evaluate_retrieval({"q1": ["a", "b"]}, {"q1": ["a", "a"]}, k=2)
        self.assertEqual(result["recall@2"], 0.5)

    def test_rejects_invalid_cutoff(self):
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    evaluate_retrieval({"q1": ["a"]}, {"q1": ["a"]}, k=k)

    def test_rejects_empty_judgments(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval({}, {}, k=5)

    def test_rejects_question_without_relevant_documents(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval({"q1": []}, {"q1": ["a"]}, k=5)

    def test_rejects_string_instead_of_chunk_id_list(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            evaluate_retrieval({"q1": "chunk-1"}, {"q1": ["chunk-1"]})

    def test_rejects_malformed_rankings(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            evaluate_retrieval({"q1": ["chunk-1"]}, {"q1": "chunk-1"})

    def test_rejects_blank_chunk_ids(self):
        with self.assertRaisesRegex(ValueError, "invalid chunk ID"):
            evaluate_retrieval({"q1": [" "]}, {"q1": []})

    def test_rejects_non_mapping_payloads(self):
        with self.assertRaisesRegex(ValueError, "rankings must be an object"):
            evaluate_retrieval({"q1": ["a"]}, ["a"])


if __name__ == "__main__":
    unittest.main()
