"""Tests for retrieval evaluation input validation."""

import unittest

from evaluation.run_retrieval import normalize_questions


class NormalizeQuestionsTests(unittest.TestCase):
    def test_trims_question_ids_and_question_text(self):
        self.assertEqual(
            normalize_questions({
                "questions": [
                    {"id": "  question-1  ", "question": "  What is RAG?  "}
                ]
            }),
            [("question-1", "What is RAG?")],
        )

    def test_rejects_duplicate_ids_after_whitespace_normalization(self):
        with self.assertRaisesRegex(ValueError, "Duplicate question id"):
            normalize_questions({
                "questions": [
                    {"id": "question-1", "question": "First question"},
                    {"id": " question-1 ", "question": "Second question"},
                ]
            })

    def test_rejects_empty_or_invalid_questions_payload(self):
        for payload in (None, [], {}, {"questions": []}, {"questions": "invalid"}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    normalize_questions(payload)

    def test_rejects_invalid_question_records(self):
        invalid_records = [
            None,
            "not an object",
            {},
            {"id": " ", "question": "Question"},
            {"id": "q1", "question": " "},
            {"id": 123, "question": "Question"},
        ]
        for record in invalid_records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    normalize_questions({"questions": [record]})

    def test_rejects_duplicate_ids_exactly(self):
        with self.assertRaisesRegex(ValueError, "Duplicate question id"):
            normalize_questions({
                "questions": [
                    {"id": "q1", "question": "First"},
                    {"id": "q1", "question": "Second"},
                ]
            })


if __name__ == "__main__":
    unittest.main()
