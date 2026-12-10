"""Unit tests for API query request validation."""

import unittest

from request_validation import (
    MAX_CONVERSATION_ID_LENGTH,
    MAX_QUESTION_LENGTH,
    validate_query_payload,
)


class QueryPayloadValidationTests(unittest.TestCase):
    def test_trims_question_and_conversation_id(self):
        self.assertEqual(
            validate_query_payload(
                {"question": "  Explain RAG  ", "conversation_id": "  convo-1  "}
            ),
            ("Explain RAG", "convo-1"),
        )

    def test_missing_or_blank_conversation_id_is_optional(self):
        self.assertEqual(validate_query_payload({"question": "hello"}), ("hello", None))
        self.assertEqual(
            validate_query_payload({"question": "hello", "conversation_id": "  "}),
            ("hello", None),
        )

    def test_rejects_non_object_payload(self):
        for body in (None, [], "question", 42):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "JSON object"):
                    validate_query_payload(body)

    def test_rejects_missing_or_non_string_question(self):
        for body in ({}, {"question": None}, {"question": 123}):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "Question must be a string"):
                    validate_query_payload(body)

    def test_rejects_blank_question(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            validate_query_payload({"question": "  \n "})

    def test_rejects_question_over_limit(self):
        with self.assertRaisesRegex(ValueError, "maximum length"):
            validate_query_payload({"question": "x" * (MAX_QUESTION_LENGTH + 1)})

    def test_accepts_question_at_limit(self):
        question, conversation_id = validate_query_payload(
            {"question": "x" * MAX_QUESTION_LENGTH}
        )
        self.assertEqual(len(question), MAX_QUESTION_LENGTH)
        self.assertIsNone(conversation_id)

    def test_rejects_non_string_conversation_id(self):
        with self.assertRaisesRegex(ValueError, "Conversation ID must be a string"):
            validate_query_payload({"question": "hello", "conversation_id": []})

    def test_rejects_oversized_conversation_id(self):
        with self.assertRaisesRegex(ValueError, "Conversation ID exceeds"):
            validate_query_payload(
                {
                    "question": "hello",
                    "conversation_id": "x" * (MAX_CONVERSATION_ID_LENGTH + 1),
                }
            )


if __name__ == "__main__":
    unittest.main()
