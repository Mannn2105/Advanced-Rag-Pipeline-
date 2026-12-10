import unittest

from retrieval_utils import (
    has_web_fallback_results,
    normalize_hyde_query,
    parse_yes_no_verdict,
)


class NormalizeHydeQueryTests(unittest.TestCase):
    def test_none_falls_back_to_original(self):
        self.assertEqual(normalize_hyde_query(None, "original query"), "original query")

    def test_blank_falls_back_to_original(self):
        self.assertEqual(normalize_hyde_query("  \n", "original query"), "original query")

    def test_non_string_falls_back_to_original(self):
        self.assertEqual(normalize_hyde_query([], "original query"), "original query")

    def test_valid_result_is_trimmed(self):
        self.assertEqual(normalize_hyde_query("  expanded query  ", "original query"), "expanded query")


class ParseYesNoVerdictTests(unittest.TestCase):
    def test_accepts_yes_token(self):
        self.assertIs(parse_yes_no_verdict("YES"), True)
        self.assertIs(parse_yes_no_verdict(" yes — enough evidence"), True)

    def test_accepts_no_token(self):
        self.assertIs(parse_yes_no_verdict("NO"), False)
        self.assertIs(parse_yes_no_verdict("No, evidence is missing."), False)

    def test_rejects_yes_appearing_later_in_sentence(self):
        self.assertIsNone(parse_yes_no_verdict("I cannot answer YES from these documents."))

    def test_rejects_unrelated_words_containing_yes_prefix(self):
        self.assertIsNone(parse_yes_no_verdict("yesterday's results"))

    def test_rejects_ambiguous_or_empty_output(self):
        for value in ("", "maybe", "YES or NO", None, 123):
            with self.subTest(value=value):
                self.assertIsNone(parse_yes_no_verdict(value))


class WebFallbackClassificationTests(unittest.TestCase):
    def test_unavailable_fallback_returning_original_context_is_not_web(self):
        context = "Internal document excerpts"
        self.assertFalse(has_web_fallback_results(context, context))

    def test_whitespace_only_fallback_is_not_web(self):
        self.assertFalse(has_web_fallback_results("  ", "Internal docs"))

    def test_enriched_context_is_classified_as_web(self):
        docs = "Internal document excerpts"
        enriched = "[INTERNAL DOCUMENTS]\n" + docs + "\n[WEB RESULTS]\nNew result"
        self.assertTrue(has_web_fallback_results(enriched, docs))

    def test_web_only_context_is_classified_as_web(self):
        self.assertTrue(has_web_fallback_results("Web result", ""))

    def test_non_string_values_are_safe(self):
        self.assertFalse(has_web_fallback_results(None, "docs"))


if __name__ == "__main__":
    unittest.main()
