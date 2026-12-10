import unittest

from retrieval_utils import (
    has_web_fallback_results,
    should_abstain_after_fallback,
    extract_web_sources,
    normalize_hyde_query,
    parse_yes_no_verdict,
    is_simple_query,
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


class CragFallbackAbstentionTests(unittest.TestCase):
    def test_abstains_when_crag_rejects_and_fallback_returns_original_context(self):
        context = "Insufficient internal excerpts"
        self.assertTrue(should_abstain_after_fallback(False, context, context))

    def test_does_not_abstain_when_web_fallback_adds_evidence(self):
        docs = "Internal document excerpts"
        web_context = docs + "\\n[WEB SOURCE: https://example.com]\nAdditional evidence"
        self.assertFalse(should_abstain_after_fallback(False, web_context, docs))

    def test_does_not_abstain_when_crag_accepts_documents(self):
        context = "Sufficient internal excerpts"
        self.assertFalse(should_abstain_after_fallback(True, context, context))


class ExtractWebSourcesTests(unittest.TestCase):
    def test_extracts_url_and_excerpt(self):
        context = "[WEB SOURCE: https://example.com/article]\nUseful article text"
        self.assertEqual(extract_web_sources(context), [{"kind": "web", "file": "example.com", "url": "https://example.com/article", "excerpt": "Useful article text"}])
    def test_deduplicates_urls_and_ignores_unsafe_urls(self):
        context = "[WEB SOURCE: https://example.com/a]\nFirst\n\n---\n\n[WEB SOURCE: https://example.com/a]\nDuplicate\n\n---\n\n[WEB SOURCE: javascript:alert(1)]\nUnsafe"
        sources = extract_web_sources(context)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["url"], "https://example.com/a")
    def test_empty_or_non_string_context_returns_no_sources(self):
        self.assertEqual(extract_web_sources(""), [])
        self.assertEqual(extract_web_sources(None), [])


class SimpleQueryClassificationTests(unittest.TestCase):
    def test_short_single_fact_questions_use_fast_path(self):
        for question in (
            "What is BM25?",
            "Who developed Python?",
            "What does RAG stand for?",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_simple_query(question))

    def test_multi_intent_questions_use_full_path(self):
        for question in (
            "Compare BM25 and vector search.",
            "What is RAG and how does it work?",
            "Explain why reranking improves retrieval.",
            "What are the pros and cons of HyDE?",
        ):
            with self.subTest(question=question):
                self.assertFalse(is_simple_query(question))

    def test_long_questions_use_full_path(self):
        question = "Explain the retrieval process in detail, including how the system combines semantic and keyword search results."
        self.assertFalse(is_simple_query(question))

    def test_invalid_input_does_not_use_fast_path(self):
        for question in (None, 123, [], "", "   \n  "):
            with self.subTest(question=question):
                self.assertFalse(is_simple_query(question))


if __name__ == "__main__":
    unittest.main()
