"""Tests for the minimal unauthenticated health response."""

import unittest

from status_utils import build_public_status


class PublicStatusTests(unittest.TestCase):
    def test_ready_index_returns_only_health_and_aggregate_counts(self):
        result = build_public_status(True, [object(), object(), object()], 2)
        self.assertEqual(
            result,
            {"ready": True, "chunks": 3, "documents": 2},
        )

    def test_missing_index_reports_zero_counts(self):
        result = build_public_status(False, None, 0)
        self.assertEqual(
            result,
            {"ready": False, "chunks": 0, "documents": 0},
        )

    def test_response_does_not_expose_runtime_configuration(self):
        result = build_public_status(True, [], 0)
        self.assertEqual(set(result), {"ready", "chunks", "documents"})

    def test_negative_document_count_is_clamped(self):
        result = build_public_status(True, [object()], -3)
        self.assertEqual(result["documents"], 0)


if __name__ == "__main__":
    unittest.main()
