"""Tests for actionable hosted smoke-test HTTP errors."""

import io
import unittest
from unittest.mock import patch
import urllib.error

from smoke_test import SmokeTestError, SmokeTester


class SmokeTestAuthenticationErrors(unittest.TestCase):
    def test_401_explains_how_to_configure_basic_auth_without_secrets(self):
        error = urllib.error.HTTPError(
            "https://example.invalid/api/documents",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b""),
        )
        with patch.dict("os.environ", {}, clear=True):
            tester = SmokeTester("https://example.invalid")

        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(SmokeTestError) as raised:
                tester.request("/api/documents")

        message = str(raised.exception)
        self.assertIn("HTTP 401 Unauthorized", message)
        self.assertIn("APP_USERNAME", message)
        self.assertIn("APP_PASSWORD", message)
        self.assertIn("same PowerShell window", message)
        self.assertNotIn("secret", message.lower())

    def test_503_explains_railway_auth_configuration(self):
        error = urllib.error.HTTPError(
            "https://example.invalid/api/documents",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(b""),
        )
        with patch.dict("os.environ", {}, clear=True):
            tester = SmokeTester("https://example.invalid")

        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(SmokeTestError) as raised:
                tester.request("/api/documents")

        message = str(raised.exception)
        self.assertIn("HTTP 503 Service Unavailable", message)
        self.assertIn("configured in Railway", message)


if __name__ == "__main__":
    unittest.main()
