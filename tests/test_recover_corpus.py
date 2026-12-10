import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

from evaluation.recover_corpus import (
    RecoveryError,
    extract_recovered_archive,
    safe_archive_filename,
)


class RecoverCorpusTests(unittest.TestCase):
    def test_accepts_simple_markdown_and_text_names(self):
        self.assertEqual(safe_archive_filename("guide-recovered.md"), "guide-recovered.md")
        self.assertEqual(safe_archive_filename("notes.txt"), "notes.txt")

    def test_rejects_traversal_and_nested_paths(self):
        for name in ("../outside.txt", "/tmp/out.txt", "folder/file.txt", "..\\outside.txt"):
            with self.subTest(name=name):
                with self.assertRaises(RecoveryError):
                    safe_archive_filename(name)

    def test_rejects_non_text_extensions(self):
        with self.assertRaises(RecoveryError):
            safe_archive_filename("payload.pkl")

    def test_extracts_valid_archive(self):
        payload = BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("guide.md", "# Guide")
            archive.writestr("notes.txt", "Some notes")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = extract_recovered_archive(payload.getvalue(), output)
            self.assertEqual(len(result), 2)
            self.assertEqual((output / "guide.md").read_text(), "# Guide")

    def test_existing_files_are_not_overwritten_by_default(self):
        payload = BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("guide.md", "new content")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "guide.md").write_text("keep this")
            with self.assertRaisesRegex(RecoveryError, "already exist"):
                extract_recovered_archive(payload.getvalue(), output)
            self.assertEqual((output / "guide.md").read_text(), "keep this")


if __name__ == "__main__":
    unittest.main()
