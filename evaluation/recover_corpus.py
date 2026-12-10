"""Safely recover the hosted app's reconstructed document text for local evaluation.

The hosted API exports text reconstructed from indexed chunks, not original source
files. This is useful for rebuilding a local evaluation corpus, but it is not a
byte-for-byte backup of the original documents.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import stat
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_FILE_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIXES = {".txt", ".md", ".markdown"}


class RecoveryError(RuntimeError):
    """Raised when hosted corpus recovery cannot safely complete."""


def _credentials() -> tuple[str, str]:
    username = os.getenv("APP_USERNAME", "").strip()
    password = os.getenv("APP_PASSWORD", "")
    if not username or not password:
        raise RecoveryError(
            "Set APP_USERNAME and APP_PASSWORD in this PowerShell session "
            "using the actual Railway values before running recovery."
        )
    if username.upper().startswith("YOUR_") or password.upper().startswith("YOUR_"):
        raise RecoveryError(
            "Placeholder credentials detected. Replace them with the actual "
            "Railway values; do not paste credentials into chat."
        )
    return username, password


def _get(base_url: str, route: str, username: str, password: str) -> tuple[bytes, dict[str, str]]:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{route}",
        headers={"Authorization": f"Basic {token}", "Accept": "*/*"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(), {key.lower(): value for key, value in response.headers.items()}
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RecoveryError(
                "Railway returned HTTP 401. APP_USERNAME/APP_PASSWORD do not "
                "match the values configured on the Railway service."
            ) from None
        if exc.code == 503:
            raise RecoveryError(
                "Railway returned HTTP 503. Check that both authentication "
                "variables are configured and the service has finished deploying."
            ) from None
        raise RecoveryError(f"Hosted API returned HTTP {exc.code} for {route}.") from None
    except urllib.error.URLError as exc:
        raise RecoveryError(f"Could not reach the hosted API: {exc.reason}") from None


def safe_archive_filename(name: str) -> str:
    """Accept only simple text filenames; reject traversal and nested paths."""
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        not name
        or name in {".", ".."}
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or len(posix.parts) != 1
        or "/" in name
        or "\\" in name
        or posix.name != name
    ):
        raise RecoveryError(f"Unsafe archive member path rejected: {name!r}")
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise RecoveryError(f"Unsupported recovered file type: {name!r}")
    return name


def extract_recovered_archive(
    archive_bytes: bytes, output_dir: Path, overwrite: bool = False
) -> list[dict[str, Any]]:
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise RecoveryError("Archive exceeds the 100 MB safety limit.")
    try:
        bundle = zipfile.ZipFile(BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise RecoveryError("Hosted document archive is not a valid ZIP file.") from exc

    with bundle:
        entries: list[tuple[zipfile.ZipInfo, str]] = []
        seen: set[str] = set()
        total_size = 0
        for info in bundle.infolist():
            if info.is_dir():
                continue
            filename = safe_archive_filename(info.filename)
            if info.file_size > MAX_FILE_BYTES:
                raise RecoveryError(f"Recovered file exceeds 25 MB: {filename}")
            total_size += info.file_size
            if total_size > MAX_ARCHIVE_BYTES:
                raise RecoveryError("Uncompressed archive exceeds the 100 MB safety limit.")
            if filename.casefold() in seen:
                raise RecoveryError(f"Duplicate archive filename rejected: {filename}")
            seen.add(filename.casefold())
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise RecoveryError(f"Symbolic link rejected in archive: {filename}")
            entries.append((info, filename))

        if not entries:
            raise RecoveryError("The hosted archive contains no recoverable text files.")

        # Enforce compressed/uncompressed size limits before testzip() reads
        # and decompresses every member for its integrity check.
        corrupt_member = bundle.testzip()
        if corrupt_member:
            raise RecoveryError(f"Archive integrity check failed for {corrupt_member!r}.")

        output_dir.mkdir(parents=True, exist_ok=True)
        collisions = [name for _, name in entries if (output_dir / name).exists()]
        if collisions and not overwrite:
            raise RecoveryError(
                "Output files already exist; nothing was written. Choose another "
                "output directory or pass --overwrite: " + ", ".join(collisions)
            )

        written = []
        for info, filename in entries:
            content = bundle.read(info)
            if not content.strip():
                raise RecoveryError(f"Recovered document is empty: {filename}")
            destination = output_dir / filename
            destination.write_bytes(content)
            written.append({"name": filename, "size_bytes": len(content)})
        return written


def recover(base_url: str, output_dir: Path, overwrite: bool = False) -> dict[str, Any]:
    username, password = _credentials()
    diagnostics_bytes, _ = _get(base_url, "/api/documents/diagnostics", username, password)
    try:
        diagnostics = json.loads(diagnostics_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryError("Hosted diagnostics response was not valid JSON.") from exc

    if not diagnostics.get("snapshot_exists"):
        raise RecoveryError("The hosted BM25 snapshot is missing; no corpus was exported.")
    expected = diagnostics.get("documents_with_recoverable_text", 0)
    if not isinstance(expected, int) or expected < 1:
        raise RecoveryError("The hosted snapshot reports no recoverable document text.")

    archive_bytes, headers = _get(
        base_url, "/api/documents/archive/download-all", username, password
    )
    if "application/zip" not in headers.get("content-type", ""):
        raise RecoveryError("Hosted archive endpoint did not return a ZIP file.")
    files = extract_recovered_archive(archive_bytes, output_dir, overwrite)
    if len(files) != expected:
        raise RecoveryError(
            f"Expected {expected} recoverable documents but archive contained "
            f"{len(files)} files. Files were saved for inspection; do not ingest yet."
        )

    manifest = {
        "source": base_url.rstrip("/"),
        "recovered_at": datetime.now(timezone.utc).isoformat(),
        "recovery_type": "text reconstructed from indexed chunks; not original source files",
        "hosted_diagnostics": {
            "loaded_chunks": diagnostics.get("loaded_chunks"),
            "document_count": diagnostics.get("document_count"),
            "documents_with_recoverable_text": expected,
        },
        "files": files,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "recovery_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download reconstructed text from the authenticated hosted RAG document library."
    )
    parser.add_argument(
        "--base-url",
        default="https://rag-api-live-production.up.railway.app",
        help="Hosted RAG API base URL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/recovered"),
        help="Destination directory (default: docs/recovered).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing recovered files with the same names.",
    )
    args = parser.parse_args()
    try:
        manifest = recover(args.base_url, args.output_dir, args.overwrite)
    except RecoveryError as exc:
        parser.error(str(exc))
    print(
        f"Recovered {len(manifest['files'])} document(s) into {args.output_dir}. "
        "These are reconstructed indexed text, not original source files."
    )
    for item in manifest["files"]:
        print(f"  {item['name']} — {item['size_bytes']} bytes")
    print("Review the files before using them to build a local evaluation index.")


if __name__ == "__main__":
    main()
