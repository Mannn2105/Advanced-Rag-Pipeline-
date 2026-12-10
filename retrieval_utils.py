"""Defensive helpers for retrieval query inputs."""

import re
from urllib.parse import urlsplit


def normalize_hyde_query(expanded_query: object, original_query: str) -> str:
    """Use the original query when HyDE returns None, a non-string, or blank text."""
    if not isinstance(expanded_query, str) or not expanded_query.strip():
        return original_query
    return expanded_query.strip()


def parse_yes_no_verdict(response: object):
    """Parse a model's strict YES/NO verdict; return None for ambiguous output.

    Only a leading YES or NO token is accepted. Explicit alternatives such as
    "YES or NO" are rejected rather than interpreted as a positive verdict.
    """
    if not isinstance(response, str):
        return None
    match = re.match(
        r"""^\s*[\"'\x60]*\s*(YES|NO)\b(?!\s*(?:OR|/)\s*(?:YES|NO)\b)""",
        response.strip(),
        re.IGNORECASE,
    )
    if not match:
        return None
    return match.group(1).upper() == "YES"


def has_web_fallback_results(web_context: object, document_context: object) -> bool:
    """Return True only when fallback adds content beyond the original documents.

    web_fallback returns the original document context unchanged when Tavily is
    unconfigured, fails, or returns no usable results. Those cases must not be
    labelled as web-enriched or trigger a second generation call.
    """
    if not isinstance(web_context, str) or not web_context.strip():
        return False
    original = document_context.strip() if isinstance(document_context, str) else ""
    return web_context.strip() != original



def should_abstain_after_fallback(
    crag_sufficient: bool, web_context: object, document_context: object
) -> bool:
    """Abstain when CRAG rejects the documents and web fallback adds no evidence."""
    if crag_sufficient:
        return False
    return not has_web_fallback_results(web_context, document_context)


def extract_web_sources(web_context: object) -> list[dict]:
    """Extract safe, de-duplicated source cards from Tavily context markers."""
    if not isinstance(web_context, str) or not web_context.strip():
        return []
    pattern = re.compile(
        r"^\[WEB SOURCE:\s*(https?://[^\]\s]+)\]\s*\n(.*?)(?=\n\s*---\s*\n|\n\s*\[WEB SOURCE:|$)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    sources = []
    seen = set()
    for match in pattern.finditer(web_context):
        url = match.group(1).rstrip(".,;)")
        try:
            parsed = urlsplit(url)
            if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
                continue
        except ValueError:
            continue
        normalized = parsed._replace(fragment="").geturl()
        if normalized in seen:
            continue
        seen.add(normalized)
        excerpt = " ".join(match.group(2).split())
        sources.append({"kind": "web", "file": parsed.hostname, "url": normalized,
                        "excerpt": excerpt[:360] + ("…" if len(excerpt) > 360 else "")})
    return sources


def is_simple_query(question: str) -> bool:
    """Return True for short, single-intent questions that need no expansion."""
    if not isinstance(question, str):
        return False
    normalized = " ".join(question.lower().split())
    if not normalized:
        return False
    words = normalized.split()
    complex_markers = (
        " compare ", " comparison ", " difference ", " versus ", " vs ",
        " pros and cons ", " step by step ", " relationship ",
        " explain how ", " explain why ", " multiple ", " each of ",
        " across ", " both ", " and ", " or ",
    )
    padded = f" {normalized} "
    return len(words) <= 16 and len(question) <= 120 and not any(
        marker in padded for marker in complex_markers
    )
