"""Defensive helpers for retrieval query inputs."""

import re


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


def is_simple_query(question: str) -> bool:
    """Return True for short, single-intent questions that need no expansion."""
    if not isinstance(question, str):
        return False
    normalized = " ".join(question.lower().split())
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
