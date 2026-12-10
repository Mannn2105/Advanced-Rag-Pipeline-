"""Validation helpers for public API request payloads."""

from __future__ import annotations

MAX_QUESTION_LENGTH = 4000
MAX_CONVERSATION_ID_LENGTH = 128


def validate_query_payload(body: object) -> tuple[str, str | None]:
    """Validate and normalize a query request without invoking the RAG pipeline.

    Conversation IDs are optional; a missing or blank ID lets the server create
    a new conversation. Existing IDs are treated as opaque strings for
    backwards compatibility, but are bounded to prevent oversized history keys.
    """
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")

    question = body.get("question")
    if not isinstance(question, str):
        raise ValueError("Question must be a string.")

    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"Question exceeds the maximum length of {MAX_QUESTION_LENGTH} characters."
        )

    conversation_id = body.get("conversation_id")
    if conversation_id is not None:
        if not isinstance(conversation_id, str):
            raise ValueError("Conversation ID must be a string.")
        conversation_id = conversation_id.strip() or None
        if conversation_id and len(conversation_id) > MAX_CONVERSATION_ID_LENGTH:
            raise ValueError(
                "Conversation ID exceeds the maximum length of "
                f"{MAX_CONVERSATION_ID_LENGTH} characters."
            )

    return question, conversation_id
