"""Minimal public health response for platform health checks."""


def build_public_status(ready: bool, nodes_store, document_count: int) -> dict:
    """Expose only readiness and aggregate index counts on the unauthenticated route."""
    chunks = len(nodes_store) if nodes_store is not None else 0
    documents = document_count if nodes_store is not None else 0
    return {
        "ready": bool(ready),
        "chunks": chunks,
        "documents": max(int(documents), 0),
    }
