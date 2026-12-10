"""Run the application's real retrieval stages and export ranked chunk IDs.

This deliberately stops before CRAG, web fallback, answer generation, and critique.
It mirrors the retrieval path in server.py so the output can be judged offline.
Run from the repository root:
    python -m evaluation.run_retrieval --questions evaluation/questions.template.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


def serialize_ranked_nodes(nodes: list[Any]) -> tuple[list[str], dict[str, dict]]:
    """Return stable node IDs and readable chunk records for human relevance review."""
    ranked_ids: list[str] = []
    chunks: dict[str, dict] = {}
    for rank, scored_node in enumerate(nodes, start=1):
        node = scored_node.node
        chunk_id = str(node.node_id)
        ranked_ids.append(chunk_id)
        metadata = getattr(node, "metadata", {}) or {}
        chunks[chunk_id] = {
            "rank": rank,
            "file_name": metadata.get("file_name", "unknown"),
            "page_label": metadata.get("page_label", "?"),
            "text": getattr(node, "text", ""),
        }
    return ranked_ids, chunks


def serialize_corpus_nodes(nodes: list[Any]) -> dict[str, dict]:
    """Export every indexed chunk so qrels can be judged beyond retrieved results."""
    chunks: dict[str, dict] = {}
    for node in nodes:
        chunk_id = str(node.node_id)
        metadata = getattr(node, "metadata", {}) or {}
        chunks[chunk_id] = {
            "file_name": metadata.get("file_name", "unknown"),
            "page_label": metadata.get("page_label", "?"),
            "text": getattr(node, "text", ""),
        }
    return chunks


def normalize_questions(payload: Any) -> list[tuple[str, str]]:
    """Validate question records and normalize IDs/text before evaluation."""
    questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(questions, list) or not questions:
        raise ValueError("Questions file must contain a non-empty 'questions' array.")

    seen_ids = set()
    normalized = []
    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("Each question must be an object with 'id' and 'question'.")
        question_id = item.get("id")
        question = item.get("question")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Every question needs a non-empty string id.")
        question_id = question_id.strip()
        if question_id in seen_ids:
            raise ValueError(f"Duplicate question id after trimming whitespace: {question_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {question_id!r} needs non-empty question text.")
        seen_ids.add(question_id)
        normalized.append((question_id, question.strip()))
    return normalized


def retrieve_one(question: str, index, nodes_store, fast_llm) -> list[Any]:
    """Mirror server.py's current retrieval, fusion, diversity, and rerank stages."""
    import config
    from pipeline import (
        build_hybrid_retrievers,
        decompose_query,
        enforce_source_diversity,
        hyde_expand,
        hybrid_retrieve_single,
        rag_fusion,
        rerank,
    )
    from retrieval_utils import is_simple_query, normalize_hyde_query

    simple_query = is_simple_query(question)
    sub_queries = [question] if simple_query else decompose_query(question, fast_llm)
    hyde_query = question
    if not simple_query:
        try:
            hyde_query = normalize_hyde_query(hyde_expand(question, fast_llm), question)
        except Exception:
            hyde_query = question

    vector_retriever, bm25_retriever = build_hybrid_retrievers(index, nodes_store)
    result_lists = []
    if simple_query:
        _, original_results, original_bm25 = hybrid_retrieve_single(
            question, question, index, nodes_store,
            vector_retriever, bm25_retriever,
        )
        result_lists.extend([original_results, original_bm25])
    else:
        result_lists.append(vector_retriever.retrieve(hyde_query))
        for sub_query in sub_queries:
            raw = bm25_retriever.retrieve(sub_query)
            result_lists.append([
                item for item in raw
                if (item.score or 0) > config.BM25_SCORE_THRESHOLD
            ])

    fused = rag_fusion(result_lists)
    diverse = enforce_source_diversity(fused)
    if simple_query:
        return diverse[:config.RERANK_TOP_N]
    return rerank(question, diverse[:12])


def run(questions_path: Path, output_path: Path) -> dict:
    import config
    from pipeline import init_models, load_index

    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    normalized = normalize_questions(payload)

    snapshot_path = Path(config.QDRANT_DIR) / "nodes.pkl"
    if not snapshot_path.is_file():
        raise FileNotFoundError(
            f"BM25 snapshot not found at {snapshot_path}. Run ingestion or restore nodes.pkl first."
        )

    _, fast_llm, _ = init_models()
    index = load_index()
    with snapshot_path.open("rb") as handle:
        nodes_store = pickle.load(handle)

    rankings = {}
    retrieved_chunks = {}
    for question_id, question in normalized:
        ranked_nodes = retrieve_one(question, index, nodes_store, fast_llm)
        ranked_ids, chunk_records = serialize_ranked_nodes(ranked_nodes)
        rankings[question_id] = ranked_ids
        retrieved_chunks[question_id] = {
            chunk_id: chunk_records[chunk_id] for chunk_id in ranked_ids
        }
        print(f"{question_id}: {len(ranked_ids)} ranked chunks")

    result = {
        "description": (
            "Actual ranked chunks produced by this repository's retrieval pipeline. "
            "The qrels object is intentionally empty until a human reviews all corpus "
            "chunk text and marks relevant chunk IDs for each question."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "indexed_chunks": len(nodes_store),
            "documents": sorted({
                (getattr(node, "metadata", {}) or {}).get("file_name", "unknown")
                for node in nodes_store
            }),
            "snapshot_path": str(snapshot_path),
        },
        "corpus_chunks": serialize_corpus_nodes(nodes_store),
        "retrieval_config": {
            "embedding_model": config.EMBED_MODEL,
            "vector_top_k": config.VECTOR_TOP_K,
            "bm25_top_k": config.BM25_TOP_K,
            "bm25_score_threshold": config.BM25_SCORE_THRESHOLD,
            "rerank_top_n": config.RERANK_TOP_N,
            "max_chunks_per_file": config.MAX_CHUNKS_PER_FILE,
        },
        "qrels": {},
        "rankings": rankings,
        "retrieved_chunks": retrieved_chunks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real ranked chunks for retrieval evaluation.")
    parser.add_argument("--questions", type=Path, required=True, help="JSON file with a questions array.")
    parser.add_argument(
        "--output", type=Path, default=Path("evaluation/actual_retrieval_run.json"),
        help="Output JSON path (default: evaluation/actual_retrieval_run.json).",
    )
    args = parser.parse_args()
    result = run(args.questions, args.output)
    print(
        f"\nExported {len(result['rankings'])} questions and "
        f"{sum(len(ids) for ids in result['rankings'].values())} ranked chunk entries "
        f"to {args.output}"
    )
    print("No relevance scores were invented. Review retrieved_chunks and fill qrels manually.")


if __name__ == "__main__":
    main()
