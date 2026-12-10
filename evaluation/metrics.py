"""Offline retrieval metrics for judged document/chunk rankings.

Run with:
    python -m evaluation.metrics --input evaluation/sample_run.json --k 5

Input JSON shape:
{
  "qrels": {"question-1": ["doc-a", "doc-b"]},
  "rankings": {"question-1": ["doc-c", "doc-a"]}
}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence


def _validate_ids(values, field: str, query_id: str) -> list[str]:
    """Validate a JSON-style list of non-empty chunk IDs."""
    if not isinstance(values, (list, tuple, set)):
        raise ValueError(f"{field} for question {query_id!r} must be a list of chunk IDs")
    items = list(values)
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{field} for question {query_id!r} contains an invalid chunk ID")
    return items


def evaluate_retrieval(
    qrels: Mapping[str, Sequence[str]],
    rankings: Mapping[str, Sequence[str]],
    k: int = 5,
) -> dict:
    """Calculate macro Recall@k, MRR, and HitRate@k over judged questions."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(qrels, Mapping) or not qrels:
        raise ValueError("qrels must contain at least one judged question")
    if not isinstance(rankings, Mapping):
        raise ValueError("rankings must be an object mapping question IDs to ranked chunk IDs")

    per_query = {}
    recalls = []
    reciprocal_ranks = []
    hits_at_k = []

    for query_id, relevant_items in qrels.items():
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("qrels contains an invalid question ID")
        relevant_list = _validate_ids(relevant_items, "qrels", query_id)
        relevant = set(relevant_list)
        if not relevant:
            raise ValueError(f"Question {query_id!r} has no relevant documents")

        ranked_list = _validate_ids(rankings.get(query_id, []), "rankings", query_id)
        top_k = ranked_list[:k]
        relevant_found = len(set(top_k) & relevant)
        first_relevant_rank = next(
            (rank for rank, item in enumerate(ranked_list, start=1) if item in relevant),
            None,
        )
        recall = relevant_found / len(relevant)
        reciprocal_rank = 1 / first_relevant_rank if first_relevant_rank else 0.0
        hit = relevant_found > 0

        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        hits_at_k.append(float(hit))
        per_query[query_id] = {
            f"recall@{k}": round(recall, 4),
            "reciprocal_rank": round(reciprocal_rank, 4),
            f"hit@{k}": hit,
            "first_relevant_rank": first_relevant_rank,
        }

    count = len(per_query)
    return {
        "questions_evaluated": count,
        f"recall@{k}": round(sum(recalls) / count, 4),
        "mrr": round(sum(reciprocal_ranks) / count, 4),
        f"hit_rate@{k}": round(sum(hits_at_k) / count, 4),
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ranked retrieval results offline.")
    parser.add_argument("--input", required=True, help="JSON file containing qrels and rankings")
    parser.add_argument("--k", type=int, default=5, help="Cutoff for Recall@k and HitRate@k")
    args = parser.parse_args()

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "qrels" not in payload or "rankings" not in payload:
            raise ValueError("Input must be a JSON object with 'qrels' and 'rankings' fields")
        results = evaluate_retrieval(payload["qrels"], payload["rankings"], k=args.k)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
