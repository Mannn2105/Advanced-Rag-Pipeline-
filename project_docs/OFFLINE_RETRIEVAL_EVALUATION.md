# Offline Retrieval Evaluation

The evaluator in `evaluation/metrics.py` measures ranked retrieval results without loading the RAG pipeline, calling an LLM, or requiring provider API keys.

## Metrics

- **Recall@k:** fraction of judged relevant chunks found in the first *k* results.
- **MRR:** mean reciprocal rank of the first relevant chunk for each question.
- **HitRate@k:** fraction of questions with at least one relevant chunk in the first *k* results.

Metrics are macro-averaged across judged questions. A missing ranking counts as zero. Duplicate retrieved IDs do not inflate recall.

## Input format

Create a JSON file with:
```json
{
  "qrels": {
    "question-1": ["relevant-chunk-id-1", "relevant-chunk-id-2"]
  },
  "rankings": {
    "question-1": ["retrieved-chunk-id-3", "relevant-chunk-id-1"]
  }
}
```

The `qrels` are relevance judgments created by a human reviewer. The `rankings` are ordered chunk IDs emitted by the retrieval stage being evaluated. Use stable chunk IDs and keep the same question set and judgments across experiments.

## Run

```bash
python -m evaluation.metrics --input evaluation/sample_run.json --k 5
python -m unittest tests.test_retrieval_metrics -v
```

The checked-in `sample_run.json` is a synthetic fixture to demonstrate the format and CLI. Its scores are not measurements of this application. Replace its example IDs with real judged questions and actual retrieval output before reporting project performance.

## Fair comparison

Keep the corpus, question set, relevance judgments, chunk-ID scheme, and cutoff fixed when comparing vector-only, BM25-only, hybrid, and reranked retrieval. Record the commit, embedding model, configuration, and date. Recall/MRR evaluate retrieval only; answer correctness, groundedness, source attribution, latency, and cost require separate measurements and must not be inferred from these metrics.
