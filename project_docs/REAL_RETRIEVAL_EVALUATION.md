# Running a real retrieval evaluation

This workflow measures the actual ranked chunks returned by the application's retrieval stages. It does not generate answers, use web fallback, or invent relevance labels.

## 1. Export actual ranked chunks

Run from the repository root after the corpus has been ingested and its Qdrant directory plus `nodes.pkl` are available:

```bash
python -m evaluation.run_retrieval --questions evaluation/questions.template.json
```

The script loads the local index and BM25 snapshot, then follows the retrieval logic in `server.py`: simple-query detection, hybrid vector/BM25 retrieval, RAG-Fusion, source diversity, and the same conditional reranking behavior. It writes `evaluation/actual_retrieval_run.json`.

For complex questions, query decomposition and HyDE use the configured fast LLM. The runner stops before context compression, CRAG, web fallback, answer generation, and self-critique.

## 2. Review and judge relevance

Open `evaluation/actual_retrieval_run.json`. For each question, inspect the full `corpus_chunks` collection, not just `retrieved_chunks`. This lets you judge relevant chunks that the current retriever failed to return. In the top-level `qrels` object, add the IDs of every corpus chunk that genuinely contains information needed to answer that question. `retrieved_chunks` is the ranked subset returned by the retriever.

Example shape (illustrative IDs only — use IDs from your generated file):

```json
"qrels": {
  "ingestion_artifacts": ["paste-an-actual-relevant-chunk-id"]
}
```

Do not mark a chunk relevant merely because it contains matching keywords. Judge whether it contains useful evidence for answering the question. Review all indexed chunks for each question to avoid incomplete relevance judgments. If the corpus is large, split the judging work into manageable batches while retaining the complete chunk ID set.

## 3. Calculate metrics

After filling qrels, run:

```bash
python -m evaluation.metrics --input evaluation/actual_retrieval_run.json --k 5
```

The existing evaluator reports macro Recall@5, MRR, HitRate@5, and per-question diagnostics. Keep the questions, qrels, corpus, and configuration fixed when comparing retrieval changes.

## Important

- `evaluation/questions.template.json` contains four corpus-oriented questions, not benchmark scores.
- The generated rankings are actual retrieval output from the local index used by the script.
- Relevance labels remain human judgments; the script intentionally leaves `qrels` empty.
- The checked-in `evaluation/sample_run.json` remains a synthetic evaluator fixture and must not be presented as project performance.
- Do not run this against the production Railway volume. Use a local copy of the same corpus/index snapshot.
