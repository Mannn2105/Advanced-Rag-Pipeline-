# Evaluation Guide

## Goal

Measure whether each retrieval stage improves evidence retrieval and answer quality on a fixed question set. Do not rely on a single anecdotal query or a project-reported percentage.

## Existing evaluation runner

The repository includes `tests.py`, a predefined question suite with expected keywords and grouped scenarios. It runs against the configured local index and model providers, so it is an integration-style evaluation rather than a fully isolated unit-test suite.

Before running it:

1. Install dependencies and configure the required provider keys.
2. Add the same evaluation documents to the local `docs/` directory.
3. Run `python ingest.py` to build the index.
4. Run `python tests.py` and preserve the generated report under the ignored local test-results directory.

The runner's keyword checks are useful regression signals, but they do not fully measure factual correctness, citation quality, or retrieval relevance. Review a sample of outputs manually.

## Reproducible retrieval evaluation

The offline retrieval runner exports the chunks actually ranked by this repository's
retrieval path. It stops after retrieval, fusion, source-diversity filtering, and
the applicable reranking step. It does not measure CRAG, web fallback, answer
generation, self-critique, or end-to-end answer quality.

### 1. Prepare a local corpus and index

The runner requires a local Qdrant index and the matching BM25 snapshot at
`qdrant_db/nodes.pkl`. Add and review the evaluation documents, then build the
local index with `python ingest.py`. If the original files are unavailable,
follow [the hosted corpus recovery guide](RECOVER_HOSTED_CORPUS.md) first.
Recovered text is reconstructed from indexed chunks, not the original source
files, so record that limitation in the experiment notes.

### 2. Prepare questions and export real rankings

Copy `evaluation/questions.template.json` to a separate working file and edit
the questions so they are answerable from the corpus. Every question needs a
unique, non-empty `id` and a non-empty `question`.

Run from the repository root:

```powershell
python -m evaluation.run_retrieval --questions evaluation/questions.template.json
```

The default output is `evaluation/actual_retrieval_run.json`. It contains the
corpus chunk text and IDs, ranked chunk IDs for each question, retrieved chunk
records, the retrieval configuration, and an intentionally empty `qrels`
object. The runner uses the application's simple-query or complex-query
retrieval path, then stops before answer-generation stages.

### 3. Add human relevance judgments

Open `evaluation/actual_retrieval_run.json` and inspect `corpus_chunks` for
each question. In `qrels`, add a list of the chunk IDs that genuinely contain
evidence relevant to that question. Judge against the full exported corpus,
not only the chunks already retrieved; otherwise relevant-but-missed chunks
cannot be counted as misses.

For example, the structure is:

```json
{
  "qrels": {
    "question-id-1": ["actual-chunk-id-a", "actual-chunk-id-b"]
  }
}
```

Keep the generated `rankings` unchanged. Do not invent chunk IDs or relevance
labels, and do not leave a question with an empty relevance list.

### 4. Calculate retrieval metrics

After completing the relevance judgments, run:

```powershell
python -m evaluation.metrics --input evaluation/actual_retrieval_run.json --k 5
```

The evaluator reports macro Recall@5, MRR, HitRate@5, and per-question
results. Use another positive `--k` value if the experiment requires a
different cutoff, and record it with the results.

`evaluation/sample_run.json` is a synthetic fixture used to demonstrate the
metrics code. Its chunk IDs and scores are not measurements of this project;
never report its output as retrieval performance.

## Recommended retrieval ablation

Run the same fixed question set against these configurations:

| Run | Retrieval configuration | Question set / corpus |
|---|---|---|
| A | Vector retrieval only | Keep fixed |
| B | BM25 only | Keep fixed |
| C | Hybrid retrieval + fusion | Keep fixed |
| D | Hybrid + fusion + reranking | Keep fixed |
| E | Full pipeline, including enrichment and compression | Keep fixed |

Change one major factor at a time where practical. Keep the corpus, questions, model versions, top-k values, and hardware consistent. Record any provider/model changes between runs.

## Metrics to record

- **Recall@k:** proportion of questions for which a relevant evidence chunk appears in the top k retrieved chunks.
- **MRR:** average reciprocal rank of the first relevant chunk.
- **Answer correctness:** human-judged correctness against the source documents.
- **Groundedness:** whether material answer claims are supported by retrieved sources.
- **Citation/source quality:** whether cited sources actually support the associated claims.
- **Latency:** end-to-end time, ideally with median and p95 over repeated runs.
- **Cost:** estimated model and external API cost per question.

Define relevance judgments before computing Recall@k or MRR. For answer quality, use a documented rubric and manually review disagreements.

## Results template

Copy this table into a run log and fill it only with measured values:

| Run | Recall@5 | MRR | Correct answers (%) | Grounded answers (%) | Median latency (s) | p95 latency (s) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — Vector only | — | — | — | — | — | — | — |
| B — BM25 only | — | — | — | — | — | — | — |
| C — Hybrid + fusion | — | — | — | — | — | — | — |
| D — + reranking | — | — | — | — | — | — | — |
| E — Full pipeline | — | — | — | — | — | — | — |

Also record the date, commit SHA, corpus version, question-set version, hardware, embedding model, LLM model/provider, and configuration values for every experiment.

## Reporting results responsibly

The 35–49% contextual-retrieval improvement mentioned in the original project notes refers to an external research-reported result. It must not be presented as a measured result of this implementation without a reproducible experiment. Likewise, latency figures should include the hardware, corpus size, model/provider, network conditions, and measurement method.
