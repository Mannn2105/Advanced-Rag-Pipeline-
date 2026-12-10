# Recovering the Hosted Evaluation Corpus

The hosted RAG service can export reconstructed text from its persisted BM25 node
snapshot. This provides a recovery path when the original local `docs/` files are
not present in a GitHub ZIP.

## Important limitation

The export joins the text of indexed chunks. It is **not** a byte-for-byte copy of
the original PDFs, DOCX files, or other source files. Page layout, tables, and
formatting may be incomplete. Keep the recovery manifest with the exported files
and describe this corpus as reconstructed indexed text in any evaluation report.

## Recover the text

Set the same HTTP Basic credentials configured on the Railway service in the
current PowerShell session. Do not commit them or paste them into reports:

```powershell
$env:APP_USERNAME = "your_actual_railway_username"
$env:APP_PASSWORD = "your_actual_railway_password"
python -m evaluation.recover_corpus
```

The default output directory is `docs/recovered/`. The script first checks the
authenticated diagnostics endpoint, then downloads the ZIP archive. It validates
the archive, rejects unsafe paths and unsupported file types, and does not
overwrite existing files unless `--overwrite` is explicitly supplied.

If it reports HTTP 401, the local environment variables do not match the values
configured on Railway. If it reports HTTP 503, check that both Railway variables
are configured and the latest deployment is healthy.

## Build a local index after reviewing the files

Only after inspecting the recovered text and confirming it is suitable for your
evaluation, run:

```powershell
python ingest.py
```

This builds a **new local index** from the reconstructed text. It does not copy
the hosted Qdrant database or reproduce the original chunk boundaries. Then run:

```powershell
python -m evaluation.run_retrieval --questions evaluation/questions.template.json
```

Review `evaluation/actual_retrieval_run.json`, assign human relevance judgments
in `qrels`, and calculate metrics only after those judgments are complete.
