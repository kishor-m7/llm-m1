# M2 — Chat With Your Document: Evaluation Report

## 1. Objective
Build a document-question-answering RAG system over `data/documents/Module_VI_Deep learning Models.pdf`. The system parses pages, chunks content, embeds chunks via `sentence-transformers/all-MiniLM-L6-v2`, stores vectors in ChromaDB (`vector_db/chroma.sqlite3`, collection `deep_learning_models`), retrieves evidence using vector and BM25 search with Reciprocal Rank Fusion (RRF), reranks candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and generates grounded answers with source-page metadata.

## 2. Dataset composition

| Category | Questions | Evaluation status |
|---|---:|---|
| Text | 12 | Evaluated by retrieval Hit@5 |
| Tables | 6 | Evaluated by retrieval Hit@5 |
| Scan/OCR | 6 | Pending OCR implementation and validation |
| Unanswerable | 6 | Run with `uv run python eval.py --check-unanswerable` |
| **Total** | **30** | |

**Important:** The six scan-category questions are content cases reserved for OCR validation. They are not counted as OCR successes. The source PDF pages inspected so far contain extractable text; OCR capability must be implemented and tested against rendered page images before these cases can be marked complete.

## 3. Evaluation method
- **Baseline:** vector-only retrieval, top 5.
- **Improved:** hybrid BM25 + vector retrieval, RRF fusion over up to 20 candidates, followed by cross-encoder reranking to top 5.
- **Metric:** Hit@5 — a question is counted as a hit when at least one of its expected source pages appears in the top-five results.
- **Unanswerable:** optionally call the configured answer generator and check whether it returns `insufficient_context`.

Run:
```powershell
uv run python eval.py
uv run python eval.py --check-unanswerable
```

The script writes measured output to `eval_results.json`. Do not fill the metrics below manually from assumptions; copy the actual values printed by the run.

## 4. Measured results

| Metric | Baseline vector-only | Improved hybrid + reranker |
|---|---:|---:|
| Questions evaluated | To be measured | To be measured |
| Hit@5 | To be measured | To be measured |
| Hits | To be measured | To be measured |
| Average latency (seconds) | To be measured | To be measured |

Unanswerable abstention: **To be measured** using `--check-unanswerable`.

## 5. Failure analysis
Complete these three entries after reviewing `eval_results.json` and the retrieved chunks. Use real question IDs and actual observed behavior.

1. **Failure 1 — Question ID:** To be filled.  
   **Observed:** To be filled.  
   **Likely cause:** To be filled (for example, table row fragmentation, query wording mismatch, or page metadata mismatch).  
   **Fix:** To be filled.

2. **Failure 2 — Question ID:** To be filled.  
   **Observed:** To be filled.  
   **Likely cause:** To be filled.  
   **Fix:** To be filled.

3. **Failure 3 — Question ID:** To be filled.  
   **Observed:** To be filled.  
   **Likely cause:** To be filled.  
   **Fix:** To be filled.

## 6. Token cost and latency
Retrieval-only evaluation does not call an LLM for text/table questions, so LLM token cost for those measurements is zero. The optional unanswerable check calls the configured provider; record actual provider/model, token usage, and latency from the returned response if available. Do not invent token-cost figures.

## 7. Current limitations and next improvements
- OCR is not yet validated; the six scan cases remain pending.
- Unanswerable evaluation requires `--check-unanswerable` and a functioning configured provider.
- Retrieval Hit@5 measures evidence retrieval, not the factual correctness or completeness of generated prose.
- Add calibrated abstention thresholds only after measuring reranker-score distributions on answerable and unanswerable examples.
- Improve citation precision by deriving citations from the final selected evidence chunks rather than listing every retrieved source.

## 8. Conclusion
This report separates measured retrieval performance from pending OCR and answer-generation validation. Final scores and failure analyses must be populated from actual evaluation output.
