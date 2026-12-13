# OCR retrieval pilot: 20 documents

Selected from the original 53-image OCR evaluation set. Includes original images, original reference records, and Bina 0.4 results from the previously uploaded full run.

Groups: 6 administrative letters, 5 legal/contract-related documents, 4 reports/minutes, 3 forms/tables, 2 technical proxies. No genuine Architecture Decision Record is represented; technical proxies must not be labeled ADRs.

The references are the dataset labels, not independently reverified transcriptions. These 20 images are a pilot sample, not a representative production corpus. Retrieval queries and relevance judgments must be developed and reviewed separately.

## Frozen retrieval labels

`golden_queries.json` is now version `pilot-approved-frozen-2`: all 50 questions are approved and eligible for scoring. The developer manually approved the previous holds `ocrret_010`, `ocrret_011`, and `ocrret_012`. Historical review notes are preserved, with their previous statuses recorded separately. The labels remain non-exhaustive document-level pilot judgments, without additional independent verification claims. Treat this version as frozen; later label changes require a new dataset version.

See [the benchmark instructions](../../ocr_retrieval/README.md) for deterministic input hashing, structural checks, isolation, manual execution, metrics and limitations.

The retrieval benchmark now generates fresh OCR through the production PyMuPDF/Bina path on every run. Archived recognition files are not read. Input hashing retains the frozen version and deterministic framing, with scope `source-images-reference-golden-v2` excluding historical OCR bytes; compare hashes only within the same scope. Fresh OCR and converted PDFs are saved under the run artifacts, never into this dataset.
