# MVP Evaluation Results

These results summarize the evaluation of `secure-rag-eval-v1` against the synthetic `mock-kb-persian-v1` fixture on **9 December 2026**, using the Ollama-based configuration recorded below. They do not certify later code, model or runtime changes.

## Retrieval Evaluation

All 30 retrieval test cases were evaluated using Sparse, Dense, and Hybrid retrieval, resulting in 90 completed requests with zero dependency failures.

| Retrieval Mode | Completed | Recall@5 | MRR@5 | Precision@5 |
| --- | ---: | ---: | ---: | ---: |
| Sparse | 30/30 | 79.17% | 0.792 | 22.67% |
| Dense | 30/30 | 87.50% | 0.833 | 28.67% |
| Hybrid | 30/30 | **91.67%** | **0.917** | **28.67%** |

Overall request latency across all 90 requests was **1.211 s median** and **1.597 s p95**.

Recall@5 and MRR@5 were calculated over 24 test cases with accessible gold sources. Precision@5 was calculated over all 30 retrieval cases.

Precision@5 measures matches against the dataset's labeled gold sources. Because these labels do not necessarily cover every semantically relevant chunk, and six cases have no accessible gold source, this metric should not be interpreted as a complete measure of contextual relevance.

Hybrid retrieval achieved the highest Recall@5 and MRR@5 in this evaluation. However, these results are based on a small synthetic corpus with correlated translations and do not establish superiority on real organizational documents.

## Retrieval Error Analysis

Hybrid retrieval successfully retrieved the expected gold sources for 22 of the 24 scored cases.

Two cases recorded Recall@5 = 0:

- **EN-04:** English question involving PDF content and authorization.
- **EN-06:** English partial-answer question.

Both cases also recorded Recall@5 = 0 under Dense retrieval.

The underlying causes have not yet been established. Further investigation should examine retrieved candidates, ranking, indexed content, authorization filtering, and dataset gold-source definitions.

Sparse retrieval returned empty results for 5 of the 30 cases (16.67%), while Dense and Hybrid returned no empty result sets.

These observations identify potential retrieval limitations but do not establish their root causes.

## QA and Security

### QA Evaluation

**QA quality remains inconclusive.**

The previous QA evaluation, performed on 4 December 2026, stopped after an HTTP 503 response. No answers were completed or reviewed.

No complete human-reviewed QA evaluation was recorded for the 9 December configuration.

The 5 December migration checks reported structurally valid live QA that combined
onboarding activities incorrectly, a Persian probe that repeated its question,
and an English probe that returned `HTTP_429` but selected `partial`. These were
diagnostic observations, not a completed quality evaluation.

Consequently, no verified quantitative results are currently available for:

- Answer correctness and groundedness.
- Citation support and accuracy.
- Abstention correctness.
- Conflict handling.

Citation ID validation alone does not establish whether a cited source supports the generated claim.

### Security Evaluation

Security and regression tests were previously reported as passing based on operator verification.

The 5 December migration report recorded 435 passed / 2 skipped with disposable
PostgreSQL 17 and Qdrant 1.12.6, plus two separately passing real-model tests.
It also reported successful readiness, isolated backup restores, and blocked
external TCP access from the inference network. These are historical operator
reports, not results revalidated against the current checkout.

The evaluation infrastructure includes eight isolated security scenarios covering authorization, permission changes, prompt injection, citation manipulation, and information disclosure.

These results have not been independently re-executed as part of the 9 December retrieval evaluation.

## Evaluation Reproducibility

The retrieval evaluation used the following configuration:

| Parameter | Value |
| --- | --- |
| Evaluation Date | 2026-12-09 |
| Dataset | secure-rag-eval-v1 |
| Seed Version | mock-kb-persian-v1 |
| Run Label | current-config-retrieval |
| Retrieval Modes | Sparse, Dense, Hybrid |
| Top-K | 5 |
| Embedding Provider | Ollama |
| Embedding Model | qwen3-embedding:0.6b |
| Embedding Dimensions | 1024 |
| Generation Provider | Ollama |
| Generation Model | qwen3:4b-instruct-2507-q4_K_M |
| Dense Candidates | 50 |
| Sparse Candidates | 50 |
| Parser Version | commit3-v1 |
| Chunker Version | commit3-v1 |
| Chunk Max Tokens | 512 |
| Completed Requests | 90/90 |
| Dependency Failures | 0 |
| Git Commit | aa65ea5b76629b04feecf9c459757b739122fc3a |
| Index Phase | Unknown in original runner report |
| Synchronization Checkpoint | Not recorded in original runner report |

Before the evaluation, operational checks confirmed that initial ingestion had completed, 25 indexed documents were in the `ready` state, and the synchronization durable checkpoint was 58.

These observations were obtained separately from the evaluation runner and should not be treated as an atomic snapshot of the index at the exact evaluation timestamp.

For stronger reproducibility, future runs should record the Git commit, index phase, synchronization checkpoint, and relevant runtime configuration directly in the evaluation artifacts.

## Limitations

- The dataset is synthetic and relatively small.
- Correlated translations may influence retrieval performance.
- Gold-source labels may not include all semantically relevant chunks.
- Retrieval quality does not establish answer-generation quality.
- No complete current-configuration QA evaluation has been performed.
- Security evaluation results have not been independently revalidated in this run.
- The reported metrics are insufficient to establish statistical superiority across retrieval modes.

## Evaluation Artifacts

The 9 December retrieval evaluation generated local artifacts under `benchmarks/results/`, including `report.json` and `summary.md`.

These artifacts are ignored by Git and should be preserved separately when reproducibility or auditability is required.

See the [evaluation guide](evaluation.md) for evaluation commands, metric definitions, and the human-review rubric.

The verified retrieval evaluation corresponds to run
`secure-rag-vrooz417`, stored under
`benchmarks/results/secure-rag-vrooz417/`.

The reported retrieval metrics were independently checked against
this run's `report.json`. Runtime configuration and synchronization
checkpoint observations were collected separately and are not
attested by the evaluation artifact.
## OCR Retrieval Evaluation

Run **`run-stn9kf29`** completed successfully with `status: complete`. This section records the saved [report.json](../benchmarks/results/ocr_retrieval/run-stn9kf29/report.json), [summary.md](../benchmarks/results/ocr_retrieval/run-stn9kf29/summary.md), and [fresh_ocr.json](../benchmarks/results/ocr_retrieval/run-stn9kf29/fresh_ocr.json). Metrics below are copied from the report's aggregate fields, without recalculating scores or rerunning the evaluation. All 20 fresh OCR records report `status: ok` and selected extraction source `ocr`.

### Experiment and configuration

The experiment compares supplied corrected reference text (**Ground Truth**) with **freshly generated Bina OCR** for the same 20 Persian documents and 50 approved retrieval queries. Fresh OCR uses the production `PyMuPDFParser` and CPU ONNX `BinaOCRProvider`, including production eligibility, quality checks, resource limits and extraction provenance. Historical Bina predictions are not benchmark inputs. Reference transcriptions and relevance judgments retain their documented pilot review scope; this run does not independently verify them.

| Parameter | Recorded value |
| --- | --- |
| Run identifier | `run-stn9kf29` |
| Dataset version | `pilot-approved-frozen-2` |
| Dataset SHA-256 | `0c68fe4955497ebbb53fab4580022932d8861b420053793ee3cfdc95a6d5ea55` |
| Hash scope | `source-images-reference-golden-v2` |
| Documents / approved queries | 20 / 50 |
| Retrieval modes | Dense, Sparse, Hybrid |
| Evaluation unit / cutoff | Document / 5 distinct documents |
| Embedding provider | Ollama |
| Embedding model / response model | `qwen3-embedding:0.6b` / `qwen3-embedding:0.6b` |
| Embedding dimensions / encoding | 1024 / `float32-l2` |
| Embedding token limit / conservative character limit | 4096 / 16000 |
| Document / query embedding prefixes | Empty / empty |
| Embedding fingerprint | `28d17577a26e9cf238fbfa51807c7931a8bab88b69c73d12860ae7ff35291e83` |
| Chunk maximum / overlap / maximum chunks | 512 tokens / 64 tokens / 20000 |
| Text normalization | `rag.parsing.unicode.normalize_extracted_text` |
| Dense distance | Cosine |
| Sparse analyzer / modifier | `fa_bm25_v1` / IDF |
| Hybrid ranking | Production reciprocal rank fusion; constant 60 |
| Configured Dense / Sparse candidates | 50 / 50 |
| Candidate-pool policy | `exhaustive_pilot_shared_limit_v1` |
| Effective per-branch pool size, both conditions | 50 |
| Indexed chunks, Ground Truth / Bina OCR | 23 / 23 |
| Index backend | Persistent local Qdrant; separate benchmark collections |
| Image-to-PDF conversion | Unchanged pixels; lossless GIF/WebP-to-PNG conversion; 300 DPI page geometry |
| Bina model directory / CPU threads | `/opt/models/bina` / 1 |
| OCR languages / pixel cap | `fas`, `eng` / 4000000 |
| OCR timeout / address-space limit | 60 seconds / 2147483648 bytes |
| PDF timeout / address-space limit | 90 seconds / 1073741824 bytes |

Both conditions use the same queries, labels, embedding identity, normalization, chunking and retrieval controls. Ground Truth and OCR have independent indexes and IDF corpora. The hash covers source images, manifest, reference records and frozen queries, excluding historical OCR outputs under the recorded scope.

### Document-level retrieval results

Each aggregate below has `count: 50`. Values are the report's ratios, retaining their recorded decimal precision.

| Condition | Mode | Recall@5 | MRR@5 | Precision@5 |
| --- | --- | ---: | ---: | ---: |
| Ground Truth | Dense | 1.0 | 0.9346666666666666 | 0.2 |
| Ground Truth | Sparse | 1.0 | 1.0 | 0.2 |
| Ground Truth | Hybrid | 1.0 | 0.9766666666666667 | 0.2 |
| Fresh Bina OCR | Dense | 0.98 | 0.9466666666666668 | 0.196 |
| Fresh Bina OCR | Sparse | 0.98 | 0.9666666666666667 | 0.196 |
| Fresh Bina OCR | Hybrid | 0.98 | 0.97 | 0.196 |

The report records these paired differences, defined as **OCR minus Ground Truth**:

| Mode | Recall@5 delta | MRR@5 delta | Precision@5 delta |
| --- | ---: | ---: | ---: |
| Dense | -0.020000000000000018 | 0.012000000000000122 | -0.0040000000000000036 |
| Sparse | -0.020000000000000018 | -0.033333333333333326 | -0.0040000000000000036 |
| Hybrid | -0.020000000000000018 | -0.00666666666666671 | -0.0040000000000000036 |

First-relevant-rank comparisons are also copied from the report. A miss within the five-document cutoff is treated as rank six for this comparison.

| Mode | OCR improves | OCR worsens | OCR preserves |
| --- | ---: | ---: | ---: |
| Dense | 2 | 1 | 47 |
| Sparse | 0 | 2 | 48 |
| Hybrid | 2 | 1 | 47 |

The positive Dense MRR delta coexists with a lower Recall@5: aggregate rank improvements on some queries do not remove the observed miss. Detailed per-query results and breakdowns by source document, document category and query type remain in the saved report.

### Candidate-pool interpretation

The benchmark requests a shared per-branch limit covering all chunks in either condition, with the configured Dense/Sparse limits as lower bounds. In this run the limit was 50 and each condition contained 23 chunks. Thus candidate coverage was exhaustive for the pilot. The numeric limit was equal to the configured limits, rather than increased beyond them; the important distinction from typical production retrieval is the generous pool relative to this tiny corpus. In larger production corpora a fixed candidate limit generally covers only a fraction of indexed chunks.

Production chunk scoring, ordering, point deduplication and Hybrid fusion are preserved. Documents are ranked by their first occurrence in the chunk ranking, then truncated to five distinct documents. No missing documents are inserted. The report's `queries_with_fewer_than_five_unique_results` list is empty. Pool exhaustion describes available candidates, not exhaustive relevance judgments.

Recall@5 measures retrieval of labeled relevant documents; MRR@5 measures the first labeled relevant document's reciprocal rank within the cutoff. Precision@5 counts labeled relevant documents among the five results with a fixed denominator of five. These are document-level metrics, not chunk-level relevance judgments. Unlabeled documents and chunks are unjudged, rather than definitively irrelevant.

### Observed identifier retrieval failure

Query **`ocrret_008`**, “نامه شماره ۵۳/۸۳۰۵۷ مربوط به چه موضوعی است؟”, labels **`image_046`** as relevant. The expected identifier is **`۵۳/۸۳۰۵۷`**, while that document's fresh OCR output contains **`۵۲/۸۲۰۵۲`** (`ثاره ..۵۲/۸۲۰۵۲`).

| Mode | Ground Truth first relevant rank | Fresh OCR first relevant rank |
| --- | ---: | --- |
| Dense | 5 | Not in Top-5 |
| Sparse | 1 | Not in Top-5 |
| Hybrid | 1 | Not in Top-5 |

The OCR condition records Recall@5, MRR@5 and Precision@5 of `0.0` for this query in every mode. The relevant document was not retrieved in the final Top-5 under Dense, Sparse or Hybrid OCR retrieval. This is a **likely OCR-induced identifier retrieval failure**, consistent with the observed digit substitution. It is not a conclusively proven causal diagnosis: the comparison changes the whole OCR transcription, and no controlled intervention isolating that identifier was performed.

### Limitations and reproducibility

- This is a small 20-document pilot with 50 reviewed queries, not a representative production corpus. No statistical significance or retrieval-mode superiority is claimed.
- Document-level relevance labels are non-exhaustive and retain the documented pilot review scope. Precision against these labels is not a complete judgment of the relevance of every retrieved document or chunk.
- The exhaustive candidate pool relative to corpus size is more generous than typical production candidate coverage. These results do not establish performance under production candidate truncation, authorization filtering, scale or latency constraints.
- Successful document retrieval does not establish factual correctness of extracted identifiers, dates, amounts or other numbers. OCR quality checks and successful processing do not verify transcription accuracy.
- Local Qdrant execution and the small independent corpora differ from deployed retrieval conditions. The evaluation does not establish answer correctness, groundedness or security behavior.
- These results cannot be directly compared with the previous 30-query synthetic retrieval evaluation above: the corpora, questions, relevance labels, scoring cohorts and candidate coverage differ. They are separate experiments, not a before/after quality measurement.
- Dataset and embedding fingerprints support traceability, but exact reproduction also requires the working-tree code, runtime image/dependencies and provisioned model assets. The recorded model name alone does not establish immutable weights or an exact code revision.

See the [benchmark runner](../benchmarks/ocr_retrieval/runner.py) and [reproducibility instructions](../benchmarks/ocr_retrieval/README.md), including the temporary Docker workflow for internal-network Ollama access, required model mounts, resource controls and output isolation. Preserve the entire `benchmarks/results/ocr_retrieval/run-stn9kf29/` directory separately: run artifacts are ignored by Git, so the local artifact links require that directory to remain available. No benchmark execution or metric recalculation was performed while documenting these results.
