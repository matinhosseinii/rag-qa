# MVP Evaluation Results

These results summarize the evaluation of `secure-rag-eval-v1` against the synthetic `mock-kb-persian-v1` fixture on **9 December 2026**, using the current Ollama-based configuration.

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

A complete QA evaluation using the current Ollama configuration has not yet been performed.

Consequently, no verified quantitative results are currently available for:

- Answer correctness and groundedness.
- Citation support and accuracy.
- Abstention correctness.
- Conflict handling.

Citation ID validation alone does not establish whether a cited source supports the generated claim.

### Security Evaluation

Security and regression tests were previously reported as passing based on operator verification.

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