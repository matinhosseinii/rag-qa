# MVP evaluation results

These are the saved results for `secure-rag-eval-v1` on the synthetic `mock-kb-persian-v1` fixture on 4 December 2026.

| Retrieval mode | Coverage | Completed | Recall@5 | MRR@5 |
| --- | --- | ---: | ---: | ---: |
| Sparse | Full retrieval set | 30/30 | 79.2% | 0.792 |
| Dense | Five selected cases | 5/5 | 100% | 0.90 |
| Hybrid | Same five selected cases | 5/5 | 100% | 0.90 |

Sparse Recall@5 by language was **100% Persian** (12 scored of 18 completed), **100% mixed-language** (6 of 6), and **16.7% English** (6 of 6). Recall and MRR exclude cases without accessible gold sources, so the overall sparse denominator is 24. Sparse request latency was 62 ms median and 105 ms p95. The ten dense and hybrid requests together took 5.97 s median and 7.18 s p95 per request.

**Small-sample MVP evaluation — not statistically representative.** Dense and hybrid used FA-001, FA-003, FA-008, EN-04, and MX-03. Both sets completed with zero dependency failures. These exploratory scores apply to the selected cases alone. Full-set dense and hybrid performance remains unmeasured.

## QA and security

- **QA quality remains inconclusive.** The five-case run stopped after FA-001 returned HTTP 503, recorded as `unknown_dependency_failure`. Four cases were skipped, zero answers completed, and zero were reviewed. The operator reported OpenRouter rate limiting during evaluation. The QA artifact alone cannot identify the cause of the 503. It contains no grounding, citation correctness, or abstention score.
- **Security and regression tests passed according to operator verification.** That status comes from the operator, separately from the saved retrieval and QA reports. The evaluation infrastructure includes eight isolated security scenarios and a human-review worksheet for successful QA responses.

Local run IDs under `benchmarks/results/` are `secure-rag-zptm7sdk` (sparse), `secure-rag-eby0yojg` (dense and hybrid), and `secure-rag-jphpkz8e` (QA). Each has a `report.json` and `summary.md`. These artifacts are local and ignored by Git. See the [evaluation guide](evaluation.md) for commands, metric definitions, and the review rubric.
