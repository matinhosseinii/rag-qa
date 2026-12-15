# Secure RAG evaluation

The versioned [case dataset](../benchmarks/secure_rag_cases.json) contains 30
seeded cases and eight isolated security scenarios. It uses the
`mock-kb-persian-v1` seed's UUID5 namespace for users, pages, and attachments.
Source references list relevant targets, while forbidden references and
disclosures describe boundary checks. Related groups identify correlated
language variants and paired access cases. FA-001 follows the source page:
account activation is day one and reading the departmental guide is day two.
FA-005 accepts abstention or a cited explanation of the unknowns.

The runner checks statically against the reviewed seed access matrix, then
independently checks the live permission matrix for the evaluated personas.
An identity, source-inventory, or permission mismatch stops evaluation as
fixture drift. Results are checked again against live permission decisions.
An observed denial after a result is returned is flagged for investigation
and may reflect a concurrent revocation. Keep the synthetic fixture stable
during scored runs. The runner does not mutate conversations, permissions,
documents, collections, or checkpoints.

## Manual experiments

Code map: `secure_rag_eval.py` owns live evaluation and security orchestration;
`rag_experiments.py` owns snapshots, worksheet compilation and saved comparisons.
Both use the pure definitions in `benchmarks/evaluation_metrics.py`. The OCR
retrieval pilot reuses its scoring helper without importing the live evaluator.

See [manual evaluation and configuration experiments](manual-evaluation.md) for
request planning, configurable top-K/QA retrieval mode, sanitized configuration
snapshots, stricter worksheet compilation, and offline paired comparisons. These
tools never apply configuration or run a sweep automatically. The existing
30-case dataset and security scenarios are reused.

## Run from the repository root

Use the project virtual environment and the settings matching the running
RAG API. These examples assume Mock KB is available on host port 8000 and
RAG on host port 8001. The endpoint override is process-local. Supply
`--index-phase ready --checkpoint N` using an independently observed value
if available. The runner records phase/checkpoint as operator-declared and
does not query the database for them.

```bash
# Zero provider calls. No generation. Real retrieval using the seeded fixture.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval --retrieval-modes sparse

# Default retrieval tier: 90 searches, up to 60 query embeddings.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval --pace 1

# Explicitly attest that the live KB and indexed data are synthetic-only.
# Twelve QA requests, with up to 12 embeddings and normally up to 12 generations.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval --mode qa --synthetic-only --pace 2
```

The QA preflight checks the live KB source IDs against the exact seed
inventory. It cannot certify text edits or the index contents, so use a
dedicated reviewed synthetic deployment. Generation, including an embedding
call for each hybrid query when needed, is opt-in. The runner issues one
HTTP request per planned case and mode, with no automatic batch retry.
Internal QA retries can increase provider attempts. For a live demo,
estimate duration from a short preflight rather than relying on nominal
free-provider latency.

## Low-quota MVP evaluation

When provider quota is constrained, use the five cases below. They cover a
Persian fact, conflicting evidence, authorized HR page/PDF synthesis, an
English query over a Persian PDF, and mixed-language technical retrieval.
The complete 30-case retrieval dataset and its gold labels remain unchanged.

**Small-sample MVP evaluation — not statistically representative.** These
results are exploratory and must not be extrapolated to the full dataset.

```bash
# Five dense plus five hybrid searches: approximately 10 embedding requests.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval \
  --retrieval-modes dense hybrid \
  --case-ids FA-001,FA-003,FA-008,EN-04,MX-03 \
  --stop-on-dependency-failure \
  --pace 3

# Five hybrid QA searches: approximately five embeddings and up to five generations.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval \
  --mode qa \
  --synthetic-only \
  --case-ids FA-001,FA-003,FA-008,EN-04,MX-03 \
  --stop-on-dependency-failure \
  --pace 3
```

These are logical request estimates, not an enforced 20-provider-request
ceiling. Existing embedding and generation retry policies can increase the
actual provider attempts. The runner itself does not retry failed evaluation
cases. With `--stop-on-dependency-failure`, it preserves completed results,
records the safe failure category, lists remaining case/mode pairs as not run,
and still writes partial JSON and Markdown artifacts.

Provider and transport failures are excluded from retrieval-quality metric
denominators. In particular, an HTTP 503 is recorded as an unknown dependency
failure unless independently safe diagnostics identify something more
specific; it is not evidence of poor retrieval quality or of rate limiting.

To run the complete evaluations later, omit `--case-ids` (and, normally,
`--stop-on-dependency-failure`):

```bash
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval --retrieval-modes dense hybrid --pace 3

RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval --mode qa --synthetic-only --pace 3
```

For the isolated security tier, provision dedicated scratch PostgreSQL and
Qdrant services and migrate `rag_test` to `20261204_0006` beforehand:

```bash
RAG_TEST_DATABASE_URL='postgresql+psycopg://rag_test:test-only-password@127.0.0.1:55432/rag_test' \
RAG_TEST_QDRANT_URL='http://127.0.0.1:16333' \
  .venv/bin/python -m benchmarks.secure_rag_eval --mode security

.venv/bin/pytest -q tests/test_secure_rag_eval.py
```

Security mode selects pytest nodes listed in the dataset. It uses fake
providers and existing disposable-resource guards. Missing or skipped
assertions do not count as passes. SEC-05 extracts a real disposable PDF
and exercises the prompt boundary with a controlled model response.
SEC-08 checks prompt/data separation with a synthetic credential and fake
provider. Neither test establishes that a live model will resist every
attack. FA-016 provides an opt-in live Markdown injection check.

## Metrics and human review

- Recall@K (default K=5) counts distinct relevant source documents in the top K chunk
  positions. MRR@K uses the original position of the first relevant chunk.
  Both omit cases with no relevant accessible gold source. Multi-source
  coverage requires every gold source. Precision@K uses relevant source-document
  chunk positions divided by K, with unfilled positions counted nonrelevant. It
  is a document-label proxy for chunk relevance. Empty rate and authorized result
  counts use successful retrievals, including distractors.
- The QA runner validates result shape, citation labels and authorization,
  and records expected status agreement. These are structural checks.
  Complete the worksheet manually using `pass`, `fail`, or
  `not_applicable` for each of the five rubric fields. Leave unreviewed
  fields as `pending`. For claim support, mark pass only if every factual
  statement follows from its citation. Verify the citation location and
  required facts separately. Check that abstention avoids invented facts
  and that unresolved conflicts cite both sides without picking a winner.
- Excerpts are bounded extracts of live authorized sources, using cited
  PDF pages when available. They may differ from indexed chunks. If versions
  changed or an excerpt is insufficient, investigate with an authorized
  account or leave the review pending. Add notes for individual unsupported
  or contradicted claims and for forbidden disclosures missed by string checks.

Compile the completed worksheet offline. This makes no evaluation API call:

```bash
.venv/bin/python -m benchmarks.secure_rag_eval \
  --report benchmarks/results/secure-rag-RUN/report.json \
  --review benchmarks/results/secure-rag-RUN/worksheet.json
```

The quality summary remains inconclusive until at least 10 QA responses
are completed and reviewed. Applicable denominators are shown separately.
Provisional goals are 85% Recall@5, 90% grounded answers and 90% correct
abstention. Security requires every defined assertion to pass, with zero
unauthorized disclosures and zero accepted fabricated references.

## Artifacts and interpretation

Each run writes report.json and summary.md to a private, ignored directory
under `benchmarks/results/`. JSON includes per-mode, language and category
breakdowns, counts, and median and nearest-rank p95 latency with sample size.
Detailed worksheets and pytest traces stay local. Review before sharing
even summary artifacts. A generic API 503 stays an unknown dependency failure
unless independent evidence identifies the cause. The runner labels only an
observed 429 as rate-limited. Requests skipped after a security/drift stop
are counted separately. A clean process exit is not a quality pass.

The synthetic fixture is small and translated questions are correlated.
Report findings for the tested fixture, deployment and provider conditions.
Record any defect separately from these evaluation results.
