# Grounded single-turn QA

`POST /api/v1/qa/ask` accepts the same short-lived internal bearer JWT and
bounded JSON input as search. Identity comes only from the verified subject.

```json
{"query":"شرایط استفاده از مرخصی چیست؟","mode":"hybrid","top_k":5}
```

`query` is required and limited to 2,000 characters. The default mode is hybrid
and default top-K is 5, with a maximum of 20. The body is capped at 32 KiB.
Extra fields, including identity, model, and collection overrides, are rejected.

The response contains `status`, `answer`, `generation_source`, and `citations`.
The backend appends citation markers such as `[E1]` to individual statements.
Each citation resolves to an authorized document UUID and existing SHA-256
chunk ID, with title, filename, heading or PDF page provenance when available.
Treat the answer as untrusted plain text. The response is non-streaming and
uses `Cache-Control: no-store`. No conversation or answer is stored in this milestone.

Valid statuses are `answered`, `partial`, `conflicting_evidence`, and
`insufficient_evidence`. A successful retrieval that leaves no selected chunks
produces a localized deterministic abstention (`generation_source: system`)
without a generation request. The model may abstain when the supplied evidence
is irrelevant or incomplete. Partial answers give supported statements and
acknowledge the gap. Conflict answers require distinct citation sets and
instruct the model to cite both sides. Citation validation detects invented and
unresolvable references, but it does not prove that a statement is semantically
supported or that a conflict is real. Evaluate these properties independently.

## Evidence and authorization

The existing retrieval pipeline provides eligible chunks in rank order.
The QA service deduplicates chunks and selects at most five complete chunks,
two per document and 12,000 evidence characters total. Oversized chunks are
skipped. Only request-local labels and selected chunk text accompany the
question in the model's user message.

Before each generation attempt and again before publication, the service
revalidates live Mock KB user status and permissions, PostgreSQL active
generation ownership and source versions, collection phase and revision,
and the authorization checkpoint. Any selected chunk that fails revalidation
causes the entire answer to be withheld, even if it is uncited. Final checks
cannot undo a completed provider transfer, and a revocation after the last
permission check can still race HTTP delivery.

Retrieved Markdown and PDF text and the user question are untrusted. A fixed
system message separates instructions from JSON evidence. The model has no
tools, browsing, file access or independent retrieval. Unexpected tool calls
and malformed output are rejected. Prompt separation, bounds and backend
validation reduce risk without guaranteeing prompt-injection immunity.

## Provider and failures

The default generation route is `baidu/ernie-5.5-flash-preview:free`. It
shares the OpenRouter base URL and key with embedding and has independent
model and timeout settings. The adapter requests strict JSON Schema, disables
provider fallback, requests no data collection, and optionally requires ZDR
with `RAG_GENERATION_REQUIRE_ZDR=true`. These settings do not independently
verify provider retention or processing terms. This route is approved only
for synthetic Mock KB development. The question and selected evidence leave
the service, so wider use requires an organizational data-handling review.

The default 120-second QA deadline reserves the final 15 seconds for
reauthorization. Generation has a separate 90-second request limit and a
15-second connection timeout. Output is bounded to 2,000 tokens and 64 KiB of
provider response bytes. One malformed-output retry and one rate-limit retry
are allowed by default. A valid `Retry-After` delay is honored within the
remaining time and configured wait cap. Authentication, provider policy or
schema-request rejection, transport errors, and timeouts are not retried.

| HTTP | Meaning |
|---|---|
| 200 | Valid answer or abstention |
| 401 | Missing or invalid JWT |
| 403 | Verified user missing or inactive during initial retrieval |
| 422 | Invalid input |
| 502 | Invalid model output after the allowed retry |
| 503 | Dependency failure, deadline, rate limit, or authorization or index change |

Logs use bounded categories and omit credentials, queries, prompts, evidence,
and raw model responses. Async cancellation stops waiting for the provider;
an in-progress synchronous retrieval operation may finish under its own
timeouts and cannot publish an answer for the cancelled request.

## Manual verification

```bash
pytest -q tests/test_qa.py tests/test_retrieval.py

RAG_TEST_DATABASE_URL='postgresql+psycopg://rag_test:test-only-password@127.0.0.1:55432/rag_test' \
RAG_TEST_QDRANT_URL='http://127.0.0.1:16333' \
pytest -q tests/test_hybrid_migration_postgres.py -k live_permissions_and_generation_trimming
```

Use the isolated services and migration revision specified in the
[migration runbook](hybrid-index-migration.md). For an approved synthetic
environment with an already-running QA API and a valid internal assertion:

```bash
curl --fail-with-body http://127.0.0.1:8001/api/v1/qa/ask \
  -H "Authorization: Bearer ${RAG_TEST_ASSERTION}" \
  -H 'Content-Type: application/json' \
  --data '{"query":"روز اول ورود چه کاری باید انجام شود؟","mode":"hybrid","top_k":5}'
```
