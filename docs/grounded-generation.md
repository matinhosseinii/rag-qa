# Grounded single-turn QA

`POST /api/v1/qa/ask` accepts the same short-lived internal bearer JWT and
bounded JSON input as search. Identity comes only from the verified subject.

```json
{"query":"شرایط استفاده از مرخصی چیست؟","mode":"hybrid","top_k":5}
```

`query` is required and limited to 2,000 characters. The default mode is hybrid
and default top-K is 5, with a maximum of 20. The body is capped at 32 KiB.
Extra fields, including identity, model, and collection overrides, are rejected.

The response contains `status`, `answer`, `generation_source`, `citations`, and
nullable `ocr_warning`.
The backend appends citation markers such as `[E1]` to individual statements.
Each citation resolves to an authorized document UUID and existing SHA-256
chunk ID, with title, filename, heading or PDF page provenance when available.
Treat the answer as untrusted plain text. The response is non-streaming and
uses `Cache-Control: no-store`. This single-turn endpoint does not persist its
response; conversation endpoints use their existing turn storage.

Each citation carries nullable `extraction_sources` copied from the authorized
retrieval chunk. The backend derives the read-only `ocr_warning` from citations
actually referenced by accepted final statements, not from all retrieval or
context candidates. If any final citation includes `ocr`, the response contains:

> بخشی از این پاسخ بر اساس متن استخراج‌شده با OCR تهیه شده است و ممکن است شامل خطا باشد. برای اطمینان از جزئیات، به‌ویژه تاریخ‌ها، اعداد و مفاد قرارداد، اصل سند را بررسی کنید.

The warning is deterministic backend text, including for English answers; the
LLM neither generates it nor assigns citation provenance. Native-only citations,
uncited OCR candidates, and ordinary abstentions without citations return
`ocr_warning: null`. Mixed native/OCR citations trigger the same warning once.
Unknown legacy or invalid provenance stays `null` and does not by itself trigger
the warning. Consequently, no warning is not a guarantee of OCR-free evidence.
No prompt, ranking, selection threshold or answer status changes are involved.

OCR may misread dates, numbers, punctuation, identifiers, or contract terms.
Review the original document for sensitive facts; the warning does not measure
accuracy or prove semantic support for a generated statement.
Provenance is at chunk granularity: a mixed chunk triggers the warning even if
the particular words supporting a claim may have come from its native portion.

Conversation endpoints persist provenance in the existing citation JSON and
evidence metadata, with no new database columns. Visible history and idempotent
replays derive the warning again from stored validated citations, rather than
storing a redundant warning string. Legacy citations reconstruct with unknown
provenance. Revoked or unavailable responses remain withheld as before, including
their citation provenance and warning. Prior answers remain non-authoritative;
follow-up resolution still uses only authorized previous questions and fresh
retrieval for new evidence.

Valid statuses are `answered`, `partial`, `conflicting_evidence`, and
`insufficient_evidence`. A successful retrieval with no eligible chunks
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
two per document and 12,000 evidence characters total. Whole chunks are skipped when oversized. A conservative UTF-8 byte token bound
accounts for the serialized question (including resolved conversation context),
system prompt, evidence labels and text, template reserve, and output allowance.
If eligible evidence exists but none fits, QA fails with a context-budget error
instead of claiming insufficient evidence. No chunk text is silently truncated. Only request-local labels and selected chunk text accompany the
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

The default is local `qwen3:4b-instruct-2507-q4_K_M` through Ollama native
`/api/chat`, with the original system prompt and Pydantic `ModelAnswer` JSON
schema (`status`, `statements[{text,evidence_ids}]`). There are no model tools.
Requests are non-streaming, temperature 0.1, 4096 context, and 512 output tokens.
The pinned runtime accepts `think:false`, `truncate:false`, and `shift:false`;
the selected Instruct model has no thinking capability. Responses must identify
the expected model, finish with `done:true`/`done_reason:stop`, and fit their
reported token counts. A response at the output limit is rejected even if JSON
parses. Tool calls, thinking payloads, malformed JSON and invalid references fail.

QA has a 420-second total deadline, with 15 seconds reserved for final checks.
Embedding requests have a 120-second limit; generation has a 270-second limit
and 240-second read timeout. One malformed-output retry is allowed within the
same total deadline. Transport failures and missing models are not generation
retries; rate-limit retries default to zero. Response bytes remain capped at
64 KiB. This bounds CPU work and keeps provider errors distinct from abstention.
See [local inference](local-inference.md) for BFF timeout coordination, memory
limits, model lifetimes, and the deliberately conservative prompt bound.

The legacy OpenRouter adapter remains available only through explicit provider
selection, credentials, and model configuration; it never serves as a fallback.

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
