# Versioned indexing and initial ingestion

## OpenRouter embeddings

Set `RAG_OPENROUTER_API_KEY` to a backend-only OpenRouter key. It is independent
from `RAG_MOCK_KB_SERVICE_TOKEN` and must never be exposed to a browser or logged.
The worker sends normalized organizational chunk text to OpenRouter, so deploying
this configuration explicitly authorizes external disclosure to OpenRouter and
the selected model provider. Review organizational policy and provider retention,
privacy, and regional terms before ingestion.

The verified request model is `nvidia/nemotron-3.5-embed-1b:free`. OpenRouter's
verified response identifies it as `nvidia/nemotron-3.5-embed-1b`, with 2048
dimensions. These identities are configured separately and compared exactly;
the application does not strip `:free` or accept arbitrary aliases. Pricing,
free-tier eligibility, rate limits, dimensions, and model
availability can change. Verify all of them in OpenRouter immediately before use;
the `:free` suffix alone is not proof of zero cost. If the selected model is not
available under acceptable terms, stop and explicitly configure another approved
model and matching dimensions. The application never switches providers or falls
back to a paid model.

OpenRouter model tokenization is not available locally in this milestone. The
configured `RAG_EMBEDDING_MODEL_MAX_INPUT_TOKENS` records the reviewed provider
limit but is not claimed as exact local token enforcement. Inputs instead fail
closed against conservative per-input character, total-batch character, encoded
request-byte, batch-count, response-byte, phase-timeout, and overall-deadline
limits. Text is never silently truncated.

The embedding fingerprint includes a schema version, provider, exact requested
route (including `:free`), exact expected response identity, dimensions, encoding
format, configured input metadata, and prefixes. Changing any fingerprinted
setting creates a different Qdrant collection and forces new document generations;
embeddings from different fingerprints cannot mix.

## Run and recover

Apply Alembic migrations, then start `rag-worker`. On its first run it records the
change-feed checkpoint, resumes any stored scan cursor, indexes every enumerated
document, and replays changes after the checkpoint. The OpenRouter adapter makes
exactly one HTTP attempt. The ingestion orchestrator retries only typed HTTP 429
rate limits, using a valid `Retry-After` delay when present or bounded exponential
backoff with jitter otherwise. Retry count and cumulative waiting are capped.
The continuous worker applies bounded synchronization retries to provider
timeouts and unavailability. Authentication, input, and response validation
failures pause the worker until restart. Exhausted rate limits leave the
generation inactive with the safe `embedding_rate_limit_exhausted` code and
defer the next synchronization attempt to the periodic interval.

`RAG_EMBEDDING_MIN_REQUEST_INTERVAL_SECONDS` optionally paces requests when an
observed provider limit justifies doing so; its zero default adds no delay. The
requested `:free` route and its fingerprint remain unchanged across every retry.

Scan cursor and `scanned_count` are committed only after every document in a
listing page succeeds. Consequently, `scanned_count` means documents in fully
committed scan pages. If document 25 in the first 100-item page fails, 24 ready
documents can coexist with `scanned_count = 0`; restart intentionally replays that
page, and idempotent current documents are skipped. This page-level boundary is
what prevents the scan cursor from skipping failed work.

Replay completes only after an empty change-feed page whose `next_after` and
`checkpoint` equal the last durably processed sequence. Sequence numbers may have
valid gaps, but duplicate or backward progress fails closed. Restarts and later
synchronization passes reconcile from the durable checkpoint. Signed webhooks
provide durable low-latency wake-ups, while periodic polling recovers missed
notifications.

Document update and permission events preserve the existing fail-closed
invalidation behavior. Immediately before activation, authoritative Mock KB
metadata is fetched again, then the still-pending generation is conditionally
activated under a PostgreSQL row lock. Qdrant completion alone never activates a
generation.

Inspect `indexed_documents`, `index_generations`, `ingestion_bootstraps`, and
`change_feed_failures` in PostgreSQL. Safe failure codes deliberately contain no
source body, API key, request, response, or raw exception detail. Compare each
active generation's expected chunk identities with the exact Qdrant points in
`rag_chunks_<full-fingerprint>`.

Embedding diagnostics use the following stable, non-sensitive failure codes:

| Failure code | Meaning |
|---|---|
| `embedding_authentication_failed` | OpenRouter rejected authentication or authorization. |
| `embedding_rate_limited` | A typed rate-limit error outside an exhausted ingestion retry cycle. |
| `embedding_rate_limit_exhausted` | Bounded HTTP 429 retries or their cumulative wait budget were exhausted. |
| `embedding_timeout` | The embedding request exceeded a configured timeout or deadline. |
| `embedding_provider_unavailable` | The provider could not be reached or returned a server failure. |
| `embedding_invalid_input` | Input violated a configured batch, character, or request-size limit. |
| `embedding_malformed_response` | The response status, JSON, indexes, cardinality, or size was invalid. |
| `embedding_vector_validation_failed` | Returned model identity, dimensions, or vector values failed validation. |
| `embedding_failed` | Defensive fallback for an otherwise unclassified embedding error. |

These codes are stored on both the failed generation and its document state. The
worker log includes only the document type, document UUID, generation-safe code,
and fixed operational messages; it does not include provider exception messages,
headers, bodies, request payloads, API keys, or document content.

## Manual checks

```bash
alembic upgrade head
pytest
rag-worker
```

To change models, stop the worker and update `RAG_EMBEDDING_MODEL`,
`RAG_EMBEDDING_RESPONSE_MODEL`, and `RAG_EMBEDDING_DIMENSIONS` (plus reviewed
limits). Verify both identities, pricing, and availability, then restart. Existing
ready generations have a different fingerprint and are reindexed rather than reused.

## Limitations

No exact OpenRouter tokenizer is bundled, and Persian retrieval quality for the
selected model is unverified. Free-tier capacity may disappear or rate-limit
ingestion. Continuous webhook-driven synchronization is described in
`docs/synchronization.md`; sparse retrieval remains Commit 6 and answer generation
remains Commit 7. PDF OCR remains disabled.
