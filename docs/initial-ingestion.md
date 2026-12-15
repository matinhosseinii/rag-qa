# Versioned indexing and initial ingestion

## Local embeddings

The default provider is Ollama with `qwen3-embedding:0.6b`, 1024 dimensions,
and batches of 2. Use [local provisioning and re-embedding](local-inference.md)
for standalone-volume reuse and switching an existing index. No external API
credential is needed. Native `/api/embed` returns an ordered `embeddings` list;
the adapter validates exact model identity, count, dimensions, finite numeric
values, and nonzero vectors. It sends `truncate:false` and never clips source text.

Character, batch, request/response byte, phase timeout, and overall deadline
limits remain enforced. Ollama enforces the actual model context with truncation
disabled. Source parsing keeps Persian yeh/kaf normalization, ZWNJ and English
identifiers unchanged. The sparse analyzer and RRF algorithm are unchanged.

Fingerprint schema version 2 and canonical hashing are preserved. The identity
includes provider, exact request/response model names, dimensions, input limits,
document/query prefixes and encoding/normalization policy (`float32-l2` for
Ollama's normalized native output; legacy OpenRouter retains `float`). Operational
batch size, thread count and timeouts do not change vector meaning. Equal
embedding dimensions never imply compatibility. Replacing model artifacts under
the same mutable tag requires an explicit new model tag and reindex; record the
model digest from `python -m rag.verify_local` before deployment.

## Run and recover

Apply Alembic migrations, then start `rag-worker`. On its first run it records the
change-feed checkpoint, resumes any stored scan cursor, indexes every enumerated
document, and replays changes after the checkpoint. The provider adapter makes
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
configured model identity and its fingerprint remain unchanged across every retry.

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
the collection selected by `collection_route`; do not assume the legacy dense
collection name. See [routing and recovery](hybrid-index-migration.md).

Embedding diagnostics use the following stable, non-sensitive failure codes:

| Failure code | Meaning |
|---|---|
| `embedding_authentication_failed` | The provider rejected authentication or authorization. |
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

To change embedding models, use the explicit [re-embedding procedure](local-inference.md).
Restarting with changed settings alone does not migrate PostgreSQL routing.

## Limitations

Retrieval quality and abstention need a human-reviewed Persian evaluation. Model
artifacts must be provisioned before normal offline operation. PDF OCR is
disabled by default; see [optional OCR setup](parsing-and-chunking.md#manual-setup-and-verification-not-executed).
Continuous synchronization is described in [synchronization](synchronization.md).
