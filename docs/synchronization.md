# Reliable webhook-driven synchronization

## Contract and trust boundary

Mock KB sends `POST /api/v1/webhooks/mock-kb` over the shared backend network.
The endpoint has no user-JWT dependency. It requires these headers:

- `X-Mock-KB-Webhook-Delivery`: stable UUID, equal to the JSON `delivery_id`.
- `X-Mock-KB-Webhook-Timestamp`: Unix seconds in ASCII decimal.
- `X-Mock-KB-Webhook-Signature`: `v1=` plus lowercase HMAC-SHA256 hex.

The MAC input is the timestamp header's exact ASCII bytes, one `.` byte, and the
exact raw request body. The body schema is strictly limited to non-negative
`checkpoint`, UUID `delivery_id`, timezone-aware `event_timestamp`, and
`schema_version: "1.0"`; extra fields, document bodies, and permission data are
rejected. The receiver enforces body and clock-skew limits and compares every
configured rotation key in constant time. It never logs bodies, signatures, or
keys.

The payload checkpoint is a notification hint only. Authoritative progress is
always derived from `GET /api/v1/integration/changes?after=<durable checkpoint>`
using the service token.

## Durable wake-up and worker behavior

Before returning HTTP 202, the API inserts the delivery UUID and updates the
singleton `synchronization_wakeups` row in one PostgreSQL transaction. Duplicate
UUIDs retained in the delivery ledger are acknowledged without a second wake-up.
The receiver serializes inserts and cleanup under the singleton row lock. Age
and count pruning runs on unique deliveries. Each unique delivery gets a later
wake-up generation even if its checkpoint hint is lower. The active pass can
consume only through the generation it observed before starting.

The worker polls durable wake-up state every
`RAG_INGESTION_WAKEUP_POLL_SECONDS` and reconciles unconditionally every
`RAG_INGESTION_POLL_SECONDS`. It first resumes bootstrap if necessary, then uses
the existing replay and indexing pipeline. A session-level PostgreSQL advisory
lock permits only one worker process to scan/replay at a time. The worker binds
ingestion transactions to the physical connection that owns the lock. A
replacement connection cannot execute statements for an interrupted pass. An
already-started Qdrant request can finish after lock loss, but its generation ID
is separate from the successor's and PostgreSQL controls activation. Checkpoints advance
one successfully processed, strictly increasing event at a time; gaps are valid.
Unknown or failed events stop the pass and retain their checkpoint and safe
failure record.

Typed transient Mock KB, Qdrant, and embedding-provider failures receive bounded
exponential retries. Permanent authentication, authorization, schema, and input
failures pause the worker until an operator corrects the cause and restarts it.
The bounded 429/`Retry-After` policy remains available, with zero automatic rate-limit retries by default for local Ollama. After
429 exhaustion or a transient retry batch, synchronization can resume at the
next periodic interval with the wake-up still pending.

## Deployment and key rotation

Create the same external Docker network in both repositories. Set
`RAG_EXTERNAL_NETWORK` to its name, keep `RAG_MOCK_KB_BASE_URL` reachable from the
worker (for example `http://mock-kb-api:8000` in development), and configure the
Mock KB webhook destination as
`http://<rag-api-service>:8000/api/v1/webhooks/mock-kb`. The exact API Compose DNS
name or network alias must match the independently deployed stack.

For rotation, configure `RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS` with the new and old
keys (newest first), restart the RAG API, switch Mock KB to the new key, wait
beyond its delivery retry horizon, then remove the old key. Never expose these
keys to a browser. RAG needs no access to Mock KB PostgreSQL or MinIO.

## Manual verification

Run these commands in an isolated development/test environment after filling
`.env`; they were intentionally not run during this source-only change:

```bash
alembic upgrade head
pytest tests/test_webhooks.py tests/test_ingestion.py tests/test_worker.py
pytest
docker compose config
docker compose up -d --build
docker compose logs -f api worker
```

Verify a valid producer delivery returns 202, an invalid/stale signature returns
401, and `synchronization_wakeups`, `webhook_deliveries`,
`ingestion_bootstraps`, and `change_feed_failures` reflect expected durable state.
Stop and restart the worker with a pending wake-up to confirm recovery.

CPU inference and interrupted shutdown behavior are described in [local inference](local-inference.md).
