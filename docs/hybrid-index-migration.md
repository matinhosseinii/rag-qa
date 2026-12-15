# Hybrid index migration

This is a development maintenance-window procedure for Qdrant 1.12.6 and
qdrant-client 1.12.1. Schedule downtime and stop every old indexing writer.
Production zero-downtime migration would require a separate deployment design.

## Preparation and cutover

Use an existing, completed ingestion bootstrap and legacy dense collection. Back up
PostgreSQL and the legacy Qdrant collection, verify that the backups are
restorable, and budget disk for both collections and their indexes. Keep the
same Qdrant collection base and dense embedding settings. Deploy the new API
and apply the new Alembic revision before starting the routing-aware worker.
The routing row is deliberately initialized by the operator against the
actual legacy schema and fingerprint. An absent row gates the worker and
`/ready/index`; `/ready` still reports dependency health.

Close and drain any consumers that expose indexed evidence. Stop all workers,
wait for in-flight Qdrant writes to settle, and remove any legacy or standalone
indexing writer from service. The confirmation flag attests to these operator
checks. The command also acquires the worker's PostgreSQL advisory lock and
fences its database connection. The lock can coordinate only participating
writers. Keep the API running to accept webhook wake-ups.

From the project directory:

```bash
docker compose stop worker
docker compose build api worker migrate
docker compose run --rm --no-deps migrate alembic upgrade head
docker compose up -d --no-deps api
docker compose exec -T api rag-index-migrate init --confirm-maintenance
docker compose exec -T api rag-index-migrate copy --confirm-maintenance
docker compose exec -T api rag-index-migrate status
docker compose up -d --no-deps worker
docker compose logs -f worker
```

Run `init` once for the legacy collection. `copy` records the durable and
authorization checkpoints, copies only verified active points, and checks
exact staging coverage before publishing the hybrid route in `reconciling`.
The original collection stays intact. The worker starts from the same
durable checkpoint and handles any changes accumulated during maintenance.
When replay has caught up, run:

```bash
docker compose exec -T api rag-index-migrate ready --confirm-maintenance
docker compose exec -T api rag-index-migrate status
curl --fail http://127.0.0.1:8001/ready/index
```

If the worker holds the lock, retry between passes. If the feed still has
events, wait for the worker and retry. The readiness command checks completion
since publication, outstanding event failures, current generation coverage,
both query paths, and an empty authoritative change page at the durable
checkpoint. Continued Mock KB writes can move the feed beyond that observation.

## Recovery

- After an interrupted operation, inspect `status` first. Once the old process
  and any outstanding writes have settled, repeat `copy` if the legacy route is
  still in maintenance. Writes are deterministic and the target must match
  the manifest exactly. Unexpected staging points require operator
  investigation and removal or recreation of the **unpublished staging
  collection**. The command never deletes collections.
- If the route is already hybrid and reconciling, restart the worker and
  resolve blocked changes through the normal ingestion procedure. Do not
  rewind checkpoints or clear wake-ups to bypass a failure.
- To pause the hybrid route, run
  `docker compose exec -T api rag-index-migrate pause --confirm-maintenance`,
  then stop and drain writers. To return to forward reconciliation, run the
  same command with `resume` in place of `pause`, restart the worker, and repeat
  the readiness procedure.
- The `rollback` action requires the paused hybrid route and verifies exact
  current-generation coverage in the legacy collection. It leaves the legacy
  route gated in maintenance. There is no automatic switch to a dense writer.
  If a post-cutover update created a generation absent from the legacy
  collection, rollback is refused. Prefer forward recovery. Restoring legacy
  service beyond the verified pointer change requires a separately approved
  dense-only recovery procedure.
- Keep the original collection for at least seven days after successful
  reconciliation, with adequate space reserved up front. Any later removal is
  an explicit operator action. Recheck current coverage before any rollback,
  even within the retention window.

## Lexical scoring and verification

`fa_bm25_v1` uses compatible Unicode normalization, Arabic/Persian yeh and kaf
folding, digit folding, Arabic diacritic removal, and ZWNJ removal for lexical
matching. Display text is preserved. Token IDs use versioned BLAKE2s hashing
into unsigned 32-bit IDs. Collisions merge counts within a document and can
produce false lexical matches. Document weights use BM25-style saturation
with fixed average length 128, `k1=1.2`, and `b=0.75`. Qdrant supplies
collection-wide IDF. This differs from exact corpus BM25 and from IDF computed
over only the searcher's authorized documents. Document-only index zero
represents tokenless chunks. Query encoding emits no index for those inputs.
Input is capped at 100,000 characters, 4,096 tokens, and 128 characters per
token. Dense readback comparison allows float rounding from cosine
normalization during transfer.

Test only against dedicated scratch services:

```bash
pytest tests/test_lexical.py tests/test_collection_routing.py tests/test_worker.py tests/test_versioned_qdrant.py
RAG_TEST_DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/rag_test' \
RAG_TEST_QDRANT_URL='http://localhost:6333' \
pytest tests/test_hybrid_migration_postgres.py
```

The integration fixture requires `public.alembic_version` in `rag_test` to
contain revision `20261204_0005` or `20261204_0006` before it creates any fixtures. Apply that
revision separately to the dedicated test database, with explicit test-only
PostgreSQL host, port, credentials, and database settings. Each test uses a
scratch PostgreSQL schema and newly created Qdrant collections.
