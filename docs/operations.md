# Operations guide

## Services and configuration

Use the two Compose projects on one integration network. Mock KB runs the browser frontend, API, PostgreSQL, and private MinIO. Its optional webhook worker reduces synchronization delay. The RAG stack runs the API, ingestion worker, PostgreSQL, Qdrant, and local CPU Ollama. Inference requires no external API after model provisioning. Follow [local inference](local-inference.md) first when reusing the standalone model volume or migrating an existing embedding index. The Compose databases and storage services stay on private networks.

Use each repository's `.env.example` for variable names and keep actual values in backend configuration. The normal host endpoints are Mock KB frontend `http://localhost:5173`, Mock KB backend `http://127.0.0.1:8000`, and RAG API `http://127.0.0.1:8001`. Containers use Compose service DNS and port 8000 for backend calls.

| Configure | What to check |
| --- | --- |
| Browser and storage | Set Mock KB's trusted browser origins and database and MinIO credentials. Follow `confluence-rag/docs/deployment.md` for TLS and Secure-cookie settings. |
| Backend connectivity | Mock KB Compose attaches its backend to external `mock-kb-network` as `mock-kb-api`. On RAG use the same `RAG_EXTERNAL_NETWORK` and set `RAG_MOCK_KB_BASE_URL=http://mock-kb-api:8000` for local Compose. Mock KB uses `RAG_API_ORIGIN=http://api:8000` if that DNS name identifies the intended RAG API. |
| Internal user identity | Set the same `RAG_IDENTITY_JWT_SECRET`, issuer, and audience on both backends. The example issuer and audience differ between repositories. Choose one pair and set it explicitly on both. |
| Integration and notifications | Provision a read-only service token in the intended Mock KB database and set `RAG_MOCK_KB_SERVICE_TOKEN` on RAG. For webhooks, configure the destination, exact allowed host, and matching signing keys using the [synchronization runbook](synchronization.md) and `confluence-rag/docs/integration.md`. Use private/HTTP exceptions only for trusted local development. |
| RAG storage and provider | Set `RAG_POSTGRES_*`, `RAG_QDRANT_URL`, `RAG_OLLAMA_BASE_URL`, and the selected local embedding and generation models. Do not retain stale OpenRouter provider/model/response-model overrides when migrating `.env`. The embedding model, dimensions, and fingerprint must match the selected index. |

Keep tokens and keys out of browser configuration, shell history, screenshots, and shared logs. Record newly provisioned tokens in protected storage when issued. Coordinate a JWT secret change and restart both backends. Rotate webhook keys with the documented overlap period and revoke superseded service tokens after switching and verifying the consumer. Use separate credentials for isolated demo environments.

## Startup and readiness

1. Follow `confluence-rag/docs/deployment.md` for the shared network, Mock KB dependencies, and explicit migration through `0005_webhook_outbox`. Start the backend and frontend. Use `confluence-rag/docs/demo.md` for synthetic fixtures. If using that guide's separate demo stack, resolve its backend port 8001 collision with RAG before starting, configure the paired backend URLs and JWT settings, and point RAG's service token and index at the demo fixture. Update browser trusted origins if the selected browser origin changes.
2. With the shared network present and the RAG environment configured, start or rebuild the stack from the RAG root using the single `compose.yaml`:

   ```bash
   docker compose up -d --build
   ```

   RAG Compose applies `alembic upgrade head` in the one-shot `migrate` service after PostgreSQL is healthy. API and worker startup require that migration to succeed and Qdrant and Ollama to be healthy. Model provisioning is separate from server health. Optional CPU-only Bina OCR stays disabled with `RAG_PARSING_OCR_ENABLED=false`; the default read-only mount uses `docker/empty-bina-model/`, preserved by `.gitignore`, and requires no model assets. To enable it, set that flag to lowercase `true`, set `RAG_PARSING_OCR_PROVIDER=bina`, and provide an existing absolute `RAG_BINA_MODEL_HOST_DIR` outside the repository in `.env`, then use the same startup command. Only the Worker build installs OCR extras; its model mount is read-only. See [OCR deployment and limitations](parsing-and-chunking.md#manual-setup-and-verification-not-executed) for the empty-directory fallback, required assets, and CPU sizing. Enabling OCR with only the empty fallback fails explicitly on an eligible page. The current RAG head is `20261204_0006`. For a non-Compose deployment, apply the same Alembic migration before starting `rag-api` and `rag-worker`.
3. Check both stacks from the host, substituting any configured ports.

   ```bash
   curl --fail http://127.0.0.1:8000/api/v1/health
   curl --fail http://127.0.0.1:8001/health
   curl --fail http://127.0.0.1:8001/ready
   curl --fail http://127.0.0.1:8001/ready/index
   curl --fail http://127.0.0.1:8001/ready/inference
   ```

   Mock KB health covers PostgreSQL and MinIO. RAG health checks process liveness, `/ready` checks PostgreSQL and Qdrant, and `/ready/index` checks the ready hybrid route and collection schema. `/ready/inference` checks that both configured models exist without loading them; run the local smoke check to verify actual inference. Missing models do not prevent API liveness or provisioning operations.
4. Confirm collection routing and ingestion progress. The routing-aware worker requires an initialized route. For a completed legacy dense bootstrap, use the [hybrid migration runbook](hybrid-index-migration.md) before relying on search. For a blank deployment, use the fresh hybrid initialization procedure below. `/ready/index` and retrieval remain unavailable until bootstrap and readiness checks complete.

## Fresh hybrid installation

Use this procedure only for a fresh RAG deployment with migrations through `20261204_0006`, no collection route, and no collection at the configured hybrid target name. Keep the configured embedding model, dimensions, and fingerprint unchanged. The target name is derived from the configured collection base, `hybrid_v1`, analyzer version, and full embedding fingerprint. A legacy dense collection or prepared snapshot is not required.

Keep retrieval gated and stop and drain the RAG worker and any independent index writers. From the RAG root, with the API container running:

```bash
docker compose stop worker
docker compose exec -T api rag-index-migrate --confirm-maintenance init-hybrid
docker compose exec -T api rag-index-migrate status
docker compose start worker
```

The explicit `--confirm-maintenance` flag is required. The action takes the existing synchronization lock, rejects any initialized route or existing target collection, creates the named dense/COSINE and lexical/IDF vectors with required keyword payload indexes, and validates the schema before committing the PostgreSQL route. The initial route has layout `hybrid_v1`, phase `reconciling`, revision 1, a publication timestamp, and no readiness timestamp. The worker can now perform its normal initial scan and replay. Retrieval stays unavailable during `reconciling`.

Monitor worker logs and `ingestion_bootstraps` using [initial ingestion and recovery](initial-ingestion.md). After bootstrap completes and replay catches up, run:

```bash
docker compose exec -T api rag-index-migrate --confirm-maintenance ready
docker compose exec -T api rag-index-migrate status
```

The existing `ready` action verifies completed bootstrap/replay since publication, absence of unresolved change-feed failures, active generation coverage and hybrid schema, and the live replay boundary. Success advances the route from `reconciling` to `ready` (revision 2) and enables retrieval. A failed readiness check leaves it in `reconciling`; resolve ingestion failures and retry `ready`. Later `pause` and `resume` use the existing `maintenance` → `reconciling` → `ready` workflow. Fresh initialization does not create a legacy collection for rollback.

If initialization fails, stop writers and inspect `rag-index-migrate status` and the exact target collection before retrying. There is no cross-service transaction:

- If no route and no target exist, retry `init-hybrid` after resolving the failure.
- If the route was committed despite an interrupted response, `status` reports the hybrid `reconciling` route. Continue worker bootstrap and `ready`; repeating `init-hybrid` is rejected.
- If a target was created but indexes, validation, or PostgreSQL publication failed, the collection is preserved and no route is published. A retry refuses the existing target, even if it appears empty or compatible. Initialization never adopts, overwrites, recreates, or deletes it. Preserve it for investigation and use a separately reviewed recovery or consistent restore procedure before retrying; there is no automatic orphan repair action. Do not insert a route manually or reset databases, collections, or volumes as a retry step.

The legacy `init` and `copy` actions retain their existing migration behavior. Do not use them to recover an interrupted fresh initialization.

## Monitor and troubleshoot

From the RAG root, use `docker compose logs --tail=100 api worker migrate` and `docker compose exec -T api rag-index-migrate status` on the running stack. Check `ingestion_bootstraps` for scan and replay progress, `indexed_documents` and `index_generations` for lifecycle status, and `change_feed_failures` for a blocking event. If webhook delivery lags, check Mock KB's outbox status and the RAG wake-up ledger. The worker periodically reconciles independently. Follow [initial ingestion and recovery](initial-ingestion.md) and [synchronization](synchronization.md) when a checkpoint stalls.

| HTTP status | What to check |
| --- | --- |
| 401 | Browser session expiry or missing login, invalid or expired RAG assertion, rejected integration token, or invalid webhook signature. Identify the endpoint first and check the corresponding credential and clocks. |
| 403 | Mock KB trusted Origin or CSRF checks, missing administrator role, or inactive RAG subject. A denied page or attachment can instead return a non-enumerating 404. |
| 502 | The direct RAG QA API rejected model output after allowed retries. The Mock KB proxy can return 502 for an unexpected upstream rejection and maps upstream RAG 5xx to a generic 503. Check the failing hop and safe diagnostics. |
| 503 | Check dependency health, hybrid routing, backend connectivity, identity settings, and request deadlines. Also check provider quota or availability using approved diagnostics. A generic 503 leaves the cause unknown. |

For Ollama, check `docker compose exec -T ollama ollama list`, model names,
`/ready/inference`, CPU/RAM pressure, request deadlines, and the safe failure
category. No model is pulled or provider selected automatically. A missing model
or local server failure is a dependency failure, never an insufficient-evidence
answer. Sparse search can test retrieval without model inference. See the
[CPU and timeout guidance](local-inference.md) before changing deadlines.
## Backup and recovery

The 5 December 2026 cutover recorded a PostgreSQL dump, Qdrant snapshot, and
previous environment under the ignored `.local-backups/ollama-20261205/` directory.
The dump and snapshot were reported restored into scratch stores at that time;
this does not verify their current availability or suitability. Keep previous
collections and protected backups until verification and the chosen retention
period are complete. Do not repeat initial migration on an already migrated index;
inspect its route and use the appropriate recovery procedure.

Use the [hybrid migration recovery procedure](hybrid-index-migration.md#recovery) for routing and Qdrant recovery, the [ingestion runbook](initial-ingestion.md#run-and-recover) for resuming replay, and the persistence and private storage sections of `confluence-rag/docs/deployment.md` for Mock KB PostgreSQL and MinIO. Protect and verify restorable backups of both databases, Qdrant, and attachment storage. Rehearse restores in isolation and confirm matching content, routing, and checkpoints before reopening search. Preserve named volumes during restarts and use the documented checkpoint recovery path. See [conversation retention](conversations.md#concurrency-and-retention) for conversation and backup retention responsibilities.
