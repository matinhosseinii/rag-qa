# Local inference deployment

The local deployment uses `ollama/ollama:0.13.5`, CPU only, on `rag-internal`.
It publishes no inference port and preserves the existing integration network,
PostgreSQL volume, and Qdrant volume. API and worker wait for the Ollama server
health check (`ollama list`, available in the pinned image). Model readiness is
separate from server liveness; models are never downloaded during startup.

## Reuse the standalone installation

The inspected VM has container `ollama-local`, volume `ollama_models`, and all
three selected models. Set `RAG_OLLAMA_MODEL_VOLUME=ollama_models`. Stop the
standalone process before starting Compose Ollama, to avoid two inference
servers competing for CPU/RAM and writing the same model store:

```bash
docker exec ollama-local ollama list
docker stop ollama-local
docker compose up -d ollama
docker compose exec -T ollama ollama list
```

Stopping preserves the container and model volume. Do not delete either. No
port conflict occurs because Compose does not publish 11434. To return to the
standalone server, stop Compose Ollama first, then `docker start ollama-local`.
Never run model provisioning against both servers concurrently.

## Provisioning a new installation

The external volume must exist before Compose starts. On a new host, create it
with `docker volume create ollama_models`. To download missing models, stop
Compose Ollama and use a temporary provisioning container with internet access
and no published ports:

```bash
docker compose stop ollama
docker run -d --name rag-ollama-provision -e OLLAMA_NO_CLOUD=1 \
  -v ollama_models:/root/.ollama ollama/ollama:0.13.5
docker exec rag-ollama-provision ollama pull qwen3-embedding:0.6b
docker exec rag-ollama-provision ollama pull qwen3:4b-instruct-2507-q4_K_M
# Optional benchmark baseline:
# docker exec rag-ollama-provision ollama pull qwen3:1.7b-q4_K_M
docker stop rag-ollama-provision
docker rm rag-ollama-provision
docker compose up -d ollama
```

Only the disposable provisioning container is removed. Model artifacts persist.
Normal inference uses the internal network without internet access. There is
no host-gateway dependency or automatic external inference fallback.

## Re-embed an existing index

Changing the provider, model, dimensions, prefixes, or normalization identity
requires a full scan. Keep the collection base unchanged. Back up RAG PostgreSQL
and Qdrant first and verify that those backups are restorable. Drain consumers
and stop all independent writers. Do not run the old `copy` operation: it reuses
dense vectors and is only for changing layout with the same embedding identity.

Build the new application, start storage/migrations, and record the old full
fingerprint from `collection_route` using RAG's PostgreSQL (never Mock KB storage):

```bash
docker compose stop api worker
docker compose build api worker migrate
docker compose up -d postgres qdrant ollama
docker compose run --rm migrate
# The row also records collection_name, phase, and revision for recovery.
docker compose exec -T postgres sh -c \
  'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "TABLE collection_route"'
```

Update `.env` from the local inference section of `.env.example`, including the
1024 dimensions and batch size 2. Remove stale `RAG_EMBEDDING_RESPONSE_MODEL` or
set it to `qwen3-embedding:0.6b`; remove stale generation response-model overrides.
Set `OLD_FP` to the recorded 64-character fingerprint. The explicit source
fingerprint lets the new binary gate the old route without OpenRouter credentials:

```bash
docker compose run --rm --no-deps api rag-index-migrate pause \
  --from-fingerprint "$OLD_FP" --confirm-maintenance
docker compose run --rm --no-deps api rag-index-migrate reembed \
  --from-fingerprint "$OLD_FP" --confirm-maintenance
docker compose up -d api worker
docker compose exec -T api rag-index-migrate status
docker compose logs -f worker
# After the scan and change replay complete:
docker compose exec -T api rag-index-migrate ready --confirm-maintenance
curl --fail http://127.0.0.1:8001/ready/index
curl --fail http://127.0.0.1:8001/ready/inference
```

`reembed` acquires the synchronization lock. It creates/validates an empty
hybrid target, then atomically excludes old generations, resets the existing
bootstrap to scanning, and publishes the new route in `reconciling`. It preserves
source IDs, source versions, historical generation rows, durable and authorization
checkpoints, notifications, and the old collection. The worker fetches documents
through Mock KB integration APIs and embeds each new generation locally. Documents
no longer enumerated are marked deleted after a completed scan. No partially
rebuilt collection is exposed. Readiness also rejects unresolved failed/updating
rows and unresolved change events.

After interruption, repeat the same `reembed` command. If publication already
committed, it does nothing and preserves the saved scan cursor. If publication
failed, an empty compatible staging collection may be reused. A nonempty
unpublished target is refused for investigation. Restart the worker to recover
failed scan pages; existing completed generations are skipped. Do not reset
PostgreSQL, delete collections, or rewind checkpoints. Old collections are kept;
cleanup requires a separate explicit operator decision after verification.

For a completely blank index use `rag-index-migrate init-hybrid
--confirm-maintenance`, followed by the same worker/replay/ready procedure.
