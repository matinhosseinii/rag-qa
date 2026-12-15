# Local inference deployment

The local deployment uses the image pinned in [compose.yaml](../compose.yaml)
(`ollama/ollama:0.40.22`), CPU only, on `rag-internal`.
It publishes no inference port and preserves the existing integration network,
PostgreSQL volume, and Qdrant volume. API and worker wait for the Ollama server
health check (`ollama list`, available in the pinned image). Model readiness is
separate from server liveness; models are never downloaded during startup.

## Reuse the standalone installation

If reusing a standalone container named `ollama-local` with volume `ollama_models`,
inspect its provisioned models and set `RAG_OLLAMA_MODEL_VOLUME=ollama_models`. Stop the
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
  -v ollama_models:/root/.ollama ollama/ollama:0.40.22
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

## Models, identity and context

The defaults are `qwen3-embedding:0.6b` (1024 dimensions, batch 2) and
`qwen3:4b-instruct-2507-q4_K_M` (Q4_K_M, context 4096, output 512,
temperature 0.1, non-streaming). `qwen3:1.7b-q4_K_M` is an optional comparison
model, selected only by changing `RAG_GENERATION_MODEL`. Clear any exact
response-model override when changing generation models.

The [Qwen embedding model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
recommends English retrieval instructions on queries and no document instructions.
This migration preserves empty query/document prefixes until a Persian evaluation
justifies a policy change. To evaluate an instruction, use the documented form
`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: `
as the query prefix (supply an actual newline through the deployment's environment
loader). Prefix changes are fingerprinted and require the explicit index migration;
never change query instructions against an existing index. There is no claim of
measured retrieval improvement from adding an instruction in this repository.

Fingerprint schema 2 is unchanged. `float32-l2` explicitly records native Ollama's
normalization policy. Input normalization remains in the existing parser; no new
Persian or English text transformations are introduced. Record artifact digests:
mutable model tags alone do not protect against replacing local model files.

The [pinned 0.13.5 API types](https://github.com/ollama/ollama/blob/v0.13.5/api/types.go)
and [server implementation](https://github.com/ollama/ollama/blob/v0.13.5/server/routes.go)
were inspected for native embed/chat contracts. Inference uses `/api/embed` and
`/api/chat`, with `think:false` accepted by the selected model/runtime. Requests
disable prompt truncation and context shifting. Generation validates completion
reason and token counts as well as the Pydantic answer schema.

Prompt sizing uses UTF-8 byte count as a deliberately conservative bound for
Qwen's byte-level BPE, plus a 256-token template reserve. It counts the exact
serialized question and evidence labels/text, system message, conversation topic
in the rewritten question, and 512 output tokens. Metadata retained only by the
backend is not sent to the model. Whole authorized chunks are considered in
retrieval order; chunks that do not fit are skipped. Source IDs and citation
resolution stay unchanged. A request with evidence but no fitting chunks returns
a dependency/context error, not false insufficient evidence. This bound can
underuse the context, especially for Persian. A locally packaged tokenizer could
improve utilization later. Actual reported prompt token counts are also checked.

## CPU operation and timeout coordination

The target is 4 vCPUs, 8 GB RAM, 2 GB swap, and no compute GPU. Requests explicitly
set `num_gpu:0` and 4 threads. Embedding uses an effective 4096-token context
(`RAG_EMBEDDING_MODEL_MAX_INPUT_TOKENS`), independently of the generation
context. The model supports longer inputs, but explicitly loading a 32k embedding
context on this VM reported about 5.3 GiB, so it is unsuitable for the initial
resource budget. At 4096, the measured loaded size was 1,414,783,616 bytes
(about 1.32 GiB), with zero GPU bytes. The context setting is fingerprinted and
requires reindexing. Ollama allows one active inference, one loaded
model, and two queued requests. Keep-alive defaults to zero at both server and
request level, unloading after a request. This minimizes idle memory and avoids
pinning the wrong model; every request may pay a cold-load cost. The scheduler
serializes active work and does not evict an actively executing model. There is
no API/worker priority scheduler. Bulk ingestion can queue ahead of interactive
QA and cause extra swaps. Pause/drain the worker for interactive demonstrations
or schedule bulk ingestion outside chat use; then restart to replay queued changes.
Do not run the standalone server alongside Compose Ollama.

The user's benchmarks measured approximately 1.29 GiB loaded for embedding and
3.53 GiB for generation, with generation around 10–11 tokens/second. Large prompts
can exceed 180 seconds. These are supplied observations, not new quality or
throughput measurements. Monitor available RAM, swap, disk and CPU during real
corpus ingestion. Preserve space for the old and new Qdrant collections.

| Setting | Default seconds |
| --- | ---: |
| Embedding read / overall request | 90 / 120 |
| Search overall | 150 |
| Generation read / overall request | 240 / 270 |
| QA overall / final authorization reserve | 420 / 15 |
| Worker Compose shutdown grace | 150 |

There is at most one malformed-output retry within the same QA deadline; no
immediate rate-limit retry by default. Synchronization transient retries default
to one, then defer to periodic reconciliation, avoiding repeated CPU work. Stop
signals let the current worker pass finish; the shutdown grace can still expire
on a large multi-document pass. Forced termination leaves inactive generations
and a resumable page/event checkpoint. It cannot publish partial indexing.

**Required Mock KB coordination:** the inspected sibling
`backend/app/core/config.py:56` has `rag_read_timeout_seconds` default 130 and
maximum 180. It uses unprefixed settings. Set
`RAG_READ_TIMEOUT_SECONDS=450` after the Mock KB maintainer raises that
field's upper bound to at least 450 (for example `le=600`). Its Compose backend environment must also pass `RAG_READ_TIMEOUT_SECONDS`
through (it currently does not). No Mock KB repository change was made here. Any reverse proxy/browser request timeout must likewise
cover the QA deadline plus delivery margin. Until coordinated, the BFF can time
out while a valid direct RAG request is still running.

## Verification after provisioning

**Known version mismatch:** `rag.verify_local` and `tests/test_deployment.py`
still require Ollama `0.13.5`, while Compose pins `0.40.22`. The smoke command
below will reject the configured runtime at its version check. These code/test
updates are outside documentation cleanup; do not downgrade the deployment or
interpret that rejection as a model-quality result. `/ready/inference` checks
model presence only and does not replace inference contract verification.

```bash
docker compose build api worker migrate
docker compose up -d ollama
# Model-contract smoke check, requiring no OpenRouter credential:
docker compose run --rm --no-deps api python -m rag.verify_local
```

The smoke check verifies version, local artifacts/digests, single and batch
1024-dimensional embeddings, non-streaming JSON schema output and evidence IDs.
Its `grounding_probe` field is a separate semantic observation; `status:ok`
means contract compatibility, not a quality score. The observed short Persian
probe repeated its question with a valid citation. A longer English service-guide
probe returned the correct HTTP_429 fact but selected `partial`. Review Persian
answers, false abstention and status selection with the golden dataset before
claiming a quality target. The system prompt was preserved.

Unit tests use HTTPX mock transports; no downloads occur. Run `python -m pytest`.
Real-model tests are opt-in with `RAG_TEST_OLLAMA_URL` and marker `ollama`.
`tests/test_ollama_live.py` also uses the existing disposable `rag_test` PostgreSQL
and scratch Qdrant fixtures when both test service URLs are set. It exercises
actual local ingestion, dense/sparse/hybrid retrieval, QA, and revocation, while
Mock KB integration responses are deterministic HTTPX doubles. This is not a
browser/BFF integration test or a claim of live Mock KB corpus migration.

For a repeatable offline test image, build the runtime and test image while
provisioning is allowed:

```bash
docker compose build api
docker build -f Dockerfile.test -t rag-qa-tests .
```

Start disposable test PostgreSQL/Qdrant (never use production stores), migrate
`rag_test` through `20261204_0006`, and attach them to the Compose internal network
with aliases `test-postgres` and `test-qdrant`. Then run:

```bash
docker run --rm --network rag-qa_rag-internal --env-file .env.example \
  -e RAG_TEST_DATABASE_URL=postgresql+psycopg://rag_test:test-only-password@test-postgres:5432/rag_test \
  -e RAG_TEST_QDRANT_URL=http://test-qdrant:6333 \
  -e RAG_TEST_OLLAMA_URL=http://ollama:11434 \
  rag-qa-tests python -m pytest tests/test_ollama_live.py -q -p no:cacheprovider
```

The network name assumes Compose project `rag-qa`; inspect it if using `-p`.
Confirm `docker network inspect rag-qa_rag-internal` reports `Internal: true` and
that the test runner and Ollama have only that network. No downloads or network
rewiring of Mock KB are needed for normal inference. Initial image builds and
model pulls can require internet access. On AlmaLinux use Docker's named volume
for models; avoid bind mounts with unreviewed SELinux relabeling. Keep the
integration network and existing database/vector volumes intact.
