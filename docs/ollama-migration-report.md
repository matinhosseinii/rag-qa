# Ollama migration report — 2026-12-05

Implemented and deployed on the supplied AlmaLinux VM. Both inference providers
are local Ollama; the running API has no OpenRouter credential. Model downloads
were reused from `ollama_models`. No Mock KB repository files were changed. The existing Mock KB backend and frontend
were restarted for live integration. Disposable test services were stopped after
verification; their containers were preserved.

## Commits and files

| Commit | Message | Files |
| --- | --- | --- |
| `f3e2dde` | `feat: add local Ollama inference infrastructure` | `.env.example`, `compose.yaml`, `docs/local-inference.md`, `src/rag/config.py`, `tests/test_config.py`, `tests/test_deployment.py` |
| `571b6c3` | `feat: migrate embedding and generation providers to Ollama` | `src/rag/api/routes.py`, `src/rag/embedding.py`, `src/rag/generation.py`, `src/rag/qa.py`, `tests/test_embedding.py`, `tests/test_evaluation_security.py`, `tests/test_hybrid_migration_postgres.py`, `tests/test_ollama.py`, `tests/test_qa.py`, `tests/test_qdrant.py` |
| `55774b5` | `feat: support local embedding index migration` | `docs/local-inference.md`, `src/rag/index_repository.py`, `src/rag/ingestion.py`, `src/rag/migrate_index.py`, `tests/conftest.py`, `tests/test_local_migration_postgres.py`, `tests/test_migrate_index.py` |
| Final test/docs commit (hash in final handover and `git log`) | `test: validate offline RAG and finalize deployment documentation` | `.env.example`, `.gitignore`, `Dockerfile.test`, `Dockerfile.test.dockerignore`, `RAG_SPEC.md`, `RAG_IMPLEMENTATION_PLAN.md`, `README.md`, `pyproject.toml`, `src/rag/config.py`, `src/rag/verify_local.py`, `benchmarks/secure_rag_eval.py`, `tests/test_config.py`, `tests/test_ollama.py`, `tests/test_ollama_live.py`, `tests/test_secure_rag_eval.py`, `docs/architecture.md`, `docs/grounded-generation.md`, `docs/initial-ingestion.md`, `docs/local-inference.md`, `docs/operations.md`, `docs/retrieval-search.md`, `docs/security.md`, `docs/synchronization.md`, this report |

## Decisions

- Ollama 0.13.5 is connected only to the internal RAG network and has no host
  inference port. Cloud features are disabled. Proxy environment variables and
  redirects are disabled in inference HTTP clients. There is no fallback.
- The standalone `ollama-local` container is stopped and preserved; its external
  model volume is reused. Models were not pulled again. PostgreSQL/Qdrant volumes
  and the Mock KB integration network were retained.
- The common HTTP transport/validation logic is shared. Native embed and chat
  schemas are distinct from the retained, explicitly selected legacy OpenRouter
  adapters. Optional legacy support does not require a credential in local mode.
- The actual `ModelAnswer` contract remains `status` plus evidence-bearing
  statements. Permissions, current-user checks, generation readiness and citation
  resolution remain authoritative in the backend. The system prompt is unchanged.
- Schema-2 fingerprint hashing is preserved; Ollama identity records provider,
  model, dimensions, prefixes, effective input limit and `float32-l2` output policy.
  Prefixes remain empty pending a Persian retrieval evaluation.
- Generation uses a 4096-token context and 512 output tokens. Whole authorized
  evidence is selected under a conservative serialized UTF-8 byte token bound.
  Truncation/context shifting and thinking are disabled through verified native
  runtime parameters. Completion and reported token counts are validated.
- Explicitly allocating a 32k embedding context reported about 5.3 GiB loaded
  memory. The corrected 4096-token context was measured at 1,414,783,616 bytes
  (about 1.32 GiB), with zero GPU bytes. The effective embedding context was corrected to 4096 and the index
  was safely rebuilt again because that setting is fingerprinted.
- Inference concurrency and loaded-model count are one; keep-alive is zero.
  There is no worker-priority scheduler. Pause bulk ingestion when interactive
  response times matter. Transient synchronization retries default to one.

## Verification

- Full suite with real disposable PostgreSQL 17 and Qdrant 1.12.6: **435 passed,
  2 skipped**. The skipped tests are the opt-in real-model tests, executed
  separately. Five dependency/deprecation and deliberate weak-test-key warnings
  remain; no test failures remain.
- Real-model offline suite: **2 passed in 32.78 seconds** on Docker's internal-only network,
  including local embeddings, structured generation, ingestion, dense/sparse/hybrid
  retrieval, QA and permission revocation. Mock KB integration responses in these
  tests are deterministic HTTPX doubles. This is separate from the live Mock KB
  check below.
- External TCP access from the inference network was actively probed and blocked.
  Ollama had only `rag-internal`, no gateway, no port binding, and zero GPU memory.
- Runtime images and the dedicated test image built successfully. Compose
  configuration, Python compilation, and `git diff --check` passed.
- The live Mock KB integration was used to rescan all **25 documents**. The
  authoritative checkpoint stayed **56**, with zero blocked changes. The final
  ready route has revision **8** and fingerprint:

  `28d17577a26e9cf238fbfa51807c7931a8bab88b69c73d12860ae7ff35291e83`

- The original OpenRouter collection remains intact with **45 points**. The
  intermediate local collection is also retained. New generations are isolated
  in the final compatible collection; historical PostgreSQL generations remain.
- The original database dump was restored into a scratch database and its
  25 ready documents verified. A Qdrant snapshot was restored into a scratch
  collection and all 45 points verified. Backups and the previous environment
  are retained with restricted permissions under
  `.local-backups/ollama-20261205/`, excluded from Git.
- Live authenticated dense/sparse/hybrid search returned 5/4/5 authorized hits.
  Live Persian QA returned HTTP 200, `generation_source:llm`, `status:partial`,
  and two backend-resolved citations. These checks exercised real Mock KB APIs,
  PostgreSQL, Qdrant, and Ollama. No source permission changes were made for the
  live check.
- All live health/readiness endpoints passed: `/health`, `/ready`, `/ready/index`,
  and `/ready/inference`.

The direct live QA response was structurally valid but combined onboarding
activities incorrectly. The short synthetic Persian probe also repeated its
question; the explicit English service-guide probe returned HTTP_429 correctly
but used `partial`. These observations establish a need for human review, not
successful attainment of the existing quality targets. Local inference does not
remove prompt injection or hallucination risks.

## Deployment, provisioning and reindexing

The complete executable procedures are in [local inference](local-inference.md).
For an already provisioned installation:

```bash
docker compose build api worker migrate
docker compose up -d
curl --fail http://127.0.0.1:8001/ready/inference
curl --fail http://127.0.0.1:8001/ready/index
docker compose run --rm --no-deps api python -m rag.verify_local
```

Do not repeat initial index migration on the already migrated VM. On another
existing installation, stop/drain consumers and writers, back up storage,
record `OLD_FP`, update the environment, and run:

```bash
docker compose run --rm --no-deps api rag-index-migrate pause \
  --from-fingerprint "$OLD_FP" --confirm-maintenance
docker compose run --rm --no-deps api rag-index-migrate reembed \
  --from-fingerprint "$OLD_FP" --confirm-maintenance
docker compose up -d api worker
# Wait for bootstrap scan and replay to complete, then:
docker compose exec -T api rag-index-migrate ready --confirm-maintenance
```

For provisioning, the runbook uses a disposable network-enabled Ollama container
with the same model volume and no published port. Pull only the selected models
there, stop it, then start Compose Ollama on the internal network. Provisioning
may use internet; normal inference does not. No automatic downloads occur.

## Environment and manual steps

The VM's ignored `.env` was updated only for inference settings and related
limits; unrelated credentials/settings were preserved. The previous file is
in the protected backup directory. Required settings are:

```dotenv
RAG_EMBEDDING_PROVIDER=ollama
RAG_EMBEDDING_MODEL=qwen3-embedding:0.6b
RAG_EMBEDDING_DIMENSIONS=1024
RAG_EMBEDDING_BATCH_SIZE=2
RAG_EMBEDDING_MODEL_MAX_INPUT_TOKENS=4096
RAG_GENERATION_PROVIDER=ollama
RAG_GENERATION_MODEL=qwen3:4b-instruct-2507-q4_K_M
RAG_OLLAMA_BASE_URL=http://ollama:11434
RAG_OLLAMA_MODEL_VOLUME=ollama_models
RAG_OLLAMA_NUM_CTX=4096
RAG_OLLAMA_NUM_THREAD=4
RAG_OLLAMA_KEEP_ALIVE_SECONDS=0
RAG_GENERATION_MAX_OUTPUT_TOKENS=512
RAG_GENERATION_TEMPERATURE=0.1
RAG_EMBEDDING_REQUEST_DEADLINE_SECONDS=120
RAG_SEARCH_DEADLINE_SECONDS=150
RAG_GENERATION_REQUEST_DEADLINE_SECONDS=270
RAG_QA_DEADLINE_SECONDS=420
RAG_INGESTION_TRANSIENT_MAX_RETRIES=1
```

Use the complete `.env.example` for phase timeouts and bounded retry settings.
Remove stale OpenRouter provider/model overrides and response-model identities.
OpenRouter credentials are unnecessary. Named model volumes avoid AlmaLinux
bind-mount/SELinux relabeling requirements. Backups contain sensitive data and
belong in protected durable backup storage according to local retention policy.

Mock KB's `backend/app/core/config.py:56` caps `rag_read_timeout_seconds` at 180
and defaults it to 130. Coordinate raising its cap (for example `le=600`), setting
`RAG_READ_TIMEOUT_SECONDS=450`, and passing that setting through its Compose
backend environment. Its current Compose configuration does not pass it through.
This cross-repository change was reported and was not made. Reverse proxies and
browser clients also need enough time for the 420-second QA budget. Until then,
a BFF request may time out before a direct RAG request completes.

Recommended next work is a human-reviewed Persian retrieval/QA evaluation,
status/abstention calibration, and a locally packaged tokenizer to use more of
the context safely. Retain previous collections and backups until verification
and the chosen retention period are complete; cleanup is never automatic.
