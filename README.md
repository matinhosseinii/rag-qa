# Secure Confluence RAG

The Commit 6 indexing infrastructure uses an operator-controlled sibling
collection migration. See [the hybrid index migration runbook](docs/hybrid-index-migration.md)
before starting a routing-aware worker against an existing dense index.
The [internal search API](docs/retrieval-search.md) documents authenticated
dense, sparse, and hybrid retrieval and its authorization checks.
The [grounded QA guide](docs/grounded-generation.md) covers single-turn
generation, citations, abstention, and synthetic-only provider use.
The [conversation API guide](docs/conversations.md) covers persistent turns,
follow-ups, and live authorization of administrative history.
The [evaluation guide](docs/evaluation.md) covers the seeded retrieval benchmark,
opt-in answer review, and isolated security regression suite.

## Parser dependencies

PyMuPDF is the production MVP PDF parser and is installed with the normal
application dependencies. Docling, PyTorch, torchvision, and their model
artifacts are benchmark-only dependencies; install them only through the
separate `benchmark` optional dependency group and CPU-only procedure in
`benchmarks/pdf_parsers/README.md`.

Commit 5 adds a signed notification-only webhook and continuous, PostgreSQL-
serialized change-feed synchronization on top of Commit 4's immutable indexing
lifecycles. See [docs/synchronization.md](docs/synchronization.md).

Commit 2 adds a backend-only asynchronous Mock KB integration client and verification of short-lived BFF identity assertions. It does not expose integration credentials or add browser-facing authentication endpoints.

## Manual setup

Python 3.12+, PostgreSQL, and Qdrant are required for local development.

The Qdrant compatibility baseline is server `1.12.6` with Python client
`1.12.1`. Commit 4 uses only the 1.12 client surface: named dense vectors,
collection inspection/creation, keyword payload indexes, point upserts,
filter/count/scroll verification, and filter-based deletion. Changing the Python
client does not require recreating collections or modifying the
`rag-qa-1_qdrant-data` volume. The Compose server image remains pinned separately.

Normal runtime embeddings use HTTPX and require no PyTorch, CUDA, local model,
or model-volume setup. Docling and its heavyweight dependencies remain confined
to the independent `benchmark` optional group.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

Edit `.env` and replace the placeholder password. The `RAG_POSTGRES_*` variables are the single source of database configuration for both the application and Compose. For processes running outside Compose, set `RAG_POSTGRES_HOST` and `RAG_QDRANT_URL` to hosts reachable from your machine (normally `localhost`). Passwords may contain URL-special characters such as `%`, `@`, `/`, or `:`; the application constructs and escapes the SQLAlchemy URL.

Set `RAG_OPENROUTER_API_KEY`, then verify the configured embedding model's
current price, availability, dimensions, and limits in OpenRouter before starting
ingestion. A `:free` suffix is an explicit selection, not a guarantee of continued
zero cost or availability. The worker never falls back to another model.

Also replace `RAG_MOCK_KB_SERVICE_TOKEN`, `RAG_IDENTITY_JWT_SECRET`, and
`RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS` with independently generated secrets. The
service token and webhook keys are backend-only. HTTPS is required unless
`RAG_MOCK_KB_ALLOW_INSECURE_HTTP=true` is explicitly set in development.

The local MVP identity assertion algorithm is fixed to HS256; both backends must share the JWT secret and agree on issuer and audience. Assertions must include `sub`, `iss`, `aud`, `exp`, `iat`, and `jti`, may live for at most 60 seconds, and must use a UUID subject. Only the verified UUID subject is retained. The MVP supports one active HS256 key, so rotation currently requires a coordinated configuration change and service restart. `jti` is validated as required but single-use replay tracking is deferred; a captured assertion can be reused until its short expiration.

Mock KB JSON, Markdown, and PDF response sizes and all HTTP timeout phases are bounded through the corresponding `RAG_MOCK_KB_*` settings. The ingestion worker passes fetched content directly to the existing parsers and stores document bodies only in the versioned Qdrant chunk payloads, not PostgreSQL.

## Migrations

Apply the empty baseline after PostgreSQL is available and before starting the services:

```bash
alembic upgrade head
```

Start continuous ingestion with `rag-worker`. It resumes bootstrap when needed,
then responds to durable webhook wake-ups and periodically reconciles missed
notifications. It never advances past a failed change event. No Mock KB database
or object store access is used.

## Run locally

Terminal 1:

```bash
uvicorn rag.main:app --reload
```

Terminal 2:

```bash
source .venv/bin/activate
rag-worker
```

`GET http://localhost:8000/health` is a process liveness check. `GET http://localhost:8000/ready` checks PostgreSQL and Qdrant with bounded timeouts and returns HTTP 503 when either is unavailable. Stop the worker with `Ctrl-C`; it handles `SIGINT` and `SIGTERM` gracefully.

## Run with Docker Compose

The Compose stack expects the configurable external integration network to exist.
Both `api` and `worker` join it: Mock KB posts to the API service and the worker
calls Mock KB by its Compose DNS name. PostgreSQL and Qdrant remain private.

```bash
cp .env.example .env
docker network create "$(sed -n 's/^RAG_EXTERNAL_NETWORK=//p' .env)"
docker compose build
docker compose up -d
curl --fail http://localhost:8000/health
curl --fail http://localhost:8000/ready
docker compose ps --all
docker compose logs -f api worker
```

Compose runs the `migrate` one-shot service after PostgreSQL becomes healthy. API and worker startup requires that migration to complete successfully and that Qdrant is healthy. PostgreSQL and Qdrant retain data in named volumes across normal restarts and `docker compose down`; do not pass `--volumes` unless you intend to delete that data.

## Tests

```bash
pytest
```

The normal suite uses no external services. It checks required configuration and URL escaping, liveness/readiness behavior, database engine/session construction, Qdrant client configuration, and worker shutdown.

The standalone Persian PDF parser benchmark has separate dependencies and preparation instructions in [benchmarks/pdf_parsers/README.md](benchmarks/pdf_parsers/README.md). It requires pre-downloaded Docling artifacts and never enables OCR or runtime model downloads.

To additionally check a dedicated PostgreSQL test database, provide its full test-only URL. This test is explicitly skipped when the variable is absent and fails normally if a configured database cannot be reached:

```bash
RAG_TEST_DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/rag_test' pytest
```

