# Secure Confluence RAG

Commit 1 foundation for an independent FastAPI RAG API, ingestion worker, PostgreSQL persistence, and Qdrant connectivity. Ingestion, retrieval, authentication, embeddings, and generation are intentionally not implemented yet.

## Manual setup

Python 3.12+, PostgreSQL, and Qdrant are required for local development.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

Edit `.env` and replace the placeholder password. The `RAG_POSTGRES_*` variables are the single source of database configuration for both the application and Compose. For processes running outside Compose, set `RAG_POSTGRES_HOST` and `RAG_QDRANT_URL` to hosts reachable from your machine (normally `localhost`). Passwords may contain URL-special characters such as `%`, `@`, `/`, or `:`; the application constructs and escapes the SQLAlchemy URL.

## Migrations

Apply the empty baseline after PostgreSQL is available and before starting the services:

```bash
alembic upgrade head
```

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

The Compose stack expects the configurable external integration network to exist. PostgreSQL and Qdrant are attached only to the private internal network and do not publish host ports.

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

To additionally check a dedicated PostgreSQL test database, provide its full test-only URL. This test is explicitly skipped when the variable is absent and fails normally if a configured database cannot be reached:

```bash
RAG_TEST_DATABASE_URL='postgresql+psycopg://user:password@localhost:5432/rag_test' pytest
```

