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
