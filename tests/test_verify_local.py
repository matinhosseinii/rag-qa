"""Provisioning verification with mocked HTTP; no live models or services."""
import json

import httpx
import pytest

from rag import verify_local
from rag.config import Settings
from rag.embedding import embedding_identity


def mock_ollama(monkeypatch, runtime_version):
    settings = Settings(_env_file=None)
    calls, clients = [], []

    def handle(request):
        calls.append(request.url.path)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": runtime_version})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": settings.embedding_model, "digest": "synthetic-embedding"},
                {"name": settings.generation_model, "digest": "synthetic-generation"},
            ]})
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={
                "model": settings.embedding_model,
                "embeddings": [[1.] + [0.] * (settings.embedding_dimensions - 1)
                               for _ in body["input"]],
            })
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={
            "model": settings.generation_model, "done": True, "done_reason": "stop",
            "eval_count": 10, "prompt_eval_count": 512,
            "message": {"role": "assistant", "content": json.dumps({
                "status": "answered", "statements": [
                    {"text": "کد خطا HTTP_429 است.", "evidence_ids": ["E1"]},
                ],
            })},
        })

    client_class = httpx.AsyncClient

    def client(**kwargs):
        instance = client_class(**kwargs, transport=httpx.MockTransport(handle))
        clients.append(instance)
        return instance

    monkeypatch.setattr(verify_local.httpx, "AsyncClient", client)
    return settings, calls, clients


@pytest.mark.anyio
async def test_matching_runtime_completes_verification(monkeypatch):
    settings, calls, clients = mock_ollama(monkeypatch, verify_local.EXPECTED_OLLAMA_VERSION)
    result = await verify_local.verify(settings)
    assert result == {
        "status": "ok", "runtime": verify_local.EXPECTED_OLLAMA_VERSION,
        "dimensions": settings.embedding_dimensions,
        "embedding_fingerprint": embedding_identity(settings).fingerprint,
        "models": {settings.embedding_model: "synthetic-embedding",
                   settings.generation_model: "synthetic-generation"},
        "answer_status": "answered", "grounding_probe": True,
    }
    assert calls == ["/api/version", "/api/tags", "/api/embed", "/api/embed", "/api/chat"]
    assert all(client.is_closed for client in clients)


@pytest.mark.anyio
@pytest.mark.parametrize("runtime_version", ["0.13.5", "0.40.21", "0.40.23", "0.40.22-dev", "", None])
async def test_mismatched_runtime_stops_before_model_calls(monkeypatch, runtime_version):
    settings, calls, clients = mock_ollama(monkeypatch, runtime_version)
    with pytest.raises(ValueError, match=r"Expected pinned Ollama 0\.40\.22 runtime"):
        await verify_local.verify(settings)
    assert calls == ["/api/version"]
    assert all(client.is_closed for client in clients)
