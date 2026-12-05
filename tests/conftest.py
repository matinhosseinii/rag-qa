import os

import pytest


TEST_SETTINGS = {
    "RAG_EMBEDDING_PROVIDER": "ollama",
    "RAG_EMBEDDING_RESPONSE_MODEL": "qwen3-embedding:0.6b",
    "RAG_EMBEDDING_MODEL": "qwen3-embedding:0.6b",
    "RAG_EMBEDDING_DIMENSIONS": "1024",
    "RAG_EMBEDDING_BATCH_SIZE": "2",
    "RAG_GENERATION_PROVIDER": "ollama",
    "RAG_GENERATION_MODEL": "qwen3:4b-instruct-2507-q4_K_M",
    "RAG_POSTGRES_HOST": "localhost",
    "RAG_POSTGRES_DATABASE": "rag_test",
    "RAG_POSTGRES_USER": "rag_test",
    "RAG_POSTGRES_PASSWORD": "test-only-password",
    "RAG_MOCK_KB_BASE_URL": "http://mock-kb.test",
    "RAG_MOCK_KB_SERVICE_TOKEN": "test-service-token-at-least-32-characters",
    "RAG_MOCK_KB_ALLOW_INSECURE_HTTP": "true",
    "RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS": "test-webhook-secret-at-least-32-characters",
    "RAG_IDENTITY_JWT_SECRET": "test-identity-secret-at-least-32-characters",
    "RAG_IDENTITY_JWT_ISSUER": "mock-kb-bff",
    "RAG_IDENTITY_JWT_AUDIENCE": "secure-rag",
    "RAG_OPENROUTER_API_KEY": "sk-or-v1-test-key-at-least-twenty-characters",
}

for name, value in TEST_SETTINGS.items():
    os.environ.setdefault(name, value)


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "anyio: run an async test with AnyIO")

@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
