import json

import httpx
import pytest
from pydantic import ValidationError

from rag.config import Settings
from rag.embedding import (
    EmbeddingAuthenticationError,
    EmbeddingInputError,
    EmbeddingMalformedResponseError,
    EmbeddingProviderUnavailableError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingValidationError,
    OpenRouterEmbeddingProvider,
    create_embedding_provider,
)


def settings(**values) -> Settings:
    defaults = dict(
        embedding_provider="openrouter",
        postgres_host="db",
        postgres_database="rag",
        postgres_user="rag",
        postgres_password="secret",
        openrouter_api_key="sk-or-v1-test-key-at-least-twenty-characters",
        embedding_model="test/embedding:free",
        embedding_response_model="test/embedding",
        embedding_dimensions=3,
        embedding_batch_size=4,
        embedding_max_input_characters=20,
        embedding_max_batch_characters=40,
        embedding_max_request_bytes=1024,
    )
    defaults.update(values)
    return Settings(_env_file=None, **defaults)


def response(model="test/embedding", data=None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": model,
            "data": data
            if data is not None
            else [
                {"object": "embedding", "index": 1, "embedding": [0.0, 1.0, 0.0]},
                {"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0]},
            ],
        },
    )


def provider(handler, **values) -> OpenRouterEmbeddingProvider:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://openrouter.ai/api/v1/",
    )
    return OpenRouterEmbeddingProvider(settings(**values), http_client=client)


@pytest.mark.anyio
async def test_valid_response_is_ordered_and_request_is_not_truncated() -> None:
    observed = {}
    def handler(request):
        observed["authorization"] = request.headers["authorization"]
        observed["body"] = json.loads(request.content)
        return response()
    embeddings = provider(handler)
    vectors = await embeddings.embed_documents(["first text", "second text"])
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert observed["body"]["input"] == ["first text", "second text"]
    assert observed["body"]["model"] == "test/embedding:free"
    assert observed["authorization"].startswith("Bearer sk-or-v1-")


def test_provider_and_free_model_are_explicit_and_never_fallback() -> None:
    configured = settings(
        embedding_model="chosen/model:free",
        embedding_response_model="chosen/model",
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response()),
        base_url="https://openrouter.ai/api/v1/",
    )
    embeddings = create_embedding_provider(configured, http_client=client)
    assert embeddings.identity.provider == "openrouter"
    assert embeddings.identity.model == "chosen/model:free"
    assert embeddings.identity.response_model == "chosen/model"
    assert embeddings.identity.fingerprint_schema_version == 2


@pytest.mark.anyio
async def test_verified_free_route_accepts_explicit_canonical_response_model() -> None:
    requested = "nvidia/nemotron-3.5-embed-1b:free"
    returned = "nvidia/nemotron-3.5-embed-1b"
    observed = {}

    def handler(request):
        observed["model"] = json.loads(request.content)["model"]
        return response(
            model=returned,
            data=[{"index": 0, "embedding": [0.0] * 2048}],
        )

    embeddings = provider(
        handler,
        embedding_model=requested,
        embedding_response_model=returned,
        embedding_dimensions=2048,
    )

    vector = await embeddings.embed_query("verified input")

    assert observed["model"] == requested
    assert len(vector) == 2048
    assert embeddings.identity.model == requested
    assert embeddings.identity.response_model == returned


@pytest.mark.anyio
@pytest.mark.parametrize(
    "unexpected",
    [
        "nvidia/nemotron-3.5-embed-1b:free",
        "nvidia/nemotron-3.5-embed-1b-alias",
        "paid/fallback-model",
    ],
)
async def test_verified_route_rejects_unconfigured_response_identity(unexpected) -> None:
    embeddings = provider(
        lambda request: response(
            model=unexpected,
            data=[{"index": 0, "embedding": [0.0] * 2048}],
        ),
        embedding_model="nvidia/nemotron-3.5-embed-1b:free",
        embedding_response_model="nvidia/nemotron-3.5-embed-1b",
        embedding_dimensions=2048,
    )

    with pytest.raises(EmbeddingValidationError, match="model identity"):
        await embeddings.embed_query("verified input")


def test_missing_or_invalid_api_key_is_rejected(monkeypatch) -> None:
    monkeypatch.delenv("RAG_OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_provider="openrouter", postgres_host="db", postgres_database="rag", postgres_user="rag", postgres_password="secret")
    with pytest.raises(ValidationError):
        settings(openrouter_api_key="short")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "error"),
    [(401, EmbeddingAuthenticationError), (403, EmbeddingAuthenticationError), (429, EmbeddingRateLimitError), (503, EmbeddingProviderUnavailableError)],
)
async def test_provider_http_failures_are_typed(status, error) -> None:
    embeddings = provider(lambda request: httpx.Response(status))
    with pytest.raises(error):
        await embeddings.embed_query("query")


@pytest.mark.anyio
async def test_rate_limit_preserves_retry_after_without_retrying() -> None:
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "7"})

    embeddings = provider(handler)
    with pytest.raises(EmbeddingRateLimitError) as raised:
        await embeddings.embed_query("query")

    assert raised.value.retry_after == "7"
    assert len(calls) == 1


@pytest.mark.anyio
async def test_timeout_and_network_unavailability_are_typed() -> None:
    timeout_provider = provider(lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("timeout", request=request)))
    with pytest.raises(EmbeddingTimeoutError):
        await timeout_provider.embed_query("query")
    unavailable = provider(lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline", request=request)))
    with pytest.raises(EmbeddingProviderUnavailableError):
        await unavailable.embed_query("query")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": [1.0, 0.0, 0.0]}],
        [{"index": 0, "embedding": [1.0, 0.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0, 0.0]}],
        [{"index": 0, "embedding": [1.0, 0.0, 0.0]}, {"index": 2, "embedding": [0.0, 1.0, 0.0]}],
    ],
)
async def test_missing_duplicate_or_unexpected_indices_fail(data) -> None:
    embeddings = provider(lambda request: response(data=data))
    with pytest.raises(EmbeddingMalformedResponseError):
        await embeddings.embed_documents(["one", "two"])


@pytest.mark.anyio
async def test_malformed_and_oversized_responses_fail() -> None:
    malformed = provider(lambda request: httpx.Response(200, content=b"not-json"))
    with pytest.raises(EmbeddingMalformedResponseError):
        await malformed.embed_query("one")
    oversized = provider(
        lambda request: response(data=[{"index": 0, "embedding": [1.0, 0.0, 0.0]}]),
        embedding_max_response_bytes=10,
    )
    with pytest.raises(EmbeddingMalformedResponseError, match="size"):
        await oversized.embed_query("one")


@pytest.mark.anyio
async def test_wrong_model_dimensions_and_nonfinite_vectors_fail() -> None:
    wrong_model = provider(lambda request: response(model="paid/fallback"))
    with pytest.raises(EmbeddingValidationError, match="model identity"):
        await wrong_model.embed_documents(["one", "two"])
    wrong_dimensions = provider(lambda request: response(data=[{"index": 0, "embedding": [1.0]}]))
    with pytest.raises(EmbeddingValidationError, match="dimension"):
        await wrong_dimensions.embed_query("one")
    for token in (b"NaN", b"Infinity", b"-Infinity"):
        raw_response = (
            b'{"model":"test/embedding","data":['
            b'{"index":0,"embedding":[' + token + b',0.0,0.0]}]}'
        )
        nonfinite = provider(
            lambda request, content=raw_response: httpx.Response(
                200,
                content=content,
                headers={"content-type": "application/json"},
            )
        )
        with pytest.raises(EmbeddingValidationError, match="non-finite"):
            await nonfinite.embed_query("one")


@pytest.mark.anyio
async def test_batch_character_and_byte_limits_fail_before_http() -> None:
    calls = []
    embeddings = provider(lambda request: calls.append(request) or response())
    with pytest.raises(EmbeddingInputError, match="batch"):
        await embeddings.embed_documents(["a", "b", "c", "d", "e"])
    with pytest.raises(EmbeddingInputError, match="input"):
        await embeddings.embed_query("x" * 21)
    with pytest.raises(EmbeddingInputError, match="batch"):
        await embeddings.embed_documents(["x" * 20, "y" * 20, "z"])
    byte_limited = provider(lambda request: calls.append(request) or response(), embedding_max_request_bytes=50)
    with pytest.raises(EmbeddingInputError, match="byte"):
        await byte_limited.embed_query("valid")
    assert calls == []


@pytest.mark.anyio
async def test_no_automatic_retry_or_paid_fallback() -> None:
    calls = []
    def handler(request):
        calls.append(json.loads(request.content)["model"])
        return httpx.Response(429)
    embeddings = provider(handler, embedding_model="selected/free:free")
    with pytest.raises(EmbeddingRateLimitError):
        await embeddings.embed_query("one")
    assert calls == ["selected/free:free"]


def test_fingerprint_changes_with_model_dimensions_and_request_configuration() -> None:
    base = provider(lambda request: response())
    changed_model = provider(
        lambda request: response(model="other/model"),
        embedding_model="other/model:free",
        embedding_response_model="other/model",
    )
    changed_response_model = provider(
        lambda request: response(model="test/alternate"),
        embedding_response_model="test/alternate",
    )
    changed_dimensions = provider(lambda request: response(), embedding_dimensions=4)
    changed_limit = provider(lambda request: response(), embedding_max_input_characters=19)
    assert len({base.identity.fingerprint, changed_model.identity.fingerprint, changed_response_model.identity.fingerprint, changed_dimensions.identity.fingerprint, changed_limit.identity.fingerprint}) == 5
