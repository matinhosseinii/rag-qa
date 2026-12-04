from __future__ import annotations

import asyncio
import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from types import TracebackType

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rag.config import Settings


class EmbeddingError(Exception):
    """Safe base error; messages never contain credentials or input text."""

    code = "embedding_failed"


class EmbeddingAuthenticationError(EmbeddingError):
    code = "embedding_authentication_failed"


class EmbeddingRateLimitError(EmbeddingError):
    code = "embedding_rate_limited"

    def __init__(self, message: str, *, retry_after: str | None = None) -> None:
        super().__init__(message)
        # This is provider control metadata, never response content or credentials.
        self.retry_after = retry_after


class EmbeddingTimeoutError(EmbeddingError):
    code = "embedding_timeout"


class EmbeddingProviderUnavailableError(EmbeddingError):
    code = "embedding_provider_unavailable"


class EmbeddingInputError(EmbeddingError):
    code = "embedding_invalid_input"


class EmbeddingMalformedResponseError(EmbeddingError):
    code = "embedding_malformed_response"


class EmbeddingValidationError(EmbeddingError):
    code = "embedding_vector_validation_failed"


@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    fingerprint_schema_version: int
    provider: str
    model: str
    response_model: str
    dimensions: int
    encoding_format: str
    model_max_input_tokens: int
    conservative_max_input_characters: int
    document_prefix: str
    query_prefix: str

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


class EmbeddingProvider(ABC):
    identity: EmbeddingIdentity

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...

    @abstractmethod
    async def aclose(self) -> None: ...


class _EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    index: int = Field(ge=0)
    embedding: list[float]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = Field(min_length=1)
    data: list[_EmbeddingItem]


def embedding_identity(settings: Settings) -> EmbeddingIdentity:
    return EmbeddingIdentity(
        fingerprint_schema_version=2,
        provider="openrouter",
        model=settings.embedding_model,
        response_model=settings.embedding_response_model,
        dimensions=settings.embedding_dimensions,
        encoding_format="float",
        model_max_input_tokens=settings.embedding_model_max_input_tokens,
        conservative_max_input_characters=settings.embedding_max_input_characters,
        document_prefix=settings.embedding_document_prefix,
        query_prefix=settings.embedding_query_prefix,
    )


class OpenRouterEmbeddingProvider(EmbeddingProvider):
    """Bounded OpenRouter adapter. It performs exactly one HTTP attempt."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.identity = embedding_identity(settings)
        self._base_url = httpx.URL(str(settings.openrouter_base_url).rstrip("/") + "/")
        self._owns_client = http_client is None
        if http_client is not None and str(http_client.base_url).rstrip("/") != str(self._base_url).rstrip("/"):
            raise ValueError("Injected HTTP client base URL must match OpenRouter URL")
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(
                connect=settings.embedding_connect_timeout_seconds,
                read=settings.embedding_read_timeout_seconds,
                write=settings.embedding_write_timeout_seconds,
                pool=settings.embedding_pool_timeout_seconds,
            ),
            follow_redirects=False,
        )

    async def __aenter__(self) -> "OpenRouterEmbeddingProvider": return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, self.identity.document_prefix)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], self.identity.query_prefix))[0]

    async def _embed(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > self.settings.embedding_batch_size:
            raise EmbeddingInputError("embedding batch exceeds the configured limit")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingInputError("embedding inputs must be non-empty strings")
        inputs = [prefix + text for text in texts]
        if any(len(text) > self.settings.embedding_max_input_characters for text in inputs):
            raise EmbeddingInputError("embedding input exceeds the conservative character limit")
        if sum(len(text) for text in inputs) > self.settings.embedding_max_batch_characters:
            raise EmbeddingInputError("embedding batch exceeds the conservative character limit")
        payload = {
            "model": self.identity.model,
            "input": inputs,
            "encoding_format": self.identity.encoding_format,
            "dimensions": self.identity.dimensions,
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        if len(encoded) > self.settings.embedding_max_request_bytes:
            raise EmbeddingInputError("embedding request exceeds the byte limit")
        content = await self._post(encoded)
        try:
            decoded = json.loads(content)
            response = _EmbeddingResponse.model_validate(decoded)
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            raise EmbeddingMalformedResponseError("OpenRouter returned a malformed embedding response") from exc
        if response.model != self.identity.response_model:
            raise EmbeddingValidationError("OpenRouter returned a different embedding model identity")
        return self._ordered_vectors(response.data, len(inputs))

    async def _post(self, encoded: bytes) -> bytes:
        headers = {
            "Authorization": "Bearer " + self.settings.openrouter_api_key.get_secret_value(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            async with asyncio.timeout(self.settings.embedding_request_deadline_seconds):
                async with self._client.stream("POST", "embeddings", headers=headers, content=encoded) as response:
                    self._raise_for_status(response)
                    content = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                        if len(content) + len(chunk) > self.settings.embedding_max_response_bytes:
                            raise EmbeddingMalformedResponseError("OpenRouter embedding response exceeded the size limit")
                        content.extend(chunk)
                    return bytes(content)
        except EmbeddingError:
            raise
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise EmbeddingTimeoutError("OpenRouter embedding request timed out") from exc
        except httpx.RequestError as exc:
            raise EmbeddingProviderUnavailableError("OpenRouter embedding provider is unavailable") from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300: return
        if status in {401, 403}:
            raise EmbeddingAuthenticationError("OpenRouter rejected embedding authentication")
        if status == 429:
            raise EmbeddingRateLimitError(
                "OpenRouter embedding rate limit exceeded",
                retry_after=response.headers.get("retry-after"),
            )
        if status >= 500:
            raise EmbeddingProviderUnavailableError("OpenRouter embedding provider is unavailable")
        raise EmbeddingMalformedResponseError(f"OpenRouter rejected the embedding request with HTTP {status}")

    def _ordered_vectors(self, items: Sequence[_EmbeddingItem], expected_count: int) -> list[list[float]]:
        by_index: dict[int, list[float]] = {}
        for item in items:
            if item.index in by_index:
                raise EmbeddingMalformedResponseError("OpenRouter returned a duplicate embedding index")
            by_index[item.index] = item.embedding
        if set(by_index) != set(range(expected_count)):
            raise EmbeddingMalformedResponseError("OpenRouter embedding indices do not match request ordering")
        vectors = [by_index[index] for index in range(expected_count)]
        for vector in vectors:
            if len(vector) != self.identity.dimensions:
                raise EmbeddingValidationError("embedding vector dimension mismatch")
            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingValidationError("embedding vector contains non-finite values")
        return vectors

def create_embedding_provider(settings: Settings, *, http_client: httpx.AsyncClient | None = None) -> EmbeddingProvider:
    if settings.embedding_provider == "openrouter":
        return OpenRouterEmbeddingProvider(settings, http_client=http_client)
    raise ValueError("unsupported embedding provider")
