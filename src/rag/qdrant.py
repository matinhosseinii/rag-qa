import asyncio
import uuid
from collections.abc import Sequence

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag.config import Settings, get_settings


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    configured = settings or get_settings()
    return QdrantClient(
        url=configured.qdrant_url,
        api_key=configured.qdrant_api_key,
        timeout=configured.qdrant_timeout_seconds,
    )


class QdrantIndexError(Exception):
    pass


class QdrantTransientError(QdrantIndexError):
    pass


def _operation_error(exc: Exception, message: str) -> QdrantIndexError:
    cause = exc.source if isinstance(exc, ResponseHandlingException) else exc
    if isinstance(cause, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError)):
        return QdrantTransientError(message)
    if isinstance(cause, UnexpectedResponse) and (
        cause.status_code in {408, 429} or 500 <= cause.status_code < 600
    ):
        return QdrantTransientError(message)
    return QdrantIndexError(message)


POINT_NAMESPACE = uuid.UUID("38776e9b-566e-5cc4-a9d5-bd2aa4dd63ed")


def deterministic_point_id(generation_id: uuid.UUID, chunk_id: str) -> uuid.UUID:
    return uuid.uuid5(POINT_NAMESPACE, f"{generation_id}:{chunk_id}")


class VersionedQdrantIndex:
    DENSE_VECTOR = "dense"

    def __init__(self, client: QdrantClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.collection_name: str | None = None

    async def ensure_collection(self, fingerprint: str) -> None:
        self.collection_name = f"{self.settings.qdrant_collection}_{fingerprint}"
        try:
            exists = await asyncio.to_thread(self.client.collection_exists, self.collection_name)
            if not exists:
                await asyncio.to_thread(
                    self.client.create_collection,
                    collection_name=self.collection_name,
                    vectors_config={self.DENSE_VECTOR: models.VectorParams(size=self.settings.embedding_dimensions, distance=models.Distance.COSINE)},
                )
            info = await asyncio.to_thread(self.client.get_collection, self.collection_name)
            vector = info.config.params.vectors[self.DENSE_VECTOR]
            if vector.size != self.settings.embedding_dimensions or vector.distance != models.Distance.COSINE:
                raise QdrantIndexError("Qdrant dense vector configuration mismatch")
            # Payload indexes also prepare Commit 6 filters; PostgreSQL remains authoritative.
            for field in ("document_type", "document_id", "generation_id", "embedding_fingerprint"):
                await asyncio.to_thread(
                    self.client.create_payload_index,
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
        except QdrantIndexError:
            raise
        except Exception as exc:
            raise _operation_error(exc, "Qdrant collection initialization failed") from exc

    async def upsert_chunks(
        self, *, document_type: str, document_id: uuid.UUID,
        generation_id: uuid.UUID, source_version: str, fingerprint: str,
        chunks: Sequence, vectors: Sequence[Sequence[float]],
        parser_version: str = "commit3-v1", chunker_version: str = "commit3-v1",
    ) -> None:
        if self.collection_name is None or not self.collection_name.endswith(fingerprint):
            raise QdrantIndexError("embedding fingerprint collection is not initialized")
        if len(chunks) != len(vectors):
            raise QdrantIndexError("chunk and vector cardinality mismatch")
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.settings.embedding_dimensions:
                raise QdrantIndexError("vector dimension mismatch")
            points.append(models.PointStruct(
                id=str(deterministic_point_id(generation_id, chunk.chunk_id)),
                vector={self.DENSE_VECTOR: list(vector)},
                payload={
                    "document_type": document_type,
                    "document_id": str(document_id),
                    "generation_id": str(generation_id),
                    "source_version": source_version,
                    "embedding_fingerprint": fingerprint,
                    "chunk_id": chunk.chunk_id,
                    "chunk_order": chunk.ordinal,
                    "text": chunk.text,
                    "heading_path": list(chunk.heading_path),
                    "pdf_pages": list(chunk.page_numbers),
                    "parser_version": parser_version,
                    "chunker_version": chunker_version,
                    "sparse_pending": True,
                },
            ))
        for start in range(0, len(points), self.settings.qdrant_upsert_batch_size):
            try:
                result = await asyncio.to_thread(
                    self.client.upsert,
                    collection_name=self.collection_name,
                    points=points[start:start + self.settings.qdrant_upsert_batch_size],
                    wait=True,
                )
                if str(result.status).lower().split(".")[-1] != "completed":
                    raise QdrantIndexError("Qdrant did not complete an upsert")
            except QdrantIndexError:
                raise
            except Exception as exc:
                raise _operation_error(exc, "Qdrant chunk upsert failed") from exc

    def _generation_filter(self, generation_id: uuid.UUID) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="generation_id", match=models.MatchValue(value=str(generation_id)))])

    async def verify_generation(
        self, generation_id: uuid.UUID, expected_chunk_ids: Sequence[str], fingerprint: str
    ) -> None:
        if self.collection_name is None or not self.collection_name.endswith(fingerprint):
            raise QdrantIndexError("embedding fingerprint collection is not initialized")
        try:
            count = await asyncio.to_thread(
                self.client.count,
                collection_name=self.collection_name,
                count_filter=self._generation_filter(generation_id), exact=True,
            )
            expected = {
                str(deterministic_point_id(generation_id, chunk_id)): chunk_id
                for chunk_id in expected_chunk_ids
            }
            if len(expected) != len(expected_chunk_ids):
                raise QdrantIndexError("expected chunk identities are not unique")
            if count.count != len(expected):
                raise QdrantIndexError("Qdrant generation point count mismatch")
            found: dict[str, str] = {}
            cursor = None
            while True:
                points, cursor = await asyncio.to_thread(
                    self.client.scroll,
                    collection_name=self.collection_name,
                    scroll_filter=self._generation_filter(generation_id),
                    limit=min(256, max(1, len(expected))), offset=cursor,
                    with_payload=True, with_vectors=False,
                )
                for point in points:
                    point_id = str(point.id)
                    payload = point.payload or {}
                    if (
                        payload.get("generation_id") != str(generation_id)
                        or payload.get("embedding_fingerprint") != fingerprint
                        or not isinstance(payload.get("chunk_id"), str)
                    ):
                        raise QdrantIndexError("Qdrant generation payload mismatch")
                    found[point_id] = payload["chunk_id"]
                if cursor is None:
                    break
            if found != expected:
                raise QdrantIndexError("Qdrant generation verification failed")
        except QdrantIndexError:
            raise
        except Exception as exc:
            raise _operation_error(exc, "Qdrant generation verification failed") from exc

    async def delete_generation(self, generation_id: uuid.UUID) -> None:
        if self.collection_name is None:
            raise QdrantIndexError("embedding fingerprint collection is not initialized")
        try:
            await asyncio.to_thread(
                self.client.delete,
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=self._generation_filter(generation_id)),
                wait=True,
            )
        except Exception as exc:
            raise QdrantIndexError("Qdrant generation cleanup failed") from exc

