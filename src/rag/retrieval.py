"""Security-trimmed retrieval over the PostgreSQL-selected hybrid collection."""

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, field_validator
from sqlalchemy import select, tuple_

from rag.collection_routing import HYBRID, load_route
from rag.config import Settings
from rag.db import SessionLocal
from rag.embedding import create_embedding_provider, embedding_identity
from rag.index_models import (
    BootstrapStatus, DocumentState, GenerationStatus, IndexedDocument,
    IndexGeneration, IngestionBootstrap,
)
from rag.lexical import ANALYZER, encode
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBNotFoundError
from rag.mock_kb.models import DocumentKey, DocumentType
from rag.qdrant import create_qdrant_client, deterministic_point_id, valid_dense, validate_schema

Mode = Literal["dense", "sparse", "hybrid"]
ChunkId = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]


def _extraction_sources(value: object) -> list[str] | None:
    # Missing, empty, or malformed metadata is unknown, never implicitly native.
    # Reject the entire malformed field rather than exposing partial raw values.
    if not isinstance(value, (list, tuple)) or not value or not all(
        isinstance(item, str) and item in ("native", "ocr") for item in value
    ):
        return None
    return list(dict.fromkeys(value))


ExtractionSources = Annotated[
    list[Literal["native", "ocr"]] | None, BeforeValidator(_extraction_sources),
]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    mode: Mode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query is blank")
        return value


class SearchHit(BaseModel):
    document_type: DocumentType
    document_id: UUID
    chunk_id: ChunkId
    text: str
    title: str | None = None
    filename: str | None = None
    heading_path: list[str]
    page_number: int | None = None
    page_numbers: list[int] | None = None
    extraction_sources: ExtractionSources = None


class SearchResponse(BaseModel):
    mode: Mode
    results: list[SearchHit]


class SearchUnavailable(Exception):
    pass


class SearchUserDenied(Exception):
    pass


class CandidateIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_type: DocumentType
    document_id: UUID
    generation_id: UUID
    chunk_id: ChunkId
    source_version: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=255)]
    embedding_fingerprint: ChunkId
    sparse_analyzer: Literal[ANALYZER]

    @property
    def key(self):
        return self.document_type, self.document_id

    @property
    def point_id(self):
        return deterministic_point_id(self.generation_id, self.chunk_id)


IDENTITY_FIELDS = tuple(CandidateIdentity.model_fields)
EVIDENCE_FIELDS = (*IDENTITY_FIELDS, "text", "heading_path", "pdf_pages", "extraction_sources")


class Evidence(CandidateIdentity):
    text: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=100_000)]
    heading_path: list[Annotated[str, StringConstraints(strict=True)]]
    pdf_pages: list[Annotated[int, Field(strict=True, ge=1)]]
    extraction_sources: ExtractionSources = None


@dataclass(frozen=True)
class AuthorizedChunk:
    identity: CandidateIdentity
    hit: SearchHit


@dataclass(frozen=True)
class AuthorizedEvidence:
    baseline: tuple[str, int, UUID, int]
    fingerprint: str
    chunks: tuple[AuthorizedChunk, ...]


def _identity(point) -> CandidateIdentity:
    identity = CandidateIdentity.model_validate(point.payload)
    if UUID(str(point.id)) != identity.point_id:
        raise SearchUnavailable("candidate identity mismatch")
    return identity


def _rank_branch(response, limit: int) -> list[CandidateIdentity]:
    if not isinstance(response.points, list) or len(response.points) > limit:
        raise SearchUnavailable("invalid candidate response size")
    points = {}
    for point in response.points:
        identity = _identity(point)
        if type(point.score) not in (int, float) or not math.isfinite(point.score):
            raise SearchUnavailable("invalid candidate score")
        previous = points.get(identity.point_id)
        if previous is not None and previous[0] != identity:
            raise SearchUnavailable("conflicting candidate identities")
        if previous is None or point.score > previous[1]:
            points[identity.point_id] = (identity, point.score)
    return [identity for identity, _ in sorted(
        points.values(), key=lambda item: (-item[1], item[0].point_id),
    )]


def rank(branches: list[list[CandidateIdentity]], allowed: set, constant: int):
    scores = {}
    points = {}
    for branch in branches:
        seen = set()
        position = 0
        for candidate in branch:
            point_id = candidate.point_id
            if candidate not in allowed or point_id in seen:
                continue
            seen.add(point_id)
            position += 1
            points[point_id] = candidate
            scores[point_id] = scores.get(point_id, 0.0) + 1 / (constant + position)
    return [points[key] for key in sorted(scores, key=lambda key: (-scores[key], key))]


def _snapshot(settings, fingerprint, candidates=(), *, with_metadata=False):
    """Read routing, authorization barrier and active rows in one MVCC snapshot."""
    with SessionLocal() as session:
        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        route = load_route(session, settings.qdrant_collection, fingerprint)
        if route.phase != "ready" or route.layout_version != HYBRID:
            raise SearchUnavailable("index is gated")
        bootstrap = session.scalar(
            select(IngestionBootstrap).order_by(IngestionBootstrap.created_at.desc()).limit(1)
        )
        if bootstrap is None or bootstrap.status != BootstrapStatus.COMPLETE:
            raise SearchUnavailable("bootstrap state unavailable")
        keys = {key.key for key in candidates}
        active = {}
        if keys:
            columns = [
                IndexedDocument.document_type, IndexedDocument.source_id,
                IndexGeneration.id, IndexGeneration.source_version,
            ]
            if with_metadata:
                columns.append(IndexedDocument.source_metadata)
            rows = session.execute(
                select(*columns).select_from(IndexedDocument)
                .join(IndexGeneration, IndexGeneration.id == IndexedDocument.active_generation_id)
                .where(
                    tuple_(IndexedDocument.document_type, IndexedDocument.source_id).in_(keys),
                    IndexedDocument.state == DocumentState.READY,
                    IndexGeneration.status == GenerationStatus.ACTIVE,
                    IndexGeneration.document_id == IndexedDocument.id,
                    IndexGeneration.source_version == IndexedDocument.source_version,
                    IndexGeneration.embedding_fingerprint == fingerprint,
                    IndexGeneration.expected_chunk_count == IndexGeneration.indexed_chunk_count,
                )
            )
            by_key = {(kind, source_id): (generation, version, metadata)
                      for kind, source_id, generation, version, *metadata in rows}
            for candidate in candidates:
                matched = by_key.get(candidate.key)
                if matched is not None:
                    generation, version, metadata = matched
                    if (candidate.generation_id == generation
                            and candidate.source_version == version
                            and candidate.embedding_fingerprint == fingerprint):
                        active[candidate] = metadata[0] if metadata else {}
        return (route.collection_name, route.revision, bootstrap.id,
                bootstrap.authorization_checkpoint), active


def _qdrant(settings, operation: Callable):
    # Keep the client lifetime on the same thread, even if the request times out.
    client = create_qdrant_client(settings)
    try:
        return operation(client)
    finally:
        client.close()


def _candidates(client, collection, dimensions, queries, cancelled: Event):
    if cancelled.is_set():
        return []
    validate_schema(client, collection, dimensions, hybrid=True)
    branches = []
    known = {}
    for name, vector, limit in queries:
        if cancelled.is_set():
            return []
        if name == "lexical" and not vector.indices:
            branches.append([])
            continue
        branch = _rank_branch(client.query_points(
            collection_name=collection, using=name, query=vector, limit=limit,
            with_payload=list(IDENTITY_FIELDS), with_vectors=False,
        ), limit)
        for candidate in branch:
            if known.setdefault(candidate.point_id, candidate) != candidate:
                raise SearchUnavailable("candidate identity changed across branches")
        branches.append(branch)
    return branches


def _evidence(client, collection, selected):
    expected = {item.point_id: item for item in selected}
    found = {}
    for point in client.retrieve(
        collection_name=collection, ids=[str(point_id) for point_id in expected],
        with_payload=list(EVIDENCE_FIELDS),
        with_vectors=False,
    ):
        point_id = UUID(str(point.id))
        item = Evidence.model_validate(point.payload)
        candidate = CandidateIdentity.model_validate(item.model_dump(include=set(IDENTITY_FIELDS)))
        if point_id in found or expected.get(point_id) != candidate:
            raise SearchUnavailable("evidence identity mismatch")
        found[point_id] = item
    if found.keys() != expected.keys():
        raise SearchUnavailable("evidence coverage changed")
    return found


async def _check_user(kb, user_id):
    try:
        user = await kb.get_user(user_id)
    except MockKBNotFoundError:
        raise SearchUserDenied from None
    if user.id != user_id:
        raise SearchUnavailable("user identity mismatch")
    if not user.is_active:
        raise SearchUserDenied


async def _authorize(kb, user_id, candidates, batch_size):
    keys = sorted({item.key for item in candidates})
    allowed = set()
    for offset in range(0, len(keys), batch_size):
        batch = keys[offset:offset + batch_size]
        decisions = await kb.check_permissions(user_id, [
            DocumentKey(type=kind, id=source_id) for kind, source_id in batch
        ])
        if len(decisions) != len(batch) or {(item.type, item.id) for item in decisions} != set(batch):
            raise SearchUnavailable("permission responses do not match request")
        allowed.update((item.type, item.id) for item in decisions if item.allowed is True)
    return {item for item in candidates if item.key in allowed}


async def retrieve_evidence(settings: Settings, request: SearchRequest, user_id: UUID) -> AuthorizedEvidence:
    fingerprint = embedding_identity(settings).fingerprint
    baseline, _ = await asyncio.to_thread(_snapshot, settings, fingerprint)
    collection = baseline[0]
    async with MockKBClient(settings) as kb:
        await _check_user(kb, user_id)
        queries = []
        if request.mode in {"dense", "hybrid"}:
            provider = create_embedding_provider(settings)
            try:
                if provider.identity.fingerprint != fingerprint:
                    raise SearchUnavailable("embedding identity mismatch")
                dense = await provider.embed_query(request.query)
                if not valid_dense(dense, settings.embedding_dimensions):
                    raise SearchUnavailable("invalid query embedding")
            finally:
                await provider.aclose()
            queries.append(("dense", dense, settings.search_dense_candidates))
        if request.mode in {"sparse", "hybrid"}:
            sparse = encode(request.query, document=False)
            if (sparse.indices != sorted(set(sparse.indices))
                    or len(sparse.indices) != len(sparse.values)
                    or any(type(i) is not int or not 0 < i < 2**32 for i in sparse.indices)
                    or any(not math.isfinite(weight) or weight <= 0 for weight in sparse.values)):
                raise SearchUnavailable("invalid lexical query vector")
            queries.append(("lexical", sparse, settings.search_sparse_candidates))

        cancelled = Event()
        try:
            branches = await asyncio.to_thread(_qdrant, settings, lambda client: _candidates(
                client, collection, settings.embedding_dimensions, queries, cancelled,
            ))
        finally:
            cancelled.set()
        current, active = await asyncio.to_thread(
            _snapshot, settings, fingerprint, {item for branch in branches for item in branch},
        )
        if current != baseline:
            raise SearchUnavailable("routing or authorization changed")
        allowed = await _authorize(kb, user_id, active, settings.search_permission_batch_size)
        selected = rank(branches, allowed, settings.search_rrf_constant)[:request.top_k]
        evidence = await asyncio.to_thread(
            _qdrant, settings, lambda client: _evidence(client, collection, selected)
        ) if selected else {}
        if selected:
            # Revocations can precede their change-feed checkpoint. Check the
            # shortlisted documents again after the evidence fetch.
            await _check_user(kb, user_id)
            still_allowed = await _authorize(kb, user_id, selected, settings.search_permission_batch_size)
            selected = [item for item in selected if item in still_allowed]

    current, active = await asyncio.to_thread(
        _snapshot, settings, fingerprint, selected, with_metadata=True,
    )
    if current != baseline:
        raise SearchUnavailable("routing or authorization changed")
    results = []
    for item in selected:
        if item not in active:
            continue
        chunk = evidence[item.point_id]
        metadata = active[item]
        title = metadata.get("title") if item.document_type == DocumentType.PAGE else None
        filename = metadata.get("filename") if item.document_type == DocumentType.ATTACHMENT else None
        results.append(AuthorizedChunk(item, SearchHit(
            document_type=item.document_type, document_id=item.document_id, chunk_id=item.chunk_id,
            text=chunk.text, heading_path=chunk.heading_path,
            title=title if isinstance(title, str) else None,
            filename=filename if isinstance(filename, str) else None,
            page_number=chunk.pdf_pages[0] if len(chunk.pdf_pages) == 1 else None,
            page_numbers=chunk.pdf_pages if len(chunk.pdf_pages) > 1 else None,
            extraction_sources=chunk.extraction_sources,
        )))
    return AuthorizedEvidence(baseline, fingerprint, tuple(results))


async def search(settings: Settings, request: SearchRequest, user_id: UUID) -> SearchResponse:
    evidence = await retrieve_evidence(settings, request, user_id)
    return SearchResponse(mode=request.mode, results=[chunk.hit for chunk in evidence.chunks])


async def revalidate_evidence(settings: Settings, user_id: UUID, evidence: AuthorizedEvidence) -> None:
    candidates = {chunk.identity for chunk in evidence.chunks}
    try:
        async with MockKBClient(settings) as kb:
            await _check_user(kb, user_id)
            allowed = await _authorize(kb, user_id, candidates, settings.search_permission_batch_size)
    except SearchUserDenied:
        raise SearchUnavailable("evidence authorization changed") from None
    if allowed != candidates:
        raise SearchUnavailable("evidence authorization changed")
    current, active = await asyncio.to_thread(_snapshot, settings, evidence.fingerprint, candidates)
    if current != evidence.baseline or set(active) != candidates:
        raise SearchUnavailable("evidence consistency changed")
