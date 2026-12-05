"""Operator-controlled maintenance-window migration of the Qdrant index."""

import argparse
import asyncio
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from qdrant_client import models
from sqlalchemy import select, text

from rag.collection_routing import HYBRID, LEGACY, RoutingError, collection_name, load_route, transition
from rag.config import get_settings
from rag.db import create_session_factory
from rag.embedding import embedding_identity
from rag.index_models import (
    BootstrapStatus, ChangeFeedFailure, CollectionRoute, DocumentState, GenerationStatus,
    IndexedDocument, IndexGeneration, IngestionBootstrap,
)
from rag.lexical import ANALYZER, encode
from rag.index_repository import IndexRepository
from rag.mock_kb.client import MockKBClient
from rag.qdrant import (
    PAYLOAD_INDEXES, create_qdrant_client, deterministic_point_id, sparse_matches,
    valid_dense, validate_schema,
)
from rag.worker import synchronization_connection


@dataclass(frozen=True)
class Generation:
    id: UUID
    kind: str
    source_id: UUID
    version: str
    count: int


def require(condition, message):
    if not condition:
        raise RoutingError(message)


def manifest(session, fingerprint):
    rows = session.execute(
        select(IndexedDocument, IndexGeneration)
        .outerjoin(IndexGeneration, IndexGeneration.id == IndexedDocument.active_generation_id)
        .where(IndexedDocument.state == DocumentState.READY)
        .order_by(IndexedDocument.id)
        .execution_options(populate_existing=True)
    )
    result = []
    for doc, gen in rows:
        require(
            gen is not None and gen.document_id == doc.id and gen.status == GenerationStatus.ACTIVE
            and gen.source_version == doc.source_version and gen.embedding_fingerprint == fingerprint
            and gen.expected_chunk_count == gen.indexed_chunk_count,
            f"Inconsistent active generation for document {doc.id}",
        )
        result.append(Generation(gen.id, doc.document_type, doc.source_id, gen.source_version, gen.indexed_chunk_count))
    return result


def checkpoint(session):
    bootstrap = session.scalar(
        select(IngestionBootstrap).order_by(IngestionBootstrap.created_at.desc())
        .limit(1).execution_options(populate_existing=True)
    )
    require(bootstrap is not None and bootstrap.status == BootstrapStatus.COMPLETE,
            "Completed bootstrap required")
    return (bootstrap.id, bootstrap.durable_checkpoint, bootstrap.authorization_checkpoint,
            bootstrap.completed_at)


def create_target(client, name, dimensions, *, require_absent=False):
    exists = client.collection_exists(name)
    require(not (require_absent and exists),
            f"Fresh hybrid target already exists: {name}; inspect routing and collection before recovery")
    if not exists:
        require(client.create_collection(
            name, vectors_config={"dense": models.VectorParams(size=dimensions, distance=models.Distance.COSINE)},
            sparse_vectors_config={"lexical": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        ), "Target creation failed")
    # Validate vector schema before making any changes to a preexisting target.
    info = client.get_collection(name)
    dense = info.config.params.vectors
    sparse = info.config.params.sparse_vectors or {}
    require(isinstance(dense, dict) and set(dense) == {"dense"}
            and dense["dense"].size == dimensions and dense["dense"].distance == models.Distance.COSINE
            and set(sparse) == {"lexical"} and sparse["lexical"].modifier == models.Modifier.IDF,
            "Incompatible staging collection")
    for field in PAYLOAD_INDEXES:
        if field not in info.payload_schema:
            require(client.create_payload_index(
                name, field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
            ).status == models.UpdateStatus.COMPLETED, "Payload index creation incomplete")
    validate_schema(client, name, dimensions, hybrid=True)


def validate_point(point, generation, fingerprint, dimensions):
    payload = point.payload or {}
    chunk_id = payload.get("chunk_id")
    require(
        isinstance(chunk_id, str) and bool(chunk_id)
        and str(point.id) == str(deterministic_point_id(generation.id, chunk_id))
        and payload.get("document_id") == str(generation.source_id)
        and payload.get("document_type") == generation.kind
        and payload.get("generation_id") == str(generation.id)
        and payload.get("source_version") == generation.version
        and payload.get("embedding_fingerprint") == fingerprint
        and isinstance(payload.get("text"), str) and bool(payload["text"].strip())
        and type(payload.get("chunk_order")) is int and payload["chunk_order"] >= 0
        and isinstance(payload.get("heading_path"), list)
        and all(isinstance(item, str) for item in payload["heading_path"])
        and isinstance(payload.get("pdf_pages"), list)
        and all(type(page) is int and page >= 1 for page in payload["pdf_pages"])
        and (generation.kind != "attachment" or bool(payload["pdf_pages"]))
        and all(isinstance(payload.get(key), str) and payload[key]
                for key in ("parser_version", "chunker_version"))
        and isinstance(point.vector, dict) and valid_dense(point.vector.get("dense"), dimensions),
        f"Invalid point in generation {generation.id}",
    )


def scan_generation(client, name, generation, limit):
    offset = None
    count = 0
    seen = set()
    query = models.Filter(must=[models.FieldCondition(
        key="generation_id", match=models.MatchValue(value=str(generation.id)),
    )])
    while True:
        points, next_offset = client.scroll(
            name, scroll_filter=query, offset=offset, limit=limit,
            with_payload=True, with_vectors=True,
        )
        for point in points:
            require(str(point.id) not in seen, "Duplicate point during scroll")
            seen.add(str(point.id))
        count += len(points)
        require(count <= generation.count, "Unexpected generation point count")
        yield points
        if next_offset is None:
            break
        require(points and next_offset != offset, "Non-advancing point scroll")
        offset = next_offset
    require(count == generation.count, f"Incomplete generation {generation.id}")


def target_payload(point):
    return {**point.payload, "sparse_pending": False, "sparse_analyzer": ANALYZER}


def copy_and_verify(session, client, source, target, active, fingerprint, settings):
    total = 0
    sample = None
    args = (fingerprint, settings.embedding_dimensions)
    for gen in active:
        for points in scan_generation(client, source, gen, settings.qdrant_upsert_batch_size):
            batch = []
            for point in points:
                validate_point(point, gen, *args)
                batch.append(models.PointStruct(
                    id=point.id, payload=target_payload(point),
                    vector={"dense": point.vector["dense"], "lexical": encode(point.payload["text"])},
                ))
            if not batch:
                continue
            session.execute(text("SELECT 1"))  # Check the fenced connection before each write.
            result = client.upsert(target, points=batch, wait=True)
            require(result.status == models.UpdateStatus.COMPLETED, "Target write incomplete")
            observed = {str(p.id): p for p in client.retrieve(
                target, ids=[p.id for p in batch], with_payload=True, with_vectors=True,
            )}
            require(set(observed) == {str(p.id) for p in batch}, "Target point IDs mismatch")
            for expected in batch:
                actual = observed[str(expected.id)]
                validate_point(actual, gen, *args)
                require(actual.payload == expected.payload, "Target payload mismatch")
                require(all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
                            for a, b in zip(actual.vector["dense"], expected.vector["dense"])),
                        "Target dense vector changed")
                require(sparse_matches(actual.vector.get("lexical"), expected.vector["lexical"]),
                        "Target sparse vector mismatch")
                sample = actual
            total += len(batch)
    require(client.count(target, exact=True).count == total, "Unexpected points in target")
    probe(client, target, sample, settings.embedding_dimensions)


def probe(client, name, sample, dimensions):
    query_filter = models.Filter(must=[models.HasIdCondition(has_id=[sample.id] if sample else [])])
    for field, query in (
        ("dense", sample.vector["dense"] if sample else [1.0] + [0.0] * (dimensions - 1)),
        ("lexical", sample.vector["lexical"] if sample else models.SparseVector(indices=[0], values=[1.])),
    ):
        hits = client.query_points(name, using=field, query=query, query_filter=query_filter,
                                   limit=1, with_payload=False).points
        require([str(hit.id) for hit in hits] == ([str(sample.id)] if sample else []),
                f"{field} probe returned unexpected results")


def verify_active(client, name, active, fingerprint, settings, *, hybrid):
    validate_schema(client, name, settings.embedding_dimensions, hybrid=hybrid)
    sample = None
    for gen in active:
        for points in scan_generation(client, name, gen, settings.qdrant_upsert_batch_size):
            for point in points:
                validate_point(point, gen, fingerprint, settings.embedding_dimensions)
                if hybrid:
                    require(point.payload.get("sparse_analyzer") == ANALYZER
                            and sparse_matches(point.vector.get("lexical"), encode(point.payload["text"])),
                            "Active generation has invalid sparse coverage")
                    sample = point
    if hybrid:
        probe(client, name, sample, settings.embedding_dimensions)


async def require_replay_boundary(settings, after):
    async with MockKBClient(settings) as kb:
        page = await kb.get_changes(after=after, limit=1)
    require(not page.items and page.checkpoint == page.next_after == after,
            "Change feed still has unreconciled events")


def reembed(session, client, settings, fingerprint, source_fingerprint):
    require(source_fingerprint is not None and re.fullmatch(r"[0-9a-f]{64}", source_fingerprint),
            "Re-embedding requires --from-fingerprint with the exact old fingerprint")
    require(source_fingerprint != fingerprint, "Source and target embedding identities are equal")
    route = session.get(CollectionRoute, 1)
    require(route is not None, "Existing routing required; use init-hybrid for a fresh installation")
    # A successful retry is a no-op; never reset a scan already in progress.
    if route.embedding_fingerprint == fingerprint:
        load_route(session, settings.qdrant_collection, fingerprint)
        require(route.layout_version == HYBRID and route.phase in {"reconciling", "ready"},
                "Target route is not reconciling or ready")
        return
    route = load_route(session, settings.qdrant_collection, source_fingerprint)
    require(route.phase == "maintenance", "Pause the old route and drain all writers first")
    bootstrap = session.scalar(select(IngestionBootstrap).order_by(
        IngestionBootstrap.created_at.desc()).limit(1).with_for_update())
    require(bootstrap is not None, "Existing bootstrap required")
    target = collection_name(settings.qdrant_collection, fingerprint, HYBRID)
    # An unpublished target may survive a crash. Only an empty, compatible
    # collection may be adopted; never overwrite existing points.
    create_target(client, target, settings.embedding_dimensions)
    require(client.count(target, exact=True).count == 0, "Re-embedding target is not empty")
    IndexRepository(session).invalidate_all_documents("embedding_model_changed", commit=False)
    bootstrap.status = BootstrapStatus.SCANNING
    bootstrap.scan_cursor = None
    bootstrap.scanned_count = 0
    bootstrap.completed_at = None
    bootstrap.failure_code = "embedding_reindex"
    # Keep durable and authorization checkpoints. The worker rescans through
    # integration APIs and then replays every event from the existing boundary.
    transition(session, route, collection_name=target, embedding_fingerprint=fingerprint,
               layout_version=HYBRID, analyzer_version=ANALYZER, phase="reconciling",
               published_at=datetime.now(UTC), ready_at=None)


def operate(action, session, client, settings, fingerprint, *, source_fingerprint=None):
    if action == "reembed":
        reembed(session, client, settings, fingerprint, source_fingerprint)
        return
    if source_fingerprint is not None:
        require(action in {"status", "pause"}, "--from-fingerprint only supports status, pause and reembed")
        fingerprint = source_fingerprint
    base = settings.qdrant_collection
    legacy = collection_name(base, fingerprint, LEGACY)
    target = collection_name(base, fingerprint, HYBRID)
    if action == "init-hybrid":
        require(session.get(CollectionRoute, 1) is None, "Routing already initialized")
        # Never adopt an existing collection, including an interrupted initialization.
        # Leave any partially created target intact if validation or publication fails.
        create_target(client, target, settings.embedding_dimensions, require_absent=True)
        session.add(CollectionRoute(
            id=1, collection_name=target, embedding_fingerprint=fingerprint,
            layout_version=HYBRID, analyzer_version=ANALYZER, revision=1,
            phase="reconciling", published_at=datetime.now(UTC), ready_at=None,
        ))
        session.commit()
        return
    if action == "init":
        require(session.get(CollectionRoute, 1) is None, "Routing already initialized")
        validate_schema(client, legacy, settings.embedding_dimensions, hybrid=False)
        session.add(CollectionRoute(
            id=1, collection_name=legacy, embedding_fingerprint=fingerprint,
            layout_version=LEGACY, revision=1, phase="maintenance",
        ))
        session.commit()
        return

    route = load_route(session, base, fingerprint)
    print(f"route={route.collection_name} phase={route.phase} revision={route.revision}", flush=True)
    if action == "status":
        return
    if action == "pause":
        if route.phase != "maintenance":
            transition(session, route, phase="maintenance")
        return

    boundary = checkpoint(session)
    require(session.scalar(select(IndexedDocument.id).where(
        IndexedDocument.state.in_([DocumentState.UPDATING, DocumentState.FAILED])
    ).limit(1)) is None, "Unresolved updating or failed documents remain")
    active = manifest(session, fingerprint)
    print(f"durable={boundary[1]} authorization={boundary[2]} active={len(active)}", flush=True)
    if action == "copy":
        require(route.phase == "maintenance" and route.layout_version == LEGACY,
                "Copy requires a paused legacy route")
        validate_schema(client, legacy, settings.embedding_dimensions, hybrid=False)
        create_target(client, target, settings.embedding_dimensions)
        copy_and_verify(session, client, legacy, target, active, fingerprint, settings)
        require(checkpoint(session) == boundary and manifest(session, fingerprint) == active,
                "PostgreSQL baseline changed during copy")
        transition(session, route, collection_name=target, layout_version=HYBRID,
                   analyzer_version=ANALYZER, phase="reconciling",
                   published_at=datetime.now(UTC), ready_at=None)
    elif action == "ready":
        require(route.phase == "reconciling" and route.published_at is not None,
                "Readiness requires a published hybrid route")
        require(boundary[3] is not None and boundary[3] >= route.published_at,
                "Worker has not completed replay since publication")
        require(session.scalar(select(ChangeFeedFailure.sequence).limit(1)) is None,
                "An unresolved change-feed failure remains")
        verify_active(client, target, active, fingerprint, settings, hybrid=True)
        asyncio.run(require_replay_boundary(settings, boundary[1]))
        require(checkpoint(session) == boundary and manifest(session, fingerprint) == active,
                "PostgreSQL baseline changed during readiness checks")
        transition(session, route, phase="ready", ready_at=datetime.now(UTC))
    elif action == "resume":
        require(route.phase == "maintenance" and route.layout_version == HYBRID,
                "Resume requires a paused hybrid route")
        validate_schema(client, target, settings.embedding_dimensions, hybrid=True)
        transition(session, route, phase="reconciling",
                   published_at=datetime.now(UTC), ready_at=None)
    elif action == "rollback":
        require(route.phase == "maintenance" and route.layout_version == HYBRID,
                "Rollback requires a paused hybrid route")
        verify_active(client, legacy, active, fingerprint, settings, hybrid=False)
        require(checkpoint(session) == boundary and manifest(session, fingerprint) == active,
                "PostgreSQL baseline changed during rollback checks")
        transition(session, route, collection_name=legacy, layout_version=LEGACY,
                   analyzer_version=None, phase="maintenance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "init-hybrid", "pause", "copy", "resume", "ready", "status", "rollback", "reembed"))
    parser.add_argument("--confirm-maintenance", action="store_true",
                        help="Confirm retrieval is gated and legacy/independent writers are stopped")
    parser.add_argument("--from-fingerprint", help="Exact previous embedding fingerprint for maintenance cutover")
    args = parser.parse_args()
    if args.action == "reembed" and args.from_fingerprint is None:
        parser.error("reembed requires --from-fingerprint")
    if args.from_fingerprint is not None and not re.fullmatch(r"[0-9a-f]{64}", args.from_fingerprint):
        parser.error("--from-fingerprint must be 64 lowercase hex characters")
    if args.action != "status" and not args.confirm_maintenance:
        parser.error("--confirm-maintenance is required for changes")
    settings = get_settings()
    fingerprint = embedding_identity(settings).fingerprint
    try:
        with synchronization_connection() as connection:
            require(connection is not None, "Synchronization lock is busy; retry after the pass")
            client = create_qdrant_client(settings)
            try:
                with create_session_factory(connection)() as session:
                    operate(args.action, session, client, settings, fingerprint, source_fingerprint=args.from_fingerprint)
            finally:
                client.close()
    except Exception as exc:
        detail = str(exc) if isinstance(exc, RoutingError) else type(exc).__name__
        parser.exit(1, f"Index operation stopped: {detail}. Check status before retrying.\n")


if __name__ == "__main__":
    main()
