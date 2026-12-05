"""Real PostgreSQL/Qdrant cutover and recovery on isolated fixture data."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select

from rag import migrate_index, worker, retrieval
from rag.collection_routing import HYBRID, LEGACY, RoutingError, collection_name
from rag.config import get_settings
from rag.db import create_session_factory
from rag.embedding import embedding_identity, create_embedding_provider
from rag.index_models import CollectionRoute, IndexedDocument, IngestionBootstrap, IndexGeneration
from rag.index_models import BootstrapStatus, DocumentState, GenerationStatus
from rag.mock_kb.models import ChangePage, DocumentKey, DocumentType
from rag.ingestion import IngestionService
from rag.qdrant import VersionedQdrantIndex
from test_hybrid_migration_postgres import FP, resources, run, seed, ScratchCollections
from test_ingestion import page


@pytest.fixture
def cutover(resources):
    db, client, old, names = resources
    seed(db, client, names[LEGACY])
    run(resources, "init")
    config = get_settings().model_copy(update={"qdrant_collection": old.qdrant_collection})
    fingerprint = embedding_identity(config).fingerprint
    target = collection_name(config.qdrant_collection, fingerprint, HYBRID)
    new_client = ScratchCollections(client.client, [target], client.cleanup)
    return db, client, config, fingerprint, target, new_client, names


def switch(data):
    db, _, config, fingerprint, _, client, _ = data
    with create_session_factory(db)() as session:
        migrate_index.operate("reembed", session, client, config, fingerprint, source_fingerprint=FP)


def test_cutover_excludes_old_preserves_provenance_and_checkpoints(cutover):
    db, old_client, config, fingerprint, target, new_client, names = cutover
    factory = create_session_factory(db)
    with factory() as session:
        before = session.scalars(select(IndexedDocument)).one()
        source, version, old_gen = before.source_id, before.source_version, before.active_generation_id
        checkpoint = session.scalars(select(IngestionBootstrap)).one().durable_checkpoint
    switch(cutover)
    with factory() as session:
        route = session.get(CollectionRoute, 1)
        assert route.collection_name == target and route.phase == "reconciling"
        assert route.ready_at is None
        doc = session.scalars(select(IndexedDocument)).one()
        assert doc.source_id == source and doc.source_version == version
        assert doc.state == DocumentState.UPDATING and doc.active_generation_id is None
        assert session.get(IndexGeneration, old_gen).status == GenerationStatus.OBSOLETE
        bootstrap = session.scalars(select(IngestionBootstrap)).one()
        assert bootstrap.durable_checkpoint == checkpoint
        assert bootstrap.status == BootstrapStatus.SCANNING and bootstrap.scan_cursor is None
        bootstrap.scan_cursor, bootstrap.scanned_count = "saved-cursor", 12
        session.commit()
        revision = route.revision
    switch(cutover)
    with factory() as session:
        assert session.get(CollectionRoute, 1).revision == revision
        assert session.scalars(select(IngestionBootstrap)).one().scan_cursor == "saved-cursor"
    assert new_client.get_collection(target).config.params.vectors["dense"].size == 1024
    assert old_client.count(names[LEGACY], exact=True).count == 2


def test_interrupted_target_creation_is_recoverable_without_resetting_data(cutover, monkeypatch):
    db, _, _, _, target, new_client, _ = cutover
    original = migrate_index.transition
    with monkeypatch.context() as patch:
        patch.setattr(migrate_index, "transition", Mock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError): switch(cutover)
    with create_session_factory(db)() as session:
        assert session.get(CollectionRoute, 1).embedding_fingerprint == FP
        assert session.scalars(select(IndexedDocument)).one().state == DocumentState.READY
    assert new_client.count(target, exact=True).count == 0
    switch(cutover)


def test_cutover_requires_old_route_pause_and_exact_source(cutover):
    db, _, config, fingerprint, _, client, _ = cutover
    factory = create_session_factory(db)
    with factory() as session:
        with pytest.raises(RoutingError):
            migrate_index.operate("reembed", session, client, config, fingerprint, source_fingerprint="c" * 64)
        session.get(CollectionRoute, 1).phase = "ready"
        from datetime import datetime, UTC
        session.get(CollectionRoute, 1).ready_at = datetime.now(UTC)
        session.commit()
    with pytest.raises(RoutingError): switch(cutover)


@pytest.mark.anyio
async def test_local_reembedding_ingests_new_vectors_before_ready(cutover, monkeypatch):
    db, old_client, config, fingerprint, target, new_client, names = cutover
    switch(cutover)
    factory = create_session_factory(db)
    with factory() as session:
        source = session.scalars(select(IndexedDocument)).one().source_id
        route = session.get(CollectionRoute, 1)
    meta = page(3).model_copy(update={"id": source})
    kb = AsyncMock()
    kb.get_document.return_value = meta
    kb.get_document_content.return_value = "# شبکه\n\nکد HTTP_429 مربوط به محدودیت درخواست است."
    def embed(request):
        import json
        body = json.loads(request.content)
        assert request.url.host == "ollama"
        assert body["model"] == config.embedding_model
        return httpx.Response(200, json={"model": config.embedding_model,
            "embeddings": [[1.] + [0.] * 1023 for _ in body["input"]]})
    async with httpx.AsyncClient(base_url=str(config.ollama_base_url), transport=httpx.MockTransport(embed)) as client:
        provider = create_embedding_provider(config, http_client=client)
        index = VersionedQdrantIndex(new_client, config, route=route)
        service = IngestionService(config, kb, provider, index, factory)
        await service.index_document(DocumentKey(type=DocumentType.PAGE, id=source))
    with factory() as session:
        doc = session.scalars(select(IndexedDocument)).one()
        assert doc.state == DocumentState.READY and doc.source_version == "3"
        assert session.get(IndexGeneration, doc.active_generation_id).embedding_fingerprint == fingerprint
        # A document can be ready while the collection remains globally gated.
        assert session.get(CollectionRoute, 1).phase == "reconciling"
        with pytest.raises(RoutingError):
            migrate_index.operate("ready", session, new_client, config, fingerprint)
    assert old_client.count(names[LEGACY], exact=True).count == 2
    assert new_client.count(target, exact=True).count > 0
