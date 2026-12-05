"""Opt-in integration test using a scratch schema and UUID-named collections."""

import os
import json
import asyncio
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from datetime import UTC, datetime
from uuid import UUID, uuid4
from urllib.parse import urlsplit

import pytest
import httpx
from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from rag.collection_routing import HYBRID, LEGACY, RoutingError, collection_name
from rag.db import Base, create_session_factory
from rag.index_models import (
    BootstrapStatus, CollectionRoute, DocumentState, GenerationStatus,
    IndexedDocument, IndexGeneration, IngestionBootstrap, SynchronizationWakeup,
)
from rag.index_repository import IndexRepository
from rag.migrate_index import create_target, operate
from rag.mock_kb.models import ChangeEvent, ChangePage
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBServiceUnavailableError
from rag.qdrant import deterministic_point_id
from rag import retrieval, worker
from rag.lexical import encode
from rag.config import get_settings

FP = "b" * 64
REVISION = "20261204_0005"


class ScratchCollections:
    """Expose only collection-scoped operations on this fixture's names."""

    operations = {
        "collection_exists", "get_collection", "create_payload_index",
        "upsert", "retrieve", "count", "scroll", "query_points", "delete",
    }

    def __init__(self, client, names, cleanup):
        self.client = client
        self.names = frozenset(names)
        self.owned = set()
        self.cleanup = cleanup

    def check(self, name):
        if name not in self.names:
            raise AssertionError("Qdrant collection is outside the fixture namespace")

    def create_collection(self, collection_name, **kwargs):
        self.check(collection_name)
        created = self.client.create_collection(collection_name, **kwargs)
        if not created:
            raise AssertionError("Fixture could not create its scratch collection")
        self.owned.add(collection_name)
        self.cleanup.callback(self.client.delete_collection, collection_name)
        return created

    def close(self):
        # The fixture owns the client, including when a worker borrows it.
        pass

    def __getattr__(self, operation):
        if operation not in self.operations:
            raise AttributeError(operation)

        def guarded(collection_name, *args, **kwargs):
            self.check(collection_name)
            if operation != "collection_exists" and collection_name not in self.owned:
                raise AssertionError("Qdrant collection was not created by this fixture")
            return getattr(self.client, operation)(collection_name, *args, **kwargs)

        return guarded


def verify_database(connection):
    if connection.scalar(text("SELECT current_database()")) != "rag_test":
        pytest.fail("PostgreSQL connection did not resolve to rag_test")


def test_collection_guard_only_mutates_and_cleans_up_owned_names():
    raw = Mock()
    raw.create_collection.side_effect = [True, False]
    with ExitStack() as cleanup:
        client = ScratchCollections(raw, {"scratch_a", "scratch_b"}, cleanup)
        with pytest.raises(AssertionError, match="outside"):
            client.upsert("development", points=[])
        with pytest.raises(AssertionError, match="not created"):
            client.delete("scratch_b", points_selector=[])
        client.create_collection("scratch_a")
        with pytest.raises(AssertionError, match="could not create"):
            client.create_collection("scratch_b")
        client.upsert("scratch_a", points=[])
    raw.upsert.assert_called_once_with("scratch_a", points=[])
    raw.delete.assert_not_called()
    raw.delete_collection.assert_called_once_with("scratch_a")


@pytest.fixture
def resources(monkeypatch):
    pg = os.getenv("RAG_TEST_DATABASE_URL")
    qdrant = os.getenv("RAG_TEST_QDRANT_URL")
    if not pg or not qdrant:
        pytest.skip("Set disposable RAG_TEST_DATABASE_URL and RAG_TEST_QDRANT_URL")
    url = make_url(pg)
    if (url.drivername != "postgresql+psycopg" or url.database != "rag_test"
            or not url.host or not url.port or not url.username or url.query):
        pytest.fail("Use an explicit postgresql+psycopg URL to rag_test with host, port and user")
    endpoint = urlsplit(qdrant)
    if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname or not endpoint.port
            or endpoint.username is not None or endpoint.path not in {"", "/"}
            or endpoint.query or endpoint.fragment):
        pytest.fail("Use an explicit disposable Qdrant HTTP(S) host and port")
    namespace = "hybrid_test_" + uuid4().hex
    settings = SimpleNamespace(
        qdrant_collection=namespace, embedding_dimensions=4, qdrant_upsert_batch_size=1,
    )
    names = {layout: collection_name(namespace, FP, layout) for layout in (LEGACY, HYBRID)}
    with ExitStack() as cleanup:
        admin = create_engine(url)
        cleanup.callback(admin.dispose)
        with admin.connect() as connection:
            verify_database(connection)
            version_table = connection.scalar(text("SELECT to_regclass('public.alembic_version')"))
            if version_table is None or connection.scalars(
                text("SELECT version_num FROM public.alembic_version")
            ).all() not in ([REVISION], ["20261204_0006"]):
                pytest.fail(f"rag_test must be migrated to {REVISION} or 20261204_0006")

        raw_client = QdrantClient(url=qdrant, trust_env=False)
        cleanup.callback(raw_client.close)
        if any(raw_client.collection_exists(name) for name in names.values()):
            pytest.fail("Scratch collection name already exists")
        client = ScratchCollections(raw_client, names.values(), cleanup)

        with admin.begin() as connection:
            verify_database(connection)
            connection.execute(text(f"CREATE SCHEMA {namespace}"))

        def drop_schema():
            with admin.begin() as connection:
                verify_database(connection)
                connection.execute(text(f"DROP SCHEMA {namespace} CASCADE"))

        cleanup.callback(drop_schema)
        db = create_engine(url, connect_args={"options": f"-c search_path={namespace}"})
        cleanup.callback(db.dispose)
        with db.connect() as connection:
            verify_database(connection)
            assert connection.scalar(text("SELECT current_schema()")) == namespace
        Base.metadata.create_all(db)
        with create_session_factory(db).begin() as session:
            session.add(SynchronizationWakeup(id=1))
        monkeypatch.setattr(worker, "engine", db)
        monkeypatch.setattr(worker, "SessionLocal", create_session_factory(db))
        monkeypatch.setattr(worker, "create_qdrant_client", lambda settings: client)
        yield db, client, settings, names


def seed(db, client, legacy):
    factory = create_session_factory(db)
    gid, did, source = uuid4(), uuid4(), uuid4()
    with factory.begin() as session:
        doc = IndexedDocument(id=did, document_type="page", source_id=source, source_version="3",
                              state=DocumentState.UPDATING)
        session.add(doc)
        session.flush()
        session.add(IndexGeneration(id=gid, document_id=did, source_version="3",
                                    status=GenerationStatus.ACTIVE, embedding_fingerprint=FP,
                                    expected_chunk_count=1, indexed_chunk_count=1))
        session.flush()
        doc.state, doc.active_generation_id = DocumentState.READY, gid
        session.add(IngestionBootstrap(status=BootstrapStatus.COMPLETE,
                                      initial_checkpoint=58, durable_checkpoint=62,
                                      authorization_checkpoint=60))
    client.create_collection(legacy, vectors_config={
        "dense": models.VectorParams(size=4, distance=models.Distance.COSINE),
    })
    chunk_id = "a" * 64
    point_id = str(deterministic_point_id(gid, chunk_id))
    payload = {
        "document_type": "page", "document_id": str(source), "generation_id": str(gid),
        "source_version": "3", "embedding_fingerprint": FP, "chunk_id": chunk_id,
        "chunk_order": 0, "heading_path": ["شبکه"], "pdf_pages": [],
        "parser_version": "commit3-v1", "chunker_version": "commit3-v1",
        "text": "شبکه HTTP_429", "sparse_pending": True,
    }
    client.upsert(legacy, [
        models.PointStruct(id=point_id, payload=payload, vector={"dense": [1., 0., 0., 0.]}),
        models.PointStruct(id=str(uuid4()), payload={**payload, "generation_id": str(uuid4())},
                           vector={"dense": [0., 1., 0., 0.]}),
    ], wait=True)
    return gid, source, point_id, payload


def run(resources, action):
    _, client, settings, _ = resources
    with worker.synchronization_connection() as connection:
        assert connection is not None
        with create_session_factory(connection)() as session:
            operate(action, session, client, settings, FP)


def test_partial_copy_restart_preserves_existing_vectors_and_checkpoint(resources, monkeypatch):
    db, client, _, names = resources
    gid, source, point_id, payload = seed(db, client, names[LEGACY])
    run(resources, "init")
    factory = create_session_factory(db)
    with factory() as session:
        IndexRepository(session).record_webhook_wakeup(uuid4(), 66, retention_seconds=600, max_records=100)

    original = client.upsert

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted after write")

    with patch.object(client, "upsert", side_effect=interrupt):
        with pytest.raises(RuntimeError, match="interrupted"):
            run(resources, "copy")
    with factory() as session:
        assert session.get(CollectionRoute, 1).phase == "maintenance"

    run(resources, "copy")
    points = client.retrieve(names[HYBRID], [point_id], with_vectors=True, with_payload=True)
    assert points[0].vector["dense"] == [1., 0., 0., 0.]
    assert points[0].payload == {**payload, "sparse_pending": False, "sparse_analyzer": "fa_bm25_v1"}
    assert client.count(names[HYBRID], exact=True).count == 1
    assert client.count(names[LEGACY], exact=True).count == 2
    with factory() as session:
        route = session.get(CollectionRoute, 1)
        assert (route.phase, route.revision) == ("reconciling", 2)
        bootstrap = session.query(IngestionBootstrap).one()
        assert (bootstrap.durable_checkpoint, bootstrap.authorization_checkpoint) == (62, 60)
        assert IndexRepository(session).pending_wakeup_generation() == 1
        IndexRepository(session).complete_bootstrap(bootstrap.id)

    async def caught_up(settings, after):
        assert after == 62

    monkeypatch.setattr("rag.migrate_index.require_replay_boundary", caught_up)
    run(resources, "ready")
    with factory() as session:
        assert session.get(CollectionRoute, 1).phase == "ready"
        repository = IndexRepository(session)
        generation = repository.begin_generation("page", source, "4", {}, FP)
        repository.complete_generation(generation.id, 0)
        repository.activate_generation(generation.id, "4")
        # A nonempty replacement is missing from the preserved legacy collection.
        generation.expected_chunk_count = generation.indexed_chunk_count = 1
        session.commit()

    run(resources, "pause")
    with pytest.raises(RoutingError, match="Incomplete generation"):
        run(resources, "rollback")
    with factory() as session:
        assert session.get(CollectionRoute, 1).collection_name == names[HYBRID]
        IndexRepository(session).mark_deleted("page", source)
    run(resources, "rollback")
    with factory() as session:
        assert session.get(CollectionRoute, 1).phase == "maintenance"


def test_missing_source_point_prevents_cutover_and_concurrent_lock_is_rejected(resources):
    db, client, _, names = resources
    _, _, point_id, _ = seed(db, client, names[LEGACY])
    run(resources, "init")
    with worker.synchronization_connection():
        with pytest.raises(AssertionError):
            run(resources, "copy")
    client.delete(names[LEGACY], models.PointIdsList(points=[point_id]), wait=True)
    with pytest.raises(RoutingError, match="Incomplete generation"):
        run(resources, "copy")
    with create_session_factory(db)() as session:
        assert session.get(CollectionRoute, 1).collection_name == names[LEGACY]


@pytest.mark.parametrize("lose_lock", [False, True])
def test_failed_publication_leaves_legacy_route(resources, monkeypatch, lose_lock):
    db, client, _, names = resources
    seed(db, client, names[LEGACY])
    run(resources, "init")
    from rag import migrate_index

    original = migrate_index.transition

    def fail_before_commit(session, route, **values):
        if lose_lock:
            session.connection().invalidate()
            return original(session, route, **values)
        raise RoutingError("Injected publication failure")

    monkeypatch.setattr(migrate_index, "transition", fail_before_commit)
    if lose_lock:
        from sqlalchemy.exc import SQLAlchemyError

        with pytest.raises(SQLAlchemyError):
            run(resources, "copy")
    else:
        with pytest.raises(RoutingError, match="Injected"):
            run(resources, "copy")
    with create_session_factory(db)() as session:
        assert session.get(CollectionRoute, 1).collection_name == names[LEGACY]


def test_sibling_idf_weights_rare_term(resources):
    _, client, _, names = resources
    target = names[HYBRID]
    create_target(client, target, 4)
    client.upsert(target, [
        models.PointStruct(id=i, vector={
            "dense": [1., 0., 0., 0.],
            "lexical": models.SparseVector(indices=[101 if i == 1 else 202], values=[1.]),
        })
        for i in (1, 2, 3)
    ], wait=True)
    hits = client.query_points(
        target, using="lexical", limit=3,
        query=models.SparseVector(indices=[101, 202], values=[1., 1.]),
    ).points
    scores = {hit.id: hit.score for hit in hits}
    assert set(scores) == {1, 2, 3}
    assert scores[1] > scores[2] == scores[3] > 0


def test_restarted_worker_replays_delete_into_selected_layout(resources, monkeypatch):
    db, client, settings, names = resources
    _, source, point_id, _ = seed(db, client, names[LEGACY])
    run(resources, "init")
    run(resources, "copy")
    event = ChangeEvent(
        sequence=65, event_type="page.delete", resource_type="page",
        resource_id=source, payload={}, created_at=datetime.now(UTC),
    )

    class Feed:
        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def get_changes(self, *, after, limit):
            return ChangePage(items=[event] if after < 65 else [], next_after=65, checkpoint=65)

    provider = SimpleNamespace(identity=SimpleNamespace(fingerprint=FP), aclose=AsyncMock())
    settings.ingestion_change_page_size = 100
    monkeypatch.setattr(worker, "MockKBClient", Feed)
    monkeypatch.setattr(worker, "create_embedding_provider", lambda settings: provider)
    assert worker._locked_pass(settings) is True
    with create_session_factory(db)() as session:
        doc = session.query(IndexedDocument).one()
        assert doc.state == DocumentState.DELETED and doc.active_generation_id is None
        assert session.query(IngestionBootstrap).one().durable_checkpoint == 65
        assert session.get(CollectionRoute, 1).phase == "reconciling"
    assert client.retrieve(names[LEGACY], [point_id])[0].payload["source_version"] == "3"


@pytest.mark.anyio
async def test_live_permissions_and_generation_trimming_on_scratch_index(resources, monkeypatch):
    db, client, settings, names = resources
    _, engineering_doc, _, legacy_payload = seed(db, client, names[LEGACY])
    run(resources, "init")
    run(resources, "copy")
    factory = create_session_factory(db)
    hr_doc, engineering, hr = uuid4(), uuid4(), uuid4()
    with factory() as session:
        route = session.get(CollectionRoute, 1)
        route.phase, route.ready_at = "ready", datetime.now(UTC)
        session.commit()
        repository = IndexRepository(session)
        gen = repository.begin_generation("attachment", hr_doc, "1", {"filename": "hr.pdf"}, FP)
        repository.complete_generation(gen.id, 1)
        repository.activate_generation(gen.id, "1")
    target = names[HYBRID]
    payload = {
        **legacy_payload, "document_type": "attachment", "document_id": str(hr_doc),
        "generation_id": str(gen.id), "source_version": "1", "chunk_id": "b" * 64,
        "text": "شبکه منابع انسانی", "pdf_pages": [7],
        "sparse_pending": False, "sparse_analyzer": "fa_bm25_v1",
    }

    def insert(fields):
        client.upsert(target, [models.PointStruct(
            id=str(deterministic_point_id(
                UUID(fields["generation_id"]), fields["chunk_id"],
            )),
            payload=fields,
            vector={"dense": [1., 0., 0., 0.], "lexical": encode(fields["text"])},
        )], wait=True)

    insert(payload)
    insert({**payload, "chunk_id": "c" * 64, "generation_id": str(uuid4())})
    insert({**payload, "chunk_id": "d" * 64, "document_id": str(uuid4())})
    insert({**payload, "chunk_id": "e" * 64, "embedding_fingerprint": "c" * 64})
    permissions = {str(engineering): str(engineering_doc), str(hr): str(hr_doc)}
    settings = get_settings().model_copy(update={
        "qdrant_collection": settings.qdrant_collection, "embedding_dimensions": 4,
        "mock_kb_base_url": "https://mock-kb.test",
    })
    outage = False

    def transport(request):
        if request.url.path.startswith("/api/v1/integration/users/"):
            return httpx.Response(200, json={
                "id": request.url.path.split("/")[-1], "username": "test-user",
                "role": "viewer", "is_active": True,
                "created_at": "2026-12-01T00:00:00Z", "groups": [],
            })
        assert request.url.path == "/api/v1/integration/permissions/check-batch"
        if outage:
            return httpx.Response(503)
        body = json.loads(request.content)
        return httpx.Response(200, json={"results": [
            {**doc, "allowed": doc["id"] == permissions[body["user_id"]]}
            for doc in body["documents"]
        ]})

    monkeypatch.setattr(retrieval, "SessionLocal", factory)
    monkeypatch.setattr(retrieval, "create_qdrant_client", lambda settings: client)
    monkeypatch.setattr(retrieval, "embedding_identity", lambda settings: SimpleNamespace(fingerprint=FP))
    provider = SimpleNamespace(identity=SimpleNamespace(fingerprint=FP), aclose=AsyncMock(),
                               embed_query=AsyncMock(return_value=[1., 0., 0., 0.]))
    monkeypatch.setattr(retrieval, "create_embedding_provider", lambda settings: provider)
    async with httpx.AsyncClient(base_url="https://mock-kb.test", transport=httpx.MockTransport(transport)) as http:
        monkeypatch.setattr(retrieval, "MockKBClient", lambda settings: MockKBClient(settings, http_client=http))
        query = retrieval.SearchRequest(query="شبکه")
        for user, expected in ((engineering, engineering_doc), (hr, hr_doc)):
            result = await retrieval.search(settings, query, user)
            assert [hit.document_id for hit in result.results] == [expected]
            if user == hr:
                assert result.results[0].page_number == 7
                assert result.results[0].filename == "hr.pdf"
        from rag import qa
        from rag.generation import OpenRouterGeneration

        revoke_during_generation = False

        def fake_generation(request):
            payload = json.loads(request.content)
            records = json.loads(payload["messages"][1]["content"])["evidence"]
            assert records == [{"id": "E1", "text": legacy_payload["text"]}]
            if revoke_during_generation:
                permissions[str(engineering)] = None
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({
                    "status": "answered", "statements": [{"text": "کد HTTP_429", "evidence_ids": ["E1"]}],
                })},
            }]})

        async with httpx.AsyncClient(
            base_url=str(settings.openrouter_base_url), transport=httpx.MockTransport(fake_generation),
        ) as generation_http:
            monkeypatch.setattr(qa, "create_generation_provider",
                                lambda settings: OpenRouterGeneration(settings, client=generation_http))
            generated = await qa.ask(settings, query, engineering,
                                     asyncio.get_running_loop().time() + settings.qa_deadline_seconds)
            assert [citation.document_id for citation in generated.citations] == [engineering_doc]
            revoke_during_generation = True
            with pytest.raises(retrieval.SearchUnavailable):
                await qa.ask(settings, query, engineering,
                             asyncio.get_running_loop().time() + settings.qa_deadline_seconds)
            permissions[str(engineering)] = str(engineering_doc)
        permissions[str(hr)] = None
        assert (await retrieval.search(settings, query, hr)).results == []
        outage = True
        with pytest.raises(MockKBServiceUnavailableError):
            await retrieval.search(settings, query, engineering)
        outage = False
        permissions[str(hr)] = str(hr_doc)

        original_retrieve = client.retrieve

        def replace_while_fetching(*args, **kwargs):
            response = original_retrieve(*args, **kwargs)
            with factory() as session:
                IndexRepository(session).begin_generation("attachment", hr_doc, "2", {}, FP)
            return response

        with patch.object(client, "retrieve", side_effect=replace_while_fetching):
            assert (await retrieval.search(settings, query, hr)).results == []
        with factory() as session:
            IndexRepository(session).mark_deleted("page", engineering_doc)
        assert (await retrieval.search(settings, query, engineering)).results == []
        with factory() as session:
            session.get(CollectionRoute, 1).phase = "maintenance"
            session.commit()
        with pytest.raises(retrieval.SearchUnavailable):
            await retrieval.search(settings, query, engineering)
