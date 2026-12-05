"""Initialization checks with no database, Qdrant, or provider connections."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import models

from rag import migrate_index
from rag.collection_routing import HYBRID, LEGACY, RoutingError, collection_name, load_route
from rag.index_models import CollectionRoute
from rag.lexical import ANALYZER
from rag.qdrant import PAYLOAD_INDEXES, QdrantIndexError

FP = "b" * 64


@pytest.fixture
def initialization():
    settings = SimpleNamespace(qdrant_collection="chunks", embedding_dimensions=4)
    session = Mock()
    session.get.return_value = None
    # Restrict the fake to operations used by initialization; no delete/recreate API.
    client = Mock(spec=[
        "collection_exists", "create_collection", "get_collection", "create_payload_index",
    ])
    client.collection_exists.return_value = False
    info = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(
            vectors={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
            sparse_vectors={"lexical": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )),
        payload_schema={},
    )
    client.get_collection.return_value = info

    def create(*args, **kwargs):
        client.collection_exists.return_value = True
        return True

    def index(name, field, **kwargs):
        info.payload_schema[field] = SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
        return SimpleNamespace(status=models.UpdateStatus.COMPLETED)

    client.create_collection.side_effect = create
    client.create_payload_index.side_effect = index
    return session, client, settings


def initialize(resources):
    session, client, settings = resources
    migrate_index.operate("init-hybrid", session, client, settings, FP)


def test_fresh_hybrid_creates_and_validates_before_publishing(initialization):
    session, client, settings = initialization
    target = collection_name(settings.qdrant_collection, FP, HYBRID)

    def publish():
        assert set(client.get_collection.return_value.payload_schema) == set(PAYLOAD_INDEXES)
        assert client.get_collection.call_count == 2  # Including final schema validation.

    session.commit.side_effect = publish
    initialize(initialization)

    client.collection_exists.assert_called_once_with(target)
    args, config = client.create_collection.call_args
    assert args == (target,)
    assert set(config["vectors_config"]) == {"dense"}
    assert config["vectors_config"]["dense"].size == settings.embedding_dimensions
    assert config["vectors_config"]["dense"].distance == models.Distance.COSINE
    assert set(config["sparse_vectors_config"]) == {"lexical"}
    assert config["sparse_vectors_config"]["lexical"].modifier == models.Modifier.IDF
    assert client.create_payload_index.call_count == len(PAYLOAD_INDEXES)
    for field in PAYLOAD_INDEXES:
        client.create_payload_index.assert_any_call(
            target, field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
        )
    route = session.add.call_args.args[0]
    assert isinstance(route, CollectionRoute)
    assert (route.id, route.revision, route.phase) == (1, 1, "reconciling")
    assert (route.collection_name, route.embedding_fingerprint) == (target, FP)
    assert (route.layout_version, route.analyzer_version) == (HYBRID, ANALYZER)
    assert route.published_at is not None and route.ready_at is None
    session.commit.assert_called_once()

    session.get.return_value = route
    assert load_route(session, settings.qdrant_collection, FP) is route
    with pytest.raises(RoutingError, match="Routing already initialized"):
        initialize(initialization)
    assert client.create_collection.call_count == session.commit.call_count == 1


@pytest.mark.parametrize("layout", [LEGACY, HYBRID])
def test_existing_route_is_rejected_before_qdrant_access(initialization, layout):
    session, client, _ = initialization
    session.get.return_value = SimpleNamespace(layout_version=layout)
    with pytest.raises(RoutingError, match="Routing already initialized"):
        initialize(initialization)
    assert not client.mock_calls
    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_existing_target_is_never_adopted_or_modified(initialization):
    session, client, _ = initialization
    client.collection_exists.return_value = True
    with pytest.raises(RoutingError, match="target already exists"):
        initialize(initialization)
    client.create_collection.assert_not_called()
    client.get_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    session.add.assert_not_called()
    session.commit.assert_not_called()


@pytest.mark.parametrize("stage", ["create", "indexes", "schema", "commit"])
def test_partial_failure_preserves_target_and_refuses_retry(initialization, stage):
    session, client, _ = initialization
    if stage == "create":
        def lost_response(*args, **kwargs):
            client.collection_exists.return_value = True
            raise RuntimeError("lost create response")
        client.create_collection.side_effect = lost_response
    elif stage == "indexes":
        original = client.create_payload_index.side_effect

        def failed_index(name, field, **kwargs):
            if field == PAYLOAD_INDEXES[1]:
                return SimpleNamespace(status=models.UpdateStatus.ACKNOWLEDGED)
            return original(name, field, **kwargs)
        client.create_payload_index.side_effect = failed_index
    elif stage == "schema":
        # Index operations report completion but final schema validation disagrees.
        client.create_payload_index.side_effect = None
        client.create_payload_index.return_value = SimpleNamespace(status=models.UpdateStatus.COMPLETED)
    else:
        session.commit.side_effect = RuntimeError("publication failed")

    with pytest.raises((RoutingError, QdrantIndexError, RuntimeError)):
        initialize(initialization)
    if stage != "commit":
        session.add.assert_not_called()
        session.commit.assert_not_called()
    # A new DB session sees no committed route. The Qdrant target survives.
    session.reset_mock()
    session.get.return_value = None
    with pytest.raises(RoutingError, match="target already exists"):
        initialize(initialization)
    assert client.create_collection.call_count == 1
    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_failed_create_without_collection_can_be_retried(initialization):
    session, client, _ = initialization
    original = client.create_collection.side_effect
    client.create_collection.side_effect = None
    client.create_collection.return_value = False
    with pytest.raises(RoutingError, match="Target creation failed"):
        initialize(initialization)
    session.add.assert_not_called()
    session.commit.assert_not_called()
    client.create_collection.side_effect = original
    initialize(initialization)
    session.commit.assert_called_once()


@pytest.mark.parametrize("action", ["init", "init-hybrid"])
def test_initialization_requires_maintenance_confirmation(monkeypatch, action):
    settings = Mock()
    monkeypatch.setattr(migrate_index, "get_settings", settings)
    monkeypatch.setattr("sys.argv", ["rag-index-migrate", action])
    with pytest.raises(SystemExit) as exc:
        migrate_index.main()
    assert exc.value.code == 2
    settings.assert_not_called()


def test_legacy_init_still_selects_dense_collection(initialization, monkeypatch):
    session, client, settings = initialization
    validate = Mock()
    monkeypatch.setattr(migrate_index, "validate_schema", validate)
    migrate_index.operate("init", session, client, settings, FP)
    legacy = collection_name(settings.qdrant_collection, FP, LEGACY)
    validate.assert_called_once_with(client, legacy, settings.embedding_dimensions, hybrid=False)
    route = session.add.call_args.args[0]
    assert (route.collection_name, route.layout_version, route.phase) == (legacy, LEGACY, "maintenance")
    client.create_collection.assert_not_called()
    session.commit.assert_called_once()


@pytest.mark.parametrize("source", [None, "bad", FP])
def test_reembedding_rejects_missing_malformed_or_equal_fingerprint(initialization, source):
    session, client, settings = initialization
    with pytest.raises(RoutingError):
        migrate_index.operate("reembed", session, client, settings, FP, source_fingerprint=source)
    assert not client.mock_calls
    session.commit.assert_not_called()
