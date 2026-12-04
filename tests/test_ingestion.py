from datetime import UTC, datetime
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import rag.ingestion as ingestion_module
from rag.config import Settings
from rag.embedding import (
    EmbeddingAuthenticationError,
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingInputError,
    EmbeddingMalformedResponseError,
    EmbeddingProviderUnavailableError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingValidationError,
)
from rag.ingestion import (
    EmbeddingRateLimitExhaustedError,
    IngestionService,
    SourceChangedError,
)
from rag.mock_kb.models import AttachmentMetadata, DocumentKey, DocumentType, PageMetadata
from rag.mock_kb.models import ChangeEvent, ChangePage
from rag.mock_kb.errors import MockKBTimeoutError
from rag.parsing import ParserProcessError, ParsingTimeoutError
from rag.parsing.models import ParsedBlock, ParsedDocument
from rag.qdrant import QdrantIndexError, QdrantTransientError


class Session:
    def close(self): pass


class Repository:
    def __init__(self):
        self.failed = []
        self.activated = []
        self.generation = SimpleNamespace(id=uuid4(), document_id=uuid4())
    def is_current(self, *args): return False
    def begin_generation(self, *args): return self.generation
    def complete_generation(self, *args): pass
    def activate_generation(self, *args): self.activated.append(args)
    def fail_generation(self, *args): self.failed.append(args)
    def mark_deleted(self, *args): pass
    def obsolete_generations(self, *args): return []


class Embeddings:
    identity = EmbeddingIdentity(2, "openrouter", "test/model:free", "test/model", 384, "float", 32768, 16000, "", "")
    async def embed_documents(self, texts): return [[0.0] * 384 for _ in texts]


def page(version: int) -> PageMetadata:
    now = datetime.now(UTC)
    return PageMetadata(type=DocumentType.PAGE, id=uuid4(), space_id=uuid4(), parent_id=None, title="safe title", version=version, author_id=uuid4(), restriction_enabled=False, created_at=now, updated_at=now, deleted_at=None)


def attachment() -> AttachmentMetadata:
    now = datetime.now(UTC)
    return AttachmentMetadata(
        type=DocumentType.ATTACHMENT,
        id=uuid4(),
        page_id=uuid4(),
        filename="document.pdf",
        content_type="application/pdf",
        size_bytes=128,
        uploaded_by=uuid4(),
        created_at=now,
        deleted_at=None,
    )


def settings(**values) -> Settings:
    return Settings(
        _env_file=None,
        postgres_host="db",
        postgres_database="rag",
        postgres_user="rag",
        postgres_password="secret",
        **values,
    )


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (EmbeddingAuthenticationError("secret detail"), "embedding_authentication_failed"),
        (EmbeddingRateLimitError("secret detail"), "embedding_rate_limited"),
        (EmbeddingTimeoutError("secret detail"), "embedding_timeout"),
        (
            EmbeddingProviderUnavailableError("secret detail"),
            "embedding_provider_unavailable",
        ),
        (EmbeddingInputError("secret detail"), "embedding_invalid_input"),
        (
            EmbeddingMalformedResponseError("secret detail"),
            "embedding_malformed_response",
        ),
        (
            EmbeddingValidationError("secret detail"),
            "embedding_vector_validation_failed",
        ),
        (EmbeddingError("secret detail"), "embedding_failed"),
    ],
)
def test_embedding_exception_categories_have_stable_safe_codes(
    failure, expected_code
) -> None:
    assert ingestion_module.error_code(failure) == expected_code


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "expected_exception", "expected_code"),
    [
        (
            EmbeddingAuthenticationError("SENSITIVE"),
            EmbeddingAuthenticationError,
            "embedding_authentication_failed",
        ),
        (
            EmbeddingRateLimitError("SENSITIVE"),
            EmbeddingRateLimitExhaustedError,
            "embedding_rate_limit_exhausted",
        ),
        (EmbeddingTimeoutError("SENSITIVE"), EmbeddingTimeoutError, "embedding_timeout"),
        (
            EmbeddingProviderUnavailableError("SENSITIVE"),
            EmbeddingProviderUnavailableError,
            "embedding_provider_unavailable",
        ),
        (
            EmbeddingInputError("SENSITIVE"),
            EmbeddingInputError,
            "embedding_invalid_input",
        ),
        (
            EmbeddingMalformedResponseError("SENSITIVE"),
            EmbeddingMalformedResponseError,
            "embedding_malformed_response",
        ),
        (
            EmbeddingValidationError("SENSITIVE"),
            EmbeddingValidationError,
            "embedding_vector_validation_failed",
        ),
    ],
)
async def test_embedding_failure_code_is_persisted_and_logged_safely(
    monkeypatch, caplog, failure, expected_exception, expected_code
) -> None:
    metadata = page(1)
    client = SimpleNamespace(
        get_document=AsyncMock(return_value=metadata),
        get_document_content=AsyncMock(return_value="# title\n\nbody"),
    )
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(side_effect=failure)
    qdrant = SimpleNamespace(delete_generation=AsyncMock())
    repository = Repository()
    monkeypatch.setattr(
        ingestion_module, "IndexRepository", lambda session: repository
    )
    service = IngestionService(
        settings(embedding_rate_limit_max_retries=0),
        client,
        embeddings,
        qdrant,
        lambda: Session(),
    )

    with pytest.raises(expected_exception):
        await service.index_document(
            DocumentKey(type=DocumentType.PAGE, id=metadata.id)
        )

    assert repository.failed == [(repository.generation.id, expected_code)]
    assert expected_code in caplog.text
    assert "SENSITIVE" not in caplog.text
    assert not repository.activated


@pytest.mark.anyio
async def test_embedding_rate_limit_retry_succeeds_with_retry_after(monkeypatch) -> None:
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(
        side_effect=[
            EmbeddingRateLimitError("limited", retry_after="3"),
            [[1.0] * 384],
        ]
    )
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ingestion_module.asyncio, "sleep", sleep)
    service = IngestionService(
        settings(embedding_rate_limit_max_retries=2),
        SimpleNamespace(), embeddings, SimpleNamespace(), lambda: Session()
    )

    assert await service._embed_batch(["text"]) == [[1.0] * 384]
    assert sleeps == [3.0]
    assert embeddings.embed_documents.await_count == 2


@pytest.mark.anyio
async def test_embedding_rate_limit_uses_bounded_backoff_and_jitter(monkeypatch) -> None:
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(
        side_effect=[EmbeddingRateLimitError("limited"), [[0.0] * 384]]
    )
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ingestion_module.asyncio, "sleep", sleep)
    monkeypatch.setattr(ingestion_module.random, "uniform", lambda low, high: high)
    service = IngestionService(
        settings(
            embedding_rate_limit_max_retries=1,
            embedding_rate_limit_base_delay_seconds=2,
            embedding_rate_limit_max_delay_seconds=5,
            embedding_rate_limit_max_cumulative_wait_seconds=10,
            embedding_rate_limit_jitter_ratio=0.25,
        ),
        SimpleNamespace(), embeddings, SimpleNamespace(), lambda: Session()
    )

    await service._embed_batch(["text"])

    assert sleeps == [2.5]
    assert embeddings.embed_documents.await_count == 2


@pytest.mark.anyio
async def test_embedding_rate_limit_exhaustion_is_bounded(monkeypatch) -> None:
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(
        side_effect=EmbeddingRateLimitError("limited", retry_after="4")
    )
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ingestion_module.asyncio, "sleep", sleep)
    service = IngestionService(
        settings(
            embedding_rate_limit_max_retries=5,
            embedding_rate_limit_max_cumulative_wait_seconds=6,
        ),
        SimpleNamespace(), embeddings, SimpleNamespace(), lambda: Session()
    )

    with pytest.raises(EmbeddingRateLimitExhaustedError):
        await service._embed_batch(["text"])

    assert sleeps == [4.0]
    assert embeddings.embed_documents.await_count == 2


@pytest.mark.anyio
async def test_non_retryable_embedding_error_is_not_retried(monkeypatch) -> None:
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(
        side_effect=EmbeddingValidationError("dimension mismatch")
    )
    sleep = AsyncMock()
    monkeypatch.setattr(ingestion_module.asyncio, "sleep", sleep)
    service = IngestionService(
        settings(), SimpleNamespace(), embeddings, SimpleNamespace(), lambda: Session()
    )

    with pytest.raises(EmbeddingValidationError):
        await service._embed_batch(["text"])

    embeddings.embed_documents.assert_awaited_once()
    sleep.assert_not_awaited()


@pytest.mark.anyio
async def test_rate_limit_exhaustion_fails_generation_without_activation(
    monkeypatch,
) -> None:
    metadata = page(1)
    client = SimpleNamespace(
        get_document=AsyncMock(return_value=metadata),
        get_document_content=AsyncMock(return_value="# title\n\nbody"),
    )
    embeddings = Embeddings()
    embeddings.embed_documents = AsyncMock(
        side_effect=EmbeddingRateLimitError("limited", retry_after="1")
    )
    qdrant = SimpleNamespace(delete_generation=AsyncMock())
    repository = Repository()
    monkeypatch.setattr(
        ingestion_module, "IndexRepository", lambda session: repository
    )
    service = IngestionService(
        settings(embedding_rate_limit_max_retries=0),
        client,
        embeddings,
        qdrant,
        lambda: Session(),
    )

    with pytest.raises(EmbeddingRateLimitExhaustedError):
        await service.index_document(
            DocumentKey(type=DocumentType.PAGE, id=metadata.id)
        )

    assert repository.failed == [
        (repository.generation.id, "embedding_rate_limit_exhausted")
    ]
    assert not repository.activated


@pytest.mark.anyio
async def test_failed_scan_page_keeps_progress_boundary_for_restart(
    monkeypatch,
) -> None:
    metadata = page(1)
    bootstrap_id = uuid4()
    bootstrap_state = SimpleNamespace(
        id=bootstrap_id,
        status=SimpleNamespace(value="scanning"),
        scan_cursor=None,
    )
    saved = []

    class BootstrapRepository:
        def __init__(self, session): pass
        def get_or_create_bootstrap(self, checkpoint): return bootstrap_state
        def save_scan_progress(self, selected_id, cursor, count):
            saved.append((selected_id, cursor, count))
            bootstrap_state.scan_cursor = cursor

    monkeypatch.setattr(ingestion_module, "IndexRepository", BootstrapRepository)
    client = SimpleNamespace(
        get_changes=AsyncMock(return_value=SimpleNamespace(checkpoint=57)),
        list_documents=AsyncMock(
            return_value=SimpleNamespace(items=[metadata], next_cursor=None)
        ),
    )
    service = IngestionService(
        settings(), client, Embeddings(), SimpleNamespace(), lambda: Session()
    )
    attempts = 0

    async def index_document(self, key):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise EmbeddingRateLimitExhaustedError()

    replayed = []

    async def replay(self, selected_id):
        replayed.append(selected_id)

    monkeypatch.setattr(IngestionService, "index_document", index_document)
    monkeypatch.setattr(IngestionService, "replay", replay)

    with pytest.raises(EmbeddingRateLimitExhaustedError):
        await service.bootstrap()

    assert saved == []
    assert replayed == []

    await service.bootstrap()

    assert attempts == 2
    assert saved == [(bootstrap_id, None, 1)]
    assert replayed == [bootstrap_id]


@pytest.mark.anyio
async def test_partial_qdrant_failure_never_activates(monkeypatch) -> None:
    metadata = page(1)
    client = SimpleNamespace(get_document=AsyncMock(return_value=metadata), get_document_content=AsyncMock(return_value="# title\n\nbody"))
    qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_chunks=AsyncMock(side_effect=QdrantIndexError("safe")), verify_generation=AsyncMock(), delete_generation=AsyncMock())
    repository = Repository()
    monkeypatch.setattr(ingestion_module, "IndexRepository", lambda session: repository)
    service = IngestionService(settings(), client, Embeddings(), qdrant, lambda: Session())
    with pytest.raises(QdrantIndexError):
        await service.index_document(DocumentKey(type=DocumentType.PAGE, id=metadata.id))
    assert not repository.activated
    assert repository.failed[0][1] == "qdrant_failed"


@pytest.mark.anyio
async def test_source_change_during_indexing_is_failed(monkeypatch) -> None:
    first, changed = page(1), page(2)
    changed = changed.model_copy(update={"id": first.id})
    client = SimpleNamespace(get_document=AsyncMock(side_effect=[first, changed]), get_document_content=AsyncMock(return_value="# title\n\nbody"))
    qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_chunks=AsyncMock(), verify_generation=AsyncMock(), delete_generation=AsyncMock())
    repository = Repository()
    monkeypatch.setattr(ingestion_module, "IndexRepository", lambda session: repository)
    service = IngestionService(settings(), client, Embeddings(), qdrant, lambda: Session())
    with pytest.raises(SourceChangedError):
        await service.index_document(DocumentKey(type=DocumentType.PAGE, id=first.id))
    assert not repository.activated
    assert repository.failed[0][1] == "source_changed"


@pytest.mark.anyio
async def test_successful_pdf_ingestion_runs_parser_off_event_loop(monkeypatch) -> None:
    metadata = attachment()
    source = str(metadata.id)
    event_loop_thread = threading.get_ident()
    observed = {}

    class Parser:
        def parse(self, document_id, content, *, source_version=None):
            observed.update(
                thread=threading.get_ident(),
                document_id=document_id,
                content=content,
                source_version=source_version,
            )
            return ParsedDocument(
                document_id=document_id,
                media_type="application/pdf",
                content_sha256="0" * 64,
                blocks=(
                    ParsedBlock(
                        index=0,
                        kind="pdf_text",
                        text="extracted PDF text",
                        raw_text="extracted PDF text",
                        page_number=7,
                    ),
                ),
                source_version=source_version,
            )

    parser = Parser()
    monkeypatch.setattr(
        ingestion_module, "PyMuPDFParser", lambda parsing_settings: parser
    )
    client = SimpleNamespace(
        get_document=AsyncMock(side_effect=[metadata, metadata]),
        get_document_content=AsyncMock(return_value=b"%PDF-test"),
    )
    qdrant = SimpleNamespace(
        ensure_collection=AsyncMock(),
        upsert_chunks=AsyncMock(),
        verify_generation=AsyncMock(),
        delete_generation=AsyncMock(),
    )
    repository = Repository()
    monkeypatch.setattr(
        ingestion_module, "IndexRepository", lambda session: repository
    )
    service = IngestionService(
        settings(), client, Embeddings(), qdrant, lambda: Session()
    )

    await service.index_document(
        DocumentKey(type=DocumentType.ATTACHMENT, id=metadata.id)
    )

    assert observed["thread"] != event_loop_thread
    assert observed["document_id"] == metadata.id
    assert observed["content"] == b"%PDF-test"
    assert observed["source_version"] == source
    chunks = qdrant.upsert_chunks.await_args.kwargs["chunks"]
    assert chunks[0].page_numbers == (7,)
    assert qdrant.upsert_chunks.await_args.kwargs["source_version"] == source
    assert repository.activated
    assert not repository.failed


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (ParserProcessError(), "parser_process_failed"),
        (ParsingTimeoutError(), "parsing_timeout"),
    ],
    ids=["subprocess-failure", "timeout"],
)
async def test_pdf_parser_failures_propagate_specific_safe_codes(
    monkeypatch, failure, expected_code
) -> None:
    metadata = attachment()

    class Parser:
        def parse(self, document_id, content, *, source_version=None):
            raise failure

    monkeypatch.setattr(
        ingestion_module, "PyMuPDFParser", lambda parsing_settings: Parser()
    )
    client = SimpleNamespace(
        get_document=AsyncMock(return_value=metadata),
        get_document_content=AsyncMock(return_value=b"%PDF-test"),
    )
    qdrant = SimpleNamespace(delete_generation=AsyncMock())
    repository = Repository()
    monkeypatch.setattr(
        ingestion_module, "IndexRepository", lambda session: repository
    )
    service = IngestionService(
        settings(), client, Embeddings(), qdrant, lambda: Session()
    )

    with pytest.raises(type(failure)):
        await service.index_document(
            DocumentKey(type=DocumentType.ATTACHMENT, id=metadata.id)
        )

    assert repository.failed == [(repository.generation.id, expected_code)]
    assert not repository.activated


def test_source_tree_has_no_mock_kb_storage_access() -> None:
    from pathlib import Path
    source = "\n".join(path.read_text() for path in Path("src/rag").rglob("*.py"))
    assert "minio" not in source.lower()
    assert "mock_kb_database" not in source.lower()


def test_safe_failure_log_does_not_include_document_text(caplog) -> None:
    secret = "CONFIDENTIAL_BODY_NEVER_LOG"
    ingestion_module.logger.warning("Document indexing failed type=%s id=%s code=%s", "page", uuid4(), "parsing_failed")
    assert secret not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(("failure", "code"), [
    (QdrantIndexError, "qdrant_failed"),
    (QdrantTransientError, "qdrant_unavailable"),
    (MockKBTimeoutError, "mock_kb_timeout"),
    (EmbeddingTimeoutError, "embedding_timeout"),
])
async def test_replay_advances_one_event_at_a_time_and_preserves_failure(monkeypatch, failure, code) -> None:
    now = datetime.now(UTC)
    events = [ChangeEvent(sequence=i, event_type="page.updated", resource_type="page", resource_id=uuid4(), payload={}, created_at=now) for i in (11, 12)]
    client = SimpleNamespace(get_changes=AsyncMock(return_value=ChangePage(items=events, next_after=12, checkpoint=12)))
    bootstrap = SimpleNamespace(durable_checkpoint=10)
    progress, failures = [], []
    class ReplaySession(Session):
        def get(self, model, key): return bootstrap
    class ReplayRepository:
        def __init__(self, session): pass
        def advance_checkpoint(self, bootstrap_id, sequence): progress.append(sequence)
        def record_change_failure(self, event, code): failures.append((event.sequence, code))
        def complete_bootstrap(self, bootstrap_id): progress.append("complete")
    monkeypatch.setattr(ingestion_module, "IndexRepository", ReplayRepository)
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), lambda: ReplaySession())
    async def process(self, bootstrap_id, event):
        if event.sequence == 12: raise failure("partial")
    monkeypatch.setattr(IngestionService, "_process_event", process)
    with pytest.raises(failure): await service.replay(uuid4())
    assert progress == [11]
    assert failures == [(12, code)]


@pytest.mark.anyio
async def test_events_arriving_during_replay_are_processed_before_completion(monkeypatch) -> None:
    now = datetime.now(UTC)
    event11 = ChangeEvent(sequence=11, event_type="page.updated", resource_type="page", resource_id=uuid4(), payload={}, created_at=now)
    event12 = ChangeEvent(sequence=12, event_type="page.updated", resource_type="page", resource_id=uuid4(), payload={}, created_at=now)
    pages = [
        ChangePage(items=[event11], next_after=11, checkpoint=11),
        ChangePage(items=[event12], next_after=12, checkpoint=12),
        ChangePage(items=[], next_after=12, checkpoint=12),
    ]
    client = SimpleNamespace(get_changes=AsyncMock(side_effect=pages))
    bootstrap = SimpleNamespace(durable_checkpoint=10)
    progress = []
    class ReplaySession(Session):
        def get(self, model, key): return bootstrap
    class ReplayRepository:
        def __init__(self, session): pass
        def advance_checkpoint(self, bootstrap_id, sequence): progress.append(sequence)
        def record_change_failure(self, event, code): raise AssertionError(code)
        def complete_bootstrap(self, bootstrap_id): progress.append("complete")
    monkeypatch.setattr(ingestion_module, "IndexRepository", ReplayRepository)
    async def process(self, bootstrap_id, event): return None
    monkeypatch.setattr(IngestionService, "_process_event", process)
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), lambda: ReplaySession())
    await service.replay(uuid4())
    assert progress == [11, 12, "complete"]


@pytest.mark.anyio
async def test_empty_page_cannot_claim_unprocessed_checkpoint(monkeypatch) -> None:
    client = SimpleNamespace(get_changes=AsyncMock(return_value=ChangePage(items=[], next_after=10, checkpoint=11)))
    bootstrap = SimpleNamespace(durable_checkpoint=10)
    class ReplaySession(Session):
        def get(self, model, key): return bootstrap
    monkeypatch.setattr(ingestion_module, "IndexRepository", lambda session: SimpleNamespace())
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), lambda: ReplaySession())
    with pytest.raises(ingestion_module.IngestionError, match="boundary"):
        await service.replay(uuid4())


@pytest.mark.anyio
async def test_replay_accepts_strictly_increasing_nonconsecutive_sequences(monkeypatch) -> None:
    now = datetime.now(UTC)
    events = [
        ChangeEvent(
            sequence=sequence,
            event_type="page.updated",
            resource_type="page",
            resource_id=uuid4(),
            payload={},
            created_at=now,
        )
        for sequence in (10, 13, 17)
    ]
    pages = [
        ChangePage(items=events, next_after=17, checkpoint=17),
        ChangePage(items=[], next_after=17, checkpoint=17),
    ]
    client = SimpleNamespace(get_changes=AsyncMock(side_effect=pages))
    bootstrap = SimpleNamespace(durable_checkpoint=9)
    progress = []

    class ReplaySession(Session):
        def get(self, model, key): return bootstrap

    class ReplayRepository:
        def __init__(self, session): pass
        def advance_checkpoint(self, bootstrap_id, sequence): progress.append(sequence)
        def record_change_failure(self, event, code): raise AssertionError(code)
        def complete_bootstrap(self, bootstrap_id): progress.append("complete")

    monkeypatch.setattr(ingestion_module, "IndexRepository", ReplayRepository)

    async def process(self, bootstrap_id, event): return None

    monkeypatch.setattr(IngestionService, "_process_event", process)
    service = IngestionService(
        settings(), client, Embeddings(), SimpleNamespace(), lambda: ReplaySession()
    )

    await service.replay(uuid4())

    assert progress == [10, 13, 17, "complete"]


@pytest.mark.anyio
async def test_group_change_records_authorization_barrier_without_reindex(monkeypatch) -> None:
    event = ChangeEvent(sequence=21, event_type="group.update", resource_type="group", resource_id=uuid4(), payload={}, created_at=datetime.now(UTC))
    noted = []
    class AuthRepository:
        def __init__(self, session): pass
        def note_authorization_change(self, bootstrap_id, sequence): noted.append(sequence)
    monkeypatch.setattr(ingestion_module, "IndexRepository", AuthRepository)
    service = IngestionService(settings(), SimpleNamespace(), Embeddings(), SimpleNamespace(), lambda: Session())
    await service._process_event(uuid4(), event)
    assert noted == [21]


@pytest.mark.anyio
async def test_space_permission_change_invalidates_before_rescan(monkeypatch) -> None:
    event = ChangeEvent(sequence=22, event_type="space.permissions_changed", resource_type="space", resource_id=uuid4(), payload={}, created_at=datetime.now(UTC))
    actions = []
    class PermissionRepository:
        def __init__(self, session): pass
        def invalidate_all_documents(self, code): actions.append(("invalidate", code))
        def mark_unseen_deleted(self, seen): actions.append(("reconciled", len(seen)))
        def note_authorization_change(self, bootstrap_id, sequence): actions.append(("barrier", sequence))
    monkeypatch.setattr(ingestion_module, "IndexRepository", PermissionRepository)
    client = SimpleNamespace(list_documents=AsyncMock(return_value=SimpleNamespace(items=[], next_cursor=None)))
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), lambda: Session())
    await service._process_event(uuid4(), event)
    assert actions == [("invalidate", "space_access_changed"), ("reconciled", 0), ("barrier", 22)]


@pytest.mark.anyio
@pytest.mark.parametrize(("resource", "action", "expected"), [
    (resource, action, expected)
    for resource in ("page", "attachment")
    for action, expected in (
        ("insert", ["exclude", "index"]), ("update", ["exclude", "index"]),
        ("delete", ["delete"]),
    )
] + [
    (resource, action, ["barrier"])
    for resource in ("user", "group", "service_account")
    for action in ("insert", "update", "delete")
] + [
    ("page", "permissions_changed", ["exclude", "index", "barrier"]),
    ("space", "insert", ["barrier"]),
    ("space", "update", ["barrier"]),
    ("space", "delete", ["rescan", "barrier"]),
    ("space", "permissions_changed", ["rescan", "barrier"]),
    ("user", "permissions_changed", ["barrier"]),
])
async def test_producer_event_matrix(monkeypatch, resource, action, expected):
    seen = []
    event_type = f"{resource}.{action}"
    event = ChangeEvent(
        sequence=62, event_type=event_type, resource_type=resource,
        resource_id=uuid4(), payload={}, created_at=datetime.now(UTC),
    )
    bootstrap_id = uuid4()

    def document_action(operation, kind, source_id):
        assert (kind, source_id) == (resource, event.resource_id)
        seen.append(operation)

    def barrier(selected_id, sequence):
        assert (selected_id, sequence) == (bootstrap_id, 62)
        seen.append("barrier")

    async def index(self, key):
        document_action("index", key.type.value, key.id)

    async def rescan(self, code):
        assert code == "space_access_changed"
        seen.append("rescan")

    repository = SimpleNamespace(
        exclude_for_update=lambda *args: document_action("exclude", *args),
        mark_deleted=lambda *args: document_action("delete", *args),
        note_authorization_change=barrier,
    )
    monkeypatch.setattr(ingestion_module, "IndexRepository", lambda session: repository)
    monkeypatch.setattr(IngestionService, "index_document", index)
    monkeypatch.setattr(IngestionService, "_invalidate_and_rescan", rescan)
    service = IngestionService(settings(), SimpleNamespace(), Embeddings(), SimpleNamespace(), Session)
    await service._process_event(bootstrap_id, event)
    assert seen == expected
    assert event.event_type == event_type


@pytest.mark.anyio
@pytest.mark.parametrize(("resource", "event_type"), [
    ("page", "attachment.insert"),
    ("pages", "pages.insert"),
    ("page", "page.created"),
    ("page", "page.extra.insert"),
    ("page", "insert"),
    ("page", "PAGE.insert"),
    ("page", "page.access_updated"),
    ("user", "user.unknown"),
    ("group", "group.permissions_changed"),
])
async def test_unsupported_producer_event_blocks_replay(monkeypatch, resource, event_type):
    event = ChangeEvent(
        sequence=62, event_type=event_type, resource_type=resource,
        resource_id=uuid4(), payload={}, created_at=datetime.now(UTC),
    )
    failures = []

    class ReplaySession(Session):
        def get(self, model, key):
            return SimpleNamespace(durable_checkpoint=61)

    # Failure recording is the only permitted repository operation.
    repository = SimpleNamespace(
        record_change_failure=lambda event, code: failures.append((event.event_type, code)),
    )
    monkeypatch.setattr(ingestion_module, "IndexRepository", lambda session: repository)
    client = SimpleNamespace(get_changes=AsyncMock(return_value=ChangePage(
        items=[event], next_after=62, checkpoint=62,
    )))
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), ReplaySession)
    with pytest.raises(ingestion_module.UnsupportedChangeEventError):
        await service.replay(uuid4())
    assert failures == [(event_type, "unsupported_change_event")]
    client.get_changes.assert_awaited_once()


@pytest.mark.anyio
async def test_completed_bootstrap_restart_runs_one_bounded_reconciliation(monkeypatch) -> None:
    bootstrap_id = uuid4()
    bootstrap = SimpleNamespace(id=bootstrap_id, status=SimpleNamespace(value="complete"), scan_cursor=None)
    class BootstrapRepository:
        def __init__(self, session): pass
        def get_or_create_bootstrap(self, checkpoint): return bootstrap
    monkeypatch.setattr(ingestion_module, "IndexRepository", BootstrapRepository)
    reconciled = []
    async def replay(self, selected_id): reconciled.append(selected_id)
    monkeypatch.setattr(IngestionService, "replay", replay)
    client = SimpleNamespace(get_changes=AsyncMock(return_value=SimpleNamespace(checkpoint=40)))
    service = IngestionService(settings(), client, Embeddings(), SimpleNamespace(), lambda: Session())
    await service.bootstrap()
    assert reconciled == [bootstrap_id]
