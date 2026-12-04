import os
import uuid

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag.index_models import DocumentState, GenerationStatus, IndexedDocument, IndexGeneration
from rag.index_repository import IndexRepository, LifecycleError, StaleGenerationError


@pytest.fixture
def repository():
    url = os.getenv("RAG_TEST_DATABASE_URL")
    if not url: pytest.skip("RAG_TEST_DATABASE_URL is required for PostgreSQL lifecycle tests")
    engine = create_engine(url)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory() as session:
        yield IndexRepository(session)
        session.rollback()
    engine.dispose()


def test_incomplete_generation_never_activates(repository) -> None:
    source_id = uuid.uuid4()
    generation = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    with pytest.raises(LifecycleError): repository.activate_generation(generation.id, "1")


def test_failed_update_excludes_previous_generation(repository) -> None:
    source_id = uuid.uuid4()
    first = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    repository.complete_generation(first.id, 0); repository.activate_generation(first.id, "1")
    second = repository.begin_generation("page", source_id, "2", {}, "a" * 64)
    document = repository.session.scalar(select(IndexedDocument).where(IndexedDocument.source_id == source_id))
    assert document.state is DocumentState.UPDATING and document.active_generation_id is None
    repository.fail_generation(second.id, "embedding_failed")
    assert document.state is DocumentState.FAILED and document.active_generation_id is None


def test_source_change_rejects_activation_and_deletion_excludes(repository) -> None:
    source_id = uuid.uuid4()
    generation = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    repository.complete_generation(generation.id, 0)
    with pytest.raises(StaleGenerationError): repository.activate_generation(generation.id, "2")
    repository.mark_deleted("page", source_id)
    document = repository.session.scalar(select(IndexedDocument).where(IndexedDocument.source_id == source_id))
    assert document.state is DocumentState.DELETED and document.active_generation_id is None


def test_duplicate_processing_supersedes_abandoned_pending_generation(repository) -> None:
    source_id = uuid.uuid4()
    abandoned = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    replacement = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    repository.session.refresh(abandoned)
    assert abandoned.status is GenerationStatus.OBSOLETE
    assert replacement.id != abandoned.id


def test_stale_worker_cannot_complete_or_fail_newer_generation(repository) -> None:
    source_id = uuid.uuid4()
    stale = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    current = repository.begin_generation("page", source_id, "2", {}, "a" * 64)
    with pytest.raises(StaleGenerationError):
        repository.complete_generation(stale.id, 3)
    repository.fail_generation(stale.id, "late_worker_failure")
    document = repository.session.scalar(select(IndexedDocument).where(IndexedDocument.source_id == source_id))
    repository.session.refresh(current)
    assert document.pending_generation_id == current.id
    assert document.state is DocumentState.UPDATING
    assert current.status is GenerationStatus.INDEXING


def test_interleaved_activation_rejects_superseded_worker(repository) -> None:
    source_id = uuid.uuid4()
    stale = repository.begin_generation("page", source_id, "1", {}, "a" * 64)
    current = repository.begin_generation("page", source_id, "2", {}, "a" * 64)
    repository.complete_generation(current.id, 0)
    with pytest.raises(StaleGenerationError):
        repository.activate_generation(stale.id, "1")
    repository.activate_generation(current.id, "2")
    document = repository.session.scalar(select(IndexedDocument).where(IndexedDocument.source_id == source_id))
    assert document.active_generation_id == current.id
    assert document.state is DocumentState.READY


def test_two_worker_sessions_preserve_newer_pending_generation(repository) -> None:
    factory = sessionmaker(repository.session.get_bind(), expire_on_commit=False)
    source_id = uuid.uuid4()
    with factory() as first_session, factory() as second_session:
        first_worker = IndexRepository(first_session)
        second_worker = IndexRepository(second_session)
        stale = first_worker.begin_generation("page", source_id, "1", {}, "a" * 64)
        current = second_worker.begin_generation("page", source_id, "2", {}, "a" * 64)
        first_worker.fail_generation(stale.id, "late_failure")
        document = second_session.scalar(select(IndexedDocument).where(IndexedDocument.source_id == source_id))
        second_session.refresh(document)
        assert document.pending_generation_id == current.id
        assert document.state is DocumentState.UPDATING
