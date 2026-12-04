"""Integration checks requiring an isolated, migrated PostgreSQL database."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, delete, select, text, update
from sqlalchemy.orm import sessionmaker

from rag.index_models import (
    BootstrapStatus, IndexedDocument, IngestionBootstrap, SynchronizationWakeup,
    WebhookDelivery,
)
from rag.index_repository import IndexRepository
import rag.worker as worker


@pytest.fixture
def synchronization_sessions():
    url = os.getenv("RAG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("RAG_TEST_DATABASE_URL is not configured")
    database_engine = create_engine(url)
    factory = sessionmaker(bind=database_engine, expire_on_commit=False)
    with factory() as session:
        session.execute(delete(WebhookDelivery))
        session.execute(
            update(SynchronizationWakeup)
            .where(SynchronizationWakeup.id == 1)
            .values(
                requested_generation=0,
                consumed_generation=0,
                max_notified_checkpoint=0,
            )
        )
        session.commit()
    yield factory
    with factory() as session:
        session.execute(delete(WebhookDelivery))
        session.execute(
            update(SynchronizationWakeup)
            .where(SynchronizationWakeup.id == 1)
            .values(
                requested_generation=0,
                consumed_generation=0,
                max_notified_checkpoint=0,
            )
        )
        session.commit()
    database_engine.dispose()


def record(factory, delivery_id, checkpoint):
    with factory() as session:
        return IndexRepository(session).record_webhook_wakeup(
            delivery_id,
            checkpoint,
            retention_seconds=3600,
            max_records=100,
        )


def test_duplicate_is_coalesced_and_out_of_order_delivery_requests_wakeup(
    synchronization_sessions,
) -> None:
    factory = synchronization_sessions
    delivery_id = uuid4()
    assert record(factory, delivery_id, 58) is True
    assert record(factory, delivery_id, 58) is False
    assert record(factory, uuid4(), 40) is True
    with factory() as session:
        wakeup = session.get(SynchronizationWakeup, 1)
        assert wakeup.requested_generation == 2
        assert wakeup.max_notified_checkpoint == 58
        assert session.scalar(select(WebhookDelivery).where(
            WebhookDelivery.delivery_id == delivery_id
        )) is not None


def test_concurrent_duplicate_delivery_creates_one_wakeup(
    synchronization_sessions,
) -> None:
    factory = synchronization_sessions
    delivery_id = uuid4()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda _: record(factory, delivery_id, 61), range(2)
        ))
    assert sorted(results) == [False, True]
    with factory() as session:
        wakeup = session.get(SynchronizationWakeup, 1)
        assert wakeup.requested_generation == 1
        assert IndexRepository(session).pending_wakeup_generation() == 1


def test_wakeup_received_during_sync_survives_consumption_boundary(
    synchronization_sessions,
) -> None:
    factory = synchronization_sessions
    assert record(factory, uuid4(), 70) is True
    with factory() as session:
        observed = IndexRepository(session).pending_wakeup_generation()
    assert observed == 1
    assert record(factory, uuid4(), 69) is True
    with factory() as session:
        repository = IndexRepository(session)
        repository.consume_wakeup_through(observed)
    with factory() as session:
        assert IndexRepository(session).pending_wakeup_generation() == 2


def test_postgres_advisory_lock_serializes_workers(
    synchronization_sessions, monkeypatch,
) -> None:
    database_engine = synchronization_sessions.kw["bind"]
    monkeypatch.setattr(worker, "engine", database_engine)
    original = RuntimeError("pass failed")

    async def failing_pass(settings, session_factory):
        assert await worker._synchronize_once(settings) is False
        raise original

    monkeypatch.setattr(worker, "_run_ingestion", failing_pass)
    with pytest.raises(RuntimeError) as raised:
        worker._locked_pass(object())
    assert raised.value is original

    with database_engine.connect() as first, database_engine.connect() as second:
        for connection in (first, second):
            assert connection.scalar(
                text("SELECT pg_advisory_unlock(:key)"),
                {"key": worker._SYNCHRONIZATION_LOCK},
            ) is False

    async def successful_pass(settings, session_factory):
        pass

    monkeypatch.setattr(worker, "_run_ingestion", successful_pass)
    assert worker._locked_pass(object()) is True


def test_lock_loss_fences_stale_mutations_after_takeover(
    synchronization_sessions, monkeypatch,
) -> None:
    factory = synchronization_sessions
    monkeypatch.setattr(worker, "engine", factory.kw["bind"])
    source_id = uuid4()
    with factory() as session:
        bootstrap = IngestionBootstrap(
            status=BootstrapStatus.COMPLETE, initial_checkpoint=10,
            durable_checkpoint=10,
        )
        session.add(bootstrap)
        session.commit()
        bootstrap_id = bootstrap.id

    async def original_pass(settings, stale_factory):
        with stale_factory() as session:
            repository = IndexRepository(session)
            generation = repository.begin_generation("page", source_id, "1", {}, "f" * 64)
            repository.complete_generation(generation.id, 0)
        # Close the physical PostgreSQL connection and release its session lock.
        stale_factory.kw["bind"].invalidate()

        async def successor(settings, current_factory):
            with current_factory() as session:
                repository = IndexRepository(session)
                repository.mark_deleted("page", source_id)
                repository.note_authorization_change(bootstrap_id, 13)
                repository.advance_checkpoint(bootstrap_id, 13)

            for mutate in (
                lambda repo: repo.activate_generation(generation.id, "1"),
                lambda repo: repo.begin_generation("page", source_id, "1", {}, "f" * 64),
                lambda repo: repo.advance_checkpoint(bootstrap_id, 17),
                lambda repo: repo.note_authorization_change(bootstrap_id, 17),
            ):
                with stale_factory() as session:
                    with pytest.raises(worker.SynchronizationOwnershipLost):
                        mutate(IndexRepository(session))

        monkeypatch.setattr(worker, "_run_ingestion", successor)
        assert await worker._synchronize_once(settings) is True

    monkeypatch.setattr(worker, "_run_ingestion", original_pass)
    try:
        with pytest.raises(worker.SynchronizationOwnershipLost):
            worker._locked_pass(object())
        with factory() as session:
            bootstrap = session.get(IngestionBootstrap, bootstrap_id)
            assert bootstrap.durable_checkpoint == 13
            assert bootstrap.authorization_checkpoint == 13
            document = session.scalar(select(IndexedDocument).where(
                IndexedDocument.source_id == source_id
            ))
            assert document.state.value == "deleted"
            assert document.active_generation_id is None
    finally:
        with factory() as session:
            session.execute(delete(IndexedDocument).where(
                IndexedDocument.source_id == source_id
            ))
            session.execute(delete(IngestionBootstrap).where(
                IngestionBootstrap.id == bootstrap_id
            ))
            session.commit()
