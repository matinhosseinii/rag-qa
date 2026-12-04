import threading
import logging
from types import SimpleNamespace
import pytest
from unittest.mock import AsyncMock, MagicMock

from sqlalchemy.exc import OperationalError

from rag.embedding import EmbeddingTimeoutError
from rag.mock_kb.errors import MockKBTimeoutError, MockKBAuthorizationError
from rag.qdrant import QdrantIndexError, QdrantTransientError

import rag.worker as worker_module
from rag.worker import run_worker


def test_worker_stops_when_shutdown_is_already_requested(caplog) -> None:
    caplog.set_level(logging.INFO)
    stopping = threading.Event()
    stopping.set()

    run_worker(stopping)

    assert "Ingestion worker stopped gracefully" in caplog.text


def test_worker_pauses_after_failure_without_retry_loop(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    stopping = threading.Event()
    attempts = []
    def fail_once(coroutine):
        coroutine.close()
        attempts.append(1)
        stopping.set()
        raise RuntimeError("untrusted detail")
    monkeypatch.setattr(worker_module, "get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(worker_module.asyncio, "run", fail_once)
    run_worker(stopping)
    assert attempts == [1]
    assert "untrusted detail" not in caplog.text
    assert "paused" in caplog.text


@pytest.mark.anyio
async def test_pending_wakeup_is_consumed_only_after_success(monkeypatch) -> None:
    stopping = threading.Event()
    consumed = []

    async def synchronize(settings):
        stopping.set()
        return True

    monkeypatch.setattr(worker_module, "_pending_wakeup", lambda: 7)
    monkeypatch.setattr(worker_module, "_consume_wakeup", consumed.append)
    monkeypatch.setattr(worker_module, "_synchronize_with_retries", synchronize)
    settings = SimpleNamespace(
        ingestion_poll_seconds=30,
        ingestion_wakeup_poll_seconds=0.01,
    )
    await worker_module._worker_loop(stopping, settings)
    assert consumed == [7]


@pytest.mark.anyio
async def test_failed_synchronization_preserves_pending_wakeup(monkeypatch) -> None:
    stopping = threading.Event()
    consumed = []

    async def synchronize(settings):
        stopping.set()
        return False

    monkeypatch.setattr(worker_module, "_pending_wakeup", lambda: 8)
    monkeypatch.setattr(worker_module, "_consume_wakeup", consumed.append)
    monkeypatch.setattr(worker_module, "_synchronize_with_retries", synchronize)
    settings = SimpleNamespace(
        ingestion_poll_seconds=30,
        ingestion_wakeup_poll_seconds=0.01,
    )
    await worker_module._worker_loop(stopping, settings)
    assert consumed == []


@pytest.mark.anyio
async def test_periodic_reconciliation_runs_without_webhook(monkeypatch) -> None:
    stopping = threading.Event()
    calls = []

    async def synchronize(settings):
        calls.append("reconciled")
        stopping.set()
        return True

    monkeypatch.setattr(worker_module, "_pending_wakeup", lambda: None)
    monkeypatch.setattr(worker_module, "_synchronize_with_retries", synchronize)
    settings = SimpleNamespace(
        ingestion_poll_seconds=30,
        ingestion_wakeup_poll_seconds=0.01,
    )
    await worker_module._worker_loop(stopping, settings)
    assert calls == ["reconciled"]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [MockKBTimeoutError, EmbeddingTimeoutError, QdrantTransientError])
async def test_transient_failures_use_bounded_retries(monkeypatch, failure):
    synchronize = AsyncMock(side_effect=failure("private detail"))
    sleep = AsyncMock()
    monkeypatch.setattr(worker_module, "_synchronize_once", synchronize)
    monkeypatch.setattr(worker_module.asyncio, "sleep", sleep)
    settings = SimpleNamespace(
        ingestion_transient_max_retries=2,
        ingestion_retry_base_seconds=1,
        ingestion_retry_max_seconds=1.5,
    )
    assert await worker_module._synchronize_with_retries(settings) is False
    assert synchronize.await_count == 3
    assert [call.args[0] for call in sleep.await_args_list] == [1, 1.5]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [MockKBAuthorizationError, QdrantIndexError])
async def test_permanent_failure_propagates_without_retry(monkeypatch, failure):
    original = failure("private detail")
    synchronize = AsyncMock(side_effect=original)
    monkeypatch.setattr(worker_module, "_synchronize_once", synchronize)
    with pytest.raises(failure) as raised:
        await worker_module._synchronize_with_retries(SimpleNamespace())
    assert raised.value is original
    synchronize.assert_awaited_once()


@pytest.fixture
def locked_pass_connection(monkeypatch):
    connection = MagicMock()
    connection.invalidated = False
    lock_result, probe_result, unlock_result = MagicMock(), MagicMock(), MagicMock()
    lock_result.scalar_one.return_value = True
    unlock_result.scalar_one.return_value = True
    connection.execute.side_effect = [lock_result, probe_result, unlock_result]
    monkeypatch.setattr(
        worker_module, "engine",
        SimpleNamespace(connect=lambda: connection),
    )
    connection.__enter__.return_value = connection
    monkeypatch.setattr(worker_module.event, "listen", MagicMock())
    monkeypatch.setattr(worker_module, "_run_ingestion", AsyncMock())
    return connection, unlock_result


def test_locked_pass_checks_successful_unlock(locked_pass_connection):
    connection, result = locked_pass_connection
    assert worker_module._locked_pass(object()) is True
    assert "pg_advisory_unlock" in str(connection.execute.call_args.args[0])
    result.scalar_one.assert_called_once_with()
    connection.invalidate.assert_not_called()


def test_locked_pass_discards_connection_on_false_unlock(locked_pass_connection):
    connection, result = locked_pass_connection
    result.scalar_one.return_value = False
    with pytest.raises(worker_module.SynchronizationOwnershipLost):
        worker_module._locked_pass(object())
    connection.invalidate.assert_called_once_with()


@pytest.mark.parametrize("failure", [
    worker_module.SynchronizationOwnershipLost(),
    OperationalError(None, None, RuntimeError("connection lost")),
    RuntimeError("unexpected cleanup failure"),
])
def test_locked_pass_discards_connection_on_cleanup_error(locked_pass_connection, failure):
    connection, result = locked_pass_connection
    result.scalar_one.side_effect = failure
    with pytest.raises(type(failure)) as raised:
        worker_module._locked_pass(object())
    assert raised.value is failure
    connection.invalidate.assert_called_once_with()


def test_locked_pass_preserves_ingestion_error_on_cleanup_failure(
    monkeypatch, locked_pass_connection, caplog,
):
    connection, result = locked_pass_connection
    original = MockKBTimeoutError("ingestion failed")
    monkeypatch.setattr(worker_module, "_run_ingestion", AsyncMock(side_effect=original))
    acquire_result = MagicMock()
    acquire_result.scalar_one.return_value = True
    connection.execute.side_effect = [acquire_result, result]
    result.scalar_one.return_value = False
    with pytest.raises(MockKBTimeoutError) as raised:
        worker_module._locked_pass(object())
    assert raised.value is original
    connection.invalidate.assert_called_once_with()
    assert "Synchronization lock connection discarded" in caplog.text
