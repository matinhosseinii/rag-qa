import asyncio
import logging
import signal
import threading
import time
from contextlib import contextmanager

from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError

from rag.config import Settings, get_settings
from rag.collection_routing import load_route
from rag.db import SessionLocal, create_session_factory, engine
from rag.embedding import (
    EmbeddingProviderUnavailableError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    create_embedding_provider,
)
from rag.index_repository import IndexRepository
from rag.ingestion import (
    EmbeddingRateLimitExhaustedError, IngestionService, SourceChangedError, error_code,
)
from rag.logging import configure_logging
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBServiceUnavailableError, MockKBTimeoutError
from rag.qdrant import QdrantTransientError, VersionedQdrantIndex, create_qdrant_client

logger = logging.getLogger(__name__)
_SYNCHRONIZATION_LOCK = 0x52414753594E43


class SynchronizationOwnershipLost(SQLAlchemyError):
    """The pass cannot continue on a replacement PostgreSQL connection."""


_TRANSIENT_FAILURES = (
    MockKBServiceUnavailableError,
    MockKBTimeoutError,
    EmbeddingProviderUnavailableError,
    EmbeddingTimeoutError,
    EmbeddingRateLimitError,
    QdrantTransientError,
    SourceChangedError,
)


def _pending_wakeup() -> int | None:
    with SessionLocal() as session:
        return IndexRepository(session).pending_wakeup_generation()


def _consume_wakeup(generation: int) -> None:
    with SessionLocal() as session:
        IndexRepository(session).consume_wakeup_through(generation)


async def _synchronize_once(settings: Settings) -> bool:
    return await asyncio.to_thread(_locked_pass, settings)


def _locked_pass(settings: Settings) -> bool:
    with synchronization_connection() as connection:
        if connection is None:
            return False
        return asyncio.run(_run_ingestion(settings, create_session_factory(connection))) is not False


@contextmanager
def synchronization_connection():
    # Bind every ingestion transaction to the backend holding the lock.
    # Commits preserve the session lock, but a disconnected backend cannot write.
    with engine.connect() as lock_connection:
        owner = lock_connection.connection.dbapi_connection

        def require_original_backend(conn, cursor, statement, parameters, context, many):
            if conn.connection.dbapi_connection is not owner:
                raise SynchronizationOwnershipLost()

        event.listen(lock_connection, "before_cursor_execute", require_original_backend)
        try:
            acquired = lock_connection.execute(
                text("SELECT pg_try_advisory_lock(:key)"),
                {"key": _SYNCHRONIZATION_LOCK},
            ).scalar_one()
            lock_connection.commit()
        except BaseException:
            lock_connection.invalidate()
            raise
        if not acquired:
            yield None
            return
        pass_succeeded = False
        try:
            yield lock_connection
            lock_connection.execute(text("SELECT 1"))
            pass_succeeded = True
        finally:
            try:
                lock_connection.rollback()
                if lock_connection.invalidated:
                    raise SynchronizationOwnershipLost()
                unlocked = lock_connection.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": _SYNCHRONIZATION_LOCK},
                ).scalar_one()
                if unlocked is not True:
                    raise SynchronizationOwnershipLost()
                lock_connection.rollback()
            except BaseException:
                lock_connection.invalidate()
                logger.warning("Synchronization lock connection discarded")
                if pass_succeeded:
                    raise


async def _run_ingestion(settings: Settings, session_factory) -> bool:
    embeddings = create_embedding_provider(settings)
    try:
        with session_factory() as session:
            route = load_route(session, settings.qdrant_collection, embeddings.identity.fingerprint)
        if route.phase == "maintenance":
            return False
        async with MockKBClient(settings) as mock_kb:
            client = create_qdrant_client(settings)
            try:
                index = VersionedQdrantIndex(client, settings, route=route)
                await index.ensure_collection(embeddings.identity.fingerprint)
                await IngestionService(
                    settings, mock_kb, embeddings, index, session_factory,
                ).bootstrap()
            finally:
                client.close()
        return True
    finally:
        await embeddings.aclose()


async def _synchronize_with_retries(settings: Settings) -> bool:
    attempt = 0
    while True:
        try:
            return await _synchronize_once(settings)
        except _TRANSIENT_FAILURES as exc:
            if attempt >= settings.ingestion_transient_max_retries:
                logger.warning("Synchronization paused after bounded transient retries")
                return False
            delay = min(
                settings.ingestion_retry_max_seconds,
                settings.ingestion_retry_base_seconds * (2**attempt),
            )
            attempt += 1
            logger.warning(
                "Transient synchronization failure code=%s retry=%d",
                error_code(exc), attempt,
            )
            await asyncio.sleep(delay)
        except (EmbeddingRateLimitExhaustedError, SQLAlchemyError) as exc:
            logger.warning("Synchronization deferred code=%s", error_code(exc))
            return False
        except Exception as exc:
            logger.error("Synchronization stopped code=%s", error_code(exc))
            raise


async def _worker_loop(stopping: threading.Event, settings: Settings) -> None:
    next_reconciliation = time.monotonic()
    retry_after = next_reconciliation
    while not stopping.is_set():
        try:
            now = time.monotonic()
            if now >= retry_after:
                wakeup_generation = await asyncio.to_thread(_pending_wakeup)
                if wakeup_generation is not None or now >= next_reconciliation:
                    completed = await _synchronize_with_retries(settings)
                    if completed and wakeup_generation is not None:
                        await asyncio.to_thread(_consume_wakeup, wakeup_generation)
                    next_reconciliation = time.monotonic() + settings.ingestion_poll_seconds
                    if not completed:
                        retry_after = next_reconciliation
        except SQLAlchemyError:
            logger.warning("Synchronization wake-up database unavailable")
            retry_after = time.monotonic() + settings.ingestion_poll_seconds
        await asyncio.to_thread(stopping.wait, settings.ingestion_wakeup_poll_seconds)


def run_worker(stopping: threading.Event) -> None:
    settings = get_settings()
    logger.info("Continuous ingestion worker started")
    if not stopping.is_set():
        try:
            asyncio.run(_worker_loop(stopping, settings))
        except Exception:
            logger.error("Ingestion worker paused after an internal failure")
            stopping.wait()
    logger.info("Ingestion worker stopped gracefully")


def main() -> None:
    configure_logging(get_settings().log_level)
    stopping = threading.Event()

    def request_shutdown(signum: int, _frame: object) -> None:
        logger.info("Shutdown requested by signal %s", signal.Signals(signum).name)
        stopping.set()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    run_worker(stopping)


if __name__ == "__main__":
    main()

