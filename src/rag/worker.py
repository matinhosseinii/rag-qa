import asyncio
import logging
import signal
import threading

from rag.config import get_settings
from rag.logging import configure_logging
from rag.db import SessionLocal
from rag.embedding import create_embedding_provider
from rag.ingestion import IngestionService
from rag.mock_kb.client import MockKBClient
from rag.qdrant import VersionedQdrantIndex, create_qdrant_client

logger = logging.getLogger(__name__)


def run_worker(stopping: threading.Event) -> None:
    settings = get_settings()
    logger.info("Initial ingestion worker started")
    if not stopping.is_set():
        async def ingest() -> None:
            async with MockKBClient(settings) as mock_kb:
                embeddings = create_embedding_provider(settings)
                try:
                    service = IngestionService(
                        settings=settings,
                        mock_kb=mock_kb,
                        embeddings=embeddings,
                        qdrant=VersionedQdrantIndex(create_qdrant_client(settings), settings),
                        session_factory=SessionLocal,
                    )
                    await service.bootstrap()
                finally:
                    await embeddings.aclose()
        try:
            asyncio.run(ingest())
        except Exception:
            # Failure details are persisted as safe codes by ingestion. Keep the
            # process paused to avoid a hot Compose restart loop; an operator
            # restarts it after correcting the dependency or source failure.
            logger.error("Initial ingestion paused; inspect persisted safe failure codes")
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

