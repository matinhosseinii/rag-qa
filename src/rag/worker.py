import logging
import signal
import threading

from rag.config import get_settings
from rag.logging import configure_logging

logger = logging.getLogger(__name__)


def run_worker(stopping: threading.Event) -> None:
    logger.info("Ingestion worker started; no ingestion jobs are configured yet")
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

