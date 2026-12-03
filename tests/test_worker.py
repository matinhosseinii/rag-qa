import threading
import logging

from rag.worker import run_worker


def test_worker_stops_when_shutdown_is_already_requested(caplog) -> None:
    caplog.set_level(logging.INFO)
    stopping = threading.Event()
    stopping.set()

    run_worker(stopping)

    assert "Ingestion worker stopped gracefully" in caplog.text
