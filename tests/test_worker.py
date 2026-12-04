import threading
import logging
from types import SimpleNamespace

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
