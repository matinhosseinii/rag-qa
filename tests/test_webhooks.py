import hashlib
import hmac
import json
import time
from contextlib import contextmanager
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

import rag.api.webhooks as webhook_module
from rag.config import Settings, get_settings
from rag.main import create_app


SECRET = "webhook-test-secret-with-at-least-32-characters"


def configured_settings(**changes) -> Settings:
    values = {
        "_env_file": None,
        "postgres_host": "db",
        "postgres_database": "rag",
        "postgres_user": "rag",
        "postgres_password": "secret",
        "mock_kb_webhook_signing_secrets": [SECRET],
    }
    values.update(changes)
    return Settings(**values)


def payload(delivery_id=None, **changes) -> bytes:
    value = {
        "checkpoint": 58,
        "delivery_id": str(delivery_id or uuid4()),
        "event_timestamp": "2026-12-04T07:11:37Z",
        "schema_version": "1.0",
    }
    value.update(changes)
    return json.dumps(value, separators=(",", ":")).encode()


def signature(body: bytes, timestamp: str, secret: str = SECRET) -> str:
    digest = hmac.new(
        secret.encode(), timestamp.encode("ascii") + b"." + body, hashlib.sha256
    ).hexdigest()
    return "v1=" + digest


def client(monkeypatch, settings=None, *, inserted=True):
    configured = settings or configured_settings()
    recorded = []

    class Repository:
        def __init__(self, session): pass
        def record_webhook_wakeup(self, delivery_id, checkpoint, **limits):
            recorded.append((delivery_id, checkpoint, limits))
            return inserted

    @contextmanager
    def session_override():
        yield object()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: configured
    monkeypatch.setattr(webhook_module, "SessionLocal", session_override)
    monkeypatch.setattr(webhook_module, "IndexRepository", Repository)
    return TestClient(app), recorded


def test_persistence_outage_returns_controlled_503(monkeypatch, caplog):
    test_client, recorded = client(monkeypatch)

    def unavailable():
        raise OperationalError("private query", {}, RuntimeError("private detail"))

    monkeypatch.setattr(webhook_module, "SessionLocal", unavailable)
    delivery_id = uuid4()
    body = payload(delivery_id)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body, headers=headers(body, delivery_id)
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Webhook persistence unavailable"}
    assert not recorded
    assert "private detail" not in caplog.text


def headers(body: bytes, delivery_id, timestamp=None, secret=SECRET):
    timestamp = timestamp or str(int(time.time()))
    return {
        "X-Mock-KB-Webhook-Delivery": str(delivery_id),
        "X-Mock-KB-Webhook-Timestamp": timestamp,
        "X-Mock-KB-Webhook-Signature": signature(body, timestamp, secret),
        "Content-Type": "application/json",
    }


def test_valid_signature_durably_records_wakeup(monkeypatch) -> None:
    delivery_id = uuid4()
    body = payload(delivery_id)
    test_client, recorded = client(monkeypatch)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body, headers=headers(body, delivery_id)
    )
    assert response.status_code == 202
    assert response.json() == {"status": "accepted", "duplicate": False}
    assert recorded[0][:2] == (delivery_id, 58)


def test_invalid_signature_is_rejected_without_persistence(monkeypatch) -> None:
    delivery_id = uuid4()
    body = payload(delivery_id)
    test_client, recorded = client(monkeypatch)
    request_headers = headers(body, delivery_id)
    request_headers["X-Mock-KB-Webhook-Signature"] = "v1=" + "0" * 64
    response = test_client.post("/api/v1/webhooks/mock-kb", content=body, headers=request_headers)
    assert response.status_code == 401
    assert recorded == []


def test_stale_timestamp_is_rejected(monkeypatch) -> None:
    delivery_id = uuid4()
    body = payload(delivery_id)
    test_client, recorded = client(monkeypatch)
    stale = str(int(time.time()) - 301)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body,
        headers=headers(body, delivery_id, timestamp=stale),
    )
    assert response.status_code == 401
    assert recorded == []


def test_rotated_secret_is_accepted(monkeypatch) -> None:
    old_secret = "old-webhook-secret-with-at-least-32-characters"
    delivery_id = uuid4()
    body = payload(delivery_id)
    settings = configured_settings(
        mock_kb_webhook_signing_secrets=[SECRET, old_secret]
    )
    test_client, recorded = client(monkeypatch, settings)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body,
        headers=headers(body, delivery_id, secret=old_secret),
    )
    assert response.status_code == 202
    assert len(recorded) == 1


def test_oversized_payload_is_rejected_before_authentication(monkeypatch) -> None:
    delivery_id = uuid4()
    body = b"{" + b" " * 256 + b"}"
    test_client, recorded = client(
        monkeypatch, configured_settings(mock_kb_webhook_max_body_bytes=128)
    )
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body, headers=headers(body, delivery_id)
    )
    assert response.status_code == 413
    assert recorded == []


def test_schema_and_delivery_id_mismatch_fail_closed(monkeypatch) -> None:
    body_id = uuid4()
    malformed = payload(body_id, checkpoint="58", unexpected=True)
    test_client, recorded = client(monkeypatch)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=malformed,
        headers=headers(malformed, body_id),
    )
    assert response.status_code == 400
    assert recorded == []

    valid = payload(body_id)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=valid,
        headers=headers(valid, uuid4()),
    )
    assert response.status_code == 400
    assert recorded == []


def test_duplicate_delivery_is_acknowledged_without_new_wakeup(monkeypatch) -> None:
    delivery_id = uuid4()
    body = payload(delivery_id)
    test_client, recorded = client(monkeypatch, inserted=False)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body, headers=headers(body, delivery_id)
    )
    assert response.status_code == 202
    assert response.json()["duplicate"] is True
    assert len(recorded) == 1


def test_logs_do_not_contain_signature_secret_or_raw_body(monkeypatch, caplog) -> None:
    marker = "RAW_BODY_SECRET_MARKER"
    delivery_id = uuid4()
    body = payload(delivery_id, event_timestamp=marker)
    test_client, _ = client(monkeypatch)
    response = test_client.post(
        "/api/v1/webhooks/mock-kb", content=body, headers=headers(body, delivery_id)
    )
    assert response.status_code == 400
    assert marker not in caplog.text
    assert SECRET not in caplog.text
    assert signature(body, str(int(time.time())))[3:] not in caplog.text
