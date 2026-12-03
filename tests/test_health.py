from fastapi.testclient import TestClient

from rag.api import routes
from rag.main import app


def test_health_endpoint() -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_endpoint_checks_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(routes, "check_postgres", lambda: None)
    monkeypatch.setattr(routes, "check_qdrant", lambda: None)

    response = TestClient(app).get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "postgres": "ok",
        "qdrant": "ok",
    }


def test_readiness_endpoint_reports_unavailable_dependencies(monkeypatch) -> None:
    def unavailable() -> None:
        raise ConnectionError("not available")

    monkeypatch.setattr(routes, "check_postgres", unavailable)
    monkeypatch.setattr(routes, "check_qdrant", lambda: None)

    response = TestClient(app).get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "detail": {"status": "not_ready", "unavailable": ["postgres"]}
    }

