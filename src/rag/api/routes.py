import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text

from rag.collection_routing import HYBRID, load_route
from rag.config import get_settings
from rag.db import SessionLocal, engine
from rag.embedding import embedding_identity
from rag.qdrant import create_qdrant_client, validate_schema

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    postgres: Literal["ok"]
    qdrant: Literal["ok"]


router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


def check_postgres() -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def check_qdrant() -> None:
    client = create_qdrant_client()
    try:
        client.get_collections()
    finally:
        client.close()


@router.get("/ready", response_model=ReadinessResponse, tags=["system"])
def ready() -> ReadinessResponse:
    unavailable: list[str] = []
    for service, check in (("postgres", check_postgres), ("qdrant", check_qdrant)):
        try:
            check()
        except Exception:
            logger.exception("Readiness check failed for %s", service)
            unavailable.append(service)

    if unavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "not_ready", "unavailable": unavailable},
        )
    return ReadinessResponse(status="ready", postgres="ok", qdrant="ok")


@router.get("/ready/index", tags=["system"])
def index_ready() -> dict[str, str]:
    settings = get_settings()
    fingerprint = embedding_identity(settings).fingerprint

    def selected_route():
        with SessionLocal() as session:
            route = load_route(session, settings.qdrant_collection, fingerprint)
            if route.phase != "ready" or route.layout_version != HYBRID:
                raise ValueError("Hybrid index is gated")
            return route.collection_name, route.revision

    try:
        name, revision = selected_route()
        client = create_qdrant_client(settings)
        try:
            validate_schema(client, name, settings.embedding_dimensions, hybrid=True)
        finally:
            client.close()
        if selected_route() != (name, revision):
            raise ValueError("Routing changed during readiness check")
    except Exception:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Hybrid index unavailable") from None
    return {"status": "ready"}

