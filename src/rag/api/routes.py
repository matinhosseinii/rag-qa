import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text

from rag.db import engine
from rag.qdrant import create_qdrant_client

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

