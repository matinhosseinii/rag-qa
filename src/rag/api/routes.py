import json
import logging

import httpx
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



@router.get("/ready/inference", tags=["system"])
async def inference_ready() -> dict[str, str]:
    settings = get_settings()
    if settings.embedding_provider != "ollama" or settings.generation_provider != "ollama":
        raise HTTPException(503, "Local inference is not selected")
    try:
        async with httpx.AsyncClient(base_url=str(settings.ollama_base_url), timeout=5,
                                     follow_redirects=False, trust_env=False) as client:
            async with client.stream("GET", "/api/tags") as response:
                if response.status_code != 200:
                    raise ValueError
                body = bytearray()
                async for part in response.aiter_bytes():
                    if len(body) + len(part) > 1024 * 1024:
                        raise ValueError
                    body.extend(part)
        models = {item["name"] for item in json.loads(body)["models"]}
        if not {settings.embedding_model, settings.generation_model} <= models:
            raise ValueError
    except Exception:
        raise HTTPException(503, "Local inference unavailable; verify server and provisioned models") from None
    return {"status": "ready"}
