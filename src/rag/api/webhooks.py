from __future__ import annotations

import hashlib
import hmac
import re
import time
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from rag.config import Settings, get_settings
from rag.db import SessionLocal
from rag.index_repository import IndexRepository, LifecycleError

router = APIRouter(prefix="/api/v1/webhooks", tags=["webhooks"])
_SIGNATURE = re.compile(r"v1=([0-9a-f]{64})\Z")


class MockKBWebhook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint: Annotated[StrictInt, Field(ge=0, le=2**63 - 1)]
    delivery_id: UUID
    event_timestamp: AwareDatetime
    schema_version: Literal["1.0"]


class WebhookAcknowledgement(BaseModel):
    status: Literal["accepted"] = "accepted"
    duplicate: bool


async def _limited_body(request: Request, maximum: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Malformed request") from exc
        if declared < 0:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Malformed request")
        if declared > maximum:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Payload too large")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > maximum:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Payload too large")
        body.extend(chunk)
    return bytes(body)


def _authenticate(
    body: bytes,
    timestamp_header: str,
    signature_header: str,
    settings: Settings,
) -> None:
    if len(timestamp_header) > 20 or not timestamp_header.isascii() or not timestamp_header.isdigit():
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid webhook authentication")
    timestamp = int(timestamp_header)
    if abs(int(time.time()) - timestamp) > settings.mock_kb_webhook_timestamp_skew_seconds:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid webhook authentication")
    match = _SIGNATURE.fullmatch(signature_header)
    if match is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid webhook authentication")
    supplied = match.group(1)
    signing_input = timestamp_header.encode("ascii") + b"." + body
    valid = False
    # Evaluate every configured key so key position is not exposed by timing.
    for secret in settings.mock_kb_webhook_signing_secrets:
        expected = hmac.new(
            secret.get_secret_value().encode("utf-8"), signing_input, hashlib.sha256
        ).hexdigest()
        valid = hmac.compare_digest(expected, supplied) or valid
    if not valid:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid webhook authentication")


@router.post(
    "/mock-kb",
    response_model=WebhookAcknowledgement,
    status_code=status.HTTP_202_ACCEPTED,
)
async def receive_mock_kb_webhook(
    request: Request,
    delivery_header: Annotated[
        str, Header(alias="X-Mock-KB-Webhook-Delivery")
    ],
    timestamp_header: Annotated[
        str, Header(alias="X-Mock-KB-Webhook-Timestamp")
    ],
    signature_header: Annotated[
        str, Header(alias="X-Mock-KB-Webhook-Signature")
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> WebhookAcknowledgement:
    body = await _limited_body(request, settings.mock_kb_webhook_max_body_bytes)
    _authenticate(body, timestamp_header, signature_header, settings)
    try:
        delivery_id = UUID(delivery_header)
        payload = MockKBWebhook.model_validate_json(body)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Malformed webhook") from exc
    if delivery_id != payload.delivery_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Delivery identifier mismatch")

    try:
        inserted = await run_in_threadpool(
            _persist_delivery, delivery_id, payload.checkpoint, settings
        )
    except (SQLAlchemyError, LifecycleError):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Webhook persistence unavailable"
        ) from None
    return WebhookAcknowledgement(duplicate=not inserted)


def _persist_delivery(delivery_id: UUID, checkpoint: int, settings: Settings) -> bool:
    with SessionLocal() as session:
        return IndexRepository(session).record_webhook_wakeup(
            delivery_id,
            checkpoint,
            retention_seconds=settings.mock_kb_webhook_delivery_retention_seconds,
            max_records=settings.mock_kb_webhook_max_delivery_records,
        )
