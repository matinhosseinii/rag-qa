import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials

from rag import conversations as store
from rag.api.retrieval import bearer, parse_search_request, verify_search_identity
from rag.config import Settings, get_settings
from rag.generation import InvalidModelOutput
from rag.retrieval import SearchUserDenied
from rag.qa import Citation, ocr_warning_for_citations

import logging

logger = logging.getLogger(__name__)

class SafeConversationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request):
            try:
                return await handler(request)
            except RequestValidationError:
                raise _error(422, "Invalid conversation request") from None

        return route


router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"], route_class=SafeConversationRoute)
admin_router = APIRouter(prefix="/api/v1/admin/conversations", tags=["admin conversations"], route_class=SafeConversationRoute)
SettingsDep = Annotated[Settings, Depends(get_settings)]
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
Limit = Annotated[int, Query(ge=1, le=20)]
SequenceCursor = Annotated[int, Query(ge=0, le=2**63 - 1)]
IdempotencyKey = Annotated[str, Header(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9._:-]+$")]


@asynccontextmanager
async def authorized(request, response, credentials, settings, *, admin=False):
    deadline = asyncio.get_running_loop().time() + settings.qa_deadline_seconds
    try:
        async with asyncio.timeout_at(deadline):
            user_id = verify_search_identity(request, credentials, settings).user_id
            await store.current_user(settings, user_id, admin=admin)
            yield user_id, deadline
    except HTTPException as exc:
        exc.headers = {**(exc.headers or {}), "Cache-Control": "no-store"}
        raise
    except SearchUserDenied:
        raise _error(403, "User access unavailable") from None
    except store.ConversationNotFound:
        raise _error(404, "Conversation unavailable") from None
    except store.ConversationConflict:
        raise _error(409, "Conversation request conflict") from None
    except InvalidModelOutput:
        raise _error(502, "Invalid generation response") from None
    except Exception as exc:
        from rag.generation import GenerationUnavailable

        if isinstance(exc, GenerationUnavailable):
            logger.warning(
                "conversation_failed category=GenerationUnavailable reason=%s",
                str(exc),
            )
        else:
            logger.warning(
                "conversation_failed category=%s",
                type(exc).__name__,
            )

        raise _error(503, "Conversation service unavailable") from None
    response.headers["Cache-Control"] = "no-store"


def _error(status, detail):
    return HTTPException(status, detail, headers={"Cache-Control": "no-store"})


def _turn(turn, visible):
    citations = [Citation.model_validate(item) for item in turn.citations] if visible else []
    return {
        "sequence_number": turn.sequence_number, "question": turn.question,
        "created_at": turn.created_at, "unavailable": not visible,
        "response": {
            "status": turn.status, "answer": turn.answer,
            "generation_source": turn.generation_source,
            "citations": [item.model_dump(mode="json") for item in citations],
            "ocr_warning": ocr_warning_for_citations(citations),
        } if visible else None,
    }


@router.post("", status_code=201)
async def create_conversation(request: Request, response: Response, credentials: Credentials,
                              settings: SettingsDep):
    async with authorized(request, response, credentials, settings) as (owner, _):
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 1024:
                raise _error(422, "Expected empty JSON object")
            body.extend(part)
        try:
            if json.loads(body) != {}:
                raise ValueError
        except ValueError:
            raise _error(422, "Expected empty JSON object") from None
        row = await asyncio.to_thread(store.create, owner, settings.conversation_retention_days)
        return {"id": row.id, "created_at": row.created_at, "expires_at": row.expires_at}


@router.post("/{conversation_id}/turns")
async def submit_turn(conversation_id: UUID, request: Request, response: Response,
                      credentials: Credentials, settings: SettingsDep, idempotency_key: IdempotencyKey):
    async with authorized(request, response, credentials, settings) as (owner, deadline):
        question = await parse_search_request(request, settings)
        turn, visible = await store.submit(settings, conversation_id, owner, idempotency_key, question, deadline)
        return _turn(turn, visible)


async def _messages(settings, viewer, owner, conversation_id, after, limit, *, admin):
    rows = await asyncio.to_thread(store.read_turns, conversation_id, owner, after, limit + 1)
    page = rows[:limit]
    visible = await store.visible_turns(settings, viewer, page)
    await store.current_user(settings, viewer, admin=admin)
    await asyncio.to_thread(store.check_conversation, conversation_id, owner)
    return {"messages": [_turn(turn, turn.id in visible) for turn, _ in page],
            "next_after": page[-1][0].sequence_number if len(rows) > limit else None}


@router.get("/{conversation_id}/messages")
async def owner_messages(conversation_id: UUID, request: Request, response: Response,
                         credentials: Credentials, settings: SettingsDep,
                         after: SequenceCursor = 0, limit: Limit = 10):
    async with authorized(request, response, credentials, settings) as (owner, _):
        return await _messages(settings, owner, owner, conversation_id, after, limit, admin=False)


@admin_router.get("")
async def admin_list(request: Request, response: Response, credentials: Credentials,
                     settings: SettingsDep, after: UUID | None = None, limit: Limit = 10):
    async with authorized(request, response, credentials, settings, admin=True):
        rows = await asyncio.to_thread(store.list_conversations, after, limit)
        now = datetime.now(UTC)
        return {"conversations": [
            {"id": row.id, "owner_user_id": row.owner_user_id, "created_at": row.created_at,
             "last_activity_at": row.last_activity_at, "expired": row.expires_at <= now}
            for row in rows[:limit]
        ], "next_after": rows[limit - 1].id if len(rows) > limit else None}


@admin_router.get("/{conversation_id}/messages")
async def admin_messages(conversation_id: UUID, request: Request, response: Response,
                         credentials: Credentials, settings: SettingsDep,
                         after: SequenceCursor = 0, limit: Limit = 10):
    async with authorized(request, response, credentials, settings, admin=True) as (viewer, _):
        return await _messages(settings, viewer, None, conversation_id, after, limit, admin=True)


@admin_router.delete("/{conversation_id}", status_code=204)
async def admin_delete(conversation_id: UUID, request: Request, response: Response,
                       credentials: Credentials, settings: SettingsDep):
    async with authorized(request, response, credentials, settings, admin=True):
        await asyncio.to_thread(store.delete, conversation_id)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
