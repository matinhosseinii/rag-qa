import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from rag.config import Settings, get_settings
from rag.retrieval import SearchRequest, SearchResponse, SearchUserDenied, search
from rag.security.identity import IdentityVerificationError, IdentityVerifier

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])
bearer = HTTPBearer(auto_error=False)
MAX_BODY_BYTES = 32 * 1024  # Includes JSON escaping of a 2,000-character query.


async def parse_search_request(request: Request, settings: Settings) -> SearchRequest:
    try:
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > MAX_BODY_BYTES:
                raise ValueError("Body too large")
            body.extend(part)
        parsed = SearchRequest.model_validate_json(body)
        if "mode" not in parsed.model_fields_set:
            parsed.mode = settings.search_default_mode
        if "top_k" not in parsed.model_fields_set:
            parsed.top_k = settings.search_default_top_k
        if len(parsed.query) > settings.search_max_query_length or parsed.top_k > settings.search_max_top_k:
            raise ValueError("Configured search limit exceeded")
        return parsed
    except ValueError:
        raise HTTPException(422, "Invalid search request") from None


def verify_search_identity(request, credentials, settings):
    try:
        if credentials is None or len(request.headers.getlist("authorization")) != 1:
            raise IdentityVerificationError()
        return IdentityVerifier(settings).verify(credentials.credentials)
    except IdentityVerificationError:
        raise HTTPException(401, "Invalid identity assertion",
                            headers={"WWW-Authenticate": "Bearer"}) from None


@router.post(
    "/search", response_model=SearchResponse,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/json": {"schema": SearchRequest.model_json_schema()},
    }}},
)
async def search_route(
    request: Request,
    response: Response,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SearchResponse:
    identity = verify_search_identity(request, credentials, settings)
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.search_deadline_seconds
        async with asyncio.timeout_at(deadline):
            parsed = await parse_search_request(request, settings)
            result = await search(settings, parsed, identity.user_id)
            if loop.time() >= deadline:
                raise TimeoutError
    except HTTPException:
        raise
    except SearchUserDenied:
        raise HTTPException(403, "User access unavailable") from None
    except Exception:
        # Upstream exceptions may contain credentials, candidate data or query text.
        raise HTTPException(503, "Search unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    return result
