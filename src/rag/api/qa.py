import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials

from rag.api.retrieval import bearer, parse_search_request, verify_search_identity
from rag.config import Settings, get_settings
from rag.generation import GenerationUnavailable, InvalidModelOutput
from rag.qa import QAResponse, ask
from rag.retrieval import SearchRequest, SearchUserDenied

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/qa", tags=["qa"])


@router.post(
    "/ask", response_model=QAResponse,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/json": {"schema": SearchRequest.model_json_schema()},
    }}},
)
async def ask_route(
    request: Request,
    response: Response,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> QAResponse:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.qa_deadline_seconds
    try:
        async with asyncio.timeout_at(deadline):
            identity = verify_search_identity(request, credentials, settings)
            parsed = await parse_search_request(request, settings)
            result = await ask(settings, parsed, identity.user_id, deadline)
            if loop.time() >= deadline:
                raise TimeoutError
    except HTTPException:
        raise
    except SearchUserDenied:
        raise HTTPException(403, "User access unavailable") from None
    except InvalidModelOutput:
        logger.warning("qa_failed category=invalid_output")
        raise HTTPException(502, "Invalid generation response") from None
    except (GenerationUnavailable, TimeoutError) as exc:
        logger.warning("qa_failed category=%s", type(exc).__name__)
        raise HTTPException(503, "QA unavailable") from None
    except Exception:
        logger.warning("qa_failed category=dependency_or_consistency")
        raise HTTPException(503, "QA unavailable") from None
    response.headers["Cache-Control"] = "no-store"
    return result
