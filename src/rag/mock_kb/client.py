import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from types import TracebackType
from typing import TypeVar
from urllib.parse import quote
from uuid import UUID

import httpx
from pydantic import BaseModel, ValidationError

from rag.config import Settings, get_settings
from rag.mock_kb.errors import (
    MockKBAuthenticationError,
    MockKBAuthorizationError,
    MockKBMalformedResponseError,
    MockKBNotFoundError,
    MockKBPermissionResponseError,
    MockKBResponseTooLargeError,
    MockKBServiceUnavailableError,
    MockKBTimeoutError,
    MockKBValidationError,
)
from rag.mock_kb.models import (
    AttachmentMetadata,
    BatchPermissionRequest,
    BatchPermissionResponse,
    ChangePage,
    DocumentMetadata,
    DocumentKey,
    DocumentPage,
    DocumentType,
    PageMetadata,
    PermissionDocument,
    PermissionResult,
    UserStatus,
)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class MockKBClient:
    """Read-only, service-authenticated client for the Mock KB integration API."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._owns_client = http_client is None
        self._base_url = httpx.URL(
            str(self._settings.mock_kb_base_url).rstrip("/") + "/"
        )
        self._request_headers = {
            "Authorization": (
                "Bearer " + self._settings.mock_kb_service_token.get_secret_value()
            ),
            "Accept": "application/json",
        }
        if http_client is not None and self._origin(http_client.base_url) != self._origin(
            self._base_url
        ):
            raise ValueError("Injected HTTP client origin must match Mock KB origin")
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._request_headers,
            timeout=httpx.Timeout(
                connect=self._settings.mock_kb_connect_timeout_seconds,
                read=self._settings.mock_kb_read_timeout_seconds,
                write=self._settings.mock_kb_write_timeout_seconds,
                pool=self._settings.mock_kb_pool_timeout_seconds,
            ),
            follow_redirects=False,
        )

    async def __aenter__(self) -> "MockKBClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def list_documents(
        self, *, cursor: str | None = None, limit: int = 100
    ) -> DocumentPage:
        if not 1 <= limit <= 100:
            raise ValueError("Document limit must be between 1 and 100")
        params: dict[str, str | int] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        page = await self._request_model(
            "GET", "/api/v1/integration/documents", DocumentPage, params=params
        )
        if len(page.items) > limit:
            raise MockKBMalformedResponseError(
                "Mock KB returned more documents than requested"
            )
        return page

    async def iter_document_pages(
        self, *, cursor: str | None = None, limit: int = 100
    ) -> AsyncIterator[DocumentPage]:
        seen = {cursor} if cursor is not None else set()
        while True:
            page = await self.list_documents(cursor=cursor, limit=limit)
            next_cursor = page.next_cursor
            if next_cursor is not None and next_cursor in seen:
                raise MockKBMalformedResponseError(
                    "Mock KB returned a repeated document cursor"
                )
            yield page
            if next_cursor is None:
                return
            seen.add(next_cursor)
            cursor = next_cursor

    async def get_document(self, document: DocumentKey) -> DocumentMetadata:
        model = (
            PageMetadata
            if document.type is DocumentType.PAGE
            else AttachmentMetadata
        )
        return await self._request_model("GET", self._document_path(document), model)

    async def get_document_content(self, document: DocumentKey) -> str | bytes:
        max_bytes = (
            self._settings.mock_kb_max_markdown_bytes
            if document.type is DocumentType.PAGE
            else self._settings.mock_kb_max_pdf_bytes
        )
        content = await self._request_bytes(
            "GET", self._document_path(document) + "/content", max_bytes=max_bytes
        )

        if document.type is DocumentType.ATTACHMENT:
            if not content.startswith(b"%PDF-"):
                raise MockKBMalformedResponseError(
                    "Mock KB attachment content is not a PDF"
                )
            return content
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MockKBMalformedResponseError(
                "Mock KB page content is not valid UTF-8"
            ) from exc

    async def get_changes(
        self, *, after: int | None = None, limit: int = 500
    ) -> ChangePage:
        if not 1 <= limit <= 500:
            raise ValueError("Change limit must be between 1 and 500")
        params: dict[str, int] = {"limit": limit}
        if after is not None:
            if after < 0:
                raise ValueError("Change checkpoint cannot be negative")
            params["after"] = after
        page = await self._request_model(
            "GET", "/api/v1/integration/changes", ChangePage, params=params
        )
        if len(page.items) > limit:
            raise MockKBMalformedResponseError(
                "Mock KB returned more changes than requested"
            )
        self._validate_change_page(page, requested_after=after if after is not None else 0)
        return page

    async def iter_change_pages(
        self, *, after: int | None = None, limit: int = 500
    ) -> AsyncIterator[ChangePage]:
        current_after = after
        seen: set[int] = set()
        while True:
            page = await self.get_changes(after=current_after, limit=limit)
            yield page
            if not page.items or page.next_after >= page.checkpoint:
                return
            if (
                page.next_after in seen
                or (current_after is not None and page.next_after <= current_after)
            ):
                raise MockKBMalformedResponseError(
                    "Mock KB returned a non-advancing change checkpoint"
                )
            seen.add(page.next_after)
            current_after = page.next_after

    async def check_permissions(
        self, user_id: UUID, documents: Sequence[DocumentKey]
    ) -> list[PermissionResult]:
        request = BatchPermissionRequest(
            user_id=user_id,
            documents=[
                PermissionDocument(type=document.type, id=document.id)
                for document in documents
            ],
        )
        response = await self._request_model(
            "POST",
            "/api/v1/integration/permissions/check-batch",
            BatchPermissionResponse,
            json=request.model_dump(mode="json"),
        )

        requested = Counter((item.type, item.id) for item in request.documents)
        received = Counter((item.type, item.id) for item in response.results)
        if requested != received:
            raise MockKBPermissionResponseError(
                "Permission results do not exactly match requested documents"
            )
        decisions: dict[tuple[DocumentType, UUID], bool] = {}
        for result in response.results:
            key = (result.type, result.id)
            previous = decisions.setdefault(key, result.allowed)
            if previous != result.allowed:
                raise MockKBPermissionResponseError(
                    "Permission results contain conflicting decisions"
                )
        return response.results

    async def get_user(self, user_id: UUID) -> UserStatus:
        path_id = quote(str(user_id), safe="")
        return await self._request_model(
            "GET", f"/api/v1/integration/users/{path_id}", UserStatus
        )

    async def require_active_user(self, user_id: UUID) -> UserStatus:
        user = await self.get_user(user_id)
        if not user.is_active:
            raise MockKBAuthorizationError("Mock KB user is disabled")
        return user

    def _validate_change_page(
        self, page: ChangePage, *, requested_after: int
    ) -> None:
        if not requested_after <= page.next_after <= page.checkpoint:
            raise MockKBMalformedResponseError(
                "Mock KB returned inconsistent change-feed bounds"
            )

        if not page.items:
            if page.next_after != requested_after:
                raise MockKBMalformedResponseError(
                    "Mock KB advanced an empty change-feed page"
                )
            return

        previous = requested_after
        for event in page.items:
            if not previous < event.sequence <= page.next_after:
                raise MockKBMalformedResponseError(
                    "Mock KB returned out-of-range or unordered change events"
                )
            previous = event.sequence

        if page.next_after != page.items[-1].sequence:
            raise MockKBMalformedResponseError(
                "Mock KB next_after does not match the last event sequence"
            )

    def _document_path(self, document: DocumentKey) -> str:
        path_id = quote(str(document.id), safe="")
        return f"/api/v1/integration/documents/{document.type.value}/{path_id}"

    async def _request_model(
        self,
        method: str,
        path: str,
        model: type[ResponseModel],
        **kwargs: object,
    ) -> ResponseModel:
        content = await self._request_bytes(
            method,
            path,
            max_bytes=self._settings.mock_kb_max_json_bytes,
            **kwargs,
        )
        try:
            return model.model_validate_json(content)
        except ValidationError as exc:
            raise MockKBMalformedResponseError(
                "Mock KB returned a malformed response"
            ) from exc

    async def _request_bytes(
        self, method: str, path: str, *, max_bytes: int, **kwargs: object
    ) -> bytes:
        kwargs["headers"] = self._request_headers
        try:
            url = self._base_url.join(path.lstrip("/"))
            async with asyncio.timeout(
                self._settings.mock_kb_request_deadline_seconds
            ):
                async with self._client.stream(method, url, **kwargs) as response:
                    self._raise_for_status(response)
                    self._check_content_length(response, max_bytes)
                    content = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                        if len(content) + len(chunk) > max_bytes:
                            raise MockKBResponseTooLargeError(
                                "Mock KB content exceeded the configured size limit"
                            )
                        content.extend(chunk)
                    return bytes(content)
        except MockKBResponseTooLargeError:
            raise
        except httpx.TimeoutException as exc:
            raise MockKBTimeoutError("Mock KB content request timed out") from exc
        except TimeoutError as exc:
            raise MockKBTimeoutError("Mock KB request deadline exceeded") from exc
        except httpx.RequestError as exc:
            raise MockKBServiceUnavailableError("Mock KB is unavailable") from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        if status == 401:
            raise MockKBAuthenticationError("Mock KB rejected service authentication")
        if status == 403:
            raise MockKBAuthorizationError("Mock KB denied the request")
        if status == 404:
            raise MockKBNotFoundError("Mock KB resource was not found")
        if status in {400, 409, 422}:
            raise MockKBValidationError("Mock KB rejected the request")
        if status in {408, 429} or 500 <= status < 600:
            raise MockKBServiceUnavailableError("Mock KB is unavailable")
        raise MockKBValidationError(
            f"Mock KB returned unexpected HTTP status {status}"
        )

    def _check_content_length(self, response: httpx.Response, max_bytes: int) -> None:
        value = response.headers.get("content-length")
        if value is None:
            return
        try:
            content_length = int(value)
        except ValueError as exc:
            raise MockKBMalformedResponseError(
                "Mock KB returned an invalid Content-Length"
            ) from exc
        if content_length < 0:
            raise MockKBMalformedResponseError(
                "Mock KB returned an invalid Content-Length"
            )
        if content_length > max_bytes:
            raise MockKBResponseTooLargeError(
                "Mock KB response exceeded the configured size limit"
            )

    @staticmethod
    def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
        return (url.scheme, url.host, url.port)
