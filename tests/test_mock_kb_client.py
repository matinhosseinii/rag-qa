import asyncio
from copy import deepcopy
from uuid import UUID

import httpx
import pytest

from rag.config import Settings
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import (
    MockKBAuthenticationError,
    MockKBAuthorizationError,
    MockKBMalformedResponseError,
    MockKBNotFoundError,
    MockKBPermissionResponseError,
    MockKBResponseTooLargeError,
    MockKBServiceUnavailableError,
    MockKBTimeoutError,
)
from rag.mock_kb.models import DocumentKey, DocumentType

PAGE_ID = "11111111-1111-4111-8111-111111111111"
PAGE_ID_2 = "22222222-2222-4222-8222-222222222222"
ATTACHMENT_ID = "33333333-3333-4333-8333-333333333333"
SPACE_ID = "44444444-4444-4444-8444-444444444444"
AUTHOR_ID = "55555555-5555-4555-8555-555555555555"
USER_ID = UUID("66666666-6666-4666-8666-666666666666")
MISSING_USER_ID = UUID("77777777-7777-4777-8777-777777777777")
GROUP_ID = "88888888-8888-4888-8888-888888888888"

PAGE_METADATA = {
    "type": "page",
    "id": PAGE_ID,
    "space_id": SPACE_ID,
    "parent_id": None,
    "title": "راهنمای مهندسی",
    "version": 3,
    "author_id": AUTHOR_ID,
    "restriction_enabled": True,
    "created_at": "2026-11-01T08:30:00Z",
    "updated_at": "2026-12-03T10:00:00Z",
    "deleted_at": None,
}

ATTACHMENT_METADATA = {
    "type": "attachment",
    "id": ATTACHMENT_ID,
    "page_id": PAGE_ID,
    "filename": "architecture.pdf",
    "content_type": "application/pdf",
    "size_bytes": 2048,
    "uploaded_by": AUTHOR_ID,
    "created_at": "2026-12-01T09:00:00Z",
    "deleted_at": None,
}

CHANGE_EVENT = {
    "sequence": 1,
    "event_type": "page.updated",
    "resource_type": "page",
    "resource_id": PAGE_ID,
    "payload": {"version": 3, "restriction_enabled": True},
    "created_at": "2026-12-03T10:00:00Z",
}


def change_event(sequence: int) -> dict[str, object]:
    event = deepcopy(CHANGE_EVENT)
    event["sequence"] = sequence
    return event


def settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "postgres_host": "db",
        "postgres_database": "rag",
        "postgres_user": "rag",
        "postgres_password": "secret",
        "mock_kb_base_url": "http://mock-kb.test",
        "mock_kb_service_token": "service-secret-at-least-32-characters",
        "mock_kb_allow_insecure_http": True,
        "identity_jwt_secret": "identity-secret-at-least-32-characters",
        "identity_jwt_issuer": "mock-kb-bff",
        "identity_jwt_audience": "secure-rag",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def client_for(handler, **setting_overrides: object) -> MockKBClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(
        transport=transport, base_url="http://mock-kb.test"
    )
    return MockKBClient(settings(**setting_overrides), http_client=http_client)


class SlowStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        await asyncio.sleep(0.05)
        yield b"{}"

    async def aclose(self) -> None:
        return None


@pytest.mark.anyio
async def test_document_calls_and_pagination_use_service_token() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["authorization"] == (
            "Bearer service-secret-at-least-32-characters"
        )
        if request.url.path.endswith("/documents"):
            cursor = request.url.params.get("cursor")
            item = ATTACHMENT_METADATA if cursor else PAGE_METADATA
            return httpx.Response(
                200,
                json={
                    "items": [item],
                    "next_cursor": None if cursor else "next-page",
                },
            )
        if request.url.path.endswith(f"/documents/page/{PAGE_ID}"):
            return httpx.Response(200, json=PAGE_METADATA)
        raise AssertionError(f"Unexpected request: {request.url}")

    client = client_for(handler)
    pages = [page async for page in client.iter_document_pages(limit=1)]
    document = await client.get_document(
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID)
    )
    await client._client.aclose()

    assert [page.items[0].id for page in pages] == [
        UUID(PAGE_ID),
        UUID(ATTACHMENT_ID),
    ]
    assert document.space_id == UUID(SPACE_ID)
    assert document.updated_at.isoformat() == "2026-12-03T10:00:00+00:00"
    assert requests[0].url.params["limit"] == "1"
    assert requests[1].url.params["cursor"] == "next-page"


@pytest.mark.anyio
async def test_attachment_detail_uses_attachment_contract() -> None:
    client = client_for(
        lambda request: httpx.Response(200, json=ATTACHMENT_METADATA)
    )

    attachment = await client.get_document(
        DocumentKey(type=DocumentType.ATTACHMENT, id=ATTACHMENT_ID)
    )
    await client._client.aclose()

    assert attachment.id == UUID(ATTACHMENT_ID)
    assert attachment.page_id == UUID(PAGE_ID)
    assert attachment.filename == "architecture.pdf"
    assert attachment.created_at.isoformat() == "2026-12-01T09:00:00+00:00"


@pytest.mark.anyio
async def test_change_feed_pagination_preserves_checkpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        after = request.url.params.get("after")
        event = deepcopy(CHANGE_EVENT)
        event["sequence"] = 2 if after else 1
        event["resource_id"] = PAGE_ID_2 if after else PAGE_ID
        return httpx.Response(
            200,
            json={
                "items": [event],
                "next_after": 2 if after else 1,
                "checkpoint": 2,
            },
        )

    client = client_for(handler)
    pages = [page async for page in client.iter_change_pages(limit=10)]
    await client._client.aclose()

    assert [page.items[0].sequence for page in pages] == [1, 2]
    assert pages[-1].checkpoint == 2
    assert pages[0].items[0].resource_id == UUID(PAGE_ID)
    assert pages[0].items[0].event_type == "page.updated"


@pytest.mark.anyio
async def test_raw_markdown_and_pdf_content_are_preserved() -> None:
    markdown = "# راهنما\n\nمتن فارسی"
    pdf = b"%PDF-1.7\nraw-pdf-bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        content = pdf if "/attachment/" in request.url.path else markdown.encode()
        return httpx.Response(200, content=content)

    client = client_for(handler)
    page_content = await client.get_document_content(
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID)
    )
    attachment_content = await client.get_document_content(
        DocumentKey(type=DocumentType.ATTACHMENT, id=ATTACHMENT_ID)
    )
    await client._client.aclose()

    assert page_content == markdown
    assert attachment_content == pdf


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 403])
async def test_invalid_or_revoked_service_token(status: int) -> None:
    client = client_for(lambda request: httpx.Response(status))
    error = MockKBAuthenticationError if status == 401 else MockKBAuthorizationError

    with pytest.raises(error):
        await client.list_documents()
    await client._client.aclose()


@pytest.mark.anyio
async def test_mock_kb_outage_and_timeout_are_distinct() -> None:
    def outage(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    outage_client = client_for(outage)
    timeout_client = client_for(timeout)
    with pytest.raises(MockKBServiceUnavailableError):
        await outage_client.list_documents()
    with pytest.raises(MockKBTimeoutError):
        await timeout_client.list_documents()
    await outage_client._client.aclose()
    await timeout_client._client.aclose()


@pytest.mark.anyio
async def test_malformed_response_is_rejected() -> None:
    client = client_for(
        lambda request: httpx.Response(
            200, json={"items": [{"type": "page"}], "next_cursor": None}
        )
    )

    with pytest.raises(MockKBMalformedResponseError):
        await client.list_documents()
    await client._client.aclose()


@pytest.mark.anyio
async def test_unexpected_document_type_is_rejected() -> None:
    unexpected = deepcopy(PAGE_METADATA)
    unexpected["type"] = "space"
    client = client_for(
        lambda request: httpx.Response(
            200, json={"items": [unexpected], "next_cursor": None}
        )
    )

    with pytest.raises(MockKBMalformedResponseError):
        await client.list_documents()
    await client._client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "missing_field"),
    [
        (PAGE_METADATA, "space_id"),
        (ATTACHMENT_METADATA, "size_bytes"),
    ],
)
async def test_document_metadata_missing_required_field_is_rejected(
    payload: dict[str, object], missing_field: str
) -> None:
    malformed = deepcopy(payload)
    malformed.pop(missing_field)
    client = client_for(
        lambda request: httpx.Response(
            200, json={"items": [malformed], "next_cursor": None}
        )
    )

    with pytest.raises(MockKBMalformedResponseError):
        await client.list_documents()
    await client._client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("missing_field", ["event_type", "resource_id", "payload", "created_at"])
async def test_change_event_missing_required_field_is_rejected(
    missing_field: str,
) -> None:
    malformed = deepcopy(CHANGE_EVENT)
    malformed.pop(missing_field)
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={"items": [malformed], "next_after": 1, "checkpoint": 1},
        )
    )

    with pytest.raises(MockKBMalformedResponseError):
        await client.get_changes()
    await client._client.aclose()


@pytest.mark.anyio
async def test_change_pagination_rejects_non_advancing_next_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"items": [CHANGE_EVENT], "next_after": 1, "checkpoint": 2},
        )

    client = client_for(handler)
    with pytest.raises(MockKBMalformedResponseError):
        _ = [page async for page in client.iter_change_pages(after=1)]
    await client._client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("after", "response"),
    [
        (
            2,
            {"items": [change_event(3)], "next_after": 1, "checkpoint": 3},
        ),
        (
            1,
            {"items": [change_event(2)], "next_after": 4, "checkpoint": 3},
        ),
        (
            1,
            {
                "items": [change_event(2), change_event(2)],
                "next_after": 2,
                "checkpoint": 3,
            },
        ),
        (
            2,
            {"items": [change_event(2)], "next_after": 2, "checkpoint": 3},
        ),
        (
            1,
            {"items": [change_event(2)], "next_after": 3, "checkpoint": 3},
        ),
        (
            1,
            {"items": [], "next_after": 2, "checkpoint": 3},
        ),
    ],
    ids=[
        "next-after-before-request",
        "next-after-beyond-checkpoint",
        "duplicate-sequences",
        "sequence-not-after-request",
        "next-after-not-last-sequence",
        "empty-page-advanced",
    ],
)
async def test_malformed_change_feed_pagination_is_rejected(
    after: int, response: dict[str, object]
) -> None:
    client = client_for(lambda request: httpx.Response(200, json=response))

    with pytest.raises(MockKBMalformedResponseError):
        await client.get_changes(after=after)
    await client._client.aclose()


@pytest.mark.anyio
async def test_empty_change_page_must_preserve_requested_after() -> None:
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={"items": [], "next_after": 5, "checkpoint": 8},
        )
    )

    page = await client.get_changes(after=5)
    await client._client.aclose()

    assert page.items == []
    assert page.next_after == 5


@pytest.mark.anyio
async def test_disabled_and_nonexistent_users_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/{MISSING_USER_ID}"):
            return httpx.Response(404)
        return httpx.Response(
            200,
            json={
                "id": str(USER_ID),
                "username": "disabled.user",
                "role": "viewer",
                "is_active": False,
                "created_at": "2026-10-01T12:00:00Z",
                "groups": [{"id": GROUP_ID, "name": "Engineering"}],
            },
        )

    client = client_for(handler)
    with pytest.raises(MockKBAuthorizationError):
        await client.require_active_user(USER_ID)
    with pytest.raises(MockKBNotFoundError):
        await client.require_active_user(MISSING_USER_ID)
    await client._client.aclose()


@pytest.mark.anyio
async def test_active_user_contract_preserves_role_groups_and_datetime() -> None:
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "id": str(USER_ID),
                "username": "active.editor",
                "role": "editor",
                "is_active": True,
                "created_at": "2026-10-01T12:00:00Z",
                "groups": [{"id": GROUP_ID, "name": "Engineering"}],
            },
        )
    )

    user = await client.require_active_user(USER_ID)
    await client._client.aclose()

    assert user.id == USER_ID
    assert user.role == "editor"
    assert user.is_active is True
    assert user.groups[0].id == UUID(GROUP_ID)
    assert user.created_at.isoformat() == "2026-10-01T12:00:00+00:00"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "user",
    [
        {
            "id": str(USER_ID),
            "username": "invalid.role",
            "role": "owner",
            "is_active": True,
            "created_at": "2026-10-01T12:00:00Z",
            "groups": [],
        },
        {
            "id": str(USER_ID),
            "username": "missing.groups",
            "role": "viewer",
            "is_active": True,
            "created_at": "2026-10-01T12:00:00Z",
        },
    ],
    ids=["invalid-role", "missing-groups"],
)
async def test_malformed_user_metadata_is_rejected(user: dict[str, object]) -> None:
    client = client_for(lambda request: httpx.Response(200, json=user))

    with pytest.raises(MockKBMalformedResponseError):
        await client.get_user(USER_ID)
    await client._client.aclose()


@pytest.mark.anyio
async def test_permission_denial_is_returned_and_incomplete_results_fail_closed() -> None:
    documents = [DocumentKey(type=DocumentType.PAGE, id=PAGE_ID)]

    denied_client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "results": [{"type": "page", "id": PAGE_ID, "allowed": False}]
            },
        )
    )
    result = await denied_client.check_permissions(USER_ID, documents)
    assert result[0].allowed is False

    incomplete_client = client_for(
        lambda request: httpx.Response(200, json={"results": []})
    )
    with pytest.raises(MockKBPermissionResponseError):
        await incomplete_client.check_permissions(USER_ID, documents)
    await denied_client._client.aclose()
    await incomplete_client._client.aclose()


@pytest.mark.anyio
async def test_duplicate_permission_documents_require_duplicate_results() -> None:
    documents = [
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
    ]
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "results": [{"type": "page", "id": PAGE_ID, "allowed": True}]
            },
        )
    )

    with pytest.raises(MockKBPermissionResponseError):
        await client.check_permissions(USER_ID, documents)
    await client._client.aclose()


@pytest.mark.anyio
async def test_duplicate_permission_documents_accept_exact_duplicate_results() -> None:
    documents = [
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
    ]
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "results": [
                    {"type": "page", "id": PAGE_ID, "allowed": True},
                    {"type": "page", "id": PAGE_ID, "allowed": True},
                ]
            },
        )
    )

    results = await client.check_permissions(USER_ID, documents)
    await client._client.aclose()

    assert len(results) == 2
    assert all(result.allowed for result in results)


@pytest.mark.anyio
async def test_conflicting_duplicate_permission_results_fail_closed() -> None:
    documents = [
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
        DocumentKey(type=DocumentType.PAGE, id=PAGE_ID),
    ]
    client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "results": [
                    {"type": "page", "id": PAGE_ID, "allowed": True},
                    {"type": "page", "id": PAGE_ID, "allowed": False},
                ]
            },
        )
    )

    with pytest.raises(MockKBPermissionResponseError):
        await client.check_permissions(USER_ID, documents)
    await client._client.aclose()


@pytest.mark.anyio
async def test_pdf_download_is_bounded() -> None:
    client = client_for(
        lambda request: httpx.Response(200, content=b"%PDF-" + b"x" * 20),
        mock_kb_max_pdf_bytes=10,
    )

    with pytest.raises(MockKBResponseTooLargeError):
        await client.get_document_content(
            DocumentKey(type=DocumentType.ATTACHMENT, id=ATTACHMENT_ID)
        )
    await client._client.aclose()


@pytest.mark.anyio
async def test_injected_client_cannot_change_service_token_origin() -> None:
    http_client = httpx.AsyncClient(base_url="http://attacker.test")
    try:
        with pytest.raises(ValueError, match="origin"):
            MockKBClient(settings(), http_client=http_client)
    finally:
        await http_client.aclose()


@pytest.mark.anyio
async def test_document_cursor_is_validated_before_page_is_yielded() -> None:
    client = client_for(
        lambda request: httpx.Response(
            200, json={"items": [PAGE_METADATA], "next_cursor": "same"}
        )
    )
    pages = client.iter_document_pages(cursor="same")

    with pytest.raises(MockKBMalformedResponseError):
        await anext(pages)
    await client._client.aclose()


@pytest.mark.anyio
async def test_responses_cannot_exceed_requested_page_limit() -> None:
    documents_client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "items": [PAGE_METADATA, ATTACHMENT_METADATA],
                "next_cursor": None,
            },
        )
    )
    with pytest.raises(MockKBMalformedResponseError):
        await documents_client.list_documents(limit=1)

    changes_client = client_for(
        lambda request: httpx.Response(
            200,
            json={
                "items": [change_event(1), change_event(2)],
                "next_after": 2,
                "checkpoint": 2,
            },
        )
    )
    with pytest.raises(MockKBMalformedResponseError):
        await changes_client.get_changes(limit=1)
    await documents_client._client.aclose()
    await changes_client._client.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("content_length", ["not-a-number", "999999999999999999999"])
async def test_invalid_or_oversized_content_length_is_rejected(
    content_length: str,
) -> None:
    client = client_for(
        lambda request: httpx.Response(
            200,
            headers={"content-length": content_length},
            content=b"%PDF-1.7",
        ),
        mock_kb_max_pdf_bytes=10,
    )

    expected = (
        MockKBMalformedResponseError
        if content_length == "not-a-number"
        else MockKBResponseTooLargeError
    )
    with pytest.raises(expected):
        await client.get_document_content(
            DocumentKey(type=DocumentType.ATTACHMENT, id=ATTACHMENT_ID)
        )
    await client._client.aclose()


@pytest.mark.anyio
async def test_overall_request_deadline_is_enforced() -> None:
    client = client_for(
        lambda request: httpx.Response(200, stream=SlowStream()),
        mock_kb_request_deadline_seconds=0.001,
    )

    with pytest.raises(MockKBTimeoutError):
        await client.list_documents()
    await client._client.aclose()
