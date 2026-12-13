import asyncio
import logging
from threading import Event
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient

from rag import retrieval
from rag.api import retrieval as api
from rag.collection_routing import RoutingError
from rag.config import get_settings
from rag.main import create_app
from rag.logging import RetrievalAccessFilter
from rag.mock_kb.errors import MockKBNotFoundError, MockKBTimeoutError
from rag.mock_kb.models import DocumentType

PATH = "/api/v1/retrieval/search"


def assertion(user_id=None, *, expired=False, forged=False):
    settings = get_settings()
    issued = int(time()) - (120 if expired else 0)
    token = jwt.encode({
        "sub": str(user_id or uuid4()), "iss": settings.identity_jwt_issuer,
        "aud": settings.identity_jwt_audience, "iat": issued, "exp": issued + 30,
        "jti": str(uuid4()), "role": "admin",
    }, "wrong-secret" if forged else settings.identity_jwt_secret.get_secret_value(),
        algorithm=settings.identity_jwt_algorithm)
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("body", [
    {"query": " "}, {"query": 42}, {"query": "a" * 2001},
    {"query": "topic", "top_k": True}, {"query": "topic", "top_k": "5"},
    {"query": "topic", "top_k": 5.0}, {"query": "topic", "top_k": 21},
    {"query": "topic", "mode": "any"},
    *({"query": "private", field: "foreign"} for field in (
        "user_id", "role", "group_ids", "collection_name", "candidate_limit", "allowed",
    )),
])
def test_strict_request(monkeypatch, body):
    search = AsyncMock()
    monkeypatch.setattr(api, "search", search)
    response = TestClient(create_app()).post(PATH, json=body, headers=assertion())
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid search request"}
    search.assert_not_called()


@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Basic not-a-jwt"}, {"Authorization": "Bearer malformed"},
])
def test_missing_or_malformed_assertion(headers):
    assert TestClient(create_app()).post(PATH, json={"query": "topic"}, headers=headers).status_code == 401


def test_oversized_body_is_rejected(monkeypatch):
    search = AsyncMock()
    monkeypatch.setattr(api, "search", search)
    response = TestClient(create_app()).post(
        PATH, content=b" " * (api.MAX_BODY_BYTES + 1), headers=assertion(),
    )
    assert response.status_code == 422
    search.assert_not_called()


@pytest.mark.parametrize("variant", ["forged", "expired"])
def test_invalid_assertion(variant):
    response = TestClient(create_app()).post(
        PATH, json={"query": "topic"}, headers=assertion(**{variant: True}),
    )
    assert response.status_code == 401


def test_subject_defaults_and_safe_response(monkeypatch):
    user = uuid4()
    search = AsyncMock(return_value=retrieval.SearchResponse(mode="hybrid", results=[]))
    monkeypatch.setattr(api, "search", search)
    response = TestClient(create_app()).post(PATH, json={"query": "شبکه"}, headers=assertion(user))
    assert response.json() == {"mode": "hybrid", "results": []}
    assert response.headers["Cache-Control"] == "no-store"
    _, request, identity = search.await_args.args
    assert (request.top_k, request.mode, identity) == (5, "hybrid", user)


@pytest.mark.parametrize(("error", "status"), [
    (retrieval.SearchUserDenied, 403), (MockKBTimeoutError, 503),
    (retrieval.SearchUnavailable, 503), (RuntimeError, 503),
])
def test_failure_redacts_upstream_errors(monkeypatch, caplog, error, status):
    monkeypatch.setattr(api, "search", AsyncMock(side_effect=error("private evidence and token")))
    response = TestClient(create_app()).post(PATH, json={"query": "private query"}, headers=assertion())
    assert response.status_code == status
    assert "private" not in response.text
    assert "private" not in caplog.text


def test_retrieval_access_log_omits_query_string():
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0, '%s "%s %s HTTP/%s" %d',
        ("test", "POST", PATH + "?query=secret", "1.1", 422), None,
    )
    assert RetrievalAccessFilter().filter(record)
    assert record.args[2] == PATH
    assert "secret" not in record.getMessage()


def candidate(kind=DocumentType.PAGE):
    return retrieval.CandidateIdentity(
        document_type=kind, document_id=uuid4(), generation_id=uuid4(),
        chunk_id="a" * 64, source_version="1",
        embedding_fingerprint=retrieval.embedding_identity(get_settings()).fingerprint,
        sparse_analyzer="fa_bm25_v1",
    )


def point(item, score=1., **payload):
    return SimpleNamespace(
        id=str(item.point_id), score=score,
        payload={**item.model_dump(mode="json"), **payload},
    )


def test_rank_deduplicates_before_rrf_and_breaks_ties():
    a, b, withheld = (candidate() for _ in range(3))
    assert retrieval.rank([[withheld, a, a, b], [b]], {a, b}, 60) == [b, a]
    assert retrieval.rank([[a], [b]], {a, b}, 60) == sorted([a, b], key=lambda x: x.point_id)
    response = SimpleNamespace(points=[point(a), point(b), point(a)])
    assert retrieval._rank_branch(response, 3) == sorted([a, b], key=lambda x: x.point_id)
    with pytest.raises(retrieval.SearchUnavailable):
        retrieval._rank_branch(response, 2)


def test_invalid_score_and_evidence_identity_fail_closed():
    item = candidate()
    with pytest.raises(retrieval.SearchUnavailable):
        retrieval._rank_branch(SimpleNamespace(points=[point(item, float("nan"))]), 1)
    response = point(item, text="chunk", heading_path=[], pdf_pages=[], source_version="2")
    client = Mock(**{"retrieve.return_value": [response]})
    with pytest.raises(retrieval.SearchUnavailable):
        retrieval._evidence(client, "scratch", [item])


@pytest.fixture
def dependencies(monkeypatch):
    user = uuid4()
    item, denied = candidate(), candidate(DocumentType.ATTACHMENT)
    baseline = ("scratch", 3, uuid4(), 65)
    kb = AsyncMock()
    kb.__aenter__.return_value = kb
    kb.get_user.return_value = SimpleNamespace(id=user, is_active=True)
    kb.check_permissions.return_value = [
        SimpleNamespace(id=item.document_id, type=item.document_type, allowed=True),
        SimpleNamespace(id=denied.document_id, type=denied.document_type, allowed=False),
    ]
    async def current_permissions(user_id, keys):
        requested = {(key.type, key.id) for key in keys}
        return [decision for decision in kb.check_permissions.return_value
                if (decision.type, decision.id) in requested]

    kb.check_permissions.side_effect = current_permissions
    client = Mock()
    client.query_points.return_value = SimpleNamespace(points=[point(denied, 2.), point(item)])
    client.retrieve.return_value = [point(item, text="authorized", heading_path=[], pdf_pages=[])]
    provider = Mock()
    provider.identity.fingerprint = item.embedding_fingerprint
    provider.embed_query = AsyncMock(return_value=[1.0] * get_settings().embedding_dimensions)
    provider.aclose = AsyncMock()
    monkeypatch.setattr(retrieval, "MockKBClient", lambda settings: kb)
    monkeypatch.setattr(retrieval, "create_qdrant_client", lambda settings: client)
    monkeypatch.setattr(retrieval, "validate_schema", Mock())
    monkeypatch.setattr(retrieval, "create_embedding_provider", lambda settings: provider)
    snapshot = Mock(side_effect=lambda *a, **k: (baseline, {
        candidate: {"title": "Allowed title"} for candidate in (a[2] if len(a) > 2 else ())
    }))
    monkeypatch.setattr(retrieval, "_snapshot", snapshot)
    return SimpleNamespace(user=user, item=item, denied=denied, baseline=baseline, kb=kb,
                           client=client, provider=provider, snapshot=snapshot)


async def run_search(deps, mode="sparse", query="شبکه"):
    return await retrieval.search(get_settings(), retrieval.SearchRequest(
        query=query, mode=mode,
    ), deps.user)


@pytest.mark.anyio
@pytest.mark.parametrize(("mode", "branches"), [
    ("dense", ["dense"]), ("sparse", ["lexical"]), ("hybrid", ["dense", "lexical"]),
])
async def test_only_authorized_evidence_is_fetched(dependencies, mode, branches):
    deps = dependencies
    result = await run_search(deps, mode)
    assert [row.text for row in result.results] == ["authorized"]
    assert deps.provider.embed_query.await_count == int(mode != "sparse")
    for call, branch in zip(deps.client.query_points.call_args_list, branches, strict=True):
        assert call.kwargs["using"] == branch
        assert call.kwargs["limit"] == 50
        assert call.kwargs["with_vectors"] is False
        assert "text" not in call.kwargs["with_payload"]
    assert deps.client.retrieve.call_args.kwargs["ids"] == [str(deps.item.point_id)]
    assert [call.args for call in deps.kb.get_user.await_args_list] == [(deps.user,), (deps.user,)]
    assert [len(call.args[1]) for call in deps.kb.check_permissions.await_args_list] == [2, 1]


@pytest.mark.anyio
@pytest.mark.parametrize(('sources', 'expected'), [
    (['native'], ['native']), (['ocr'], ['ocr']),
    (['native', 'ocr', 'native'], ['native', 'ocr']),
    (None, None), ([], None), ('ocr', None),
    (['native', 'untrusted'], None), ([{'private': 'value'}], None),
])
async def test_authorized_provenance_is_validated(dependencies, sources, expected):
    deps = dependencies
    deps.client.retrieve.return_value = [point(deps.item, text='authorized',
        heading_path=[], pdf_pages=[], extraction_sources=sources)]
    result = await run_search(deps)
    assert result.results[0].extraction_sources == expected
    assert result.results[0].model_dump(mode='json')['extraction_sources'] == expected
    assert 'extraction_sources' in deps.client.retrieve.call_args.kwargs['with_payload']
    for call in deps.client.query_points.call_args_list:
        assert 'extraction_sources' not in call.kwargs['with_payload']


@pytest.mark.anyio
async def test_legacy_provenance_is_unknown(dependencies):
    result = await run_search(dependencies)
    assert result.results[0].extraction_sources is None


@pytest.mark.anyio
async def test_denied_ocr_metadata_never_becomes_a_search_result(dependencies):
    deps = dependencies
    deps.client.query_points.return_value = SimpleNamespace(points=[
        point(deps.denied, 2.), point(deps.item),
    ])
    stored = {
        str(deps.denied.point_id): point(deps.denied, text='denied metadata',
            heading_path=[], pdf_pages=[], extraction_sources=['ocr']),
        str(deps.item.point_id): point(deps.item, text='authorized', heading_path=[], pdf_pages=[]),
    }
    deps.client.retrieve.side_effect = lambda **kwargs: [stored[key] for key in kwargs['ids']]
    result = await run_search(deps)
    assert len(result.results) == 1 and result.results[0].extraction_sources is None
    assert deps.client.retrieve.call_args.kwargs['ids'] == [str(deps.item.point_id)]
    assert 'denied metadata' not in result.model_dump_json()


@pytest.mark.anyio
async def test_empty_lexical_query_still_checks_user_and_index(dependencies):
    deps = dependencies
    assert (await run_search(deps, query="…")).results == []
    deps.kb.get_user.assert_awaited_once()
    deps.client.query_points.assert_not_called()
    deps.provider.embed_query.assert_not_called()
    deps.client.retrieve.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["missing", "incompatible"])
async def test_unavailable_routing_stops_before_query(dependencies, reason):
    deps = dependencies
    deps.snapshot.side_effect = RoutingError(reason)
    with pytest.raises(RoutingError):
        await run_search(deps, "hybrid")
    deps.provider.embed_query.assert_not_called()
    deps.client.query_points.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("missing", [False, True])
async def test_inactive_or_missing_user(dependencies, missing):
    deps = dependencies
    if missing:
        deps.kb.get_user.side_effect = MockKBNotFoundError()
    else:
        deps.kb.get_user.return_value.is_active = False
    with pytest.raises(retrieval.SearchUserDenied):
        await run_search(deps)
    deps.client.query_points.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["outage", "incomplete", "conflict", "second_branch"])
async def test_dependency_failure_does_not_fetch_evidence(dependencies, failure):
    deps = dependencies
    if failure == "outage":
        deps.kb.check_permissions.side_effect = MockKBTimeoutError()
    elif failure == "incomplete":
        deps.kb.check_permissions.return_value.pop()
    elif failure == "conflict":
        first = deps.kb.check_permissions.return_value[0]
        deps.kb.check_permissions.return_value[1] = SimpleNamespace(**{**vars(first), "allowed": False})
    else:
        deps.client.query_points.side_effect = [
            deps.client.query_points.return_value, RuntimeError("sparse unavailable"),
        ]
    with pytest.raises((retrieval.SearchUnavailable, MockKBTimeoutError, RuntimeError)):
        await run_search(deps, "hybrid")
    deps.client.retrieve.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["route", "authorization", "generation", "denied"])
async def test_final_consistency_and_empty_authorized_results(dependencies, change):
    deps = dependencies
    after = list(deps.baseline)
    valid = {}
    if change == "route":
        after[1] += 1
    elif change == "authorization":
        after[3] += 1
    elif change == "denied":
        for item in deps.kb.check_permissions.return_value:
            item.allowed = False
    deps.snapshot.side_effect = [
        (deps.baseline, {}), (deps.baseline, {deps.item: {}, deps.denied: {}}),
        (tuple(after), valid),
    ]
    if change in {"route", "authorization"}:
        with pytest.raises(retrieval.SearchUnavailable):
            await run_search(deps)
    else:
        assert (await run_search(deps)).results == []
    if change == "denied":
        deps.client.retrieve.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("outage", [False, True])
async def test_live_revocation_after_evidence_fetch(dependencies, outage):
    deps = dependencies
    assert deps.kb.check_permissions.return_value[0].allowed is True

    def evidence_fetch(**kwargs):
        assert deps.kb.check_permissions.await_count == 1
        if outage:
            deps.kb.check_permissions.side_effect = MockKBTimeoutError()
        else:
            deps.kb.check_permissions.return_value[0].allowed = False
        return deps.client.retrieve.return_value

    deps.client.retrieve.side_effect = evidence_fetch
    if outage:
        with pytest.raises(MockKBTimeoutError):
            await run_search(deps)
    else:
        assert (await run_search(deps)).results == []


@pytest.mark.parametrize("stage", ["mock_kb", "embedding"])
def test_slow_async_dependency_deadline_returns_503(dependencies, stage):
    cancelled = []

    async def slow(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    deps = dependencies
    if stage == "mock_kb":
        deps.kb.get_user.side_effect = slow
    else:
        deps.provider.embed_query.side_effect = slow
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: get_settings().model_copy(
        update={"search_deadline_seconds": 0.5},
    )
    response = TestClient(app).post(PATH, json={"query": "topic"}, headers=assertion(deps.user))
    assert response.status_code == 503
    assert response.json() == {"detail": "Search unavailable"}
    assert cancelled == [True]
    deps.client.retrieve.assert_not_called()
    if stage == "embedding":
        deps.provider.aclose.assert_awaited_once()


@pytest.mark.anyio
async def test_cancelled_qdrant_search_does_not_start_second_branch(dependencies):
    deps = dependencies
    started, release, closed = Event(), Event(), Event()

    def slow_branch(**kwargs):
        started.set()
        if not release.wait(5):
            raise RuntimeError("test did not release its blocked branch")
        return deps.client.query_points.return_value

    deps.client.query_points.side_effect = slow_branch
    deps.client.close.side_effect = closed.set
    task = asyncio.create_task(run_search(deps, "hybrid"))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)
    deps.client.query_points.assert_called_once()
    deps.kb.check_permissions.assert_not_called()
    deps.client.retrieve.assert_not_called()


@pytest.mark.anyio
async def test_permission_batches_are_deduplicated_and_bounded():
    candidates = [candidate() for _ in range(101)]
    duplicate_document = candidates[0].model_copy(update={"chunk_id": "d" * 64})
    all_candidates = [*candidates, duplicate_document]
    user = uuid4()

    async def decide(checked_user, keys):
        assert checked_user == user
        return [SimpleNamespace(type=key.type, id=key.id, allowed=True) for key in keys]

    kb = SimpleNamespace(check_permissions=AsyncMock(side_effect=decide))
    assert await retrieval._authorize(kb, user, all_candidates, 100) == set(all_candidates)
    assert [len(call.args[1]) for call in kb.check_permissions.await_args_list] == [100, 1]
