"""Opt-in real models, never downloaded by pytest."""
import os

import pytest

from rag.config import Settings
from rag.verify_local import verify


@pytest.mark.ollama
@pytest.mark.anyio
async def test_provisioned_local_models():
    endpoint = os.getenv("RAG_TEST_OLLAMA_URL")
    if not endpoint:
        pytest.skip("Set RAG_TEST_OLLAMA_URL for real-model checks")
    config = Settings(_env_file=None, ollama_base_url=endpoint,
                      embedding_response_model="qwen3-embedding:0.6b")
    result = await verify(config)
    assert result["status"] == "ok" and result["dimensions"] == 1024


@pytest.mark.ollama
@pytest.mark.anyio
async def test_local_ingestion_retrieval_qa_and_revocation(cutover, monkeypatch):
    import asyncio
    import json
    from datetime import UTC, datetime
    from uuid import uuid4
    import httpx
    from sqlalchemy import select
    from rag import qa, retrieval
    from rag.db import create_session_factory
    from rag.embedding import create_embedding_provider
    from rag.index_models import CollectionRoute, IndexedDocument, IngestionBootstrap, BootstrapStatus
    from rag.ingestion import IngestionService
    from rag.mock_kb.client import MockKBClient
    from rag.mock_kb.models import DocumentKey, DocumentType
    from rag.qdrant import VersionedQdrantIndex
    from test_local_migration_postgres import switch
    from test_ingestion import page

    endpoint = os.getenv("RAG_TEST_OLLAMA_URL")
    if not endpoint:
        pytest.skip("Set RAG_TEST_OLLAMA_URL for real-model checks")
    switch(cutover)
    db, _, config, fingerprint, target, client, _ = cutover
    config = config.model_copy(update={"ollama_base_url": endpoint,
                                      "mock_kb_base_url": "http://mock-kb.test"})
    factory = create_session_factory(db)
    with factory() as session:
        source = session.scalars(select(IndexedDocument)).one().source_id
        route = session.get(CollectionRoute, 1)
    meta = page(3).model_copy(update={"id": source})
    owner = uuid4()
    allowed = True
    text = "# Service guide\n\nWhen the request rate exceeds the permitted limit, the service returns HTTP_429. Wait before retrying."
    def kb_response(request):
        path = request.url.path
        if path.startswith("/api/v1/integration/users/"):
            return httpx.Response(200, json={"id": str(owner), "username": "synthetic", "role": "viewer",
                "is_active": True, "created_at": "2026-12-01T00:00:00Z", "groups": []})
        if path.endswith("/permissions/check-batch"):
            return httpx.Response(200, json={"results": [
                {**item, "allowed": allowed} for item in json.loads(request.content)["documents"]]})
        if path.endswith("/content"):
            return httpx.Response(200, text=text, headers={"content-type": "text/markdown; charset=utf-8"})
        return httpx.Response(200, json=meta.model_dump(mode="json"))
    async with httpx.AsyncClient(base_url="http://mock-kb.test", transport=httpx.MockTransport(kb_response)) as http:
        kb = MockKBClient(config, http_client=http)
        provider = create_embedding_provider(config)
        try:
            await IngestionService(config, kb, provider,
                VersionedQdrantIndex(client, config, route=route), factory).index_document(
                    DocumentKey(type=DocumentType.PAGE, id=source))
        finally:
            await provider.aclose()
        with factory() as session:
            bootstrap = session.scalars(select(IngestionBootstrap)).one()
            bootstrap.status, bootstrap.completed_at = BootstrapStatus.COMPLETE, datetime.now(UTC)
            row = session.get(CollectionRoute, 1)
            row.phase, row.ready_at = "ready", datetime.now(UTC)
            session.commit()
        monkeypatch.setattr(retrieval, "SessionLocal", factory)
        monkeypatch.setattr(retrieval, "create_qdrant_client", lambda _: client)
        monkeypatch.setattr(retrieval, "MockKBClient", lambda _: MockKBClient(config, http_client=http))
        query = retrieval.SearchRequest(query="According to the service guide, which HTTP error code signals too many requests?")
        for mode in ("dense", "sparse", "hybrid"):
            result = await retrieval.search(config, query.model_copy(update={"mode": mode}), owner)
            assert [item.document_id for item in result.results] == [source]
        result = await qa.ask(config, query, owner, asyncio.get_running_loop().time() + config.qa_deadline_seconds)
        # Semantic quality is recorded separately from schema/citation validity.
        assert result.generation_source == "llm"
        assert all(c.document_id == source for c in result.citations)
        allowed = False
        result = await qa.ask(config, query, owner, asyncio.get_running_loop().time() + config.qa_deadline_seconds)
        assert result.status == "insufficient_evidence" and result.generation_source == "system"
        assert not result.citations


from test_local_migration_postgres import cutover
from test_hybrid_migration_postgres import resources
