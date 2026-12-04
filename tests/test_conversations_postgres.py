import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from time import monotonic
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from rag import conversations as store, retrieval
from rag.conversation_models import Conversation, ConversationTurn, TurnEvidence, TurnRequest
from rag.db import Base, create_session_factory
from rag.qa import QAResponse
from test_retrieval import candidate


@pytest.fixture
def sessions(monkeypatch):
    value = os.getenv("RAG_TEST_DATABASE_URL")
    if not value:
        pytest.skip("Set the isolated rag_test database URL")
    url = make_url(value)
    if (url.drivername != "postgresql+psycopg" or url.database != "rag_test" or
            not url.host or not url.port or not url.username or url.query):
        pytest.fail("Expected explicit PostgreSQL rag_test URL")
    schema = "conversation_test_" + uuid4().hex
    admin = create_engine(url)
    engine = None
    created = False
    try:
        with admin.begin() as conn:
            assert conn.scalar(text("SELECT current_database()")) == "rag_test"
            assert conn.scalars(text("SELECT version_num FROM public.alembic_version")).all() == ["20261204_0006"]
            conn.execute(text(f"CREATE SCHEMA {schema}"))
        created = True
        engine = create_engine(url, connect_args={"options": f"-c search_path={schema}"})
        Base.metadata.create_all(engine, tables=[
            table.__table__ for table in (Conversation, ConversationTurn, TurnEvidence, TurnRequest)
        ])
        factory = create_session_factory(engine)
        monkeypatch.setattr(store, "SessionLocal", factory)
        yield factory
    finally:
        if engine is not None:
            engine.dispose()
        if created:
            with admin.begin() as conn:
                assert conn.scalar(text("SELECT current_database()")) == "rag_test"
                conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def abstention():
    return QAResponse(status="insufficient_evidence", generation_source="system",
                      answer="Insufficient evidence.", citations=[])


def test_owned_turns_idempotency_manifest_and_expiry(sessions):
    owner = uuid4()
    conversation = store.create(owner, 30)
    with pytest.raises(store.ConversationNotFound):
        store.read_turns(conversation.id, uuid4(), 0, 10)
    assert store.list_conversations(None, 10)[0].owner_user_id == owner
    first, _ = store.reserve(conversation.id, owner, "one", "a" * 64, 30)
    identity = candidate()
    chunk = retrieval.AuthorizedChunk(identity, retrieval.SearchHit(
        document_type=identity.document_type, document_id=identity.document_id,
        chunk_id=identity.chunk_id, heading_path=[], text="must not be persisted",
    ))
    result = abstention().model_copy(update={"generation_source": "llm"})
    assert store.publish(conversation.id, owner, "one", "a" * 64, first, "first", result,
                         {"E1": chunk}, monotonic() + 10).sequence_number == 1
    assert store.reserve(conversation.id, owner, "one", "a" * 64, 30) == (None, 1)
    with pytest.raises(store.ConversationConflict):
        store.reserve(conversation.id, owner, "one", "b" * 64, 30)
    second, _ = store.reserve(conversation.id, owner, "two", "b" * 64, 30)
    store.publish(conversation.id, owner, "two", "b" * 64, second, "second", abstention(), {}, monotonic() + 10)
    turn, sources = store.read_turns(conversation.id, owner, 0, 1)[0]
    assert turn.evidence_count == 1 and not turn.citations
    assert sources[0].provenance["identity"] == identity.model_dump(mode="json")
    assert "text" not in sources[0].provenance["source"]
    assert store.read_turns(conversation.id, owner, 1, 1)[0][0].generation_source == "system"
    with sessions.begin() as session:
        session.get(Conversation, conversation.id).expires_at = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(store.ConversationNotFound):
        store.reserve(conversation.id, owner, "three", "c" * 64, 30)


def test_reservation_serializes_and_prevents_publication_after_delete(sessions):
    owner = uuid4()
    conversation = store.create(owner, 30)
    def attempt(number):
        try:
            token, _ = store.reserve(conversation.id, owner, str(number), "a" * 64, 30)
            return number, token
        except store.ConversationConflict:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [result for result in pool.map(attempt, [1, 2]) if result is not None]
    assert len(winners) == 1
    number, stale = winners[0]
    with sessions.begin() as session:
        session.get(Conversation, conversation.id).reservation_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    fresh, _ = store.reserve(conversation.id, owner, str(number), "a" * 64, 30)
    with pytest.raises(store.ConversationConflict):
        store.publish(conversation.id, owner, str(number), "a" * 64, stale, "old", abstention(), {}, monotonic() + 10)
    store.delete(conversation.id)
    with pytest.raises(store.ConversationNotFound):
        store.publish(conversation.id, owner, str(number), "a" * 64, fresh, "new", abstention(), {}, monotonic() + 10)
    with sessions() as session:
        assert session.query(ConversationTurn).count() == 0
