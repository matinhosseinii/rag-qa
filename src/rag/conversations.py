"""Short-lived transactions and live authorization for stored conversation turns."""

import asyncio
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from sqlalchemy import func, select, tuple_

from rag.conversation_models import Conversation, ConversationTurn, TurnEvidence, TurnRequest
from rag.db import SessionLocal
from rag.embedding import embedding_identity
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBNotFoundError
from rag.mock_kb.models import DocumentKey, PageMetadata
from rag.qa import QAResponse, ask_with_manifest
from rag.retrieval import (
    CandidateIdentity, SearchUnavailable, SearchUserDenied, _authorize, _snapshot,
)


class ConversationNotFound(Exception):
    pass


class ConversationConflict(Exception):
    pass


async def current_user(settings, user_id, *, admin=False):
    async with MockKBClient(settings) as kb:
        try:
            user = await kb.get_user(user_id)
        except MockKBNotFoundError:
            raise SearchUserDenied from None
    if user.id != user_id:
        raise SearchUnavailable("identity mismatch")
    if not user.is_active or (admin and user.role != "admin"):
        raise SearchUserDenied
    return user


def _conversation(session, conversation_id, owner, *, lock=False):
    query = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.deleted_at.is_(None), Conversation.expires_at > func.clock_timestamp(),
    )
    if owner is not None:
        query = query.where(Conversation.owner_user_id == owner)
    row = session.scalar(query.with_for_update() if lock else query)
    if row is None:
        raise ConversationNotFound
    return row


def check_conversation(conversation_id, owner):
    with SessionLocal() as session:
        _conversation(session, conversation_id, owner)


def create(owner, retention_days):
    now = datetime.now(UTC)
    with SessionLocal.begin() as session:
        row = Conversation(owner_user_id=owner, created_at=now, last_activity_at=now,
                           expires_at=now + timedelta(days=retention_days))
        session.add(row)
        session.flush()
        return row


def list_conversations(after, limit):
    with SessionLocal() as session:
        query = select(Conversation).where(Conversation.deleted_at.is_(None))
        if after is not None:
            # Cursor order is independent of activity updates.
            cursor = session.get(Conversation, after)
            if cursor is None or cursor.deleted_at is not None:
                raise ConversationNotFound
            query = query.where(tuple_(Conversation.created_at, Conversation.id) <
                                (cursor.created_at, cursor.id))
        return list(session.scalars(query.order_by(
            Conversation.created_at.desc(), Conversation.id.desc(),
        ).limit(limit + 1)))


def delete(conversation_id):
    with SessionLocal.begin() as session:
        row = _conversation(session, conversation_id, None, lock=True)
        row.deleted_at = datetime.now(UTC)
        row.reservation_token = None
        row.reservation_expires_at = None


def reserve(conversation_id, owner, key, digest, seconds):
    with SessionLocal.begin() as session:
        row = _conversation(session, conversation_id, owner, lock=True)
        registered = session.get(TurnRequest, (conversation_id, key))
        if registered is not None and registered.digest != digest:
            raise ConversationConflict
        turn = session.scalar(select(ConversationTurn).where(
            ConversationTurn.conversation_id == row.id, ConversationTurn.idempotency_key == key,
        ))
        if turn is not None:
            return None, turn.sequence_number
        now = datetime.now(UTC)
        if row.reservation_token is not None and row.reservation_expires_at > now:
            raise ConversationConflict
        if registered is None:
            session.add(TurnRequest(conversation_id=row.id, key=key, digest=digest))
        row.reservation_token = uuid4()
        row.reservation_expires_at = now + timedelta(seconds=seconds)
        return row.reservation_token, None


def release(conversation_id, owner, token):
    with SessionLocal.begin() as session:
        row = session.scalar(select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_user_id == owner,
            Conversation.reservation_token == token,
        ).with_for_update())
        if row is not None:
            row.reservation_token = row.reservation_expires_at = None


def publish(conversation_id, owner, key, digest, token, question, result, manifest, expires,
            *, clarification=False, context_sources=()):
    with SessionLocal.begin() as session:
        row = _conversation(session, conversation_id, owner, lock=True)
        now = datetime.now(UTC)
        if monotonic() >= expires:
            raise TimeoutError
        if row.reservation_token != token or row.reservation_expires_at <= now:
            raise ConversationConflict
        sequence = session.scalar(select(func.coalesce(func.max(ConversationTurn.sequence_number), 0))
                                  .where(ConversationTurn.conversation_id == row.id)) + 1
        turn = ConversationTurn(
            conversation_id=row.id, sequence_number=sequence, idempotency_key=key,
            request_digest=digest, question=question, answer=result.answer,
            status="clarification" if clarification else result.status,
            generation_source=result.generation_source,
            citations=[citation.model_dump(mode="json") for citation in result.citations],
            evidence_count=len(manifest) + len(context_sources), created_at=now,
        )
        session.add(turn)
        session.flush()
        for label, chunk in manifest.items():
            session.add(TurnEvidence(turn_id=turn.id, label=label, provenance={
                "identity": chunk.identity.model_dump(mode="json"),
                "source": chunk.hit.model_dump(mode="json", exclude={"text"}),
            }))
        for index, source in enumerate(context_sources, 1):
            session.add(TurnEvidence(turn_id=turn.id, label=f"H{index}", provenance=source.provenance))
        row.last_activity_at = now
        row.reservation_token = row.reservation_expires_at = None
        session.flush()
        if monotonic() >= expires:
            raise TimeoutError
        return turn


def read_turns(conversation_id, owner, sequence, limit, *, recent=False, exact=False):
    with SessionLocal() as session:
        row = _conversation(session, conversation_id, owner)
        query = select(ConversationTurn).where(ConversationTurn.conversation_id == row.id)
        order = ConversationTurn.sequence_number
        if exact:
            query = query.where(order == sequence)
        elif not recent:
            query = query.where(order > sequence)
        turns = list(session.scalars(query.order_by(order.desc() if recent else order).limit(limit)))
        manifests = defaultdict(list)
        if turns:
            for record in session.scalars(select(TurnEvidence).where(
                TurnEvidence.turn_id.in_([turn.id for turn in turns])
            )):
                manifests[record.turn_id].append(record)
        return [(turn, manifests[turn.id]) for turn in turns]


async def visible_turns(settings, viewer, rows):
    candidates = {}
    invalid = set()
    for turn, manifest in rows:
        by_label = {item.label: CandidateIdentity.model_validate(item.provenance["identity"])
                    for item in manifest}
        if turn.evidence_count != len(manifest) or (turn.generation_source == "llm" and not manifest) or any(
            citation.get("citation_id") not in by_label
            or citation.get("document_id") != str(by_label[citation["citation_id"]].document_id)
            or citation.get("document_type") != by_label[citation["citation_id"]].document_type
            or citation.get("chunk_id") != by_label[citation["citation_id"]].chunk_id
            for citation in turn.citations
        ):
            invalid.add(turn.id)
        candidates[turn.id] = set(by_label.values())
    all_candidates = set().union(*candidates.values())
    if not all_candidates:
        return {turn.id for turn, _ in rows if turn.id not in invalid}

    fingerprint = embedding_identity(settings).fingerprint
    baseline, active = await asyncio.to_thread(_snapshot, settings, fingerprint, all_candidates)
    async with MockKBClient(settings) as kb:
        allowed = await _authorize(kb, viewer, active, settings.search_permission_batch_size)
        versions = {}
        keys = sorted({item.key for item in allowed})

        async def live_version(key):
            try:
                meta = await kb.get_document(DocumentKey(type=key[0], id=key[1]))
            except MockKBNotFoundError:
                return key, None
            if meta.id != key[1] or meta.type != key[0]:
                raise SearchUnavailable("document identity mismatch")
            return key, (None if meta.deleted_at is not None else
                         str(meta.version if isinstance(meta, PageMetadata) else meta.id))

        for offset in range(0, len(keys), 8):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(live_version(key)) for key in keys[offset:offset + 8]]
            versions.update(task.result() for task in tasks)
        if allowed:
            allowed = await _authorize(kb, viewer, allowed, settings.search_permission_batch_size)

    current, active = await asyncio.to_thread(_snapshot, settings, fingerprint, allowed)
    if current != baseline:
        raise SearchUnavailable("history authorization changed")
    valid = {item for item in active if versions[item.key] == item.source_version}
    return {turn_id for turn_id, sources in candidates.items() if turn_id not in invalid and sources <= valid}


_FOLLOWUP = re.compile(
    r"^(?:(?:and\s+)?(?:what|how|when|where|why|who)\b.*\b(?:it|that|they|them|those)\b"
    r"|(?:و\s+|پس\s+)?(?:آن|اون|این مورد|همان|این سند)(?:\s|$))", re.I,
)


def resolve_followup(query, recent, visible, max_length):
    if not _FOLLOWUP.match(query.strip()):
        return query
    context = []
    budget = min(6000, max_length - len(query) - 48)
    for turn, _ in recent[:3]:
        if (turn.id not in visible or turn.status == "clarification"
                or _FOLLOWUP.match(turn.question.strip()) or len(turn.question) + 1 > budget):
            break
        context.append(turn.question)
        budget -= len(turn.question) + 1
    if not context:
        return None
    # Use the nearest standalone question only. Older topics can be unrelated.
    return f"Previous topic: {context[0]}\nCurrent question: {query}"


async def submit(settings, conversation_id, owner, key, request, deadline):
    digest = sha256(request.model_dump_json().encode()).hexdigest()
    expires = monotonic() + max(0, deadline - asyncio.get_running_loop().time())
    token, replay = await asyncio.to_thread(reserve, conversation_id, owner, key, digest,
                                            settings.qa_deadline_seconds + 15)
    if replay is not None:
        rows = await asyncio.to_thread(read_turns, conversation_id, owner, replay, 1, exact=True)
        if not rows:
            raise ConversationNotFound
        visible = await visible_turns(settings, owner, rows)
        await current_user(settings, owner)
        await asyncio.to_thread(check_conversation, conversation_id, owner)
        return rows[0][0], rows[0][0].id in visible

    # Failures leave the accepted key bound to its input, but release this attempt.
    try:
        query = request.query
        recheck_context = None
        context_sources = ()
        if _FOLLOWUP.match(query.strip()):
            recent = await asyncio.to_thread(read_turns, conversation_id, owner, 0, 3, recent=True)
            visible = await visible_turns(settings, owner, recent)
            query = resolve_followup(query, recent, visible, settings.search_max_query_length)
            if query is not None:
                context_sources = recent[0][1]
                async def recheck_context():
                    if recent[0][0].id not in await visible_turns(settings, owner, recent[:1]):
                        raise SearchUnavailable("follow-up context changed")
        if query is None:
            localized = bool(re.search(r"[\u0600-\u06ff]", request.query))
            result = QAResponse(
                status="insufficient_evidence", generation_source="system", citations=[],
                answer="لطفاً موضوع سؤال را مشخص کنید." if localized else "Please clarify which topic you mean.",
            )
            manifest = {}
        else:
            result, manifest = await ask_with_manifest(
                settings, request.model_copy(update={"query": query}), owner, deadline,
                recheck_context=recheck_context,
            )
        if query is None:
            await current_user(settings, owner)
        turn = await asyncio.to_thread(
            publish, conversation_id, owner, key, digest, token, request.query, result, manifest, expires,
            clarification=query is None, context_sources=context_sources,
        )
        return turn, True
    except Exception:
        try:
            await asyncio.to_thread(release, conversation_id, owner, token)
        except Exception:
            pass  # The bounded reservation expires even if release fails.
        raise
