# Conversations and administrative history

These are internal, non-streaming APIs. Use the existing short-lived bearer
JWT. Mock KB supplies current user status, role and document permissions.
Regular users can create and continue an owned conversation and read it by ID.
They have no list or delete endpoint. The backend enforces ownership. A
future frontend decides which owned conversation is currently open.

| Method and path | Behavior |
|---|---|
| `POST /api/v1/conversations` | Accept `{}` and return the new ID and timestamps. |
| `POST /api/v1/conversations/{id}/turns` | Accept `query`, optional `mode` and `top_k`, and require an `Idempotency-Key` header. Return the committed sequence, question, timestamp and QA response. |
| `GET /api/v1/conversations/{id}/messages` | Read owned turns in ascending sequence. Pass `next_after` as `after` to continue. |
| `GET /api/v1/admin/conversations` | List IDs, owner IDs, creation and activity timestamps, and expiration status. Pass `next_after` as `after` to continue. |
| `GET /api/v1/admin/conversations/{id}/messages` | Read history using the administrator's own live permissions. |
| `DELETE /api/v1/admin/conversations/{id}` | Tombstone a conversation and invalidate any open reservation. |

Lists and histories default to 10 items and cap pages at 20. An expired
conversation may appear in the administrative list with `expired: true`, but
its content is inaccessible. A withheld turn includes the stored question
and `unavailable: true` with `response: null`. Administrators are explicitly
allowed to view stored questions, which may contain sensitive text. The
administrative list contains no question or answer previews. Stateless
`POST /api/v1/qa/ask` retains its existing schema.

## What is stored and checked

Revision `20261204_0006` stores conversations, committed turns, evidence
manifests, and idempotency key digests. Public citations include the
backend-resolved claim markers. A separate manifest retains every supplied
chunk's identity, generation, source version, fingerprint and provenance,
including uncited chunks. Source text, raw provider output, prompts and
credentials are excluded.
When a previous question is used as context, its source dependencies are
also retained for later history checks. They are never exposed as citations
for the new answer.

History checks the viewer's live permissions, current Mock KB source metadata
and active PostgreSQL generations. Denial, deletion or a superseded source
withholds the whole answer and all citations. Dependency errors fail closed
with HTTP 503. Admin role alone grants no document access. Availability can
change after reindexing even when a document's text is unchanged. Revocation
after a final check can still race response delivery.

Recognized elliptical follow-ups examine up to three recent committed pairs
and at most 6,000 characters, further bounded by the current QA query limit.
Only the nearest eligible standalone user question is used as topic context.
An unresolved reference produces a stored `clarification` outcome in the
conversation API. Prior assistant answers never serve as evidence. Factual
answers always go through fresh secure QA.

## Concurrency and retention

A short transaction reserves one in-flight turn per conversation. Another
transaction publishes the turn and manifest atomically if the reservation
is still valid. No database transaction spans external calls. Reuse the
same key and validated input after an ambiguous failure. A completed key
replays the stored result after current history authorization. Different
input with an accepted key, or a concurrent turn, returns 409. Reservations
expire after the QA deadline plus 15 seconds. A crashed attempt can result
in a repeated provider call, with at most one committed turn per key.

Default lifetime is 30 days from creation, configured by
`RAG_CONVERSATION_RETENTION_DAYS`. Deleted and expired conversations are
inaccessible immediately. There is no purge worker. After checking retention
and backup requirements, an operator can review and purge eligible rows on
the intended database. Child records cascade:

```sql
SELECT count(*) FROM conversations
WHERE expires_at <= CURRENT_TIMESTAMP OR deleted_at IS NOT NULL;

DELETE FROM conversations
WHERE expires_at <= CURRENT_TIMESTAMP OR deleted_at IS NOT NULL;
```

Backups and provider copies follow separate retention policies. QA provider
use remains limited to synthetic Mock KB development.

## Verification

Apply revision `20261204_0006` to a dedicated test database before the
opt-in PostgreSQL suite:

```bash
pytest -q tests/test_conversations.py tests/test_qa.py
RAG_TEST_DATABASE_URL='postgresql+psycopg://rag_test:test-only-password@127.0.0.1:55432/rag_test' \
pytest -q tests/test_conversations_postgres.py
```

Responses use no-store. Errors include 401 for invalid bearer assertions,
403 for inactive users or missing admin role, non-enumerating 404 for
inaccessible conversations, 409 for turn conflicts, 422 for invalid input,
502 for invalid model output and 503 for dependency failure.
