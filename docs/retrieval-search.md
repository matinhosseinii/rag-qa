# Internal hybrid search API

`POST /api/v1/retrieval/search` accepts a short-lived internal bearer JWT.
The verified JWT subject supplies the user UUID. The service checks that
user against Mock KB on every search, including searches with no candidates.
Body fields that attempt to supply identity, roles, collections, permission
overrides, or candidate limits are rejected.

```json
{"query":"تنظیمات شبکه HTTP_429","mode":"hybrid","top_k":5}
```

Only `query` is required. The body is capped at 32 KiB and accepts a nonblank
string of at most 2,000 characters, an optional `dense`, `sparse`, or `hybrid`
mode, and an optional integer `top_k` between 1 and 20. Numeric strings,
floats, booleans, and extra fields are invalid.

A successful response contains the effective mode and ordered results.
Each result contains a document type and UUID, the existing SHA-256 chunk
ID, normalized text, and heading path. A page may include a title and an
attachment may include a filename. Single-page provenance uses
`page_number`; a chunk spanning multiple pages uses `page_numbers`. Missing
optional values are null. Results never include retrieval scores, denied
document identifiers, internal collection names, or rejection counts.
An empty result indicates a successful search with no eligible evidence.

## Ranking and access checks

- Dense search sends the submitted query to the configured local Ollama
  embedding model and searches the named dense vector. Stored evidence is never
  sent with the query embedding request. No external inference provider is used
  unless explicitly selected in backend configuration.
- Sparse search uses the existing local Persian analyzer and Qdrant IDF.
  If there are no lexical tokens, the sparse branch contributes no
  candidates. Query vectors never contain the tokenless-document sentinel.
- Hybrid search combines the two filtered rankings using reciprocal rank
  fusion with one-based ranks and default constant 60. A required branch
  failure makes the whole search unavailable. No relevance threshold or
  reranker is applied.

PostgreSQL must select a compatible hybrid index in phase `ready`. Qdrant
first returns candidate identities and scores only. PostgreSQL then checks
current document and generation state, ownership, source version, and
embedding identity. Mock KB checks permissions in deduplicated document
batches. Only explicitly allowed candidates enter the final rankings and
only shortlisted chunk payloads are fetched. After fetching evidence, the
service rechecks current user status and live permissions for the shortlisted
documents, then reads a new PostgreSQL snapshot before returning evidence.
A route or authorization barrier change fails the search. Generations that
became ineligible are excluded.

Authorization and ranking are separate. Candidate caps limit work, so
inaccessible or obsolete candidates can crowd out relevant authorized
results. A still-authorized document can be served at its last indexed
version. A permission revocation or index change after the final check can
race response delivery because the services share no atomic transaction.
Evaluate Persian, English, and mixed-script queries with user-scoped
relevance judgments, Recall@5, MRR, Precision@5, and latency. Include
unauthorized high-ranking distractors and require zero evidence leakage.

## Operation

`GET /ready/index` reports index readiness. Search returns `401` for invalid
identity assertions, `403` for a verified user missing or inactive in Mock KB,
`422` for invalid input, and `503` for dependency failures or unverifiable index
state. Errors use generic messages. Successful responses use
`Cache-Control: no-store`.

The `RAG_SEARCH_*` settings default to hybrid, top-K 5, max top-K 20, query
limit 2,000 characters, 50 candidates per branch, RRF constant 60, a
150-second request deadline, and 100 documents per permission batch.
Candidate limits are server-controlled.

Search results include nullable `extraction_sources`: a validated, deduplicated
list containing `native`, `ocr`, or both. `ocr` means at least part of the chunk
text selected for indexing came from OCR; it is not a recognition-confidence
score. Native text with an unselected OCR alternative is still native evidence.
The field is fetched with chunk content only after authorization, not with the
initial candidate identities. Ranking, filtering, and permission checks are
unchanged, and unauthorized metadata is not returned.

Legacy payloads without this field, empty lists, and malformed fields return
`null` (unknown), never an inferred `native`. A field containing any unsupported
value is treated as wholly unknown; raw payload values are not exposed. Existing
collections remain readable without reindexing. `null` is not proof that OCR
was absent.

The deadline covers reading the body and running retrieval, including the final
checks. Cancellation stops the async HTTP work and prevents a subsequent
Qdrant branch from being started. A synchronous Qdrant or PostgreSQL call
already in progress can finish under its configured timeouts after the request
ends. Its result cannot be returned by the cancelled request.

```bash
pytest -q tests/test_retrieval.py tests/test_mock_kb_client.py tests/test_identity.py
```

Follow the [hybrid migration runbook](hybrid-index-migration.md) for the
isolated PostgreSQL and Qdrant integration test command. To smoke-test a
running internal API, use an assertion issued through the approved identity
flow and an authorized test account:

```bash
curl --fail http://127.0.0.1:8001/ready/index
curl --fail-with-body http://127.0.0.1:8001/api/v1/retrieval/search \
  -H "Authorization: Bearer ${RAG_TEST_ASSERTION}" \
  -H 'Content-Type: application/json' \
  --data '{"query":"تنظیمات شبکه","mode":"hybrid","top_k":5}'
```
