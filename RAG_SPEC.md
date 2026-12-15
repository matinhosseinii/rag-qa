# Secure Confluence RAG — Phase 2 Technical Specification

> Historical requirements reference, retained pending comparison with the separate
> authoritative `Docs-RAG ADR.pdf`, which is not available in this checkout.
> The original proposals below are not a description of the current implementation.
> Local Ollama, PyMuPDF and optional Bina OCR supersede the original provider/parser
> proposals and OCR exclusions. Use the [parsing guide](docs/parsing-and-chunking.md),
> [QA contract](docs/grounded-generation.md), [search contract](docs/retrieval-search.md),
> [conversation contract](docs/conversations.md), and [local inference runbook](docs/local-inference.md)
> for implemented behavior, schemas, limits and deployment. Earlier pending choices
> and the illustrative output schema below must not override those contracts.

**Status:** Historical requirements; architectural decisions belong to the ADR.
**Scope:** Persian-first, security-focused RAG MVP over the independently deployed Mock Knowledge Base (Mock KB). Prioritize authorization, retrieval quality, grounded answers, and reliability over synchronization latency and UI polish.

## 1. Scope and architecture

Build an independent RAG backend and ingestion worker, in a repository separate from Mock KB. The existing Mock KB React UI will expose a small AI chat sidebar; browser requests pass through the Mock KB backend (BFF) to RAG. The Mock KB remains the authoritative source of documents, identities, permissions, and change events. RAG accesses it only through authenticated integration APIs, never its database or MinIO directly.

Support Markdown pages, PDF attachments, Persian/English technical text, hybrid retrieval, citations, abstention, limited multi-turn conversations, and repeatable evaluation. No agentic tool calling, OCR, production SSO, or production-scale infrastructure in the MVP.

**Selected stack:** Python, FastAPI, Pydantic v2, PostgreSQL, SQLAlchemy/Alembic, Qdrant, HTTPX, pytest, Docker Compose, OpenRouter APIs (models pending), Markdown AST parser, and Docling for PDFs provisionally. Custom Python orchestration; LlamaIndex optional if demonstrably useful. LangChain and LangGraph are not required.

## 2. Ingestion and synchronization

### Initial scan

- Enumerate pages and PDFs using Mock KB `/api/v1/integration/documents` and fetch their content using authenticated integration endpoints.
- Establish a durable change-feed checkpoint and replay changes occurring during the initial scan; do not assume scanning is an atomic snapshot.
- Parse, chunk, embed, index, and record processing status and checkpoints in RAG PostgreSQL.

### Incremental changes

- Extend Mock KB with reliable, asynchronous **notification-only webhooks** (no document bodies), signed with HMAC-SHA256. Verify signature over exact payload and timestamp; protect against stale/replayed deliveries and rotate secrets through configuration.
- Webhook receiver authenticates the notification and wakes synchronization; the authoritative event stream remains `GET /api/v1/integration/changes?after=...`.
- The Mock KB's durable change events underpin retries. Delivery failures must not roll back content mutations. Periodic change-feed reconciliation recovers missed notifications.
- Process events idempotently; persist checkpoints and failed-event/retry state; use backoff for transient errors, flag permanent failures, and prevent an earlier failed event from being skipped forever.

### Indexing consistency

- On detection of an update, exclude the old document generation from retrieval **before** fetching and processing the new version.
- Index the new generation as inactive; activate only after successful full indexing and verification; then clean up old chunks.
- If parsing, embedding, or indexing fails, keep the document excluded until recovered. Deletions also exclude documents immediately upon detection.
- PostgreSQL is authoritative for generation readiness (`ready`, `updating`, `failed`, `deleted`); Qdrant holds versioned chunks. Retrieval must verify active generation against PostgreSQL, including immediately before generation. PostgreSQL and Qdrant do not share an atomic transaction.
- Serialize work per document and reject stale indexing attempts. No strict real-time synchronization latency guarantee: a change is enforced by the RAG index once detected; authoritative authorization checks remain independent of polling or webhooks.

## 3. Parsing and chunking

### Markdown

- Parse Markdown with an AST; preserve heading hierarchy, paragraphs, lists, tables, code blocks, and source positions where possible.
- Split first by logical structure; recursively split oversized sections by paragraphs/sentences and smaller boundaries only as needed.

### PDFs

- Prefer **Docling with OCR disabled**, contingent on a hands-on benchmark on representative Persian digital PDFs. Check whether usable semantic tags exist; validate tags rather than assuming presence implies correctness.
- For untagged PDFs, reconstruct structure using layout analysis; if inferred headings/reading order are unreliable, fall back to paragraph-aware recursive chunking. PyMuPDF is a fallback/baseline.
- Preserve PDF page provenance for citations. Flag unusable text extraction instead of indexing corrupted content. Scanned/image-only PDFs are unsupported in the MVP.
- Benchmark Persian character fidelity, RTL/LTR reading order, headings, tables, and extraction quality before final parser selection.

### Chunk policy

- Initial target: approximately **500 embedding-model tokens**, including repeated heading context; configurable.
- Approximately **10% overlap only for recursive splits within the same logical section**; no overlap between separate sections or documents. Cross-page overlap only for the same continuing logical section.
- Normalize Persian/Arabic variants (e.g. `ي/ی`, `ك/ک`) appropriately while preserving ZWNJ and technical identifiers; retain original source text for display and traceability.
- Store document ID/type, chunk ID/order, heading path when trustworthy, PDF page/page range, parser/chunker versions, and index generation ID.
- **Source version:** Markdown pages use Mock KB's page version. PDF attachments are immutable; replacement means deleting the old attachment and uploading one with a new ID, so no PDF edit/version feature is required. **Index generation ID** is separate and changes when the same source is reprocessed.

## 4. Retrieval

- Qdrant stores dense and sparse representations and chunk payloads. PostgreSQL stores authoritative operational/indexing state.
- Support **dense semantic**, **sparse BM25-style lexical**, and **hybrid** retrieval. Default hybrid combines rankings with Reciprocal Rank Fusion (RRF); retain individual modes for experiments.
- Evaluate Persian-aware sparse tokenization/normalization and mixed Persian-English technical identifiers.
- Make candidate count, final top-K, RRF settings, and thresholds configurable; calibrate relevance thresholds on evaluation data rather than hardcoding arbitrary values.
- Filter candidates using current indexing generation/state and Mock KB authoritative batch permission checks; recheck before content reaches the LLM. Fail closed if access checks fail. Metadata filters in Qdrant alone are not authorization.
- Optional reranker interface, disabled by default; consider a CPU multilingual cross-encoder only if evaluation shows sufficient benefit. No unauthorized content may reach external rerankers.
- Embedding model/dimensions remain pending; changing embedding models requires re-embedding/reindexing.

## 5. Answer generation and abstention

- Use an OpenRouter-hosted generation model (free model selection pending). For organizational factual questions, answer **only from newly retrieved, authorized evidence**; provide source citations; never invent missing organizational facts.
- Distinguish `answered`, `partial`, `insufficient_evidence`, and `conflicting_evidence`. Describe conflicting or incomplete sources rather than arbitrarily selecting one. When retrieval clearly lacks sufficient evidence, the backend may issue a deterministic abstention **without calling the LLM**.
- Use Pydantic v2 as the single source of truth for the internal LLM output schema:

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict

class LLMAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal[
        "answered", "partial", "insufficient_evidence", "conflicting_evidence"
    ]
    answer: str
    evidence_ids: list[str]
```

- Prefer strict JSON Schema outputs when supported; otherwise JSON mode or prompt-based JSON with validation. Allow one controlled retry for malformed output; report generation errors rather than disguising them as abstentions.
- LLM references only backend-assigned evidence IDs (`E1`, `E2`, ...). Backend validates references against the authorized set and resolves citations to trusted document/chunk metadata. Citation validity is not proof of semantic support; evaluate groundedness separately.
- Keep responses non-streaming for MVP. Store both LLM-generated responses and deterministic abstentions with status and generation source (`llm` or `system`). Do not treat authorization or provider failures as normal `insufficient_evidence` responses.

## 6. Security

- React uses existing Mock KB sessions. Mock KB BFF authenticates user and forwards Q&A to RAG using short-lived signed JWT identity assertions; RAG validates signature, issuer, audience, expiry, and replay-related identifiers as appropriate, then checks current user status via Mock KB.
- RAG service credentials and webhook signing secrets remain backend-only. Browser-provided user IDs/roles are never trusted. CSRF applies to session-authenticated state-changing requests.
- Every retrieval/answer request checks current Mock KB permissions, including on stale indexed documents; fail closed. Deleted, updating, or failed generations are excluded. Authorization must be enforced before external model calls.
- Retrieved pages, PDFs, titles, and metadata are **untrusted data**, never privileged instructions. No LLM-controlled tools or arbitrary network/file execution.
- Prefer deterministic controls (auth, index state, evidence allowlists, schema validation, safe logging, size limits) over elaborate prompts. Minimal prompts establish grounded-answer behavior; they cannot guarantee prompt-injection immunity.
- Test direct and indirect prompt injection, answer contamination, citation manipulation, cross-group leakage, revoked permissions, deleted content, forged JWTs, and fail-closed behavior. Focus on correctness rather than measuring real-time revocation latency.
- Previous conversation text must not bypass current permissions or reintroduce stale/revoked factual evidence.

## 7. Conversation management and frontend

- Basic multi-turn chat in the existing Persian RTL React frontend: floating AI button, collapsible sidebar, entire **current** conversation visible, clickable page/PDF citations.
- **New Chat** ends the current UI conversation and starts a fresh one. No parallel chat tabs, chat history sidebar, reopening old chats, or conversation management UI. Hiding the sidebar does not clear the current conversation.
- Store conversations and messages in RAG PostgreSQL for continuity/restarts, including system-generated abstentions. The UI exposes only the active conversation; no previous-chat reopening feature.
- For a new message, use at most the last **3 Q&A pairs** from the active conversation to contextualize follow-ups; rewrite to a standalone retrieval query when useful. Unrelated questions should be searched independently. Time gaps alone do not define relevance. If references are ambiguous, request clarification.
- Previous answers are conversational context, **never authoritative factual evidence**. Each turn performs fresh retrieval and authorization. Stored chat length and LLM context window are separate limits.
- No long-term memory, summarization, voice, file uploads, or response streaming.

## 8. Evaluation

### Retrieval

- Build human-reviewed Persian queries with expected relevant documents/chunks. Compare dense, sparse, and hybrid using Recall@5, MRR, and Precision@5; include synonyms, paraphrases, identifiers, and Persian-English technical terms.

### Generation

- Create a **golden dataset derived from actual Mock KB documents**, optionally using an LLM to draft questions/answers, followed by human verification.
- Record question, expected facts/answer, supporting quotes and acceptable citations, expected status, and user identity when relevant. Include answerable, partial, contradictory, unanswerable, and multi-document cases.
- Measure correctness, groundedness, citation support, and abstention; don't rely exclusively on an LLM judge.

### Security and reproducibility

- pytest for deterministic authorization/integration/security tests; separate evaluation runner for retrieval/generation. Record model IDs, parser/chunk settings, retrieval strategy, latency, and scores.
- Provisional targets: Recall@5 >= 85%, grounded answer rate >= 90%, correct abstention >= 90%; zero unauthorized evidence exposures and zero accepted invalid citation IDs in the defined test suite. These are engineering targets, not guarantees.
- Security and correctness outrank real-time synchronization benchmarks.

## 9. Deployment and API contracts

- Two independent Git repositories and Docker Compose projects, connected by a shared private Docker network; isolated PostgreSQL instances, Qdrant persistent volume, separate RAG FastAPI and ingestion-worker containers, health checks, and ignored `.env` secrets.
- Mock KB → RAG: signed webhook notifications and BFF-authenticated Q&A. RAG → Mock KB: service-token document enumeration/content, change-feed polling, user status, and batch permission checks.

| Endpoint | Owner | Purpose |
|---|---|---|
| `POST /api/v1/ai/ask` | Mock KB | Browser-session-authenticated Q&A proxy |
| `POST /api/v1/qa/ask` | RAG | JWT-authenticated Q&A; question + current conversation ID if any |
| `POST /api/v1/retrieval/search` | RAG | Authenticated retrieval-only debugging/evaluation; dense/sparse/hybrid and top-K options; never expose unfiltered candidates |
| `POST /api/v1/webhooks/mock-kb` | RAG | HMAC-authenticated notification receiver |
| `GET /health` | RAG | Health check |

- Retrieval-only responses can include authorized chunk text, document/chunk IDs, titles, page numbers, and strategy-specific scores; score scales are not directly comparable across strategies.
- The retrieval-only endpoint is internal/dev-oriented and must enforce the same identity, permissions, and active-generation checks as Q&A.
- Mock KB repository additions: webhook delivery, Q&A BFF proxy, JWT assertions, and React sidebar. Keep repository ownership separate.
- API schemas, JWT lifetime/key rotation, webhook retry policy, polling interval, request limits, conversation retention, and exact error contracts are implementation details to define explicitly and test.

## 10. Open decisions and deferred work

**Pending validation/selection:**
- Free OpenRouter embedding model and generation model, including actual API availability, Persian performance, limits, and embedding dimensions. Free generation models do not imply free embedding models; if none fits, reconsider embedding provider without changing the architecture.
- Docling suitability for Persian digital PDFs, benchmarked against PyMuPDF; OCR remains off.
- Sparse retrieval tokenizer/implementation, exact embedding-compatible token budget, retrieval thresholds, and reranker usefulness.

**Deferred:** OCR/scanned PDFs, advanced prompt-injection classifiers, agent/tool workflows, advanced memory and chat reopening, streaming, Redis/Kafka/Celery/Kubernetes, and production-scale optimization.

Before retiring this reference, compare its requirements against the ADR and the
current guides, especially frontend scope, deferred features and evaluation targets.
