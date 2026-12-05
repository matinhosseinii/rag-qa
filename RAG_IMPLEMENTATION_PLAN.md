# Secure Confluence RAG — Commit-Based Implementation Plan

> Provider amendment (2026-12-05): the local Ollama migration supersedes the
> original OpenRouter selection. See [local inference](docs/local-inference.md)
> for the selected models, actual statements-based output contract, and deployment.

**Status:** Proposed for review. **Source of truth:** `RAG_SPEC.md` (approved Phase 2 design).  
**Scope:** Implement the secure RAG MVP in a separate repository, with narrowly scoped integration changes to the existing Mock KB repository. No day-based schedule.

## Implementation principles

- Use meaningful, independently testable Git commits, not one enormous coding-agent prompt per milestone. Each commit should leave the relevant repository runnable; split or combine milestones when necessary.
- Build security checks into each feature, not only into a final security pass. Mock KB remains authoritative for identities, permissions, documents, and change events.
- Keep RAG-to-Mock-KB access through authenticated integration APIs only. Never read Mock KB PostgreSQL or MinIO directly.
- Prioritize authorization, retrieval quality, grounded answers, and reliability over synchronization latency and UI polish.
- Record deviations from `RAG_SPEC.md`; do not silently decide pending model/provider or Persian PDF parsing questions.
- Separate **source version** (Markdown page version; immutable PDF attachment identity) from **index generation** (reprocessing run).

## Meaningful Git commit milestones (target: 11)

| # | Repository | Suggested commit | Scope and verification |
|---|---|---|---|
| 1 | Secure RAG | `chore: scaffold RAG services and persistence` | FastAPI, Pydantic, HTTPX, SQLAlchemy/Alembic, PostgreSQL, Qdrant, API/worker Compose services, shared-network configuration, environment template, health checks, and basic CI/test setup. Verify clean startup, migrations, persistence, and restart. |
| 2 | Secure RAG | `feat: add Mock KB integration client and identity verification` | Read-only service-token client for document enumeration/content, change feed, user status, and batch permission checks; internal JWT validation for BFF calls; typed errors, timeouts, fail-closed handling. Test invalid/expired JWTs, unavailable Mock KB, forbidden documents, and service-token failures. |
| 3 | Secure RAG | `feat: implement document parsing and chunking` | Markdown AST processing, Persian-aware normalization, heading-aware recursive chunking, chunk provenance, and PDF parser abstraction. Benchmark Docling (OCR disabled) against PyMuPDF on representative Persian PDFs before committing to the primary implementation; flag unusable extraction. Test source version vs. index generation, page citations, RTL, and overlap rules. |
| 4 | Secure RAG | `feat: implement versioned indexing and initial ingestion` | Configurable embedding-provider interface, initial document scan, chunk embeddings, Qdrant upserts, PostgreSQL document/generation states, checkpoint-and-replay bootstrap, and safe activation of fully indexed generations. Verify deterministic IDs, restart recovery, partial-index failure, and old-generation exclusion. **Gate:** validate a usable zero-budget embedding route; if unavailable, document and approve a provider adjustment. |
| 5 | Mock KB + Secure RAG | `feat: add reliable webhook-driven synchronization` | In Mock KB: asynchronous notification-only HMAC webhook delivery with durable retry/backoff, timestamps, replay protections, and no document bodies. In RAG: signed webhook receiver, wake-up mechanism, change-feed consumption, idempotent event processing, persistent checkpoints/retries, and periodic reconciliation. Test missed/duplicate/out-of-order notifications, deletion, update failure, and no skipped events. **Use separate commits in the two repositories**, even though this is one logical milestone. |
| 6 | Secure RAG | `feat: implement secure hybrid retrieval and search API` | Dense and Persian-aware BM25-style sparse retrieval in Qdrant, RRF fusion, configurable modes/top-K, active-generation validation, authoritative batch authorization, and `POST /api/v1/retrieval/search`. Optional reranker interface disabled by default. Test HR/Engineering isolation, stale generations, deleted documents, auth-service outage, and dense/sparse/hybrid result inspection. |
| 7 | Secure RAG | `feat: implement grounded QA and abstention` | OpenRouter generation-provider interface, Pydantic v2 LLM output schema, structured-output fallback/validation, backend evidence ID resolution, citations, partial/conflicting/insufficient-evidence statuses, deterministic abstention where appropriate, and `POST /api/v1/qa/ask`. Revalidate permissions before external model calls. Test unsupported claims, invalid citations, provider errors, and no-evidence behavior. |
| 8 | Secure RAG | `feat: support limited multi-turn conversations` | PostgreSQL conversation/message storage, ownership enforcement, current-chat continuity, up-to-three-pair contextualization and standalone-query rewriting, fresh retrieval for every turn, and storage of both LLM and system abstentions. No chat history/reopening UI. Test unrelated follow-ups, ambiguous references, restarts, and revoked/stale history handling. |
| 9 | Mock KB | `feat: integrate secure AI chat into Mock KB` | Session-authenticated `/api/v1/ai/ask` BFF proxy with short-lived signed user JWT assertions, plus floating AI button, Persian RTL collapsible sidebar, entire current chat, New Chat, and clickable citations. No direct React-to-RAG calls. Test session/CSRF behavior, identity spoofing, new-chat isolation, citation links, and UI smoke flows. |
| 10 | Both (as applicable) | `test: validate RAG quality and security end to end` | Human-reviewed golden dataset derived from Mock KB documents; retrieval Recall@5/MRR/Precision@5; groundedness, citation, abstention, conflicting/partial answers; deterministic cross-group authorization, fail-closed, prompt-injection, and indexing-recovery tests. Record configuration and results; fix defects before accepting the milestone. Separate repository-specific test commits as needed. |
| 11 | Secure RAG + Mock KB docs | `docs: finalize RAG setup and integration guide` | Clean-start Compose/network setup, migrations, environment variables, service credentials, JWT/webhook setup, initial ingestion, reconciliation, retrieval-only API, QA API, evaluation commands, operational recovery, limitations, and pending/deferred choices. Verify instructions from a clean checkout. Use separate documentation commits when both repositories change. |

## Ordering and dependencies

- **Early validation gates:** Confirm an actual zero-budget embedding option and benchmark Persian PDF extraction before committing to an embedding-dependent index or a specific PDF parser. A free generation model can be selected later, before QA implementation.
- **Security from the start:** Integration client and identity checks (commit 2) precede externally usable retrieval/QA APIs; commit 6 must not expose unfiltered Qdrant results.
- **Webhook extension:** The Mock KB change feed already exists. Webhooks only notify RAG to consume authoritative changes; they are not a second content/event source of truth.
- **Failure policy:** On detected update, exclude the old generation first; do not activate a new generation until complete. If indexing fails, keep the document unavailable until recovery.
- **Frontend last:** Test RAG QA and retrieval independently before integrating the React sidebar. The Mock KB BFF remains the only browser-facing QA route.
- **Evaluation throughout:** Commit 10 is a comprehensive regression/evaluation milestone, not the first time tests are written.

## Coding-agent workflow

1. Read `RAG_SPEC.md` and this plan before implementing a milestone.
2. Implement each milestone in manageable steps; add its critical tests with the feature.
3. Before committing, inspect changed files, run relevant tests/migrations, check secrets and environment settings, and verify service startup where applicable.
4. Summarize changed files, tests run and results, unresolved decisions, and deviations from the approved specification.
5. Keep Git commits within their owning repository; never create a cross-repository commit.

## Suggested first prompt for a new implementation chat

> We are implementing Phase 2: a secure Persian-first RAG system in a **new repository**, while the Mock KB remains independent. Read `RAG_SPEC.md` and `RAG_IMPLEMENTATION_PLAN.md` as the approved baseline. Work through the meaningful commit milestones in manageable, tested steps; do not assume a day-based schedule. Start with commit 1: scaffold the FastAPI RAG API, separate ingestion worker, PostgreSQL, Qdrant, Docker Compose, migrations, health checks, and `.env.example`. Do not implement retrieval or LLM generation yet. Before each proposed commit, report changed files, test results, and any deviations. Flag the pending free embedding-model choice and Persian Docling benchmark rather than silently selecting alternatives.

## Completion criteria

The MVP is complete when the RAG repository can independently ingest and synchronize the Mock KB through authenticated APIs; provide authorized dense/sparse/hybrid retrieval and grounded QA with citations/abstention; support limited current-chat multi-turn interactions through the Mock KB sidebar; and pass documented security, failure-recovery, and evaluation tests. Deferred features are not required for completion.
