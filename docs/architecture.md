# Secure RAG architecture

Architectural decisions are maintained in the separate `Docs-RAG ADR.pdf`.
This implementation overview is retained pending comparison with that document,
which is not available in this checkout.

The MVP spans this repository and the sibling `confluence-rag` checkout. Mock KB owns users, roles, permissions, source content, and the browser session. Secure RAG owns indexing, retrieval, generation, and conversation storage.

```mermaid
flowchart LR
    Browser["Browser"]
    subgraph KB["Mock KB"]
        Frontend["Mock KB frontend"]
        Backend["Mock KB backend"]
        KBDB[("Mock KB PostgreSQL<br/>sessions, permissions, Markdown")]
        PDFs[("Private MinIO<br/>PDF attachments")]
        Frontend -->|"Same-origin API proxy"| Backend
        Backend --- KBDB
        Backend --- PDFs
    end
    subgraph RAG["Secure RAG backend"]
        API["RAG API"]
        Worker["Ingestion worker"]
        PG[("RAG PostgreSQL<br/>index lifecycle and conversations")]
        Q[("Qdrant<br/>dense and sparse vectors and chunks")]
        API --- PG
        API --- Q
        Worker --- PG
        Worker --- Q
    end
    Provider["Local Ollama / CPU"]
    Browser --> Frontend
    Backend -->|"Short-lived user JWT / chat"| API
    Backend -->|"Signed wake-up"| API
    API -->|"Service token / live user and permission checks"| Backend
    Worker -->|"Service token / content and change feed"| Backend
    Worker -->|"Document chunk embeddings"| Provider
    API -->|"Query embeddings / bounded QA prompt"| Provider
```

1. **Document ingestion.** The worker enumerates accessible-to-service Markdown pages and PDF attachments through the privileged, read-only Mock KB integration API. It parses and chunks sources, gets dense embeddings via local Ollama, and builds sparse weights with the local Persian analyzer. It writes versioned chunks and named vectors to Qdrant. RAG PostgreSQL tracks state, source versions, collection routing, and which complete generation is active. After bootstrap, the worker replays the authoritative ordered change feed from a durable checkpoint. Signed webhooks wake it up, and periodic polling catches missed notifications. A PostgreSQL advisory lock serializes worker passes.
2. **Secure retrieval.** The API verifies the backend-issued assertion and checks the user's live status. Qdrant returns candidate identities first. RAG applies PostgreSQL lifecycle checks and Mock KB permission decisions before final ranking and chunk fetch. Dense search embeds the query, sparse search uses local lexical matching, and hybrid search fuses both authorized rankings. A final live check and fresh lifecycle snapshot protect evidence release.
3. **Grounded answer generation.** The API selects bounded evidence and passes the question and labeled excerpts to local Ollama. It validates the structured response and renders claim-level citation markers linked to real chunks, with Markdown heading or PDF page provenance where available. It rechecks all supplied evidence before generation attempts and again before publication. With no eligible evidence, QA can return a deterministic abstention. The browser opens pages and downloads PDFs through ordinary Mock KB routes using the current session.
4. **Conversation persistence.** The Mock KB browser proxy uses RAG conversation endpoints for creation, turns, and owner history. PostgreSQL stores committed questions, rendered answers, citations, and a manifest of all supplied evidence. Turn reservations and idempotency keys protect against duplicate commits. Recognized follow-ups can reuse an eligible earlier question as topic context and run fresh secure retrieval. The standalone QA endpoint is stateless.
5. **Administrator history.** Internal RAG endpoints check the actor's current Mock KB admin role. The list exposes conversation metadata. Opening a conversation revalidates the evidence against the administrator's own live permissions and current source versions. A withheld answer includes the stored question and an unavailable marker. The Mock KB chat proxy exposes owner history, while cross-user administration is an internal API workflow.

The browser cookie authenticates the human to Mock KB. The JWT asserts identity to RAG, and the integration service token authenticates RAG to Mock KB. Document authorization comes from live Mock KB user and resource checks. PostgreSQL and Qdrant form the internal processing and storage boundary. Ollama is a local processing boundary on the private RAG network. Explicit legacy OpenRouter configuration remains available, with no automatic fallback.

See the [security controls](security.md), [ingestion runbook](initial-ingestion.md), [synchronization runbook](synchronization.md), [search API](retrieval-search.md), and [conversation API](conversations.md).
