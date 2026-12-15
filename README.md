# Secure Confluence RAG

Secure RAG adds permission-aware search and Persian-first chat to the synthetic Mock KB in the sibling `confluence-rag` repository. The browser uses its Mock KB session. The RAG backend indexes Markdown pages and PDF attachments, checks live permissions, and returns answers with claim-level source citations.

Architectural decisions are maintained in the separate `Docs-RAG ADR.pdf`.

## Setup and guides

Start with [operations](docs/operations.md) and [.env.example](.env.example) for
the shared Mock KB network, credentials, migrations, startup and index readiness.
Use [local inference](docs/local-inference.md) for model provisioning and safe
re-embedding. A host-run development environment requires Python 3.12+ and
`pip install -e '.[dev]'`, with reachable PostgreSQL and Qdrant services.

| Guide | Contents |
| --- | --- |
| [Implementation overview](docs/architecture.md) | Components, trust boundaries, and request flows |
| [Security](docs/security.md) | Authentication, authorization, provider exposure, and residual risks |
| [Evaluation](docs/evaluation.md) / [saved results](docs/evaluation-results.md) | Synthetic retrieval, security checks, human QA review, and OCR pilot findings |
| [Local inference](docs/local-inference.md) | Ollama provisioning, offline checks, CPU limits, and safe re-embedding |
| [Operations](docs/operations.md) | Configuration, Compose startup, migrations, readiness, and recovery |
| [Mentor demo](docs/demo.md) | A 10–15 minute session and provider-outage fallback |

## Studying the code

- Ingestion: [worker](src/rag/worker.py) → [ingestion](src/rag/ingestion.py) → [parsing and chunking](docs/parsing-and-chunking.md) → [index lifecycle](src/rag/index_repository.py).
- QA: [API](src/rag/api/qa.py) → [authorized retrieval](src/rag/retrieval.py) → [evidence selection](src/rag/qa.py) → [grounded generation](src/rag/grounded_generation.py).
- Contracts: [search](docs/retrieval-search.md), [QA](docs/grounded-generation.md), [conversations](docs/conversations.md), and [webhooks](docs/synchronization.md).

For optional evaluation tools, see [manual comparisons](docs/manual-evaluation.md),
[fixed-context generation](benchmarks/generation_evaluation/README.md),
[OCR retrieval](benchmarks/ocr_retrieval/README.md), and
[independent MIRACL retrieval](benchmarks/miracl_fa/README.md).
The [parser comparison](benchmarks/pdf_parsers/README.md) has separate optional dependencies.
Original requirements remain in [RAG_SPEC.md](RAG_SPEC.md) pending ADR comparison;
use the linked API guides for current behavior.

