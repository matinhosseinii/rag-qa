# Secure Confluence RAG

Secure RAG adds permission-aware search and Persian-first chat to the synthetic Mock KB in the sibling `confluence-rag` repository. The browser uses its Mock KB session. The RAG backend indexes Markdown pages and PDF attachments, checks live permissions, and returns answers with claim-level source citations.

- Incremental ingestion with durable checkpoints, signed wake-ups, and periodic reconciliation.
- Dense, sparse, and hybrid search over Qdrant with PostgreSQL-backed index lifecycle state.
- Bounded local Ollama generation, evidence revalidation, and abstention when evidence is insufficient.
- Persistent conversations and internal administrator history with live reauthorization.
- Seeded multilingual retrieval benchmarks, isolated security scenarios, and human QA review.

## Handover

| Guide | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Components, trust boundaries, and request flows |
| [Security](docs/security.md) | Authentication, authorization, provider exposure, and residual risks |
| [Evaluation results](docs/evaluation-results.md) | Full sparse baseline, five-case dense and hybrid sample, and QA status |
| [Migration report](docs/ollama-migration-report.md) | Commits, verification, deployed index, backups, and remaining coordination |
| [Local inference](docs/local-inference.md) | Ollama provisioning, offline checks, CPU limits, and safe re-embedding |
| [Operations](docs/operations.md) | Configuration, Compose startup, migrations, readiness, and recovery |
| [Mentor demo](docs/demo.md) | A 10–15 minute session and provider-outage fallback |

## Development references

Start with the [operations guide](docs/operations.md) and each repository's `.env.example`. For a host-run setup, use Python 3.12+, install the development extras with `pip install -e '.[dev]'`, and point the database and Qdrant settings at reachable services. The Qdrant baseline is server 1.12.6 and Python client 1.12.1. The default models are `qwen3-embedding:0.6b` (1024 dimensions) and `qwen3:4b-instruct-2507-q4_K_M`. OpenRouter credentials are unnecessary for local inference. Follow the [local migration runbook](docs/local-inference.md) to change embedding identities. An existing dense index with an unchanged identity requires the [hybrid migration procedure](docs/hybrid-index-migration.md).

See the [search API](docs/retrieval-search.md), [grounded QA](docs/grounded-generation.md), [conversation API](docs/conversations.md), and [evaluation runner](docs/evaluation.md) for request examples and verification. The [manual evaluation workflow](docs/manual-evaluation.md) covers offline planning, configuration snapshots, and saved-run comparisons. PyMuPDF is the runtime PDF parser. The [separate parser benchmark](benchmarks/pdf_parsers/README.md) documents optional Docling dependencies.

