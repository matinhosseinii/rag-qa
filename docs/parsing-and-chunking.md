# Document parsing and chunking

Commit 3 adds parsing and chunking only. It does not ingest, index, embed,
retrieve, or generate answers.

## Architecture

- `MarkdownParser` uses markdown-it-py's token AST with raw HTML processing,
  linkification, and typographic substitutions disabled. It emits headings,
  paragraphs, whole nested lists, tables, and code blocks. Heading paths are
  stored on every block.
- `PyMuPDFParser` accepts PDF bytes already obtained through the Mock KB client.
  A spawned subprocess applies an address-space limit before importing PyMuPDF;
  the parent enforces a wall-clock deadline and terminates or kills the worker
  on timeout. The worker clears its inherited environment before parsing so
  backend credentials are not exposed to the PDF process. It performs
  digital-text extraction only; there is no OCR path.
  Every block retains normalized text, reconstructed raw block text, bounding
  box, and one-based page number. Original span text is retained separately with
  page, block, line, span, and bounding-box provenance.
  The same deadline covers process startup, extraction, bounded response
  transfer, validation, and deserialization. The worker refuses to send a
  serialized result above the configured response limit, and the parent applies
  the same limit before accepting a pipe message.
- `normalize_extracted_text` applies Unicode NFKC to segments around ZWNJ so the
  exact ZWNJ count is preserved. It records presentation-form conversion,
  suspicious combining marks, leading RTL punctuation, and mixed RTL/numeric
  order. It never reverses strings or applies heuristic bidi reconstruction.
- `StructureAwareChunker` groups only blocks from one parsed document and keeps
  Markdown section and PDF page boundaries. It preserves tables and code blocks
  when they fit; oversized structures use a bounded, iterative hierarchy of
  preferred separators and are flagged.
  Chunk IDs are deterministic SHA-256 values derived from document identity,
  version, content, position, and provenance.
- `RegexTokenizer` is deterministic and embedding-provider-independent. Its
  counts are chunking budgets, not a promise that a future embedding model has
  identical tokenization. A future provider-specific counter can implement the
  same small tokenizer protocol without changing parsers or chunk metadata.

Document content is untrusted. Parsing never renders HTML, resolves links,
executes code, interprets document instructions, or logs raw document bodies.
Callers must continue to escape content in any later UI.

## Configuration

The central application `Settings` reads the following optional environment
variables and builds one validated `ParsingSettings` value for parser and
chunker construction:

| Variable | Default | Purpose |
|---|---:|---|
| `RAG_PARSING_PDF_MAX_BYTES` | `26214400` | Reject large PDF bodies before opening |
| `RAG_PARSING_PDF_MAX_PAGES` | `500` | Bound PDF traversal |
| `RAG_PARSING_PDF_TIMEOUT_SECONDS` | `30` | Parent-enforced subprocess deadline |
| `RAG_PARSING_PDF_MEMORY_LIMIT_BYTES` | `1073741824` | Isolated parser subprocess address-space limit |
| `RAG_PARSING_PDF_MAX_SERIALIZED_RESULT_BYTES` | `67108864` | Bound worker response transfer |
| `RAG_PARSING_EXTRACTED_TEXT_MAX_CHARS` | `5000000` | Bound decompressed PDF text |
| `RAG_PARSING_MARKDOWN_MAX_CHARS` | `5000000` | Bound Markdown parsing input |
| `RAG_PARSING_MARKDOWN_MAX_AST_TOKENS` | `100000` | Reject oversized Markdown ASTs |
| `RAG_PARSING_MARKDOWN_MAX_NESTING_DEPTH` | `32` | Reject excessive nesting |
| `RAG_PARSING_PARSED_MAX_BLOCKS` | `20000` | Bound blocks from either parser |
| `RAG_PARSING_CHUNK_MAX_TOKENS` | `512` | Maximum tokens per chunk |
| `RAG_PARSING_CHUNK_OVERLAP_TOKENS` | `64` | Requested overlap within a section/page |
| `RAG_PARSING_CHUNK_MAX_CHUNKS` | `20000` | Bound chunks emitted per document |

Overlap must be smaller than the maximum. Overlap is reduced and flagged when
the available token budget is smaller than requested. It is omitted and flagged
across table/code boundaries so overlap never injects a partial structured block
into a neighboring chunk.

## Known PDF limitations

PyMuPDF `dict(sort=False)` was selected from the five Persian benchmark
fixtures because it preserved block evidence more reliably than Docling.
PyMuPDF can still expose visual-order punctuation, reversed Persian/numeric
suffixes, unusual combining marks, and font-dependent glyph mappings. NFKC
removes Arabic presentation forms but does not fix bidi order. Such blocks carry
warnings and retain raw text for review; there is deliberately no silent RTL
repair.

Image-only PDFs are reported as empty because OCR is disabled. Encrypted,
malformed, over-limit, and text-empty PDFs fail with typed parser errors whose
messages do not contain document bodies. Docling remains benchmark-only.
The current memory isolation uses POSIX `RLIMIT_AS`; unsupported platforms fail
closed with `parser_resource_limit_unavailable` rather than parsing without a
memory boundary.

Markdown character limits are enforced before parsing, but AST-token and
nesting limits can only be evaluated after markdown-it has created its token
list. The character limit is therefore the pre-allocation defense; AST and
nesting limits bound subsequent block construction and chunking work.

Use `diagnostic_metadata()` for logs and metrics. It returns counts, provenance,
warnings, and identifiers without raw or normalized document text. General
`model_dump()` output contains content and must not be logged.

## Manual verification

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'

python -m pytest tests/test_parsing.py -vv
python -m pytest -vv
```

The benchmark remains separately installable as documented under
`benchmarks/pdf_parsers/README.md`; its Docling/PyTorch dependencies are not
installed by the normal command above.

## Native PDF quality diagnostics

Each parsed PDF retains page-level native extraction and structured issues
(`code`, `severity`). Diagnostic metadata exposes page numbers, source labels and
issues without bodies. Raw blocks and spans retain their original provenance.
Private-use mappings, short pages, combining marks, presentation forms and
mixed-direction text are review signals, not proof of corruption. Empty pages
and invalid/replacement characters are stronger signals. An entirely empty
PDF still raises the existing typed empty-document error.

Diagnostics do not repair, reorder or replace text. Existing NFKC normalization,
chunk boundaries and chunk IDs remain unchanged. New Qdrant writes include
extraction-source labels and warning codes; existing payloads remain readable.
Already-current documents are not automatically reprocessed. No migration or
reindex is required to deploy diagnostics.

`RAG_PARSING_QUALITY_MIN_ALNUM` defaults to 16. OCR is not part of this native
implementation. The preserved, unfinished OCR follow-up is described in
`../development/ocr-followup.md`; no OCR engine or model is installed or enabled.

Native diagnostics add a page-level scan and retain an additional text copy.
The existing PDF subprocess memory, deadline and response-size limits remain.
