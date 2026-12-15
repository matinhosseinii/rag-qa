# Document parsing and chunking

The ingestion worker uses these parsers to turn source content into bounded
chunks with source provenance. This guide covers parser behavior, limits and OCR setup.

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
  native extraction by default, with an optional isolated OCR fallback.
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

Image-only PDFs are reported as empty when OCR is disabled (the default). Encrypted,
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

## PDF quality diagnostics and optional OCR contract

Each parsed PDF now retains page-level native text, optional OCR alternative,
selected source, and structured issues (`code`, `severity`). Content-free
`diagnostic_metadata()` exposes page/source/issue metadata only. Empty pages and
unmapped/replacement characters are error signals; short pages, suspicious
combining marks, presentation forms and mixed-direction text are review warnings,
not proof of semantic corruption. Raw blocks/spans remain unchanged. Chunk
warnings and extraction-source labels are included in new Qdrant writes.
Existing indexed payloads are not migrated by this change.

No coordinate reversal or speculative identifier repair is enabled. NFKC remains
the only native text normalization; it does not reconstruct bidi order. The
original malformed Runbook remains flagged and is deliberately not corrected.

Optional settings (prefix `RAG_PARSING_`): `OCR_ENABLED` (false), `OCR_PROVIDER`
(`none`), `OCR_LANGUAGES` (JSON array, default `["fas","eng"]`),
`OCR_TIMEOUT_SECONDS` (10), `OCR_MEMORY_LIMIT_BYTES` (1073741824),
`OCR_MAX_PAGES` (5), `OCR_MAX_PIXELS` (4000000), and
`QUALITY_MIN_ALNUM` (16). The existing document deadline, memory, serialized
response, character and block limits also apply. Only empty or invalid-mapping
pages are OCR candidates. Short/mixed-direction warnings alone never trigger OCR.

This release supplies an optional Bina CPU ONNX adapter and fake-provider tests,
but **does not provision model weights or enable OCR**. An unavailable provider
or incomplete local assets fail closed with `ocr_not_provisioned`. The parser
enforces the render-pixel limit and per-page deadline, including
process startup, rendering, provider creation and inference. The adapter
uses preinstalled assets without downloads. It receives an
immutable RGB raster (`OCRImage`: width, height, samples), never a PDF page or
render callback. The adapter must not detach children or change process groups.
The enclosing parser process retains its hard document deadline and memory limit. Empty native pages can select OCR; nonempty native
text remains selected when OCR differs, with an explicit disagreement issue.

Manual review: compare the two synthetic Runbook fixtures against rendered pages;
inspect page issues and raw text privately. Validate mixed-script documents,
asymmetric numbers, dates, IPs and API paths before accepting any future recovery
or OCR adapter. Do not enable OCR or reindex production as part of verification.


### OCR resource and failure policy

OCR is disabled by default and initializes no provider in that mode. Bina model
weights are not provisioned automatically. Unknown provider names fail with
`ocr_not_provisioned`; provider exception bodies are never forwarded.
`PyMuPDFParser(..., ocr_provider=...)` is an optional injection seam for
spawn-picklable fake providers; the application constructs the configured
provider inside the OCR child. Injected instances must be spawn safe and must
not initialize models in the caller.

Each eligible page runs in a fresh spawned process with its own OCR address-space
budget. The supervisor uses a bounded response pipe and a real wall-clock deadline,
not an elapsed-time check after inference. Page timeout raises `OCRTimeoutError`
(`ocr_timeout`); the outer document timeout raises `ParsingTimeoutError`
(`parsing_timeout`). Recognized errors survive both subprocess boundaries. Invalid,
empty, or error-quality OCR results raise `OCRFailedError` (`ocr_failed`). Any
critical failure aborts the whole parse before chunking, embedding or indexing;
no partial document is returned. Exhausting `OCR_MAX_PAGES` also fails with
`oversized_document`, rather than skipping remaining candidate pages.

After session creation and memory-limit setup, the OCR child sends READY and
waits for acknowledgement. The PDF supervisor records the confirmed process
group before allowing rendering or provider initialization. Before READY,
cancellation signals only the direct child PID; it never assumes a group exists
or signals the caller's group. Failure before READY and unexpected EOF abort
with a typed failure. The page deadline includes the handshake.

Both PDF and OCR IPC use nonblocking framed reads/writes with deadline checks
for every partial transfer. There are no response receiver threads to outlive
cancellation. Pipes close on all exit paths. Cleanup sends SIGKILL to a confirmed
OCR group, or to the direct startup child, and gives direct-child joining and
nonblocking descendant reaping a shared one-second budget. Failure to finish
cleanup aborts parsing with an error rather than returning a partial result.
SIGTERM is masked during startup and cleanup to prevent interruption halfway
through ownership bookkeeping or reaping. The PDF supervisor is the only owner
allowed to signal or reap the OCR process. Before signaling, it uses Linux
`waitid(P_PID, ..., WEXITED | WNOHANG | WNOWAIT)` to confirm the direct child is
still owned without reaping it. An exited but unreaped leader pins its PID and
process-group identity until the one group signal has been sent. If ownership
has already been lost, cleanup fails without signaling. The supervisor does
not poll/reap the leader before this check or retry group signaling after reaping.
This relies on exclusive child ownership; installing an unrelated SIGCHLD reaper
in the supervisor is unsupported.

The outer caller never receives an OCR PID or PGID. On a document timeout it
terminates only its owned PDF supervisor, gives it two seconds to unwind, then
escalates to SIGKILL with a one-second bounded join. A shared cleanup-pending
boolean is diagnostic only and is read after stopping the supervisor. There is
no numeric OCR signaling fallback and no race between two group-signaling owners.
These cleanup grace periods can extend elapsed time beyond the extraction deadline.

The OCR child arms Linux `PR_SET_PDEATHSIG(SIGKILL)` before READY, and checks
its expected parent immediately afterward to close the setup race. Supervisor
death therefore terminates the direct OCR child once armed. Before that setup,
no provider may run; a late-starting child detects parent death and exits.
This mechanism does not terminate engine grandchildren. If the supervisor must
be forcibly killed before group cleanup finishes, descendant termination and
reaping cannot be guaranteed, even for children that stayed in the group.
The caller reports `ocr_cleanup_unconfirmed` instead of risking stale-PID
signaling. Detached descendants remain outside the cleanup guarantee.

Linux subreaper support is retained because killing an adapter can orphan its
engine children. They are adopted by the PDF supervisor, which uses
`waitpid(-ocr_pgid, WNOHANG)` to reap only descendants of that OCR group. Group
signaling terminates processes; subreaping collects their exit status. Without
subreaping, grandchildren could remain zombies under an unrelated PID 1. OCR
fails closed on platforms without this support. Providers must not daemonize,
change process groups or launch persistent services. Detached descendants are
outside the cleanup guarantee. This is resource isolation for trusted adapters,
not a sandbox for arbitrary provider code. Tasks stuck in uninterruptible kernel
I/O cannot be forcibly terminated or guaranteed reaped within a user-space
budget; cleanup reports failure and the outer worker may need to be killed.

Error precedence is explicit: the first extraction/timeout failure observed by
a supervisor stays primary, retaining its existing exception class and `code`.
Cleanup adds fixed codes in `ParsingError.cleanup_failures`:
`ocr_cleanup_failed`, `pdf_cleanup_failed`, or `ocr_cleanup_unconfirmed`.
Only these codes cross the subprocess boundary; cleanup exception messages,
tracebacks, PIDs and document bodies are excluded. Diagnostics are deduplicated.
If extraction succeeded but cleanup failed, parsing fails with `OCRFailedError`
(or `ParserProcessError` for outer-worker cleanup), carrying the same diagnostics.
A pending document cancellation delivered while cleanup unmasks SIGTERM does
not overwrite an existing failure. If no worker response arrives by the overall
deadline, the caller's primary error is `ParsingTimeoutError`; a killed worker's
untransferred error details cannot be recovered. A still-set cleanup-pending bit
records that uncertainty without claiming a specific descendant was reaped.
No partial document is returned on cleanup failure.

`RAG_PARSING_OCR_MEMORY_LIMIT_BYTES` independently configures OCR `RLIMIT_AS`
(default 1 GiB, minimum 64 MiB). This is a per-process virtual address-space
limit, not resident RAM, an aggregate process-tree quota, or a GPU memory limit.
PDF extraction retains its configured soft address-space limit. When OCR is
enabled, the PDF worker's inherited hard ceiling is the larger PDF/OCR budget,
so a spawned OCR child can set both its soft and hard limit to the OCR budget.
When disabled, the original PDF soft/hard limits remain equal. No protection
is silently removed. An inherited deployment ceiling that prevents setting the
configured limits fails closed. Spawn imports occur before the OCR child target
applies its own budget and therefore inherit the PDF soft limit. Adapter objects
must be lightweight and spawn safe; expensive model imports and initialization
belong after the handshake. Real PyTorch virtual mappings and memory requirements
must be measured in the Bina milestone; these defaults make no sizing claim.

Rasterization starts at 300 DPI with aspect ratio preserved. Before allocation,
the parser reduces scale until outward-rounded raster dimensions fit
`OCR_MAX_PIXELS`; it checks the actual raster again before inference. Nonfinite
or invalid geometry fails with `oversized_document`. Very large or thin pages can
lose substantial detail; the limit wins over resolution. No model-specific
preprocessing is applied. The pixel budget bounds the delivered RGB raster, not
all memory used to decode embedded PDF images; the address-space limit remains
in force. Rendering itself is inside the page deadline.

Healthy native text, short text, mixed-direction identifiers and private-use-only
warnings never trigger OCR. Empty or invalid-mapping pages do. Usable OCR replaces
only empty native text; nonempty native evidence is kept even when suspect, with
`ocr_native_disagreement` when normalized alternatives differ. Both alternatives
remain in `PageExtraction`; selected OCR blocks carry `ocr_selected`. This
conservative rule may retain corrupt native mappings and requires evaluation
before broadening. No speculative text or bidi repair is performed.

Page/source-version/document identity, native spans, block sources, chunk page
numbers and extraction-source labels remain available. OCR has a page bounding
box, not fabricated span coordinates. Existing chunk ID inputs and native
normalization are unchanged; new index metadata is additive. Page alternatives
contain sensitive text and must not be logged; use `diagnostic_metadata()`.

Manual checks using an already provisioned developer environment (not executed
as part of this milestone):

```bash
python -m pytest tests/test_pdf_quality.py tests/test_parsing.py -vv
python -m pytest -vv
```

Real Persian recognition quality, CPU sizing, model-loading overhead and
throughput still require manual evaluation. Do not enable production OCR or
reindex as part of these checks.

## Optional Bina 0.4 Microscopy on CPU

The adapter targets the locally inspected upstream source revision
`78886cef0ba985b47f9807a0a059f60be94087bc`. Provision that trusted source and
matching real ONNX weights together in an operator-managed directory outside
this repository. The directory must contain:

```text
microscopy.py
bina_rtl.py
vocab.json
reader.onnx
det_main.onnx
det_print.onnx
```

The inspected local clone's `reader.onnx` is a Git LFS pointer. Cloning source
alone does not provision usable weights. Operators must supply actual files
through their approved manual asset workflow. The adapter checks all required
files for missing/empty content and LFS pointer text, validates vocabulary JSON,
and leaves ONNX graph validation to session initialization. Missing dependencies,
unreadable assets, corrupt graphs or initialization failures raise
`OCRUnavailable` (`ocr_not_provisioned`); inference failures and malformed result
objects raise `OCRFailedError` (`ocr_failed`). Python memory failures preserve
`ParserMemoryLimitError`. Error messages do not include model paths or image text.
No runtime, image-build or startup step downloads model files.

The model directory contains **executable Python**, not just weights. Use only
reviewed source, readable by the Worker UID 10001, and mount it read-only. No
source or weights are copied into the application image. The upstream module
uses `ROOT` and inserts it into `sys.path`. The adapter loads the two source files
by absolute filename with a module-local import scope: `sys.path` is a private
copy, `bina_rtl` resolves to the configured sibling, and optional Torch imports
are disabled for this CPU-only adapter. Global `sys.path` and `sys.modules`
registrations are not changed. This is compatibility glue for the inspected
source, not a security sandbox or a loader for arbitrary Bina versions.

`OCRImage` RGB bytes become a PIL RGB image without extra preprocessing. The
official `Microscopy` API is initialized with `device="cpu"`, `backend="onnx"`,
`reader="reader.onnx"`, `single=False`, `parallel=False`, and the configured thread
count. Both detector branches run sequentially; upstream uses
`CPUExecutionProvider` for every ONNX session. No INT8 reader, Torch, Safetensors,
CUDA, CLI invocation or persistent model process is used. The adapter returns
`result["text"]` unchanged. Upstream's own detection, crop handling, RTL decoding
and noise cleanup remain part of the baseline; the application adds no speculative
repair. Existing parser normalization and conservative native/OCR selection
still apply. `OCR_LANGUAGES` does not change Bina's fixed Persian-first vocabulary
or install language packs. English, digits and punctuation are not repaired if
the model misses them.

Configuration (prefix `RAG_PARSING_`):

| Setting | Default | Purpose |
|---|---|---|
| `OCR_ENABLED` | `false` | Explicit opt-in to eligible-page OCR |
| `OCR_PROVIDER` | `none` | Set `bina` to select the optional adapter |
| `OCR_BINA_MODEL_DIR` | unset | Absolute directory containing trusted source and real assets |
| `OCR_CPU_THREADS` | `1` | 1–8 threads per native pool; both detector branches remain sequential |

Before importing model dependencies in the OCR child, the adapter sets OpenMP,
OpenBLAS, MKL and NumExpr thread counts and OpenCV's thread budget. ONNX sessions
receive the same intra-op thread count. There are multiple sessions/pools, so
this is not an aggregate process thread quota; concurrent Worker jobs multiply
CPU demand. The default of one avoids requesting multi-threaded native pools.
Source imports, dependency imports, session construction and inference are all
inside the existing OCR process boundary and applicable deadline. Models reload
on each eligible page; this cost is intentional for this milestone.

The existing 10-second OCR deadline, 1 GiB OCR virtual address-space limit,
4-million-pixel budget and 30-second PDF deadline are unchanged and **unmeasured
for Bina**. Native libraries and ONNX virtual mappings may exceed the address-space
budget even when resident RAM is lower. Measure CPU initialization, inference,
memory and whole-document latency before explicitly adjusting
`OCR_TIMEOUT_SECONDS`, `OCR_MEMORY_LIMIT_BYTES`, `OCR_MAX_PIXELS`, or
`PDF_TIMEOUT_SECONDS`. Do not assume these defaults are production-ready. Existing
process ownership, bounded cleanup and descendant limitations continue to apply.

### Manual setup and verification (not executed)

For a prepared local environment, the optional dependency extra is `.[ocr]`
(`.[dev,ocr]` with tests). It declares CPU `onnxruntime`, `numpy`,
`opencv-python-headless`, `pillow`, `pypdfium2` and `rapidfuzz`. PDF rasterization
continues to use PyMuPDF; pypdfium2 is included for upstream compatibility.
Torch and Safetensors are not dependencies of this extra.

The existing Worker is configured directly in the single `compose.yaml`; no
override file is needed. Its `INSTALL_OCR` build argument follows
`RAG_PARSING_OCR_ENABLED` (default `false`). Only the Worker opts into the OCR
extra when enabled. API and migration builds use the shared Dockerfile's default
`INSTALL_OCR=false`, so their images do not acquire OCR-only dependencies.
The Dockerfile never copies model source or weights into an image.

For the default deployment, leave `RAG_PARSING_OCR_ENABLED=false` and
`RAG_BINA_MODEL_HOST_DIR` unset or empty. Compose then mounts the repository's
`docker/empty-bina-model/` directory read-only at `/opt/models/bina`. Its `.gitignore`
preserves the directory in Git; it contains no model assets. Start or rebuild the
stack using:

```bash
docker compose up -d --build
```

After manual asset provisioning and CPU sizing, enable Bina through `.env`:

```dotenv
RAG_PARSING_OCR_ENABLED=true
RAG_PARSING_OCR_PROVIDER=bina
RAG_BINA_MODEL_HOST_DIR=/absolute/path/to/provisioned/bina
RAG_PARSING_OCR_CPU_THREADS=1
```

Use lowercase `true`/`false` for the enabled flag; it controls both the Worker
build and runtime setting. Run the same `docker compose up -d --build` command
after changing it, including when disabling OCR to rebuild without the extra.
The model directory must already exist on the Docker daemon host, contain the
trusted Bina source/vocabulary/real ONNX files listed above, and be readable by
UID 10001. Compose mounts it at `/opt/models/bina` read-only and sets the Worker's
`RAG_PARSING_OCR_BINA_MODEL_DIR` to that container path. The bind uses
`create_host_path: false`, so a misspelled path fails instead of creating an
empty directory. Unset the host path when disabling OCR if you want to stop
mounting the model assets; a supplied path is mounted even when OCR is disabled.

The fallback is an ordinary directory bind, with no device-file dependency.
Its relative source resolves against the Compose project directory. Keep this
directory empty apart from its Git marker/ignore files; provide real assets in
an operator-managed directory outside the repository instead. The fallback's
`.gitignore` excludes accidentally placed assets from normal Git additions, and
`.dockerignore` excludes the entire fallback from the image build context. The
Dockerfile's explicit COPY steps do not copy models. The disabled Worker never
initializes a provider. Enabling OCR without supplying real assets fails closed
with typed `OCRUnavailable` (`ocr_not_provisioned`) when an eligible page reaches
the provider; it does not silently skip OCR. This is a page-processing failure,
not startup validation. A rebuild neither fetches weights nor proves the model
directory is valid. A remote Docker daemon must also have the selected bind
source available. Linux remains required for OCR process isolation, independently
of this portable directory-based mount.

For a prepared local test environment, the developer can run:

```bash
python -m pip install -e '.[dev,ocr]'
python -m pytest tests/test_bina_ocr.py tests/test_pdf_quality.py tests/test_parsing.py -vv
python -m pytest -vv
```

For local (non-Docker) use, set `RAG_PARSING_OCR_PROVIDER=bina` and
`RAG_PARSING_OCR_BINA_MODEL_DIR=/absolute/path/to/provisioned/bina` as well as the
explicit enabled flag. Neither `/tmp/bina-0.4-microscopy` nor any weights are
assumed to exist in the image. No real-model inference or Docker Worker run was
performed during implementation; the tests use synthetic assets and mocked
native runtimes. Recognition accuracy, financial symbols, mixed identifiers,
tables and busy forms need human comparison against page images before relying
on OCR output.

An optional real-model smoke test uses a developer-supplied image-only PDF and
the same resource defaults. It skips unless both opt-in paths are supplied:

```bash
RAG_TEST_BINA_MODEL_DIR=/absolute/path/to/provisioned/bina \
RAG_TEST_BINA_SCAN_PDF=/absolute/path/to/small-scanned.pdf \
python -m pytest tests/test_bina_live.py -m bina -vv
```

Explicit `RAG_PARSING_` overrides for the documented OCR and PDF budgets also
apply to this smoke test. It checks successful OCR selection, not recognition
accuracy. It does not provision dependencies, assets or sample documents.
