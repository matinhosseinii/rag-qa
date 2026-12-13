# OCR retrieval pilot comparison

Compares supplied corrected reference text (Ground Truth) with fresh Bina OCR generated through the production PDF parser for the same 20 documents and 50 approved questions. Every run generates OCR, embeddings, indexes and retrieval results from scratch; no saved recognition or retrieval results are reused. This benchmark imports existing embedding, lexical encoding, normalization, chunking, candidate ranking/RRF and retrieval scoring utilities. It does not call application ingestion, synchronization, permission APIs or PostgreSQL.

## Frozen inputs

`benchmarks/datasets/ocr_retrieval_pilot_20/` contains:

- `manifest.json` and its informational CSV copy: document IDs, categories and image paths.
- `images/`: original pilot images.
- `ocr_eval_20.jsonl`: reference transcription in `text`.
- Historical recognition files remain in the dataset for archival purposes and are never read by this benchmark. `ocr_eval_20.jsonl` supplies only the authoritative reference `text`, not historical OCR predictions or scores.
- `golden_queries.json`: frozen version `pilot-approved-frozen-2`, 50 approved document-level queries, source IDs, relevance labels, query types and historical review notes.

The three previous numeric holds (`ocrret_010`–`ocrret_012`) are developer-approved. Prior judgment statuses and notes remain as historical metadata. Other judgments retain their documented reference-transcript review scope. No broader independent verification is asserted. Change future labels only as a separately versioned dataset, never based on retrieval results.

The loader structurally checks all document references, duplicate/missing records, nonempty reference texts and all 50 approvals before indexing. It computes a deterministic SHA-256 over sorted relative paths and exact bytes of the three source JSON/JSONL inputs (`manifest.json`, `ocr_eval_20.jsonl`, `golden_queries.json`) plus manifest-listed images, with NUL-delimited path and byte-length framing. README and CSV edits do not change the hash. Every report records this hash and the unchanged dataset version. Hash scope `source-images-reference-golden-v2` explicitly excludes historical recognition bytes, so hashes from the previous saved-OCR workflow are not directly comparable. The deterministic algorithm and byte framing are preserved. No hash computation or dataset validation was executed during implementation.

## Manual execution

Use the existing provisioned Python environment with OCR dependencies, local Bina assets and embedding service; these commands do not install dependencies or download models:

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_ocr_retrieval_benchmark.py
RAG_PARSING_OCR_BINA_MODEL_DIR=/absolute/path/to/provisioned/bina PYTHONPATH=src .venv/bin/python -m benchmarks.ocr_retrieval.runner --allow-create-collections
```

The flag explicitly permits creation of two fresh local benchmark collections. Without it the command stops before reading settings or creating output. There is no delete operation. All local indexes, partial results and completed artifacts are retained in a new directory under `benchmarks/results/ocr_retrieval/run-*/`. Preexisting collections are refused before creation or writes. No remote Qdrant endpoint is used, including any configured production endpoint. Never repoint this benchmark at production storage.

Settings use the existing `RAG_` environment variables and `.env` handling. Required Settings fields are `RAG_POSTGRES_HOST`, `RAG_POSTGRES_DATABASE`, `RAG_POSTGRES_USER`, and `RAG_POSTGRES_PASSWORD`; supply dummy values in an isolated environment if desired. These are required by the shared settings model but no database connection is made. Embedding controls include:

- `RAG_EMBEDDING_PROVIDER` (`ollama` by default or `openrouter`).
- `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_RESPONSE_MODEL`, `RAG_EMBEDDING_DIMENSIONS`, document/query prefixes, input limits and timeouts.
- `RAG_OLLAMA_BASE_URL` for an already provisioned Ollama model; or `RAG_OPENROUTER_BASE_URL` and `RAG_OPENROUTER_API_KEY` for external embeddings. Shared Settings also requires an API key when its generation provider is OpenRouter, although generation is never called.
- `RAG_PARSING_CHUNK_MAX_TOKENS`, `RAG_PARSING_CHUNK_OVERLAP_TOKENS`, `RAG_PARSING_CHUNK_MAX_CHUNKS`.
- `RAG_SEARCH_DENSE_CANDIDATES`, `RAG_SEARCH_SPARSE_CANDIDATES` (both at least five), `RAG_SEARCH_RRF_CONSTANT`.

Only fixed, non-sensitive pilot inputs can be loaded by the CLI. Provider requests contain only their text and questions. Settings secrets and endpoints are excluded from reports. The provider does not download models. Ensure the desired model already exists before running.

## Fresh production OCR path

The runner creates a benchmark-local copy of the current parsing settings, enabling OCR and selecting Bina. Production settings and the default disabled state are unchanged. Set `RAG_PARSING_OCR_BINA_MODEL_DIR` to the existing absolute directory containing the provisioned Bina code, vocabulary and ONNX weights. Missing assets fail explicitly inside the production adapter; there is no model download or alternate engine.

Images are embedded in single-page scanned PDFs without a text layer. JPEG/PNG source streams are embedded directly; GIF/WebP are decoded and losslessly stored as PNG without resizing, sharpening, rotation, thresholding or other recognition preprocessing. Pixel dimensions are retained. Page geometry maps source pixels to 300 DPI, avoiding artificial upsampling at the production renderer's initial 300 DPI setting. The production pixel cap can still reduce resolution, just as it does during normal ingestion. Multi-frame images are rejected rather than silently selecting a frame.

Each PDF is passed to `PyMuPDFParser.parse` with `BinaOCRProvider`. Production code controls eligibility, normalized quality assessment, page limits, rendering, OCR/PDF subprocess deadlines, memory limits, cleanup and extraction-source selection. The benchmark does not call Bina recognition directly or alter its preprocessing. It additionally requires a successful OCR-selected single page and nonempty usable output; it does not substitute native or historical text. The actual parser output goes to the OCR condition's chunker.

All production parsing limits are inherited, including `RAG_PARSING_OCR_TIMEOUT_SECONDS`, `RAG_PARSING_OCR_MEMORY_LIMIT_BYTES`, `RAG_PARSING_OCR_MAX_PIXELS`, `RAG_PARSING_OCR_MAX_PAGES`, `RAG_PARSING_OCR_CPU_THREADS`, `RAG_PARSING_PDF_TIMEOUT_SECONDS`, `RAG_PARSING_PDF_MEMORY_LIMIT_BYTES`, PDF byte/page limits, extracted-character limits and serialized-result limits. Set appropriate values explicitly for the provisioned model if the existing defaults are insufficient; the benchmark does not relax them automatically. Image-to-PDF container conversion occurs before the bounded production parser and is included in reported elapsed time; it has no separate subprocess deadline.

## Controls and artifacts

Both conditions use one embedding identity, one chunker configuration, `normalize_extracted_text`, `fa_bm25_v1` sparse encoding with Qdrant IDF, cosine dense retrieval, identical branch candidate limits, identical queries and RRF. Query embeddings are computed once and shared. Ground Truth is represented as one normalized single-page PDF text block. Fresh OCR uses the parser's normalized blocks directly, retaining OCR extraction provenance. Both pass through the same existing chunker with identical limits; no Markdown parsing is performed. The two conditions have independent IDF corpora. Differences in chunk count caused by OCR are part of the experiment.

`fresh_ocr.json` records all 20 document IDs, raw OCR text, selected extraction source, elapsed processing seconds (conversion, parsing and artifact serialization), full parsing/OCR configuration, success/failure status and safe error codes. It is updated after each document. `fresh_ocr/<document_id>.pdf` retains each generated scanned PDF; `<document_id>.parsed.json` retains successful parser output including raw/normalized text, page selection, quality issues and provenance. All images are attempted; any failure or unusable/non-OCR selection aborts before embeddings or collection creation, with a nonzero status and preserved artifacts. There is no fallback or reuse on subsequent runs.

`report.json` records the embedding identity/fingerprint, chunk limits, retrieval controls, dataset hash/version, collections, all per-query candidate chunk IDs and document rankings, Recall@5, MRR@5, Precision@5, macro averages, OCR-minus-reference differences, rank-change counts and groups by source document, source category and query type. `summary.md` contains configuration, metrics, groups, deltas and a per-query table. Failures return a nonzero status and retain partial artifacts; interpret aggregate metrics only for complete runs. Partial reports are descriptive of their completed rows and may have unequal coverage.

Ranking uses existing chunk candidate ordering and RRF. Scoring collapses duplicate documents by their first chunk occurrence and takes five distinct documents. This differs from scoring five chunks. First relevant rank is within those five documents; a miss is treated as rank six for paired improvement/worsening counts. Both conditions missing counts as preserved. Precision divides known relevant document hits by five even if fewer documents are returned. Recall is against the supplied labels, which are not exhaustive. Unlabeled documents and chunks are unjudged, not definitively irrelevant; no chunk-level metric is asserted. Category grouping uses the query's source document category.

The local Qdrant backend avoids production services, but performance and backend details may differ from deployed Qdrant. This 20-document pilot supports descriptive comparisons, not statistical significance or production quality claims. For reproduction, retain the entire run directory, exact repository revision and dependency environment, matching dataset hash and hash scope, provisioned Bina code/weights, model weights/provider version and reported configuration. Remote provider revisions may prevent bit-for-bit reproducibility even with an identical model name.

## Document-level candidate-pool policy

The benchmark uses `exhaustive_pilot_shared_limit_v1`. After fresh OCR and chunking, it counts all chunks in each condition. Every Dense and Sparse branch in both conditions uses the same request limit:

```
max(Ground Truth chunk count, Bina OCR chunk count,
    configured dense candidates, configured sparse candidates)
```

This limit covers the entire small pilot corpus, so a long document cannot hide the fifth unique document behind the former fixed chunk cutoff. It is computed once, independently of queries, relevance labels and retrieval outcomes. There is no query-specific expansion, score threshold adjustment, document padding or early stop at five documents. Sparse retrieval returns only candidates produced by the existing sparse search; it does not borrow Dense results. Empty sparse queries remain empty.

The benchmark continues to call production `_rank_branch` and `rank`, retaining their scores, point deduplication, deterministic tie ordering and RRF behavior. Hybrid uses the union of the exhaustive Dense/Sparse branches with the same RRF constant. The document ranking takes the first occurrence of each document in that unchanged chunk ranking, then cuts off at five. No document is inserted or promoted based on labels. Recall@5, MRR@5 and Precision@5 retain their existing definitions, including a fixed denominator of five for precision on short lists.

The configured `dense_candidates` and `sparse_candidates` remain recorded for provenance; `configuration.candidate_pool_policy` records the actual shared limit, effective branch limits and indexed chunk counts. These benchmark branch limits can exceed the configured production limits; this evaluates retrieval with exhaustive pilot candidates rather than reproducing production candidate truncation. Production code and settings are unchanged. Using a larger branch union can change Hybrid ordering relative to previous capped benchmark runs; the ranking formula itself is unchanged. Compare conditions within the same policy.

Each per-query/mode row records:

- `retrieved_chunks`: distinct ranked chunk candidates after production point deduplication and, for Hybrid, branch union.
- `unique_retrieved_documents`: distinct documents in the full ranked chunk pool.
- `unique_top_5_documents`: documents actually present in the final list (at most five).
- `candidate_pool_size`: requested chunk limit **per branch**, not the combined Hybrid size.
- `pool_exhausted`: every branch used for that mode returned fewer raw points than requested or covered all indexed chunk points. An empty/tokenless sparse branch is exhausted. This describes backend candidate availability, not relevance coverage.
- `branches`: branch request limits, raw returned chunk counts, distinct returned chunk counts and exhaustion flags.
- `fewer_than_five_unique_results`: explicit short-list flag.

`summary.queries_with_fewer_than_five_unique_results` lists affected condition/mode/query combinations, counts, pool sizes and exhaustion flags. Markdown includes this summary and a per-query diagnostics table. Exhausting a sparse pool may still yield fewer than five documents because few documents share query terms; no missing documents are fabricated. Candidate exhaustion does not establish exhaustive relevance judgments. Larger corpora would require a separately designed bounded policy; exhaustive retrieval here is intended only for the 20-document pilot. Local Qdrant behavior remains a limitation.

## Temporary Docker execution on the internal network

Use this workflow when Ollama is reachable as `http://ollama:11434` only from the existing Docker network. It adds no Compose service, builds no image and does not change `compose.yaml`, its `internal: true` network, production defaults or benchmark methodology.

Prerequisites:

- A running existing RAG deployment with the Worker and Ollama on its Compose `rag-internal` network. The embedding model `qwen3-embedding:0.6b` must already be provisioned in Ollama.
- An existing **OCR-enabled Worker image**, previously built with the project's `INSTALL_OCR=true` option. The standard non-OCR image does not include all runtime dependencies. The launcher never builds, installs or pulls anything.
- A Linux host with Python 3, Docker access and a non-root operator account. The host launcher uses only Python's standard library; it does not need the RAG dependencies installed on the host.
- An existing absolute Bina directory containing `microscopy.py`, `bina_rtl.py`, `vocab.json`, `reader.onnx`, `det_main.onnx`, and `det_print.onnx`. Assets must be real files, not empty files or Git LFS pointers. The production adapter performs the authoritative asset/vocabulary checks during OCR. The operator UID must be able to read these files and working-tree inputs and write the results directory.

From the repository root, identify the existing image and network **manually**:

```bash
# Read-only inspection; no build, pull or service startup.
docker compose images worker
docker network ls --filter label=com.docker.compose.network=rag-internal
# Show the Worker's actual networks to disambiguate multiple projects.
docker inspect "$(docker compose ps -q worker)" --format '{{json .NetworkSettings.Networks}}'
```

Set the existing image ID and the network belonging to that deployment. Substitute your actual network name and model path below (Compose may use a project prefix other than `rag-qa`):

```bash
WORKER_IMAGE="$(docker compose images -q worker)"
BENCHMARK_NETWORK=rag-qa_rag-internal
BINA_MODEL_DIR=/absolute/path/to/provisioned/bina

# Inspect the exact one-shot command; no Docker calls, output writes or OCR.
python3 -m benchmarks.ocr_retrieval.docker_run \
  --image "$WORKER_IMAGE" --network "$BENCHMARK_NETWORK" \
  --model-dir "$BINA_MODEL_DIR" --allow-create-collections --print-command

# Run the fresh OCR + retrieval benchmark in a temporary container.
python3 -m benchmarks.ocr_retrieval.docker_run \
  --image "$WORKER_IMAGE" --network "$BENCHMARK_NETWORK" \
  --model-dir "$BINA_MODEL_DIR" --allow-create-collections
```

`--allow-create-collections` is required explicitly. Before launching, the script checks the local model files and confirms the named network is an existing internal Compose `rag-internal` network. No network is created or changed. The container uses `--pull=never`, `--rm`, `--init`, a read-only root filesystem, no added capabilities and the operator's numeric UID/GID. It overrides the Worker entrypoint to run `python -m benchmarks.ocr_retrieval.runner`; it never starts `rag-worker`, migrations, ingestion or the API.

The working-tree `src/` and `benchmarks/` are mounted read-only, with an explicit read-only pilot dataset mount and a read-only `/opt/models/bina` mount. The only writable host bind mount is `benchmarks/results/ocr_retrieval/`; `/tmp` is an ephemeral 512 MiB tmpfs. The repository root, production `.env`, Docker socket, PostgreSQL volumes, production Qdrant volumes and Ollama model volumes are not mounted. The container runs from `/benchmark`, which has no `.env`. Host `RAG_` variables and production credentials are not forwarded. This workflow uses the shared Settings defaults for retrieval/chunking, pins the Ollama provider/model/dimensions, and supplies dummy values for unused PostgreSQL, Mock KB and identity fields required by Settings. It does not clone production `.env` tuning; the resulting effective benchmark configuration is recorded in `report.json`.

Both unused remote database addresses point to container loopback port 1. The benchmark still constructs Qdrant **only** with `QdrantClient(path=...)` inside each unique output run directory. Importing production ranking utilities constructs a lazy SQLAlchemy engine but does not open a database connection; the benchmark never calls it. The shared internal network technically contains production services, so this is storage/configuration isolation rather than a network firewall between peers. The benchmark's code path contacts only Ollama and uses no production database credentials or clients for indexing. No host port exposure is needed for Ollama or Qdrant.

The explicit initial resource profile is:

| Control | Value |
|---|---|
| Container memory / memory+swap ceiling | 6 GiB / 6 GiB (no added swap) |
| Container CPU quota | 2 CPUs |
| OCR CPU threads and numerical library threads | 1 |
| Ollama requested CPU threads | 2 (Ollama runs in its own existing service) |
| OCR subprocess address-space limit | 2 GiB (`2147483648`) |
| OCR page timeout | 60 seconds |
| PDF parser timeout | 90 seconds |
| Container process limit | 256 |

Container memory includes Python, conversion, parser/OCR processes and tmpfs; it is deliberately larger than the OCR address-space limit. Ollama's own memory is accounted to its existing service, not this temporary container. Production subprocess memory/deadline enforcement and pixel limits remain unchanged. The launcher accepts explicit `--memory-gib` (at least 4), `--cpus` and `--ocr-threads` overrides; it never automatically increases limits on failure. Changing those controls should be documented with the run. OCR timeout and address-space settings remain fixed at the measured values above.

Results, local Qdrant files, fresh OCR text, PDFs, provenance and incomplete reports persist on the host under `benchmarks/results/ocr_retrieval/run-*/` after the container exits. The launcher propagates Docker/the benchmark's nonzero exit status; incomplete runs are not success. Docker removes the temporary container on exit, but the launcher never deletes artifacts, collections or existing volumes. Abrupt termination or an OOM kill can prevent the final report from being written; inspect retained partial OCR artifacts and the exit status. In case of a lost Docker client connection, check `docker ps` for an orphaned one-shot container before retrying; do not remove production services or volumes.

Troubleshooting:

- Missing model files or LFS pointers: provision the assets separately and supply the correct absolute directory. No fallback or download is attempted.
- Missing `PIL`, ONNX Runtime, OpenCV or other OCR imports: select an already OCR-enabled Worker image. This launcher does not repair the image or install packages.
- Wrong network or Ollama transport failure: verify the selected network belongs to the same deployment as the reachable Worker and running Ollama. Keep `rag-internal` internal; do not expose additional host ports.
- Ollama model unavailable: verify the model exists in the already provisioned service. Do not interpret a partial report as a retrieval comparison.
- Permission denied: ensure your UID/GID has access to the model and repository and owns or can write the result directory. The launcher does not chown existing files or run as root. Rootless Docker/user-namespace setups may require host-specific ownership mapping.
- OCR timeout, parser memory failure or exit 137: inspect `fresh_ocr.json`, parser error codes, resource settings and host capacity. Do not silently relax limits; retain the failed run and choose any resource changes explicitly.

Manual tests in the existing developer test environment (not the Worker runtime, which does not include pytest):

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_ocr_retrieval_docker.py tests/test_ocr_retrieval_benchmark.py
```

Launcher tests mock Docker; they cover endpoint/model settings, unused service settings, mounts, missing assets, invalid resources/network, failure propagation and output persistence. Neither these tests nor a real Docker run was executed while implementing this workflow. For reproduction, retain the exact Worker image ID, launcher command/resources, code revision and the existing benchmark artifacts/configuration.

## Spawn-safe benchmark imports

The runner defers imports of `rag.retrieval` until candidate retrieval, ranking or identity creation is actually needed, after fresh OCR finishes. Production retrieval imports reach `rag.db`, which reads application settings and constructs a lazy PostgreSQL engine at import time. That work must not happen when multiprocessing re-imports the runner: the PDF worker deliberately clears its environment before spawning its own OCR worker. Scoring imports are also deferred to metric calculation.

The parser's environment clearing, serialized `ParsingSettings`, memory/time limits, fresh OCR, process cleanup and production retrieval functions are unchanged. No secrets or application environment variables are restored in parser children. The parent still requires its normal benchmark settings for retrieval. Production retrieval imports remain database-dependent when explicitly invoked; this fix isolates their import timing in the benchmark rather than redesigning the production database lifecycle.

Manual regression checks in the existing test environment:

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_ocr_retrieval_spawn.py tests/test_ocr_retrieval_benchmark.py \
  tests/test_ocr_retrieval_docker.py tests/test_pdf_quality.py tests/test_bina_ocr.py
```

The new probes use clean Python interpreters without application environment variables or a `.env`, forbid application-settings and database imports, and exercise actual PDF/OCR nested spawn with a deterministic test OCR provider. They check cleared child environment, resource-bounded rendering, extraction provenance and process cleanup, without model downloads or external services. The test provider replaces recognition only; a real locally provisioned Bina run remains a manual integration check using the Docker command above. Tests and the benchmark were not executed during this fix.
