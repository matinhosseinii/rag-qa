# Persian PDF parser benchmark

This standalone benchmark compares Docling's standard PDF pipeline with PyMuPDF on trusted, local digital PDFs. It does not parse documents for the RAG runtime and does not select a primary parser.

## Before running: Docling model artifacts

Docling's standard PDF pipeline requires local layout and table-structure model artifacts even when OCR is disabled. If no artifacts path is supplied, Docling normally downloads models on first use. This benchmark prevents that behavior by:

- requiring `--docling-artifacts` to point to an existing directory;
- setting Hugging Face and Transformers offline flags;
- setting `do_ocr=False`, remote services off, and external plugins off.

Downloading artifacts is a separate, explicit preparation step with network access. After installing the optional benchmark dependencies, prefetch the non-OCR models:

```bash
mkdir -p .cache/docling-models
docling-tools models download layout tableformer tableformerv2 \
  --output-dir .cache/docling-models
```

Docling versions can change their default table model. Keeping both TableFormer artifact variants avoids an implicit download; if the installed version reports a missing differently named artifact, stop and inspect `docling-tools models download --help` rather than enabling network access during the benchmark.

## Install benchmark dependencies

Docling and its ML stack are isolated from runtime dependencies in the
`benchmark` optional group. PyMuPDF is now also the production MVP PDF parser,
so its pinned version is a normal runtime dependency. The compatible versions
observed in the repository's Python 3.12.9 benchmark environment are:

A normal `python -m pip install -e '.[dev]'` installs PyMuPDF but does not
install Docling, PyTorch, torchvision, CUDA, NVIDIA packages, or model artifacts.

- Docling 2.156.0
- PyMuPDF 1.28.2
- PyTorch 2.15.0
- torchvision 0.29.2

They are pinned in `pyproject.toml`. The existing benchmark environment resolved the CUDA build of PyTorch and therefore must not be used as the CPU-only reference. CPU wheels with the same public PyTorch and torchvision versions are available from PyTorch's CPU index.

Create a separate environment. Install the pinned CPU wheels first from the official CPU-only index, then install the benchmark extra. Do not combine the PyTorch CPU index with the general project installation: it is a specialized index, not a PyPI mirror.

```bash
python3.12 -m venv .venv-benchmark
source .venv-benchmark/bin/activate
python -m pip install --upgrade pip

python -m pip install \
  'torch==2.15.0+cpu' \
  'torchvision==0.29.2+cpu' \
  --index-url https://download.pytorch.org/whl/cpu

python -m pip install -e '.[benchmark,dev]'
```

The second command sees the already installed CPU builds as satisfying the pinned public versions and resolves Docling and the project's remaining dependencies from normal PyPI. It does not use `--no-deps`.

Verify that no CUDA runtime was selected:

```bash
python - <<'PY'
import torch
import torchvision
from importlib.metadata import version

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("docling", version("docling"))
print("PyMuPDF", version("PyMuPDF"))
assert torch.version.cuda is None, torch.version.cuda
PY

python -m pip check
```

On macOS, official PyTorch wheels do not use CUDA; install the pinned public versions from PyPI instead. The `+cpu` command above is for supported Linux and Windows platforms.

### Why `pyproject.toml` cannot guarantee CPU wheels

PEP 621 dependency metadata can constrain package versions but cannot declare an alternate package index for one dependency group. Writing `torch==2.15.0` in the benchmark extra does not force the `+cpu` wheel: on Linux, a normal PyPI resolution can select a CUDA-backed distribution and its NVIDIA dependencies. CPU-only selection therefore requires the explicit PyTorch CPU-index installation step above, or an external constraints/index configuration maintained by the operator. This project intentionally does not introduce another dependency manager.

## Obtain representative fixtures from Mock KB

Use only documents the service token is authorized to access. Never read Mock KB PostgreSQL or MinIO directly. Avoid committing downloaded PDFs; `benchmarks/fixtures/*.pdf` is ignored.

```bash
mkdir -p benchmarks/fixtures
export MOCK_KB_BASE_URL='https://mock-kb.example.internal'
export MOCK_KB_SERVICE_TOKEN='<backend-service-token>'

curl --fail --silent --show-error \
  -H "Authorization: Bearer ${MOCK_KB_SERVICE_TOKEN}" \
  "${MOCK_KB_BASE_URL}/api/v1/integration/documents?limit=100" \
  --output /tmp/mock-kb-documents.json

jq -r '.items[] | select(.type == "attachment" and .content_type == "application/pdf") | [.id, .filename] | @tsv' \
  /tmp/mock-kb-documents.json
```

If `next_cursor` is non-null, request the next page with both `cursor` and `limit`; do not assume the enumeration is a snapshot. Download selected attachments through the authenticated content API:

```bash
attachment_id='<attachment-uuid>'
fixture_name='representative-persian.pdf'
curl --fail --silent --show-error \
  -H "Authorization: Bearer ${MOCK_KB_SERVICE_TOKEN}" \
  "${MOCK_KB_BASE_URL}/api/v1/integration/documents/attachment/${attachment_id}/content" \
  --output "benchmarks/fixtures/${fixture_name}"
```

Choose several digital PDFs covering Persian prose, multi-column RTL/LTR order, headings, paragraphs, tables, mixed Persian/English identifiers, ZWNJ, and multiple pages. Do not include scanned/image-only files: OCR is intentionally disabled.

Alternatively, the development-only exporter uses the existing authenticated `MockKBClient`, follows document pagination, filters `application/pdf` attachments, and downloads through the integration content endpoint. It saves files as `<attachment-uuid>.pdf` under `benchmarks/fixtures/`; existing files are skipped by default. Configure the normal `RAG_MOCK_KB_*` environment variables or `.env`, then run from the repository root:

```bash
source .venv/bin/activate
python -m benchmarks.pdf_parsers.export_mock_kb_fixtures
```

To deliberately replace existing fixtures:

```bash
python -m benchmarks.pdf_parsers.export_mock_kb_fixtures --overwrite
```

The exporter never reads Mock KB storage or its database directly. Download limits and HTTP safeguards are inherited from `MockKBClient`, including `RAG_MOCK_KB_MAX_PDF_BYTES`. It reports counts and the destination directory only; it does not print service credentials, original filenames, or PDF content.

## Execute

Run only after artifacts and fixtures exist locally:

```bash
python -m benchmarks.pdf_parsers \
  --docling-artifacts .cache/docling-models \
  --output-dir benchmarks/results \
  benchmarks/fixtures/*.pdf
```

Any parser failure makes the command exit nonzero, while still recording the error and the other parser's result.

## Outputs and interpretation

For each document and parser:

- `extracted.txt` contains the parser's raw exported text;
- `structured.json` contains pages, blocks, tables, provenance, versions, timings, errors, and automatic metrics.

The output root contains `report.json` and `report.md`. Automatic measurements cover character counts, suspicious replacement/presentation characters, ZWNJ counts, mixed-direction lines, detected structural elements, tables, and page-provenance coverage. These are diagnostic signals—not accuracy scores.

Human inspection is required for actual Persian character fidelity, RTL/LTR reading order, heading hierarchy, paragraph boundaries, table reconstruction, mixed-language ordering, semantic ZWNJ placement, and citation page correctness. Record those findings in the Markdown checklist before choosing a parser.

## Diagnose saved results

The follow-up diagnostic compares Docling's saved internal blocks with its
export, writes separate PyMuPDF API variants, and creates a separately labelled
NFKC view. It reuses existing results and fixtures and does not run Docling or
modify raw `extracted.txt` files:

```bash
python -m benchmarks.pdf_parsers.diagnostics \
  --results-dir benchmarks/results \
  --fixtures-dir benchmarks/fixtures \
  --output-dir benchmarks/results/diagnostics
```

The diagnostic requires PyMuPDF from the `benchmark` extra but does not require
Docling model artifacts. Automatic signals cannot establish logical reading
order; inspect the variants against rendered pages. Findings from the five
current fixtures, including the bounded parser recommendation, are documented
in [FINDINGS.md](FINDINGS.md).

## Tests

The benchmark's unit tests do not import Docling or PyMuPDF at module import
time. Tests for the saved-result and Unicode diagnostics are dependency-free;
running the diagnostic command itself requires PyMuPDF:

```bash
python -m pytest tests/test_pdf_parser_benchmark.py -vv
```
