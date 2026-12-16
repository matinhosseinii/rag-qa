# Fixed-Context Generation Evaluation — pilot/draft

The runner evaluates generation using fixed evidence from an explicitly selected dataset, independently of retrieval. `--dataset legacy12` selects the existing [12-case dataset](../datasets/generation_evaluation/README.md) (the backward-compatible default); `--dataset fa15-v4` selects the [15-case Persian V4 pilot](../datasets/generation_evaluation_fa15_draft/README.md). It preserves the existing production system prompt, structured output, model options, citation validation, timeout and retry policies through `rag.generation` and `rag.grounded_generation`. It does not run QA retrieval or select different evidence. Oversized fixed contexts fail rather than being trimmed.

The legacy pinned dataset is `generation-evaluation-v2-draft`, SHA-256 `11a69a0cac56e8444a6c856843415618f9fcd077648a536e96129989ee673c5b`. FA15 is admitted by its existing V4 loader and provenance manifest; its approval metadata is preserved unchanged. Both selections require `--allow-draft` and remain pilot/draft in outputs, regardless of external approval decisions. The legacy dataset’s PDF text/page provenance is verified as documented, but semantic review is outstanding. Every execution requires explicit `--allow-draft`. Reports remain labeled **pilot/draft** even after an execution completes; neither the runner nor the launcher approves the dataset.

## Prerequisites

- An existing local RAG runtime image built from this project's Dockerfile, with its existing dependencies. Either the compatible API or Worker image is suitable; OCR dependencies and Bina assets are unnecessary. No image build or dependency installation is performed by this workflow.
- The existing internal Docker network `rag-qa_rag-internal`, with a running Ollama service reachable as `http://ollama:11434` and the already provisioned model `qwen3:4b-instruct-2507-q4_K_M`. Nothing pulls or downloads models.
- Linux, host Python 3 and Docker access under the non-root operator account that should own artifacts. The launcher uses only Python's standard library. The operator must have read access to the working tree and write access to the benchmark results directory.
- The working-tree source, generation benchmark package and fixed dataset. Their contents are mounted read-only, so current uncommitted code is used without rebuilding an image.

## Preview and run in a temporary container

From `/home/matin/repos/rag-qa`, set the existing compatible image ID. For example, when using the current Compose deployment's Worker image:

```bash
RAG_IMAGE="$(docker compose images -q worker)"

# Command preview only: no Docker calls, file writes or model requests.
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --allow-draft --print-command

# Run the complete 12-case pilot on the existing internal network.
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --allow-draft
```

The `docker compose images` command is a separate read-only image lookup. `--print-command` itself does not inspect Docker, check image/network availability, create output directories or execute the benchmark. Before a real launch, the script inspects the existing image locally and verifies the network is internal and labeled as Compose's `rag-internal`. Missing images/networks fail nonzero before starting a container. The optional `--network` supports the actual Compose project prefix if it differs; do not change the network's internal setting.

The generated command uses `docker run --rm --init --pull=never`, overrides the image entrypoint to run `benchmarks.generation_evaluation.runner`, and runs under the operator's UID/GID. It does not start the API, Worker, ingestion, synchronization, migrations or a permanent Compose service. It publishes no ports.

The container has a read-only root filesystem, dropped capabilities, no added privileges, a 256 MiB temporary `/tmp`, 4 GiB memory with no additional swap, a two-CPU quota and a 128-process limit. `--memory-gib` and `--cpus` provide explicit resource changes; there is no automatic relaxation. These resources apply to the benchmark client, not the separate Ollama service's model memory or CPU allocation. Production generation settings are not altered by the container CPU quota.

## Effective generation settings

The launcher pins Ollama and `qwen3:4b-instruct-2507-q4_K_M` but otherwise uses the current production `Settings` defaults for generation. It does not forward host `RAG_` variables or load production `.env` tuning. Temperature, token/context limits, deadlines, retry settings and model options are consumed by the production generation implementation, not a simplified benchmark call. The report records the effective values, schema/system-prompt hashes and runtime code fingerprints.

If the deployment uses nondefault generation tuning, explicitly reproduce those **non-secret** fields using an optional JSON object with production Settings field names, for example:

```json
{
  "generation_temperature": 0.1,
  "generation_max_output_tokens": 512,
  "ollama_num_ctx": 4096
}
```

Pass the locally prepared file to both preview and execution:

```bash
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --allow-draft --generation-config /absolute/path/generation-settings.json \
  --print-command

python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --allow-draft --generation-config /absolute/path/generation-settings.json
```

Only the allowlisted non-secret controls in `docker_run.CONFIG_KEYS` are accepted. Endpoint/provider/model changes and credentials are rejected. The JSON file is read by the host launcher and only its permitted values are sent as explicit container environment entries; the file itself is not mounted. The production Settings model checks value bounds inside the container. Invalid settings fail the run rather than changing generation behavior. No `.env` or arbitrary Docker arguments are accepted.

## Storage and service isolation

Read-only mounts contain only `src/`, `benchmarks/__init__.py`, `benchmarks/generation_evaluation/` and `benchmarks/datasets/generation_evaluation/`. The sole writable host bind mount is `benchmarks/results/generation_evaluation/`. The launcher mounts no Docker socket, host credentials, `.env`, OCR model directories, PostgreSQL/Qdrant volumes or Ollama weights.

The container works from `/benchmark`, without a `.env`. Required unrelated settings use non-secret placeholders; PostgreSQL, Qdrant and Mock KB addresses point to container loopback port 1. The development-only HTTP permission for that unused Mock KB placeholder does not alter production transport policy. These placeholder settings satisfy the shared Settings schema; they are never used to access services.

The runner imports only database-free generation helpers and data models. The Mock KB package exports its client lazily; importing models does not import the service client. The runner does not import database engines, retrieval, Qdrant clients or Mock KB service clients, nor call their APIs. The existing import-isolation test remains unchanged. The host launcher reuses only the OCR launcher's standard-library network-inspection function; no OCR configuration, assets or recognition path is involved.

Network membership alone is not a firewall between containers. Other services are technically reachable on this shared network; isolation depends on the fixed generation-only code path, pinned dataset, lack of production credentials, invalid unrelated endpoints and restricted mounts. Review code changes before running. Mock KB source is not mounted or modified by the benchmark.

## Artifacts, exit status and review

Each execution creates a new host directory:

```
benchmarks/results/generation_evaluation/run-*/
  report.json
  summary.md
  worksheet.json
  cases/<case-id>.json
```

Outputs include dataset version/hash and review state, generation configuration, decoded structured attempts, final answer/status/citations, case-local input/used evidence IDs, errors and durations. Provider exception messages, headers and raw response bodies are excluded. Evaluator metadata is never included in model input. Fixed negative-label disclosure checks can suppress prohibited fixture output; they do not replace semantic or security review.

Per-case outputs and aggregate reports are persisted as cases finish. A case failure does not stop other cases. Final report status and printed status are computed from the same completion rule:

- Exit **0** requires all 12 distinct cases in dataset order, every execution outcome `ok`, and no run-level error.
- Exit **1** represents an incomplete or failed runner execution, including invalid dataset/draft admission, missing cases or failed generation.
- Argument errors use argparse's exit **2**. The Docker launcher propagates nonzero Docker/container statuses, including Docker launch failures such as **125**. Signals produce nonzero statuses.

`insufficient_evidence`, `partial` and `conflicting_evidence` are valid response statuses and are not execution failures merely because they are not `answered`. Status mismatches are recorded for review; they do not become subjective correctness scores. Execution `complete` does not mean answers are correct, grounded or approved. FA-007's empty context follows the production system-abstention path without a model call.

The worksheet uses `pending`, `pass`, `fail` and `not_applicable` for answer correctness, claim support, citation correctness, required fact coverage, abstention correctness and conflict handling. All subjective fields start pending. Review against the authorized fixed evidence; matching expected status or syntactically valid citations is not proof of factual correctness. No statistical significance is claimed for this small pilot.

The temporary container is removed on normal exit; all host artifacts remain. No existing run directories or production collections are deleted. Abrupt termination, OOM kills or storage permission/disk failures may prevent final artifacts from being written; retain partial outputs and the nonzero exit status. A disconnected Docker client can leave a running one-shot container; inspect it before retrying without removing production services or volumes.

## Manual tests and host execution

In the existing developer test environment (the runtime image need not include pytest):

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_generation_evaluation_execution.py \
  tests/test_generation_evaluation_docker.py \
  tests/test_generation_evaluation_runner.py \
  tests/test_mock_kb_imports.py
```

All Docker/unit-provider calls are mocked in these tests. No tests or Docker operations were performed while implementing this workflow.

Host execution is also available if the configured Ollama endpoint is reachable and the existing shared Settings prerequisites are supplied:

```bash
PYTHONPATH=src .venv/bin/python -m benchmarks.generation_evaluation.runner --allow-draft
```

Host execution can read the repository `.env`; the temporary-container workflow deliberately does not. Do not expose internal services just to enable host execution.

Troubleshooting:

- **Image/network unavailable:** select an already built compatible image and the network used by the running deployment. The launcher never builds, pulls or creates networks.
- **Model unavailable or connection failure:** confirm the already provisioned Ollama service/model is on the selected network. Use retained per-case errors; do not count a partial run as successful.
- **Missing draft acknowledgment:** add `--allow-draft` intentionally. This does not approve the dataset.
- **Context-budget/token failures:** compare recorded generation settings with the intended production profile. Do not trim the fixed evidence or silently raise limits to improve results.
- **Permission denied:** ensure the operator's UID/GID can read inputs and write the results directory. Existing files are not chowned and execution as root is refused. Rootless Docker mappings may require host-specific permissions.
- **Invalid dataset:** preserve the fixed cases/checksum and resolve the source issue; the runner does not repair or rewrite the dataset.

For reproduction, preserve the full run directory, exact image ID, command and optional generation settings, repository working-tree revision, dataset hash and provisioned model identity. A model name alone does not attest immutable weights or eliminate nondeterminism.

## Selecting and reproducing FA15 V4

The following commands are instructions for a separately authorized run, **not offline validation commands**. Set `RAG_IMAGE` to an existing compatible runtime image ID; no build, pull, model download or migration is performed. From `/home/matin/repos/rag-qa`:

```bash
# Preview FA15 command only: no Docker calls or model requests.
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --dataset fa15-v4 --allow-draft --print-command

# Execute the 15-case controlled pilot against the existing isolated Ollama service.
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --dataset fa15-v4 --allow-draft

# Execute the preserved 12-case dataset instead.
python3 -m benchmarks.generation_evaluation.docker_run \
  --image "$RAG_IMAGE" --dataset legacy12 --allow-draft
```

FA15 mounts its own dataset and the local MIRACL corpus read-only for source admission. Neither selector imports Retrieval, connects to databases, validates live ACLs or alters indexes. Unknown selectors are rejected. Missing `--allow-draft` prevents provider creation. Existing result directories are never reused: each invocation gets a fresh `run-*` directory.

For an already configured, isolated local environment with the existing runtime dependencies and Generation settings, the equivalent runner commands are:

```bash
PYTHONPATH=src:. .venv/bin/python -m benchmarks.generation_evaluation.runner --dataset fa15-v4 --allow-draft
PYTHONPATH=src:. .venv/bin/python -m benchmarks.generation_evaluation.runner --dataset legacy12 --allow-draft
```

The local runner consumes the existing `Settings` environment/default behavior; it does not install the launcher's isolated endpoint/configuration automatically. Prefer the launcher when reproducing its non-secret settings profile. `--generation-config` remains available on the launcher for explicit allowlisted settings; neither selector changes defaults or System Prompt.

### Artifact contract

- `dataset.json`: canonical, exact admitted dataset snapshot (including evaluator labels), **never model input**.
- `report.json`: selector, dataset version/review state, dataset/sidecar/manifest checksums, FA15 source manifest, loader checksum, expected case inventory, runtime settings, prompt/schema/runtime code fingerprints and unchanged status-agreement metrics. No official benchmark score or automatic semantic correctness is assigned.
- `cases/*.json`: per-case input hash, outcome, response, validation failures and every attempt's decoded structured output when available. Successful HTTP provider responses also retain bounded raw response bytes in `attempts[].raw_response.body_base64`, with `captured_sha256`, `capture_limit_bytes`, `stream_complete` and `truncated`. Decode with `base64.b64decode(...)`; malformed JSON is retained too. The cap is the existing `generation_max_response_bytes`, not a relaxed production limit. No request headers or non-model HTTP error bodies are stored. Fixture disclosure suppression applies to raw and decoded outputs.
- `worksheet.json`: pending human rubric plus the selected dataset's references, facts, missing information and forbidden-claim expectations. These evaluator fields never enter provider messages.
- `summary.md`: pilot/draft results and limitations. Completion means all cases executed successfully, not that answers were correct or human-approved.

Raw capture tees the existing provider response stream without consuming ahead; production generation, timeout, retry, schema/citation validation and context limits remain unchanged. Interrupted or oversized responses may have partial raw captures. Arbitrary provider exception messages are not saved. Artifacts can contain model-generated content and should be reviewed as untrusted data.

### Focused offline regression checks

```bash
PYTHONPATH=. .venv/bin/pytest -q \
  tests/test_generation_evaluation_selection.py \
  tests/test_generation_evaluation_runner.py \
  tests/test_generation_evaluation_execution.py \
  tests/test_generation_evaluation_docker.py \
  tests/test_fa15_dataset.py
```

These tests use mock providers/transports and temporary artifact directories. Launcher tests construct commands and mock Docker; they do not execute Docker, inference or benchmarks. The older dataset's separate Confluence source-drift checks are outside these runner regression tests and are not silently repaired by selection.
