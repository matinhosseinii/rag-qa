# Fixed-Context Generation Evaluation — pilot/draft

The runner evaluates generation using predetermined, authorized evidence for all 12 cases in [the Generation Evaluation dataset](../datasets/generation_evaluation/README.md), independently of retrieval. It preserves the existing production system prompt, structured output, model options, citation validation, timeout and retry policies through `rag.generation` and `rag.grounded_generation`. It does not run QA retrieval or select different evidence. Oversized fixed contexts fail rather than being trimmed.

The pinned dataset is `generation-evaluation-v2-draft`, SHA-256 `11a69a0cac56e8444a6c856843415618f9fcd077648a536e96129989ee673c5b`. Its PDF text/page provenance is verified as documented, but semantic review is outstanding. Every execution requires explicit `--allow-draft`. Reports remain labeled **pilot/draft** even after an execution completes; neither the runner nor the launcher approves the dataset.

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
