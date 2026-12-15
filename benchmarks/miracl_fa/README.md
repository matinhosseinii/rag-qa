# Persian MIRACL: 100 queries / 1,000 passages

**Reduced-corpus experimental MIRACL scores — not official MIRACL scores.**

**Completed — reduced-corpus retrieval pilot.** See the [final evaluation report](REPORT.md)
for verified measurements, limitations and reproduction commands.

The sole supported benchmark uses 100 Persian queries and 1,000 original passages
in `benchmarks/datasets/miracl_fa_100_1000/`. All 186 positive judgments and 615
retained negative judgments are frozen. Unjudged pairs remain unjudged (zero gain
for scoring only). The manifest retains source hashes, fixed seed `20261215`,
selection methodology and historical derivation. Dataset bytes are unchanged.

Dense, Sparse and Hybrid (RRF) search share one persistent dual-vector index.
Metrics remain Recall@1/5/10, MRR@10 and nDCG@10. The candidate limit is 100 per
branch; RRF constant is 60. Passage IDs break returned-score ties. Each mode has
one warmup query; reported latency excludes validation, scoring and output I/O.
This reduced candidate pool is experimental; see the [dataset manifest](../datasets/miracl_fa_100_1000/manifest.json)
for historical derivation and the [report's methodology and scope](REPORT.md#methodology-and-scope)
before comparing with older scores.

## 1. Validate offline

Run from the repository root, using the existing environment:

```bash
PYTHONPATH=src .venv/bin/python -B -m benchmarks.miracl_fa.data validate
PYTHONPATH=src .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/test_miracl_fa_benchmark.py tests/test_miracl_fa_dataset.py
```

Validation pins the manifest SHA-256 and every dataset file checksum, checks
counts/IDs/judgments and selection integrity, and needs no parent dataset,
Docker, model requests or Arrow sources. `data.py` retains generic Arrow builders
and validators; `subset.py` retains the reusable deterministic reducer and
parent-aware validator as Python utilities with explicit inputs. They are not
alternative runtime datasets or automatic regeneration of the frozen subset.
The removed parent is required only to reproduce the original reduction from
scratch; its hashes remain recorded in the unchanged manifest.

## 2. Start the isolated environment

The following are operator commands; they are not executed by validation.
Use the existing provisioned Ollama model `qwen3-embedding:0.6b` (1024 dimensions).
Do not pull another model or modify its volume. On an 8 GiB CPU host, avoid running
bulk ingestion or another index build concurrently. Qdrant and runner each have
768 MiB memory / 2 CPU limits; Ollama memory is additional.

```bash
export MIRACL_UID="$(id -u)"
export MIRACL_GID="$(id -g)"
export MIRACL_OLLAMA_CONTAINER=REPLACE_WITH_EXISTING_OLLAMA_CONTAINER_NAME
mkdir -p benchmarks/results/miracl-lightweight

# First setup only. If the network exists, inspect rather than recreate it.
docker network create --driver bridge --internal miracl-fa-lightweight-embedding
docker network connect --alias miracl-ollama \
  miracl-fa-lightweight-embedding "$MIRACL_OLLAMA_CONTAINER"

miracl_compose() {
  docker compose --env-file /dev/null -p miracl-fa-lightweight \
    -f benchmarks/miracl_fa/compose.yaml "$@"
}
miracl_index() {
  miracl_compose run --rm runner -m benchmarks.miracl_fa.index "$@"
}
miracl_eval() {
  miracl_compose run --rm runner -m benchmarks.miracl_fa.runner --run "$@"
}
miracl_compose build runner
miracl_compose up -d miracl-qdrant
```

On later sessions restore exports/functions; skip an existing network connection.
Resource names retain their historical `lightweight` spelling to preserve the
existing Compose project, persistent index and shared lifecycle lock. Use this
benchmark Compose file independently of the production Compose file; do not
combine them with multiple `-f` options.

The only index volume is `miracl-fa-lightweight-index-data`; internal index
network is `miracl-fa-lightweight-index`. Results and the shared lifecycle lock
live under `benchmarks/results/miracl-lightweight/`. The dataset is read-only.
No host ports, production database/Qdrant mounts, Docker socket, credentials or
production `.env` are passed to the runner. Inference uses the dedicated internal
embedding network and fixed alias, ignoring production endpoint configuration.

## 3. Build the persistent index

```bash
miracl_compose run --rm --name miracl-fa-lightweight-build-001 runner \
  -m benchmarks.miracl_fa.index build --batch-size 10
```

This initial build refuses any existing or partial index. One passage is embedded
per request; bounded upserts store dense cosine and sparse IDF vectors together.
No chunking or silent truncation occurs. The dataset is fixed; there is no
`--dataset` runtime option. Build/reuse/status/rebuild/evaluation accept matching
model, dimension, prefix and input-limit flags; nondefault settings must be
repeated exactly. Batch size affects writes only, not embedding identity.

## 4. Monitor progress

The attached build displays stdout/stderr directly. In another terminal:

```bash
docker logs --follow --timestamps miracl-fa-lightweight-build-001
```

For detached execution insert `--detach` after `run` in the build command.
`PYTHONUNBUFFERED=1` and explicitly flushed stdout work without a TTY. Every ten
successfully persisted points produce a line such as this illustrative example:

```text
Indexed 10/1000 (1.0%) | embedded=10 | elapsed=25.0s | avg=0.400 passages/s | ETA 2475.0s
```

`embedded` counts validated embedding responses; `Indexed` advances only after
`wait=True` writes return `completed` and the checkpoint is saved. Rates/ETA use
persisted points and elapsed build time. Logs also report connection checks,
dataset validation, embedding start, final verification and completion/failure;
no passage text, vectors, secrets or environment dumps are logged. `--rm` removes
Docker logs when the container exits, so follow while running. Persistent index
state/results remain on their mounts.

## 5. Verify completeness

```bash
miracl_index status
```

100% progress alone is not readiness. Completion requires all 1,000 points,
expected IDs/content hashes/build IDs, actual dense/sparse schema, finite nonzero
dense vectors and matching sparse vectors. A completion marker is committed last.
Identity pins the dataset/corpus checksums, model digest, embedding settings,
encoder/provider source checksums and software versions including Ollama/Qdrant.
The model/runtime are checked again before completing a build or evaluation.
`status` prints stored state before full live compatibility checks and exits
nonzero for absent, partial or incompatible indexes.

## 6. Evaluate Dense, Sparse and Hybrid

```bash
miracl_eval --modes dense sparse hybrid --output /results/all-001
# Optional individual modes, with fresh output directories:
miracl_eval --modes dense --output /results/dense-001
miracl_eval --modes sparse --output /results/sparse-001
miracl_eval --modes hybrid --output /results/hybrid-001
```

Evaluation never rebuilds or re-embeds documents. Output directories must be new;
incomplete query runs retain incomplete reports. Sparse mode makes no query
embedding requests, but still checks the provisioned model's identity. All
reports carry the experimental/non-official label above. Software compatibility
is deliberately strict; an image upgrade can require an explicit rebuild.

## 7. Reuse

```bash
miracl_index reuse
```

Full verification reuses persisted vectors with no embedding requests. Keep the
same result/control mount so concurrent commands share the exclusive lock.

## 8. Controlled recovery and cleanup

Interrupted builds retain `building` or `failed`, never silently resume or become
usable. Preserve the partial index until choosing an explicit rebuild:

```bash
miracl_index status
# Destructive only to this isolated benchmark collection, after your decision:
miracl_index rebuild --confirm-rebuild benchmark_miracl_fa_passages_v2 --batch-size 10
```

Ownership is verified before deletion; foreign collections are refused. Stopping
the environment preserves its index volume, external embedding network and host
results:

```bash
miracl_compose down
```

Do not add `--volumes` for routine shutdown. Keep active benchmark and production
resources and Ollama models intact.
