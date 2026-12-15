# Persian MIRACL retrieval evaluation pilot

**Completed — reduced-corpus retrieval pilot**

## Observed measurements

The completed [results.json](../results/miracl-lightweight/persistent-all-001/results.json)
contains 100 evaluated queries per mode, 300 query records, and ten returned
passages for every record. The older 5,000-passage Sparse artifact and incomplete
all-mode run are excluded. Values below are macro-averaged scores on a 0–1 scale;
latencies are milliseconds. Scores are rounded to six decimals and latency to three.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.378929 | 0.832750 | 0.975000 | 0.676159 | 0.749376 | 894.323 | 878.768 | 962.094 |
| Sparse | 0.316607 | 0.667786 | 0.893333 | 0.602000 | 0.657334 | 2.339 | 1.439 | 2.400 |
| Hybrid | 0.371107 | 0.845667 | 0.985000 | 0.675873 | 0.740227 | 890.342 | 876.482 | 955.004 |

Hybrid has the highest observed Recall@10 (0.985000); Dense has the highest
MRR@10 (0.676159) and nDCG@10 (0.749376). Sparse has the lowest observed latency.
Hybrid's Recall@10 exceeds Dense by 0.010000 (one percentage point).

**Interpretation:** this run suggests a tradeoff between coverage at ten results
and early ranking quality. The small Dense–Hybrid MRR difference and latency
differences do not establish a reliable advantage. No statistical significance,
confidence intervals, or production-level performance claims are made.

## Methodology and scope

- Frozen dataset: 100 selected Persian MIRACL dev queries, 1,000 original
  passages, seed `20261215`. Queries use TF-IDF cosine farthest-first selection
  with question-form/length strata. The reduction preserves all 186 positive
  judgments and 615 negative judgments, reserving lexical hard candidates and
  article-diverse background passages. See the unchanged dataset manifest for
  selection counts, source checksums and historical parent derivation.
- Dense uses cosine similarity; Sparse uses versioned `fa_bm25_v1` encoding and
  Qdrant IDF. Hybrid uses equal-weight reciprocal rank fusion, summing
  `1 / (60 + rank)` across branches. Each branch retrieves up to 100 candidates;
  scoring uses the final top ten. Returned-score ties use passage ID; ties at
  the candidate boundary can vary.
- All modes share one persistent dual-vector index. Documents retain original
  passage boundaries and use `title + "\n" + text`, without chunking or silent
  truncation. Evaluation generated zero document embeddings.
- Each mode has one excluded warmup query, then 100 queries in sorted ID order.
  Modes execute sequentially: Dense, Sparse, Hybrid. Recall divides by each
  query's known positive count; MRR uses the first positive rank; nDCG uses
  graded gain and logarithmic discount. Scores are averaged across queries.
- Latency measures sequential wall time for query encoding/embedding, search,
  sorting and fusion. Query embedding latency is included for Dense/Hybrid;
  Sparse makes no query embedding requests. Index construction, compatibility
  checks, warmup, scoring and report I/O are excluded. P50 is the median;
  P95 is nearest rank (the 95th sorted observation of 100).

**Limitations:** this is a reduced corpus of 1,000 passages and 100 selected
Persian queries, not a representative production workload or full-corpus
retrieval test. Relevance judgments are incomplete: unjudged pairs receive zero
gain only for scoring and are not asserted nonrelevant. The selected pool retains
known positives, so high recall cannot be extrapolated to the full corpus.
There is one measured pass per mode, with no randomized order or concurrency
study. Host hardware/load is not captured in the artifact; Compose limits Qdrant
and runner to two CPUs and 768 MiB each, with Ollama resources additional.
No production ACL, ingestion, or generation evaluation is included.
This is neither an official MIRACL benchmark nor production validation nor a
statistically conclusive model comparison.

## Reproducibility and compatibility evidence

Verification on 2026-12-15 checked all dataset file hashes against the manifest,
its pinned identity, all 300 saved rankings/metrics against the judgments, and
all score/latency aggregates against the original artifact. Recorded runner,
embedding provider and sparse encoder source hashes match the current files.
The canonical serialized index identity hashes to the recorded identity SHA-256.

| Identity | Recorded value |
| --- | --- |
| Results SHA-256 | `bb6c7170e3c16e0993b25ab732b6904085f0f1e6a4b8c428874baa29848492d6` |
| Dataset manifest SHA-256 | `b52bc0e7a029d9da202fb065d7aba0bb517559522a7f44ec298a48f6dc662b33` |
| Corpus SHA-256 | `2d0761e744d8950d886e477130e893ff89b29e8f66ffd05f3b039610d520bcdf` |
| Index identity SHA-256 | `a3a555f9c4fa7921b59614260f832434da760bafd0b5bc0eb442705a84649279` |
| Index build ID | `575f59af-7f8f-4515-abf2-5f419a26b30b` |
| Ollama model digest | `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d` |

Embedding identity: Ollama `qwen3-embedding:0.6b` (response model identical),
1,024 dimensions, `float32-l2`, fingerprint schema 2, empty document/query
prefixes, 32,000-character conservative limit and 4,096-token model limit.
Recorded software: Python 3.12, Qdrant server 1.12.6, qdrant-client 1.12.1,
Ollama server 0.40.22, NumPy 2.5.5, HTTPX 0.29.0, Pydantic 2.14.4 and
pydantic-settings 2.16.4. Dependency ranges alone do not reproduce these versions.

The matching runner source verifies a complete compatible index before querying:
identity/model/runtime, exact passage coverage, IDs/content hashes/build IDs,
1,024-dimensional finite nonzero dense vectors, cosine schema, and sparse
vectors with IDF. It checks model digest/runtime again before marking the run
`complete`. The recorded collection is `benchmark_miracl_fa_passages_v2`.
This is evidence of compatibility at evaluation time; this documentation task
did not contact the live model or index, so their current state is not certified.

The result is Git-ignored and may be absent on a fresh checkout. Preserve the
original artifact separately with its checksum; this report does not replace it.
The dataset manifest records original Arrow/parent hashes, but those archived
sources were not revalidated here and are unnecessary for frozen-subset scoring.

## Exact reproduction commands

From the repository root, these offline checks do not execute retrieval:

```bash
PYTHONPATH=src .venv/bin/python -B -m benchmarks.miracl_fa.data validate
sha256sum benchmarks/results/miracl-lightweight/persistent-all-001/results.json
sha256sum benchmarks/datasets/miracl_fa_100_1000/manifest.json
```

For a future evaluation only, with the existing isolated environment running,
the recorded model/runtime/source versions, and the existing compatible index,
use the following commands. They were **not executed for this report**. The
output directory must be new; preserve `persistent-all-001` unchanged.
Initial isolated setup is documented in the [runbook](README.md#2-start-the-isolated-environment).

```bash
export MIRACL_UID="$(id -u)"
export MIRACL_GID="$(id -g)"
miracl_compose() {
  docker compose --env-file /dev/null -p miracl-fa-lightweight \
    -f benchmarks/miracl_fa/compose.yaml "$@"
}
miracl_compose run --rm runner -m benchmarks.miracl_fa.index status \
  --model qwen3-embedding:0.6b --dimensions 1024 \
  --document-prefix '' --query-prefix '' \
  --max-input-characters 32000 --max-input-tokens 4096
miracl_compose run --rm runner -m benchmarks.miracl_fa.runner --run \
  --modes dense sparse hybrid --candidates 100 --rrf-constant 60 \
  --model qwen3-embedding:0.6b --dimensions 1024 \
  --document-prefix '' --query-prefix '' \
  --max-input-characters 32000 --max-input-tokens 4096 \
  --output /results/persistent-all-002
```

Keep project `miracl-fa-lightweight`, volume `miracl-fa-lightweight-index-data`
and host results/control directory `benchmarks/results/miracl-lightweight/`.
Use only the benchmark Compose file; it is separate from production Compose and
production data. Compatibility failures require investigation, not automatic
rebuilds. A repeat run need not reproduce identical timing or boundary ties.
