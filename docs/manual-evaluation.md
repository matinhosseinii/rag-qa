# Manual RAG evaluation and configuration experiments

This guide describes operator-run experiments. The implementation was verified
with automated tests; no manual evaluation, configuration tuning, inference
sweep, deployment change, or reindexing was performed for this work.

The existing runner, gold dataset, permission preflight, human worksheet, and
security tier remain the foundation. See [evaluation](evaluation.md) for the
rubric and existing security workflow. No duplicate runner or dataset was added.

## Plan one experiment offline

From the repository root:

```bash
.venv/bin/python -m benchmarks.secure_rag_eval \
  --mode qa --qa-retrieval-mode hybrid --top-k 5 \
  --case-ids FA-001,FA-003,FA-008,EN-04,MX-03 --dry-run
```

This command needs no service credentials or running services. It writes no
artifacts and makes no API calls. The output counts logical evaluation requests,
query embeddings and possible generations. It excludes permission preflight,
authorized source reads and server retries, and does not predict CPU duration.
`--dry-run` also works for retrieval; sparse retrieval needs no query embeddings.
Live QA still requires the existing explicit `--synthetic-only` attestation.

## Capture configuration without applying changes

Create a protected artifact directory, then capture the running API's allowlisted
settings. This reads configuration; it does not run inference or apply tuning:

```bash
umask 077
mkdir -p benchmarks/results/manual
# Run the snapshot script using the API container's installed runtime/settings.
# No copy, image rebuild or container filesystem write is required.
docker compose exec -T api python - snapshot \
  < benchmarks/rag_experiments.py \
  > benchmarks/results/manual/baseline-configuration.json
```

Alternatively, for a host-run API, run the following in the same environment
as that API process:

```bash
.venv/bin/python -m benchmarks.rag_experiments snapshot \
  > benchmarks/results/manual/baseline-configuration.json
```

The allowlist includes model/provider IDs, embedding dimensions and effective
context, retrieval limits/RRF, generation limits/temperature/retries, CPU context,
threads/retention, deadlines, and chunking limits. It also captures embedding
identity, a system-prompt hash, timestamp, and Git revision/dirty state when
available. It excludes credentials, service URLs, prompts, raw instructions,
documents and conversation contents. Prefix policies are represented by the
embedding fingerprint, not plaintext. Git metadata may be unavailable in a
runtime container and is then null.

Snapshots describe the process that generated them. `--configuration` labels a
run with an operator-supplied snapshot; the evaluator cannot attest that a file
matches the live server, model artifacts, index, or corpus checkpoint. The
existing `configuration` report section still describes the runner's settings;
`declared_server_configuration` is recorded separately with
`server_configuration_verified:false`. Do not change a host environment variable
and assume it changed an already-running API.

## Run a small baseline yourself

Use a reviewed, stable synthetic deployment and the settings/credentials matching
that deployment. The following commands assume Mock KB on localhost port 8000 and
RAG on localhost port 8001:

```bash
# Five cases in each retrieval mode: 15 searches, up to 10 query embeddings.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval \
  --mode retrieval --retrieval-modes dense sparse hybrid --top-k 5 \
  --case-ids FA-001,FA-003,FA-008,EN-04,MX-03 \
  --configuration benchmarks/results/manual/baseline-configuration.json \
  --run-label baseline-retrieval --stop-on-dependency-failure --pace 3

# Five QA requests, each with fresh hybrid retrieval; generation is opt-in.
RAG_MOCK_KB_BASE_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m benchmarks.secure_rag_eval \
  --mode qa --synthetic-only --qa-retrieval-mode hybrid --top-k 5 \
  --case-ids FA-001,FA-003,FA-008,EN-04,MX-03 \
  --configuration benchmarks/results/manual/baseline-configuration.json \
  --run-label baseline-qa --stop-on-dependency-failure --pace 3
```

The runner prints the private `benchmarks/results/secure-rag-RUN` artifact path.
Use that path in the commands below. A zero process exit is not a quality pass;
inspect dependency failures, run errors and not-run counts. Five cases are an
exploratory sample, not a statistically representative evaluation.

## Review QA before interpreting quality

Open the generated `worksheet.json` locally. Use the existing five fields:
claim support, citation correctness, required-fact coverage, abstention correctness,
and conflict correctness. Enter `pass`, `fail`, `not_applicable`, or leave `pending`.
Check that every factual statement follows from the cited source. In particular,
review FA-001's day-one/day-two distinction and status selection independently.
A valid citation or expected status does not establish factual correctness.

Compile your worksheet offline:

```bash
.venv/bin/python -m benchmarks.secure_rag_eval \
  --report benchmarks/results/secure-rag-BASELINE/report.json \
  --review benchmarks/results/secure-rag-BASELINE/worksheet.json
```

Compilation rejects duplicate, unknown or failed case IDs, mismatched run IDs or
available dataset checksums, unknown rubric fields and invalid review values.
Missing cases and pending judgments stay unreviewed. Applicable denominators are
preserved, with quality inconclusive below ten completed human reviews. The
compiled report retains configuration/cohort identity and sanitized case-level
judgments for comparison; it does not copy reviewer notes, answers, or excerpts.
Legacy worksheets lacking checksum metadata remain usable when their run and
version match. The current gold checksum is checked when present in the report.

## Change one configuration deliberately, then repeat

The tools do not pick a setting, change `.env`, apply configuration, restart
services, reindex, or launch a sweep. Choose any candidate configuration manually
and apply it separately using the existing operations guide before recapturing
its configuration and running the same cases.

| What you vary | How it reaches the API | Index implications |
| --- | --- | --- |
| `--top-k` (1–20), `--qa-retrieval-mode` | Explicit request fields | Existing index; API still enforces its own limits |
| Candidate counts, RRF, temperature, output limit, generation context, deadlines | Operator-applied API settings | Usually no embedding reindex; validate bounds and memory separately |
| Embedding model/dimensions/prefix/effective input policy | Operator-applied settings | New compatible embedding identity and explicit reindex required |
| Chunking policy | Operator-applied ingestion settings | Matching reprocessing required; not performed by evaluation |

Embedding or chunking changes are outside an ordinary tuning run. Never compare
a changed embedding configuration against incompatible existing vectors. A
snapshot/model tag does not verify artifact bytes or index readiness. Keep source
versions, permissions, selected cases, request cutoff, model warm/cold conditions,
background ingestion and other workload conditions stable or record the difference.
The new tools do not capture CPU/RAM telemetry or model token counts.

After your intentional candidate change, capture
`benchmarks/results/manual/candidate-configuration.json` with the same snapshot
command and repeat the baseline evaluation commands with that path and a
`candidate-*` run label. A sparse QA experiment can use
`--qa-retrieval-mode sparse`. Other defaults remain unchanged.

## Compare the saved reports offline

```bash
.venv/bin/python -m benchmarks.rag_experiments compare \
  benchmarks/results/secure-rag-BASELINE/report.json \
  benchmarks/results/secure-rag-CANDIDATE/report.json \
  > benchmarks/results/manual/retrieval-comparison.json

# For human QA quality, compare the two compiled qa_review report paths instead.
.venv/bin/python -m benchmarks.rag_experiments compare \
  benchmarks/results/secure-rag-BASELINE-REVIEW/report.json \
  benchmarks/results/secure-rag-CANDIDATE-REVIEW/report.json \
  > benchmarks/results/manual/qa-comparison.json
```

No model or service calls occur. The comparison requires the same dataset/seed
versions and selected case IDs. Known differing dataset checksums are rejected;
legacy missing checksums get an explicit warning. Retrieval reports must have
matching retrieval modes; QA strategies may differ and are paired by case ID
with a warning. Duplicate rows and invalid numeric metrics are rejected.

Only jointly successful cases contribute to paired metric/latency differences.
Attempt, success, failure and missing-case coverage stay visible so failures
cannot silently improve a score. QA rubric differences use the same cases
reviewed on both sides. Security failures and preflight drift are flagged even
when they are excluded from quality metrics. Configuration differences list field
names, with explicit warnings for changed embedding identity, chunking or prompt.
There is no automatic winner, significance claim, or promotion of a configuration.

## Metric interpretation

Recall@K and MRR@K preserve their existing source-document labels and ranking
semantics at the requested cutoff. Precision@K counts returned chunk positions
whose source document belongs to the accessible gold set, divided by K; unfilled
positions count as nonrelevant. Duplicate chunks from a relevant document each
count as relevant positions. It is a source-document proxy for chunk relevance,
not manually labeled chunk precision. No-gold cases remain excluded from Recall
and MRR, while Precision@K is zero. Legacy saved reports without precision have
an explicit zero applicable count for that field, rather than an invented value.

Expected-status agreement is automatic and structural. It cannot detect an
incorrect `answered` statement or a semantically wrong abstention that happens
to match a label. Human review remains authoritative. The provisional 85%
Recall@5 target is inconclusive when experimenting at another cutoff. The runner
retains language/category breakdowns and full failure outcomes in JSON.

## Implementation verification only

```bash
.venv/bin/python -m pytest tests/test_rag_experiments.py tests/test_secure_rag_eval.py -q
```

These tests use HTTPX doubles, in-memory data and temporary files. They do not
contact models, run a tuning experiment, or mutate the deployment. Existing real
Ollama/database/security suites remain separate and opt-in. No new commits or
Git history changes are part of this implementation workflow.
