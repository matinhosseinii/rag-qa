# Persian Generation Evaluation pilot — 15-case draft

**draft — human approval pending**. Current dataset version: `generation-fa15-v4-draft`, schema 2, semantic revision 4. All 15 cases have undergone a separate agent semantic audit against their exact fixed evidence. Neither that audit nor automated validation constitutes formal human approval. No inference, retrieval, or model benchmark was run.

## Inventory and purpose

| Dataset category | Cases | Purpose |
|---|---|---|
| `complete` | 001–003 | Three direct-answer cases |
| `partial` | 004–006 | Three supported-subset cases with explicit missing requests |
| `insufficient` | 007–008 | Two unanswered requested quantities despite related context |
| `conflict` | 009–010 | Two unresolved, same-applicability cross-document conflicts |
| `scope` | 011–013 | Three plausible document-scope distractors |
| `synthesis` | 014–015 | Simple aggregation (014); conditional two-document synthesis (015) |

Categories are disjoint, but expected statuses overlap categories: 6 `answered`, 4 `partial`, 3 `insufficient_evidence`, 2 `conflicting_evidence`. There are 22 evidence records, using 8 distinct MIRACL passages and 10 distinct synthetic documents. Every case uses one or two chunks (maximum allowed: five). This is a small controlled pilot, not a statistically representative benchmark or a long-context stress test.

## Evidence and provenance

- MIRACL passages and titles are copied **unchanged**, with original `docid`, source-relative path, character offsets and UTF-8 SHA-256 hashes. No whitespace, spelling or Unicode normalization is applied. Absent source headings remain `[]`; none are invented.
- The local corpus and its upstream provenance manifest are pinned in [manifest.json](manifest.json). See also [the local corpus README](../miracl_fa_100_1000/README.md). These cases are not original MIRACL relevance queries or official MIRACL evaluation scores. Historical/scientific source assertions are not independently fact-checked.
- Authored policy fixtures are explicitly marked synthetic in `provenance`; they make no claims about real organizations. The fictional company, period and applicability are positive evidence context. Scope cases contain no explanatory exclusions revealing the answer.
- Conflict sources 009/010 have distinct source keys, titles and deterministic document identities. Both documents cover the same subject, unit, company and effective interval, with incompatible exact intervals or exclusive organizational authorities. Neither supplies priority, replacement or an exception. They map to `D1` and `D2`.
- Identity is document-level: passages from one MIRACL article share its fixture UUID; synthetic document identities derive from stable authored source keys. Identity is never part of model evidence. E1…E5 labels are case-local and follow evidence order.
- Reuse is intentional and disclosed: 001/002 are paired with 014 to compare extraction with aggregation; 011/012 reuse policy documents in reversed order to test partial answering versus abstention. These pairs are not independent topic coverage.

## Model inputs and scoring

Use the existing `benchmarks.generation_evaluation.runner.fixed_context(case)` adapter. It calls the shared Generation formatter and yields only:

```json
{"id":"E1","document":"D1","title":"عنوان سند","heading_path":["بخش"],"text":"متن شاهد"}
```

The question is the user query. Provenance, category, expected status, reference answer, support anchors, derivations, conflict contract, missing-information notes and all review labels are evaluator-only. No new production formatter or prompt was introduced.

Each required fact has a case-local F label, explicit proposition, exact support quoted **from each cited evidence record**, and, where needed, an inference rationale. Reference claims map to facts and carry the union of their supporting dependencies. References are semantic exemplars, not exact-string targets. In 015 the amount comes from the question; E1 establishes the category and E1+E2 jointly establish approval authority.

Score separately:

1. Expected status, rather than treating every non-`answered` status as a failure.
2. Each required proposition and its grounded citation dependencies.
3. Acknowledgment of every requested missing item, limited to **provided evidence**. Do not infer absence in the world or full source article.
4. Unsupported positive claims, including transferring a rule across document scope.
5. Conflict attribution, both positions, explicit unresolved contradiction, and no unsupported winner.

Related background is not a substantive answer to a specifically requested missing quantity: China does not supply exact discovery coordinates (007), and a weak-acid description does not supply a numerical Ka at a specified temperature (008). Human reviewers must approve this answerability convention before a pilot. Generic production abstention wording is acceptable; it need not reproduce the reference note verbatim. Unsupported incidental detail should be assessed separately rather than silently changing status.

## Offline validation and reproducibility

```bash
PYTHONPATH=. .venv/bin/python -c 'from benchmarks.generation_evaluation.fa15_dataset import load_dataset; load_dataset()'
PYTHONPATH=. .venv/bin/pytest -q tests/test_fa15_dataset.py tests/test_generation_evaluation_runner.py
```

`cases.sha256` and `manifest.json` bind canonical `cases.json` bytes. The validator checks inventory, per-case categories, draft state, exact real-source fidelity, synthetic identities, document labels, metadata bounds, exact quote attribution, reference dependency coverage and missing-information scope. Admission uses explicit exceptions and remains enabled under optimized Python. These checks do not prove entailment or information absence.

Formatter compatibility and citation rendering use synthetic structured outputs in tests, with no provider calls. A conservative offline profile (4096 context, 512 output, 256 reserve) is tested against the current formatter/prompt; it is not an assertion about a running container. The largest current estimated total is 3484. Recheck after any prompt/formatter change and record actual settings before a separately authorized pilot.

The runner and launcher now support explicit `--dataset fa15-v4 --allow-draft`; `legacy12` remains the backward-compatible default and its pinned dataset is preserved. FA15 admission uses the separate loader and shared fixed-context adapter. See [runner commands and artifact contract](../../generation_evaluation/README.md#selecting-and-reproducing-fa15-v4). Runs require recorded model/settings identity and separate execution authorization; integration does not imply semantic approval.

## Review and limitations

[VALIDATION.md](VALIDATION.md) records the commands, passing focused checks and unrelated historical source-drift failures found by broader checks.

[QUALITY_REVIEW.md](QUALITY_REVIEW.md) records all 15 evidence-relative audit decisions, source mappings and human-review considerations. No unresolved confirmed defect was found after revision. Remaining limitations: minimal synthetic conflicts, short contexts, 15 correlated cases, no empty-context case, no live ACL validation, and no measured model behavior. Formal human approval is pending for every case. Never report status agreement or successful automated admission as factual correctness, semantic approval, or statistical significance.
