# Offline validation record — revision 4

State: **draft — human approval pending**. These results are structural/provenance checks and agent semantic review, not formal human approval or measured model quality. No Docker, provider inference, retrieval run, index operation, migration or benchmark execution occurred.

## Passing checks

- `PYTHONPATH=. .venv/bin/python -c 'from benchmarks.generation_evaluation.fa15_dataset import load_dataset; load_dataset()'`: admits all 15 canonical cases, sidecar and manifest; pins corpus and upstream manifest; checks quote attribution, reference dependencies, identities, category assignments and draft status.
- Original loader `benchmarks.generation_evaluation.dataset.load_dataset(allow_draft=True)`: still admits the preserved 12-case dataset. This checks the original loader contract, not current external seed fidelity.
- `PYTHONPATH=src .venv/bin/python -B -m benchmarks.miracl_fa.data validate`: PASS, 100 queries / 1,000 passages, source integrity only.
- `PYTHONPATH=. .venv/bin/pytest -q tests/test_fa15_dataset.py tests/test_generation_evaluation_runner.py`: **71 passed** on the final files. Includes corruption rejection, optimized-Python admission, per-claim citation rendering, input/label separation, D1/D2/D1 document-label reuse and conservative offline context compatibility. Provider behavior in adapter tests uses mock HTTP transport; no model is contacted.
- `git diff --check`: passed.

Inventory: 15 cases; category counts 3/3/2/2/3/2; 22 evidence records; 8 distinct real MIRACL passages; 10 distinct authored synthetic documents. The largest context estimate is 3484 under the explicit offline profile (4096 context, 256 reserve, 512 output), using current formatter and prompt. This is not a measured token count or deployed-container configuration check.

A separate agent audited every exact fixed-evidence set, question, reference claim, required fact, support mapping and missing-information note. Final verdict: 15 evidence-relative `verified`, no confirmed unresolved semantic defect. See [QUALITY_REVIEW.md](QUALITY_REVIEW.md) for the per-case findings and open human decisions.

## Broader historical checks: unrelated failures retained

The expanded run also included `tests/test_generation_evaluation.py`, which targets the **older** `benchmarks/datasets/generation_evaluation` dataset and external `/home/matin/repos/confluence-rag` seed, not FA15. At that intermediate run: **82 passed, 5 failed, 1 skipped**. Two focused regression tests were subsequently added and passed in the final 71-test focused run above; the legacy suite was not rerun because the changes did not affect it.

Four failures share the legacy `seed_literals()` parser's inability to `ast.literal_eval` a call expression in the current Confluence seed:

- `test_exact_page_excerpts_source_ids_and_versions`
- `test_seed_acl_and_persona_proofs`
- `test_no_unauthorized_evidence_even_when_original_labels_are_changed`
- `test_verified_pdf_evidence_text_ids_and_page_provenance`

The fifth, `test_source_snapshots_unchanged`, reports that the external seed hash differs from the older dataset's snapshot. The skipped manual-PDF check requires explicit opt-in. These failures are independent of FA15 content and its loader; neither the historical dataset/tests nor Confluence sources were modified to suppress them.

Before using the older pilot, reconcile its seed snapshot and provenance separately. Before using FA15, obtain human approval, explicitly select `--dataset fa15-v4 --allow-draft` in the integrated runner, record model/runtime/settings and preserve this manifest plus outputs. Passing admission must never be described as semantic approval or an inference result.

## Commit finalization checks

After runner integration, the focused offline regression set passed **162 tests** (one dependency deprecation warning): dataset selection, raw-output/failure capture with mock transports, existing runner/CLI/launcher tests, FA15 admission, Ollama adapter tests, and QA formatter/budget/grounding/citation tests. Exact command:

```bash
PYTHONPATH=. .venv/bin/pytest -q \
  tests/test_generation_evaluation_selection.py \
  tests/test_generation_evaluation_runner.py \
  tests/test_generation_evaluation_execution.py \
  tests/test_generation_evaluation_docker.py \
  tests/test_fa15_dataset.py tests/test_ollama.py \
  tests/test_qa.py::test_scope_metadata_labels_bounds_and_citations \
  tests/test_qa.py::test_metadata_is_counted_at_selection_budget_boundary \
  tests/test_qa.py::test_context_keeps_whole_chunks_and_limits_document_contribution \
  tests/test_qa.py::test_grounding_contract \
  tests/test_qa.py::test_strict_model_schema \
  tests/test_qa.py::test_unresolvable_or_contradictory_output
```

A broader QA selection stalled and was interrupted; it is not reported as a passing full-suite run. `git diff --check` passed. No live Docker, model inference, benchmark execution or database operation was performed. The historical source-drift failures above remain documented and were not rerun or suppressed during finalization. Pilot limitations and human approval status are unchanged.
