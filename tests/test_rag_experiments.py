"""Offline evaluation/tuning support; no model, database or Docker access."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from benchmarks import rag_experiments as experiments
from benchmarks import secure_rag_eval as evaluation
from rag.config import Settings


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.setattr(experiments, "revision", lambda: ("a" * 40, True))
    settings = Settings(_env_file=None).model_copy(update={
        "postgres_password": SecretStr("CREDENTIAL-CANARY"),
        "mock_kb_service_token": SecretStr("SERVICE-CANARY"),
        "openrouter_api_key": SecretStr("EXTERNAL-CANARY"),
        "identity_jwt_secret": SecretStr("IDENTITY-CANARY"),
        "embedding_query_prefix": "PRIVATE-INSTRUCTION-CANARY",
    })
    return experiments.configuration_snapshot(settings)


def report(*, qa=False, outcomes=("ok", "ok"), hits=(True, False), top_k=5):
    ids = [f"FA-{i:03}" for i in range(1, len(outcomes) + 1)]
    rows = []
    for i, (key, outcome) in enumerate(zip(ids, outcomes)):
        row = {"id": key, "mode": "hybrid", "language": "fa", "categories": ["factual"],
               "persona": "eng-viewer-seed", "outcome": outcome, "seconds": i + 1.0}
        if outcome == "ok":
            if qa:
                row.update(status="answered", expected_status=hits[i])
            else:
                row["metrics"] = evaluation.score_retrieval(["gold"], ["gold"] if hits[i] else ["wrong"], top_k=top_k)
        rows.append(row)
    return {"run_id": "test-run", "dataset_version": "v1", "seed_version": "seed",
            "dataset_sha256": "a" * 64, "mode": "qa" if qa else "retrieval",
            "selected_case_ids": ids, "selected_case_count": len(ids), "retrieval_modes": ["hybrid"],
            "configuration": {"top_k": top_k}, "cases": rows}


def test_snapshot_allowlist_excludes_secrets_endpoints_and_instruction_text(snapshot, tmp_path):
    encoded = json.dumps(snapshot)
    assert "CANARY" not in encoded
    assert "base_url" not in encoded and "api_key" not in encoded and "postgres" not in encoded
    assert snapshot["settings"]["embedding_dimensions"] == 1024
    assert snapshot["working_tree_dirty"] is True
    path = tmp_path / "snapshot.json"
    path.write_text(encoded)
    assert experiments.load_snapshot(path) == snapshot


@pytest.mark.parametrize("change", ["unknown", "secret", "bad_type", "bad_bound", "nonfinite", "missing"])
def test_snapshot_rejects_invalid_or_sensitive_fields(snapshot, tmp_path, change):
    if change == "unknown": snapshot["unknown"] = "VALUE-CANARY"
    if change == "secret": snapshot["settings"]["openrouter_api_key"] = "VALUE-CANARY"
    if change == "bad_type": snapshot["settings"]["ollama_num_ctx"] = True
    if change == "bad_bound": snapshot["settings"]["generation_temperature"] = -1
    if change == "nonfinite": snapshot["settings"]["search_deadline_seconds"] = float("inf")
    if change == "missing": del snapshot["settings"]["ollama_num_ctx"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError) as error:
        experiments.load_snapshot(path)
    assert "VALUE-CANARY" not in str(error.value)


def test_precision_uses_requested_chunk_positions_and_empty_slots():
    metrics = evaluation.score_retrieval(["a", "b"], ["a", "a", "x", "b"], top_k=3)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == .5 and metrics["mrr"] == 1
    assert evaluation.score_retrieval(["a"], ["a"], top_k=3)["precision"] == pytest.approx(1 / 3)
    assert evaluation.score_retrieval([], [], top_k=3)["precision"] == 0
    assert evaluation.score_retrieval([], [], top_k=3)["recall"] is None


@pytest.mark.parametrize("value", [0, 21, True, 1.5])
def test_invalid_metric_cutoff_rejected(value):
    with pytest.raises(ValueError): evaluation.score_retrieval([], [], top_k=value)


def test_request_plan_counts_no_generation_for_sparse_retrieval():
    args = SimpleNamespace(mode="retrieval", case_ids="FA-001,EN-04", retrieval_modes=["sparse"], top_k=3)
    plan = evaluation.plan(args, evaluation.load_dataset())
    assert (plan["planned_requests"], plan["logical_query_embeddings"], plan["logical_generations_up_to"]) == (2, 0, 0)
    args.mode, args.qa_retrieval_mode = "qa", "sparse"
    plan = evaluation.plan(args, evaluation.load_dataset())
    assert (plan["planned_requests"], plan["logical_query_embeddings"], plan["logical_generations_up_to"]) == (2, 0, 2)


def test_dry_run_subprocess_needs_no_secrets_settings_or_services(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if not key.startswith("RAG_")}
    env["PYTHONPATH"] = str(root)
    result = subprocess.run([
        sys.executable, "-m", "benchmarks.secure_rag_eval", "--mode", "qa", "--dry-run",
        "--case-ids", "FA-001", "--qa-retrieval-mode", "sparse", "--top-k", "3",
    ], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["logical_generations_up_to"] == 1 and plan["logical_query_embeddings"] == 0
    assert plan["top_k"] == 3
    assert not (tmp_path / "benchmarks").exists()


def test_offline_review_and_comparison_do_not_import_live_evaluator(tmp_path):
    root = Path(__file__).resolve().parents[1]
    retrieval, qa = report(), report(qa=True)
    worksheet = {"run_id": qa["run_id"], "cases": [
        {"id": row["id"], "review": dict.fromkeys(evaluation.REVIEW_FIELDS, "pass")}
        for row in qa["cases"]
    ]}
    code = '''
import importlib.abc
import json
import sys
class DenyLiveEvaluator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'benchmarks.secure_rag_eval', 'rag.db', 'rag.mock_kb.client'}:
            raise AssertionError('Offline operation imported ' + fullname)
sys.meta_path.insert(0, DenyLiveEvaluator())
from benchmarks.rag_experiments import compare_reports, compile_review
retrieval, qa, worksheet = json.load(sys.stdin)
print(json.dumps([compare_reports(retrieval, retrieval), compare_reports(qa, qa),
                  compile_review(qa, worksheet, qa['dataset_version'], qa['dataset_sha256'])]))
'''
    env = {key: value for key, value in os.environ.items() if not key.startswith("RAG_")}
    env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, env=env,
        input=json.dumps([retrieval, qa, worksheet]), text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        experiments.compare_reports(retrieval, retrieval), experiments.compare_reports(qa, qa),
        experiments.compile_review(qa, worksheet, qa["dataset_version"], qa["dataset_sha256"]),
    ]


def test_snapshot_from_stdin_needs_no_benchmark_package(tmp_path):
    root = Path(__file__).resolve().parents[1]
    guard = '''
import importlib.abc
import sys
class DenyBenchmarks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'benchmarks' or fullname.startswith('benchmarks.'):
            raise AssertionError('Standalone snapshot imported ' + fullname)
sys.meta_path.insert(0, DenyBenchmarks())
'''
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    result = subprocess.run([sys.executable, "-B", "-", "snapshot"], cwd=tmp_path, env=env,
        input=guard + (root / "benchmarks/rag_experiments.py").read_text(),
        text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    snapshot = experiments.Snapshot.model_validate_json(result.stdout)
    assert set(snapshot.settings) == set(experiments.SNAPSHOT_FIELDS)
    assert snapshot.origin == "settings_process"


@pytest.mark.anyio
async def test_native_request_top_k_is_sent_scored_and_bounded(monkeypatch):
    dataset = evaluation.load_dataset()
    case = dataset["cases"][0]
    client = SimpleNamespace(post=AsyncMock())
    runner = evaluation.Live(dataset, None, None, client)
    runner.top_k = 2
    monkeypatch.setattr(runner, "headers", lambda _: {})
    kind, source = runner.key("page:welcome")
    monkeypatch.setattr(runner, "permissions", AsyncMock(return_value={(kind, source)}))
    hit = {"document_type": kind, "document_id": str(source), "chunk_id": "a" * 64,
           "text": "authorized fixture", "heading_path": []}
    client.post.return_value = httpx.Response(200, json={"mode": "dense", "results": [hit]})
    row, _ = await runner.run_case(case, "dense", qa=False)
    assert client.post.await_args.kwargs["json"]["top_k"] == 2
    assert row["metrics"]["precision"] == .5
    client.post.return_value = httpx.Response(200, json={"mode": "dense", "results": [hit] * 3})
    row, _ = await runner.run_case(case, "dense", qa=False)
    assert row["outcome"] == "invalid_response"


def test_comparison_pairs_successful_cohort_and_exposes_failure_denominators():
    baseline = report(outcomes=("ok", "timeout"))
    candidate = report(hits=(False, True))
    result = experiments.compare_reports(baseline, candidate)
    assert result["coverage"]["successful_pairs"] == 1
    assert result["coverage"]["candidate_successful"] == 2
    assert result["metrics"]["hybrid"]["recall"]["delta"] == -1
    assert result["paired_latency_seconds"]["baseline"]["n"] == 1
    assert any("Incomplete" in warning for warning in result["warnings"])


@pytest.mark.parametrize("change", ["dataset", "checksum", "seed", "cohort", "modes", "duplicate", "latency", "kind"])
def test_incompatible_or_malformed_comparisons_are_rejected(change):
    baseline, candidate = report(), report()
    if change == "dataset": candidate["dataset_version"] = "v2"
    if change == "checksum": candidate["dataset_sha256"] = "b" * 64
    if change == "seed": candidate["seed_version"] = "other"
    if change == "cohort": candidate["selected_case_ids"].append("FA-003")
    if change == "modes": candidate["retrieval_modes"] = ["dense"]
    if change == "duplicate": candidate["cases"].append(deepcopy(candidate["cases"][0]))
    if change == "latency": candidate["cases"][0]["seconds"] = float("nan")
    if change == "kind": candidate["mode"] = "security"
    with pytest.raises(ValueError): experiments.compare_reports(baseline, candidate)


def test_configuration_changes_report_names_without_disclosing_values(snapshot):
    baseline, candidate = report(), report(top_k=3)
    baseline["declared_server_configuration"] = snapshot
    changed = deepcopy(snapshot)
    changed["settings"]["generation_temperature"] = .2
    changed["embedding_fingerprint"] = "f" * 64
    candidate["declared_server_configuration"] = changed
    result = experiments.compare_reports(baseline, candidate)
    assert result["changed_server_setting_names"] == ["generation_temperature"]
    assert any("Top-K differs" in warning for warning in result["warnings"])
    assert any("Embedding identity differs" in warning for warning in result["warnings"])
    assert "CANARY" not in json.dumps(result)


def test_legacy_reports_have_explicit_provenance_warning():
    a, b = report(), report()
    del a["dataset_sha256"]
    del a["cases"][0]["metrics"]["precision"]
    result = experiments.compare_reports(a, b)
    assert any("Legacy" in warning for warning in result["warnings"])
    assert result["metrics"]["hybrid"]["precision"]["baseline"]["n"] == 1


def worksheet(original):
    return {"run_id": original["run_id"], "dataset_sha256": original["dataset_sha256"],
            "cases": [{"id": row["id"], "review": dict.fromkeys(evaluation.REVIEW_FIELDS, "pass"),
                       "notes": "PRIVATE-REVIEW-CANARY", "observed": {"answer": "PRIVATE-ANSWER-CANARY"}}
                      for row in original["cases"] if row["outcome"] == "ok"]}


def test_compile_review_preserves_provenance_without_answer_or_notes():
    original = report(qa=True)
    result = experiments.compile_review(original, worksheet(original), "v1")
    assert result["source_run_id"] == original["run_id"]
    assert result["metrics"]["reviewed"] == 2 and result["metrics"]["quality"] == "inconclusive"
    assert result["metrics"]["expected_status_agreement"] == {"n": 2, "value": .5}
    assert result["dataset_sha256"] == original["dataset_sha256"]
    assert "CANARY" not in json.dumps(result)


@pytest.mark.parametrize("change", ["run", "checksum", "unknown", "duplicate", "value", "missing", "extra", "failed"])
def test_invalid_human_worksheets_are_rejected(change):
    original = report(qa=True)
    review = worksheet(original)
    if change == "run": review["run_id"] = "wrong"
    if change == "checksum": review["dataset_sha256"] = "b" * 64
    if change == "unknown": review["cases"][0]["id"] = "FA-999"
    if change == "duplicate": review["cases"].append(deepcopy(review["cases"][0]))
    if change == "value": review["cases"][0]["review"]["claim_support"] = "PASS"
    if change == "missing": del review["cases"][0]["review"]["claim_support"]
    if change == "extra": review["cases"][0]["review"]["new"] = "pass"
    if change == "failed": original["cases"][0]["outcome"] = "timeout"
    with pytest.raises(ValueError): experiments.compile_review(original, review, "v1")


def test_qa_comparison_uses_shared_reviews_and_stays_inconclusive():
    a, b = report(qa=True), report(qa=True, hits=(True, True))
    a = {**a, **experiments.compile_review(a, worksheet(a), "v1")}
    reviews = worksheet(b)
    reviews["cases"][1]["review"]["claim_support"] = "pending"
    b = {**b, **experiments.compile_review(b, reviews, "v1")}
    result = experiments.compare_reports(a, b)
    assert result["human_review_overlap"] == 1
    assert result["metrics"]["claim_support"]["baseline"]["n"] == 1
    assert result["metrics"]["expected_status_agreement"]["delta"] == .5
    assert "CANARY" not in json.dumps(result)


def test_security_and_drift_never_disappear_into_quality_metrics():
    result = experiments.compare_reports(report(outcomes=("security_failure", "ok")), report())
    assert result["security_failures_present"] is True
    assert result["coverage"]["successful_pairs"] == 1


def test_comparison_cli_is_offline_and_redacts_private_payloads(monkeypatch, tmp_path, capsys):
    a, b = report(), report()
    a["private"] = "PRIVATE-CANARY"
    baseline, candidate = tmp_path / "baseline.json", tmp_path / "candidate.json"
    baseline.write_text(json.dumps(a)); candidate.write_text(json.dumps(b))
    monkeypatch.setattr(sys, "argv", ["rag_experiments", "compare", str(baseline), str(candidate)])
    assert experiments.main() == 0
    result = capsys.readouterr().out
    assert "PRIVATE-CANARY" not in result and json.loads(result)["coverage"]["successful_pairs"] == 2


@pytest.mark.parametrize("value", [-.1, 1.1, True, "1", float("inf")])
def test_invalid_saved_quality_ratios_are_rejected(value):
    a, b = report(), report()
    a["cases"][0]["metrics"]["recall"] = value
    with pytest.raises(ValueError): experiments.compare_reports(a, b)


@pytest.mark.anyio
async def test_evaluate_respects_sparse_qa_and_records_declared_snapshot(monkeypatch, snapshot, tmp_path):
    from test_secure_rag_eval import _AsyncContext, _args, _settings
    path = tmp_path / "config.json"
    path.write_text(json.dumps(snapshot))
    class Runner:
        def __init__(self, *args): pass
        async def preflight(self, cases, *, synthetic):
            assert synthetic
        async def run_case(self, case, mode, *, qa):
            assert qa and mode == "sparse" and self.top_k == 3
            return {"id": case["id"], "mode": mode, "seconds": .01, "outcome": "ok",
                    "language": "fa", "categories": ["factual"], "persona": case["persona"],
                    "status": "partial", "expected_status": False}, {"id": case["id"], "review": dict.fromkeys(evaluation.REVIEW_FIELDS, "pending")}
    monkeypatch.setattr(evaluation, "get_settings", _settings)
    monkeypatch.setattr(evaluation, "MockKBClient", lambda _: _AsyncContext())
    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kw: _AsyncContext())
    monkeypatch.setattr(evaluation, "Live", Runner)
    saved = {"cases": []}
    await evaluation.evaluate(_args(mode="qa", case_ids="FA-001", top_k=3,
                                    qa_retrieval_mode="sparse", configuration=path), evaluation.load_dataset(), saved)
    assert saved["configuration"]["top_k"] == 3 and saved["retrieval_modes"] == ["sparse"]
    assert saved["server_configuration_verified"] is False
    assert saved["declared_server_configuration"] == snapshot
    assert saved["metrics"]["expected_status_agreement"]["value"] == 0
    assert saved["metrics"]["claim_support"]["value"] is None


def test_compile_pending_or_missing_reviews_stays_inconclusive():
    original = report(qa=True)
    review = worksheet(original)
    review["cases"] = review["cases"][:1]
    review["cases"][0]["review"] = dict.fromkeys(evaluation.REVIEW_FIELDS, "pending")
    compiled = experiments.compile_review(original, review, "v1")
    assert compiled["metrics"]["reviewed"] == 0
    assert compiled["metrics"]["quality"] == "inconclusive"


def test_qa_modes_can_be_compared_with_explicit_warning():
    a, b = report(qa=True), report(qa=True)
    b["retrieval_modes"] = ["sparse"]
    for row in b["cases"]: row["mode"] = "sparse"
    compared = experiments.compare_reports(a, b)
    assert compared["coverage"]["successful_pairs"] == 2
    assert compared["human_review_quality"]["baseline"] == "inconclusive"
    assert any("QA retrieval mode differs" in w for w in compared["warnings"])


def test_offline_comparison_subprocess_needs_no_service_credentials(tmp_path):
    baseline, candidate = tmp_path / "a.json", tmp_path / "b.json"
    baseline.write_text(json.dumps(report())); candidate.write_text(json.dumps(report()))
    env = {key: value for key, value in os.environ.items() if not key.startswith("RAG_")}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    run = subprocess.run([sys.executable, "-m", "benchmarks.rag_experiments", "compare",
                          str(baseline), str(candidate)], cwd=tmp_path, env=env,
                         text=True, capture_output=True, timeout=15)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["coverage"]["successful_pairs"] == 2


def test_review_cannot_use_changed_gold_under_the_same_version():
    original = report(qa=True)
    with pytest.raises(ValueError, match="dataset contents"):
        experiments.compile_review(original, worksheet(original), "v1", "b" * 64)


def test_failed_preflight_remains_visible_without_attempted_cases():
    a, b = report(), report()
    a.update(cases=[], run_error="fixture_drift")
    result = experiments.compare_reports(a, b)
    assert result["security_failures_present"] and result["run_errors_present"]
    assert result["coverage"]["successful_pairs"] == 0
    assert result["paired_latency_seconds"]["baseline"]["n"] == 0


@pytest.mark.anyio
async def test_nonstandard_cutoff_cannot_claim_recall_at_five_target(monkeypatch):
    from test_secure_rag_eval import _AsyncContext, _args, _settings
    class Runner:
        def __init__(self, *args): pass
        async def preflight(self, *args, **kw): pass
        async def run_case(self, case, mode, *, qa):
            return {"id": case["id"], "mode": mode, "language": case["language"],
                    "categories": case["categories"], "persona": case["persona"],
                    "outcome": "ok", "seconds": .1,
                    "metrics": evaluation.score_retrieval(["gold"], ["gold"], top_k=self.top_k)}, None
    monkeypatch.setattr(evaluation, "get_settings", _settings)
    monkeypatch.setattr(evaluation, "MockKBClient", lambda _: _AsyncContext())
    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kw: _AsyncContext())
    monkeypatch.setattr(evaluation, "Live", Runner)
    saved = {"cases": []}
    await evaluation.evaluate(_args(top_k=3), evaluation.load_dataset(), saved)
    assert saved["metrics"]["dense"]["recall_target_85"] == "inconclusive"
