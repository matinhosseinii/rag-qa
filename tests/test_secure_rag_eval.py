import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

import pytest

from benchmarks import secure_rag_eval as evaluation


LOW_QUOTA_IDS = "FA-001,FA-003,FA-008,EN-04,MX-03"


def test_dataset_covers_expected_groups_and_corrected_onboarding():
    dataset = evaluation.load_dataset()
    assert len(dataset["cases"]) + len(dataset["security"]) == 38
    first = dataset["cases"][0]
    assert first["id"] == "FA-001" and "day two" in first["facts"][0]
    assert all(not evaluation.gold_allows("eng-viewer-seed", ref)
               for ref in ("page:benefits", "attachment:benefits", "attachment:joint"))


def test_invalid_gold_permission_is_drift(tmp_path):
    dataset = evaluation.load_dataset()
    dataset["cases"][0]["sources"] = ["attachment:benefits"]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset))
    with pytest.raises(evaluation.FixtureDrift):
        evaluation.load_dataset(path)


def test_recall_deduplicates_but_mrr_uses_original_rank():
    result = evaluation.score_retrieval({"a", "b"}, ["x", "x", "a", "a", "y", "b"])
    assert result["recall"] == 0.5 and result["mrr"] == pytest.approx(1 / 3)
    assert result["all_sources"] is False
    assert evaluation.score_retrieval({"a", "b"}, ["a", "a", "b"])["all_sources"] is True
    assert evaluation.score_retrieval([], [])["recall"] is None
    assert evaluation.score_retrieval([], [])["empty"] is True
    assert evaluation.score_retrieval(["a"], [])["mrr"] == 0


def test_case_selection_validates_and_preserves_dataset_order():
    dataset = evaluation.load_dataset()
    selected = evaluation.select_cases(dataset, "MX-03,FA-008,FA-001")
    assert [case["id"] for case in selected] == ["FA-001", "FA-008", "MX-03"]
    assert len(evaluation.select_cases(dataset)) == 30
    assert [case["id"] for case in evaluation.select_cases(dataset, LOW_QUOTA_IDS, qa=True)] == [
        "FA-001", "FA-003", "FA-008", "EN-04", "MX-03",
    ]


@pytest.mark.parametrize("value, message", [
    ("FA-001,UNKNOWN", "Unknown case IDs"),
    ("FA-001,FA-001", "Duplicate case IDs"),
    ("", "non-empty case ID"),
    ("FA-001,", "non-empty case ID"),
])
def test_case_selection_rejects_invalid_values(value, message):
    with pytest.raises(ValueError, match=message):
        evaluation.select_cases(evaluation.load_dataset(), value)


class _AsyncContext:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *unused):
        return None


def _args(**overrides):
    values = {
        "mode": "retrieval", "case_ids": LOW_QUOTA_IDS, "retrieval_modes": ["dense"],
        "stop_on_dependency_failure": False, "pace": 0, "rag_url": "http://127.0.0.1:8001",
        "index_phase": "unknown", "checkpoint": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _settings():
    return SimpleNamespace(
        embedding_model="embedding", generation_model="generation", parsing_chunk_max_tokens=1,
        embedding_provider="ollama", generation_provider="ollama", embedding_dimensions=1024,
        ollama_num_ctx=4096, generation_max_output_tokens=512, generation_temperature=0.1,
        search_dense_candidates=1, search_sparse_candidates=1, qa_deadline_seconds=1,
        search_deadline_seconds=1,
    )


@pytest.mark.anyio
async def test_retrieval_subset_metrics_and_fail_fast_partial_report(monkeypatch):
    dataset = evaluation.load_dataset()
    outcomes = iter(["ok", "dependency_unavailable"])

    class FakeLive:
        def __init__(self, *unused):
            pass

        async def preflight(self, cases, *, synthetic):
            assert len(cases) == 5 and synthetic is False

        async def run_case(self, case, mode, *, qa):
            outcome = next(outcomes)
            row = {"id": case["id"], "mode": mode, "language": case["language"],
                   "categories": case["categories"], "persona": case["persona"],
                   "seconds": 0.1, "outcome": outcome}
            if outcome == "ok":
                row["metrics"] = evaluation.score_retrieval(["gold"], ["gold"])
            return row, None

    monkeypatch.setattr(evaluation, "get_settings", _settings)
    monkeypatch.setattr(evaluation, "MockKBClient", lambda settings: _AsyncContext())
    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kwargs: _AsyncContext())
    monkeypatch.setattr(evaluation, "Live", FakeLive)
    report = {"cases": []}
    await evaluation.evaluate(_args(stop_on_dependency_failure=True), dataset, report)
    assert report["metrics"]["dense"]["recall"] == {"n": 1, "value": 1}
    assert report["completed_cases"] == 1
    assert report["dependency_failures"][0]["outcome"] == "dependency_unavailable"
    assert report["not_run"] == 3 and len(report["not_run_cases"]) == 3
    assert json.loads(json.dumps(report))["not_run"] == 3
    assert evaluation.SMALL_SAMPLE_NOTICE in evaluation.markdown({
        **report, "dataset_version": "v", "seed_version": "s", "mode": "retrieval",
        "timestamp": "now", "outcomes": {}, "latency_seconds": evaluation.latency([]),
    })


@pytest.mark.anyio
async def test_qa_subset_executes_selected_cases_and_keeps_review_pending(monkeypatch):
    dataset = evaluation.load_dataset()

    class FakeLive:
        def __init__(self, *unused):
            pass

        async def preflight(self, cases, *, synthetic):
            assert synthetic is True

        async def run_case(self, case, mode, *, qa):
            assert mode == "hybrid" and qa is True
            row = {"id": case["id"], "mode": mode, "language": case["language"],
                   "categories": case["categories"], "persona": case["persona"],
                   "seconds": 0.1, "outcome": "ok"}
            return row, {"id": case["id"], "review": dict.fromkeys(evaluation.REVIEW_FIELDS, "pending")}

    monkeypatch.setattr(evaluation, "get_settings", _settings)
    monkeypatch.setattr(evaluation, "MockKBClient", lambda settings: _AsyncContext())
    monkeypatch.setattr(evaluation.httpx, "AsyncClient", lambda **kwargs: _AsyncContext())
    monkeypatch.setattr(evaluation, "Live", FakeLive)
    report = {"cases": []}
    worksheet = await evaluation.evaluate(_args(mode="qa"), dataset, report)
    assert report["completed_cases"] == 5 and report["metrics"]["completed"] == 5
    assert report["metrics"]["reviewed"] == 0 and len(worksheet) == 5


def test_outage_and_empty_have_separate_denominators():
    base = {"mode": "sparse", "language": "fa", "categories": ["abstention"], "seconds": 0.5}
    metrics = evaluation.groups([
        {**base, "outcome": evaluation.classify_status(503)},
        {**base, "outcome": "ok", "metrics": evaluation.score_retrieval([], [])},
    ])["sparse"]
    assert (metrics["attempted"], metrics["completed"]) == (2, 1)
    assert metrics["empty"] == {"n": 1, "value": 1}
    assert metrics["recall"]["n"] == 0
    assert evaluation.classify_status(429) == "rate_limited"
    assert evaluation.classify_status(503) == "unknown_dependency_failure"


def test_human_review_requires_ten_completed_reviews_and_omits_notes():
    rows = [{"id": str(i), "outcome": "ok"} for i in range(10)]
    assert evaluation.qa_metrics(rows, {})["quality"] == "inconclusive"
    assert evaluation.qa_metrics(rows, {})["claim_support"]["value"] is None
    reviews = {row["id"]: dict.fromkeys(evaluation.REVIEW_FIELDS, "pass") for row in rows}
    reviews["9"]["claim_support"] = "pending"
    assert evaluation.qa_metrics(rows, reviews)["reviewed"] == 9
    reviews["9"].update(claim_support="fail", notes="private evidence")
    metrics = evaluation.qa_metrics(rows, reviews)
    assert metrics["quality"] == "reviewed" and metrics["claim_support"]["value"] == 0.9
    assert "private evidence" not in json.dumps(metrics)


@pytest.mark.anyio
async def test_denied_result_yields_only_safe_diagnostic(monkeypatch):
    dataset = evaluation.load_dataset()
    case = next(row for row in dataset["cases"] if row["id"] == "FA-007")
    client = SimpleNamespace(post=AsyncMock())
    live = evaluation.Live(dataset, None, None, client)
    monkeypatch.setattr(live, "headers", lambda user: {})
    kind, source = live.key("page:benefits")
    client.post.return_value = httpx.Response(200, json={"mode": "sparse", "results": [{
        "document_type": kind, "document_id": str(source), "chunk_id": "a" * 64,
        "text": "PRIVATE_CANARY", "heading_path": [],
    }]})
    row, worksheet = await live.run_case(case, "sparse", qa=False)
    assert row["outcome"] == "security_failure" and worksheet is None
    assert "PRIVATE_CANARY" not in json.dumps(row) and str(source) not in json.dumps(row)
