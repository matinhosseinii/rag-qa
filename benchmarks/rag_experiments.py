"""Offline configuration snapshots, human-review validation and paired comparisons.

This module never applies configuration, calls a model, or changes an index.
"""
import argparse
from collections import Counter
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from rag.config import Settings

# Explicit allowlist: never serialize Settings.model_dump() or endpoint/secrets.
SNAPSHOT_FIELDS = (
    "embedding_provider", "embedding_model", "embedding_response_model",
    "embedding_dimensions", "embedding_distance", "embedding_model_max_input_tokens",
    "embedding_max_input_characters", "embedding_batch_size",
    "search_default_mode", "search_default_top_k", "search_max_top_k",
    "search_max_query_length", "search_dense_candidates", "search_sparse_candidates",
    "search_rrf_constant", "search_deadline_seconds",
    "generation_provider", "generation_model", "generation_response_model",
    "generation_temperature", "generation_max_context_chunks", "generation_max_context_characters",
    "generation_max_output_tokens", "generation_context_reserve_tokens",
    "generation_connect_timeout_seconds", "generation_read_timeout_seconds",
    "generation_request_deadline_seconds", "generation_malformed_max_retries",
    "generation_rate_limit_max_retries", "generation_rate_limit_max_wait_seconds",
    "ollama_num_ctx", "ollama_num_thread", "ollama_keep_alive_seconds",
    "qa_deadline_seconds", "qa_final_check_reserve_seconds",
    "parsing_chunk_max_tokens", "parsing_chunk_overlap_tokens",
)


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    captured_at: str
    origin: Literal["settings_process"]
    settings: dict
    embedding_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    system_prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    code_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")
    working_tree_dirty: bool | None = None

    @field_validator("settings")
    @classmethod
    def validate_settings(cls, values):
        if set(values) != set(SNAPSHOT_FIELDS):
            raise ValueError("Unexpected configuration fields")
        for name, value in values.items():
            TypeAdapter(Settings.model_fields[name].rebuild_annotation()).validate_python(value, strict=True)
            if type(value) is float and not math.isfinite(value):
                raise ValueError("Non-finite setting")
        return values


def read_json(path):
    def reject_constant(_):
        raise ValueError("Non-finite JSON value")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)


def revision():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                capture_output=True, text=True, check=True).stdout
        return commit, bool(status)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def configuration_snapshot(settings):
    import hashlib
    from rag.embedding import embedding_identity
    from rag.generation import SYSTEM_PROMPT
    commit, dirty = revision()
    return Snapshot(
        schema_version=1, captured_at=datetime.now(UTC).isoformat(), origin="settings_process",
        settings={name: getattr(settings, name) for name in SNAPSHOT_FIELDS},
        embedding_fingerprint=embedding_identity(settings).fingerprint,
        system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        code_revision=commit, working_tree_dirty=dirty,
    ).model_dump(mode="json")


def load_snapshot(path):
    try:
        return Snapshot.model_validate(read_json(path)).model_dump(mode="json")
    except (ValueError, TypeError):
        raise ValueError("Invalid sanitized configuration snapshot") from None


def compile_review(original, worksheet, dataset_version, dataset_sha256=None):
    # Keep metric imports local: snapshot also runs from stdin without benchmarks installed.
    from benchmarks.evaluation_metrics import REVIEW_FIELDS, qa_metrics
    if (original.get("mode") != "qa" or original.get("run_id") != worksheet.get("run_id")
            or not original.get("run_id") or original.get("dataset_version") != dataset_version
            or worksheet.get("dataset_version", dataset_version) != dataset_version
            or worksheet.get("dataset_sha256", original.get("dataset_sha256")) != original.get("dataset_sha256")):
        raise ValueError("Review does not match QA run")
    if dataset_sha256 is not None and original.get("dataset_sha256") not in (None, dataset_sha256):
        raise ValueError("Review gold dataset contents differ")
    rows = original["cases"]
    all_ids = [row["id"] for row in rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate QA report case")
    eligible = {row["id"] for row in rows if row["outcome"] == "ok"}
    reviews = {}
    for item in worksheet["cases"]:
        key, review = item["id"], item["review"]
        if key not in eligible or key in reviews:
            raise ValueError("Unknown, failed or duplicate review case")
        if (not isinstance(review, dict) or set(review) != set(REVIEW_FIELDS)
                or any(value not in ("pass", "fail", "not_applicable", "pending") for value in review.values())):
            raise ValueError("Invalid human review fields or values")
        reviews[key] = review
    # Preserve the original cohort and configuration for later paired comparison.
    # Neither reviewer notes nor answers/excerpts enter the compiled report.
    result = {key: original[key] for key in (
        "dataset_version", "seed_version", "dataset_sha256", "configuration",
        "declared_server_configuration", "server_configuration_verified", "selected_case_ids",
        "selected_case_count", "total_dataset_size", "total_retrieval_cases", "sample",
        "sample_notice", "retrieval_modes", "planned_requests",
    ) if key in original}
    result.update(mode="qa_review", source_run_id=original["run_id"],
                  cases=[{key: row[key] for key in (
                      "id", "mode", "language", "categories", "persona", "seconds", "outcome",
                      "status", "expected_status", "expected_statuses", "citation_count", "http_status",
                  ) if key in row} | ({"review": reviews[row["id"]]} if row["id"] in reviews else {})
                         for row in rows], metrics=qa_metrics(rows, reviews))
    return result


def _report_rows(report):
    from benchmarks.evaluation_metrics import MODES
    kind = report.get("mode")
    if kind not in {"retrieval", "qa", "qa_review"}:
        raise ValueError("Only retrieval and QA reports can be compared")
    selected = report.get("selected_case_ids")
    if (not isinstance(selected, list) or not selected or len(selected) != len(set(selected))
            or any(not isinstance(key, str) or not re.fullmatch(r"(?:FA|EN|MX)-\d{2,3}", key) for key in selected)):
        raise ValueError("Report must declare its selected cases")
    modes = report.get("retrieval_modes")
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError("Invalid report retrieval modes")
    if kind != "retrieval" and len(modes) != 1:
        raise ValueError("QA report must use one retrieval mode")
    rows = {}
    for row in report["cases"]:
        if row["id"] not in selected or row["mode"] not in modes:
            raise ValueError("Case outside the declared cohort")
        key = (row["id"], row["mode"]) if kind == "retrieval" else row["id"]
        if key in rows:
            raise ValueError("Duplicate report case")
        seconds = row.get("seconds")
        if seconds is not None and (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0):
            raise ValueError("Invalid latency")
        if "expected_status" in row and type(row["expected_status"]) is not bool:
            raise ValueError("Invalid status agreement")
        if row["outcome"] == "ok":
            if seconds is None:
                raise ValueError("Successful case missing latency")
            if kind == "retrieval":
                for metric, value in row["metrics"].items():
                    if metric not in {"recall", "mrr", "precision", "all_sources", "empty", "authorized_hits", "distinct_authorized_documents"}:
                        raise ValueError("Unknown retrieval metric")
                    if metric in {"recall", "mrr", "precision"}:
                        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
                            raise ValueError("Invalid retrieval ratio")
                    elif metric in {"all_sources", "empty"}:
                        if value is not None and type(value) is not bool:
                            raise ValueError("Invalid retrieval flag")
                    elif type(value) is not int or not 0 <= value <= 20:
                        raise ValueError("Invalid retrieval count")
        rows[key] = row
    return kind, selected, modes, rows


def _deltas(baseline, candidate):
    result = {}
    for key in baseline.keys() & candidate.keys():
        a, b = baseline[key], candidate[key]
        if isinstance(a, dict) and "value" in a and isinstance(b, dict) and "value" in b:
            result[key] = {"baseline": a, "candidate": b,
                           "delta": b["value"] - a["value"] if a["value"] is not None and b["value"] is not None else None}
    return result


def compare_reports(baseline, candidate):
    from benchmarks.evaluation_metrics import REVIEW_FIELDS, groups, latency, qa_metrics
    a_kind, a_ids, a_modes, a_rows = _report_rows(baseline)
    b_kind, b_ids, b_modes, b_rows = _report_rows(candidate)
    if ((a_kind == "retrieval") != (b_kind == "retrieval") or set(a_ids) != set(b_ids)
            or a_kind == "retrieval" and set(a_modes) != set(b_modes)):
        raise ValueError("Compare the same evaluation kind, cases and retrieval modes")
    for key in ("dataset_version", "seed_version"):
        if not baseline.get(key) or baseline.get(key) != candidate.get(key):
            raise ValueError("Dataset or seed versions differ")
    warnings = []
    a_hash, b_hash = baseline.get("dataset_sha256"), candidate.get("dataset_sha256")
    if a_hash and b_hash and a_hash != b_hash:
        raise ValueError("Dataset contents differ")
    if not a_hash or not b_hash:
        warnings.append("Legacy report lacks a dataset checksum; identical gold contents are not verified.")
    if baseline.get("configuration", {}).get("top_k", 5) != candidate.get("configuration", {}).get("top_k", 5):
        warnings.append("Top-K differs: retrieval metrics use different cutoffs.")
    if a_kind != "retrieval" and a_modes != b_modes:
        warnings.append("QA retrieval mode differs; cases are paired by case ID.")
    a_snapshot, b_snapshot = baseline.get("declared_server_configuration"), candidate.get("declared_server_configuration")
    changed = []
    if a_snapshot and b_snapshot:
        a_snapshot, b_snapshot = Snapshot.model_validate(a_snapshot), Snapshot.model_validate(b_snapshot)
        changed = sorted(key for key in SNAPSHOT_FIELDS if a_snapshot.settings[key] != b_snapshot.settings[key])
        if (a_snapshot.embedding_fingerprint != b_snapshot.embedding_fingerprint
                or any(name.startswith("embedding_") and name != "embedding_batch_size" for name in changed)):
            warnings.append("Embedding identity differs; compatible reindexing must be independently verified.")
        if any(name.startswith("parsing_chunk_") for name in changed):
            warnings.append("Chunking policy differs; matching reindexing must be independently verified.")
        if a_snapshot.system_prompt_sha256 != b_snapshot.system_prompt_sha256:
            warnings.append("System prompt differs.")
        if (a_snapshot.code_revision, a_snapshot.working_tree_dirty) != (b_snapshot.code_revision, b_snapshot.working_tree_dirty):
            warnings.append("Code revision or working-tree state differs.")
    else:
        warnings.append("Server configuration snapshots are missing; runner settings do not verify the server.")
    warnings.append("Snapshots are operator-supplied and do not attest the live server or corpus checkpoint.")
    paired = sorted(key for key in a_rows.keys() & b_rows.keys()
                    if a_rows[key]["outcome"] == b_rows[key]["outcome"] == "ok")
    for key in paired:
        if (a_rows[key].get("persona"), a_rows[key].get("language"), a_rows[key].get("categories")) != (
                b_rows[key].get("persona"), b_rows[key].get("language"), b_rows[key].get("categories")):
            raise ValueError("Case identities or labels differ")
    expected = len(a_ids) * (len(a_modes) if a_kind == "retrieval" else 1)
    if len(paired) != expected:
        warnings.append("Incomplete paired coverage: differences exclude failures and unrun cases; inspect coverage before interpreting.")
    a_ok, b_ok = [a_rows[key] for key in paired], [b_rows[key] for key in paired]
    if a_kind == "retrieval":
        a_metrics, b_metrics = groups(a_ok), groups(b_ok)
        metrics = {key: _deltas(a_metrics[key], b_metrics[key]) for key in a_metrics.keys() & b_metrics.keys()}
        reviewed_overlap = None
    else:
        def reviewed(row):
            values = [row.get("review", {}).get(field) for field in REVIEW_FIELDS]
            return all(v in ("pass", "fail", "not_applicable") for v in values) and any(v in ("pass", "fail") for v in values)
        shared = {key for key in paired if reviewed(a_rows[key]) and reviewed(b_rows[key])}
        a_metrics = qa_metrics(a_ok, {key: a_rows[key]["review"] for key in shared})
        b_metrics = qa_metrics(b_ok, {key: b_rows[key]["review"] for key in shared})
        metrics, reviewed_overlap = _deltas(a_metrics, b_metrics), len(shared)
    return {
        "schema_version": 1, "kind": "retrieval" if a_kind == "retrieval" else "qa",
        "baseline_run_id": baseline.get("run_id"), "candidate_run_id": candidate.get("run_id"),
        "coverage": {"planned_pairs": expected, "successful_pairs": len(paired),
                     "baseline_attempted": len(a_rows), "candidate_attempted": len(b_rows),
                     "baseline_successful": sum(r["outcome"] == "ok" for r in a_rows.values()),
                     "candidate_successful": sum(r["outcome"] == "ok" for r in b_rows.values()),
                     "baseline_outcomes": dict(Counter(r["outcome"] for r in a_rows.values())),
                     "candidate_outcomes": dict(Counter(r["outcome"] for r in b_rows.values()))},
        "paired_case_ids": sorted({a_rows[key]["id"] for key in paired}),
        "paired_latency_seconds": {"baseline": latency(r["seconds"] for r in a_ok),
                                   "candidate": latency(r["seconds"] for r in b_ok)},
        "request_configuration": {
            "baseline": {"top_k": baseline.get("configuration", {}).get("top_k", 5), "retrieval_modes": a_modes},
            "candidate": {"top_k": candidate.get("configuration", {}).get("top_k", 5), "retrieval_modes": b_modes},
        },
        "human_review_overlap": reviewed_overlap,
        "human_review_quality": None if a_kind == "retrieval" else {"baseline": a_metrics["quality"], "candidate": b_metrics["quality"]},
        "status_distribution": None if a_kind == "retrieval" else {"baseline": a_metrics["status_distribution"], "candidate": b_metrics["status_distribution"]},
        "metrics": metrics,
        "changed_server_setting_names": changed,
        "run_errors_present": bool(baseline.get("run_error") or candidate.get("run_error")),
        "security_failures_present": (baseline.get("run_error") == "fixture_drift"
                                      or candidate.get("run_error") == "fixture_drift"
                                      or any(r["outcome"] in {"security_failure", "fixture_drift"}
                                             for r in [*a_rows.values(), *b_rows.values()])),
        "warnings": warnings,
        "interpretation": "Descriptive paired differences only; no automatic tuning, winner selection or significance claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot", help="Print allowlisted settings from this process; does not contact the server")
    compare = sub.add_parser("compare", help="Compare saved reports offline")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "snapshot":
            from rag.config import get_settings
            result = configuration_snapshot(get_settings())
        else:
            result = compare_reports(read_json(args.baseline), read_json(args.candidate))
    except (ValueError, TypeError, KeyError, OSError):
        parser.error("Invalid configuration or saved report; inspect the inputs locally")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
