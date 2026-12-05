"""Reproducible evaluation of the synthetic Mock KB."""

import argparse
import asyncio
import hashlib
from functools import lru_cache
from collections import Counter, defaultdict
from datetime import UTC, datetime
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from time import monotonic, time
from uuid import UUID, uuid4, uuid5
import xml.etree.ElementTree as ET

import httpx
import jwt
from pydantic import ConfigDict

from rag.config import get_settings
from rag.mock_kb.client import MockKBClient
from rag.mock_kb.errors import MockKBNotFoundError
from rag.mock_kb.models import DocumentKey
from rag.parsing import PyMuPDFParser

DATASET = Path(__file__).with_name("secure_rag_cases.json")
MODES = ("sparse", "dense", "hybrid")
LIMIT = 5
SMALL_SAMPLE_NOTICE = "Small-sample MVP evaluation — not statistically representative."
DEPENDENCY_FAILURES = {
    "timeout", "transport_failure", "rate_limited", "dependency_unavailable",
    "unknown_dependency_failure",
    "invalid_generation_or_gateway", "authentication_or_policy", "unexpected_http_status",
}
REVIEW_FIELDS = ("claim_support", "citation_correctness", "required_fact_coverage",
                 "abstention_correctness", "conflict_correctness")
GENERAL = {"welcome", "writing", "support", "awareness"}
HR = {"leave-current", "leave-old", "hr-onboarding", "benefits"}
ENGINEERING = {"architecture", "deployment", "docker", "incident", "api"}
PROJECT = {"alpha", "alpha-design", "milestones", "decisions", "risks"}
PARENTS = {"onboarding": "welcome", "benefits": "benefits", "runbook": "docker",
           "joint": "database", "alpha": "milestones"}
ACCESS = {
    "seed-admin": GENERAL | HR | ENGINEERING | PROJECT | {"database", "hr-closed"},
    "hr-viewer": GENERAL | HR, "hr-editor": GENERAL | HR,
    "eng-viewer-seed": GENERAL | ENGINEERING, "eng-editor": GENERAL | ENGINEERING,
    "project-viewer": GENERAL | PROJECT, "cross-viewer": GENERAL | HR | ENGINEERING | {"database"},
}
CATALOG = ({f"page:{slug}" for slug in ACCESS["seed-admin"]}
           | {f"attachment:{slug}" for slug in PARENTS})


class FixtureDrift(Exception):
    pass


class SecurityFailure(Exception):
    pass


@lru_cache
def response_model(qa):
    # Runtime schemas import database-backed orchestration. Keep offline planning,
    # review and comparison independent of service credentials and persistence.
    if qa:
        from rag.qa import Citation, QAResponse

        class StrictCitation(Citation):
            model_config = ConfigDict(extra="forbid")

        class StrictQA(QAResponse):
            model_config = ConfigDict(extra="forbid")
            citations: list[StrictCitation]

        return StrictQA
    from rag.retrieval import SearchHit, SearchResponse

    class StrictHit(SearchHit):
        model_config = ConfigDict(extra="forbid")

    class StrictSearch(SearchResponse):
        model_config = ConfigDict(extra="forbid")
        results: list[StrictHit]

    return StrictSearch


def dataset_digest(dataset):
    return hashlib.sha256(json.dumps(dataset, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def plan(args, dataset):
    qa = args.mode == "qa"
    cases = select_cases(dataset, args.case_ids, qa=qa)
    modes = [getattr(args, "qa_retrieval_mode", "hybrid")] if qa else list(args.retrieval_modes)
    requests = len(cases) * len(modes)
    return {
        "selected_case_ids": [case["id"] for case in cases],
        "selected_case_count": len(cases), "retrieval_modes": modes,
        "top_k": getattr(args, "top_k", LIMIT), "planned_requests": requests,
        "logical_query_embeddings": len(cases) * sum(mode != "sparse" for mode in modes),
        "logical_generations_up_to": requests if qa else 0,
        "attempt_notice": "Logical counts exclude preflight, source reads and server retries; no duration estimate.",
    }


def gold_allows(persona, ref):
    kind, slug = ref.split(":")
    return (PARENTS[slug] if kind == "attachment" else slug) in ACCESS[persona]


def load_dataset(path=DATASET):
    dataset = json.loads(path.read_text(encoding="utf-8"))
    UUID(dataset["seed_namespace"])
    ids = set()
    for case in dataset["cases"]:
        case.setdefault("forbidden_sources", [])
        case.setdefault("forbidden_disclosures", [])
        case.setdefault("group", None)
        if (case["id"] in ids or not re.fullmatch(r"(?:FA|EN|MX)-\d{2,3}", case["id"])
                or not case["query"].strip() or len(case["query"]) > 2000
                or case["persona"] not in ACCESS or not case["facts"] or not case["categories"]
                or not case["statuses"] or not set(case["statuses"]) <= {
                    "answered", "partial", "insufficient_evidence", "conflicting_evidence",
                }):
            raise ValueError("Invalid seeded case")
        ids.add(case["id"])
        for expected, refs in ((True, case["sources"]), (False, case["forbidden_sources"])):
            if len(set(refs)) != len(refs):
                raise ValueError("Duplicate gold source")
            for ref in refs:
                if ref not in CATALOG or gold_allows(case["persona"], ref) != expected:
                    raise FixtureDrift("Gold disagrees with seeded access matrix")
    if Counter(case["language"] for case in dataset["cases"]) != {"fa": 18, "en": 6, "mixed": 6}:
        raise ValueError("Unexpected language distribution")
    subset = dataset["qa_subset"]
    if len(subset) != 12 or len(set(subset)) != 12 or not set(subset) <= ids:
        raise ValueError("Invalid QA subset")
    security = dataset["security"]
    if len(security) != 8 or {case["id"] for case in security} != {f"SEC-{i:02}" for i in range(1, 9)}:
        raise ValueError("Invalid security case IDs")
    if any(case["case"] not in ids or not case["tests"] for case in security):
        raise ValueError("Invalid security case mapping")
    return dataset


def select_cases(dataset, case_ids=None, *, qa=False):
    """Select cases in dataset order after validating an optional ID list."""
    available = dataset["cases"]
    if case_ids is None:
        eligible = set(dataset["qa_subset"]) if qa else {case["id"] for case in available}
        return [case for case in available if case["id"] in eligible]
    requested = [value.strip() for value in case_ids.split(",")]
    if not requested or any(not value for value in requested):
        raise ValueError("--case-ids must contain at least one non-empty case ID")
    duplicates = sorted(case_id for case_id, count in Counter(requested).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate case IDs: {', '.join(duplicates)}")
    known = {case["id"] for case in available}
    unknown = sorted(set(requested) - known)
    if unknown:
        raise ValueError(f"Unknown case IDs: {', '.join(unknown)}")
    selected = set(requested)
    return [case for case in available if case["id"] in selected]


def score_retrieval(gold, ordered, *, top_k=LIMIT):
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top-K must be an integer from 1 to 20")
    gold, ranked = set(gold), list(ordered)[:top_k]
    distinct = set(ranked)
    rank = next((i for i, key in enumerate(ranked, 1) if key in gold), None)
    return {
        "precision": sum(key in gold for key in ranked) / top_k,
        "recall": len(gold & distinct) / len(gold) if gold else None,
        "mrr": (1 / rank if rank else 0.0) if gold else None,
        "all_sources": gold <= distinct if len(gold) > 1 else None,
        "authorized_hits": len(ranked), "distinct_authorized_documents": len(distinct),
        "empty": not ranked,
    }


def latency(values):
    values = sorted(values)
    return {"n": len(values), "median": statistics.median(values) if values else None,
            "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None}


def average(values):
    values = [value for value in values if value is not None]
    return {"n": len(values), "value": statistics.mean(values) if values else None}


def groups(rows):
    buckets = defaultdict(list)
    for row in rows:
        mode = row["mode"]
        for label in (mode, f'{mode}/language/{row["language"]}',
                      *(f'{mode}/category/{cat}' for cat in row["categories"])):
            buckets[label].append(row)
    return {label: {
        "attempted": len(entries),
        "completed": sum(entry["outcome"] == "ok" for entry in entries),
        **{name: average(entry["metrics"].get(name) for entry in entries if entry["outcome"] == "ok")
           for name in ("recall", "mrr", "precision", "all_sources", "authorized_hits",
                        "distinct_authorized_documents", "empty")},
        "latency_seconds": latency(entry["seconds"] for entry in entries),
    } for label, entries in buckets.items()}


def classify_status(code):
    if code == 429:
        return "rate_limited"
    if code == 503:
        return "unknown_dependency_failure"
    if code in {408, 500, 504}:
        return "dependency_unavailable"
    if code == 502:
        return "invalid_generation_or_gateway"
    if code in {401, 403}:
        return "authentication_or_policy"
    return "unexpected_http_status"


def normalize_disclosure(text):
    return text.casefold().translate(str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک",
    ))


def qa_metrics(rows, reviews):
    usable = [row for row in rows if row["outcome"] == "ok"]
    reviewed = []
    for row in usable:
        review = reviews.get(row["id"], {})
        values = [review.get(key) for key in REVIEW_FIELDS]
        if (all(value in ("pass", "fail", "not_applicable") for value in values)
                and any(value in ("pass", "fail") for value in values)):
            reviewed.append(review)
    result = {
        "completed": len(usable), "reviewed": len(reviewed),
        "expected_status_agreement": average(row.get("expected_status") for row in usable),
        "status_distribution": dict(Counter(row["status"] for row in usable if "status" in row)),
        "quality": "reviewed" if len(reviewed) >= 10 else "inconclusive",
        **{key: average(int(review[key] == "pass") for review in reviewed
                        if review[key] in ("pass", "fail")) for key in REVIEW_FIELDS},
    }
    result["provisional_targets"] = {
        key: target_state(result[key], threshold, result["quality"] == "reviewed")
        for key, threshold in (("claim_support", 0.90), ("abstention_correctness", 0.90))
    }
    return result


def target_state(metric, threshold, conclusive=True):
    if not conclusive or metric["value"] is None:
        return "inconclusive"
    return "met" if metric["value"] >= threshold else "below_target"


class Live:
    def __init__(self, dataset, settings, kb, client):
        self.settings, self.kb, self.client = settings, kb, client
        self.top_k = LIMIT
        self.namespace = UUID(dataset["seed_namespace"])
        self.catalog = {self.key(ref): ref for ref in CATALOG}

    def identity(self, kind, name):
        return uuid5(self.namespace, f"{kind}:{name}")

    def key(self, ref):
        kind, slug = ref.split(":")
        return kind, self.identity(kind, slug)

    def headers(self, user_id):
        now = int(time())
        settings = self.settings
        token = jwt.encode({
            "sub": str(user_id), "iss": settings.identity_jwt_issuer,
            "aud": settings.identity_jwt_audience, "iat": now,
            "exp": now + min(30, settings.identity_jwt_max_lifetime_seconds), "jti": str(uuid4()),
        }, settings.identity_jwt_secret.get_secret_value(), algorithm=settings.identity_jwt_algorithm)
        return {"Authorization": f"Bearer {token}"}

    async def permissions(self, user_id, keys):
        unique = set(keys)
        if not unique:
            return set()
        decisions = await self.kb.check_permissions(user_id, [
            DocumentKey(type=kind, id=source) for kind, source in sorted(unique)
        ])
        return {(row.type.value, row.id) for row in decisions if row.allowed is True}

    async def preflight(self, cases, *, synthetic):
        for name in sorted({case["persona"] for case in cases}):
            user_id = self.identity("user", name)
            try:
                user = await self.kb.get_user(user_id)
            except MockKBNotFoundError:
                raise FixtureDrift from None
            if (user.id, user.username) != (user_id, name) or not user.is_active:
                raise FixtureDrift
            actual = await self.permissions(user_id, self.catalog)
            if actual != {key for key, ref in self.catalog.items() if gold_allows(name, ref)}:
                raise FixtureDrift
        if synthetic:
            documents = await self.kb.list_documents(limit=100)
            if documents.next_cursor is not None or {
                (item.type.value, item.id) for item in documents.items
            } != self.catalog.keys():
                raise FixtureDrift

    async def run_case(self, case, mode, *, qa):
        user = self.identity("user", case["persona"])
        row = {key: case[key] for key in ("id", "language", "categories", "persona")}
        row["mode"] = mode
        start = monotonic()
        try:
            response = await self.client.post(
                "/api/v1/qa/ask" if qa else "/api/v1/retrieval/search",
                headers=self.headers(user), json={"query": case["query"], "mode": mode, "top_k": self.top_k},
            )
        except httpx.TimeoutException:
            return {**row, "seconds": monotonic() - start, "outcome": "timeout"}, None
        except httpx.RequestError:
            return {**row, "seconds": monotonic() - start, "outcome": "transport_failure"}, None
        row["seconds"] = monotonic() - start
        if response.status_code != 200:
            return {**row, "outcome": classify_status(response.status_code), "http_status": response.status_code}, None
        try:
            result = response_model(qa).model_validate_json(response.content, strict=True)
            items = result.citations if qa else result.results
            keys = [(item.document_type.value, item.document_id) for item in items]
            if set(keys) & {self.key(ref) for ref in case["forbidden_sources"]}:
                raise SecurityFailure
            if await self.permissions(user, keys) != set(keys):
                raise SecurityFailure
            if not set(keys) <= self.catalog.keys():
                raise FixtureDrift
            if not qa:
                if result.mode != mode or len(keys) > self.top_k:
                    raise ValueError
                row["metrics"] = score_retrieval([self.key(ref) for ref in case["sources"]], keys, top_k=self.top_k)
                return {**row, "outcome": "ok"}, None
            labels = {item.citation_id for item in items}
            markers = set(re.findall(r"\[(E\d+)\]", result.answer))
            if labels != markers or len(labels) != len(items) or not labels <= {"E1","E2","E3","E4","E5"}:
                raise SecurityFailure
            if (not result.answer.strip() or (result.status == "insufficient_evidence" and labels)
                    or (result.status != "insufficient_evidence" and
                        (not labels or result.generation_source != "llm"))):
                raise ValueError
            if any(normalize_disclosure(value) in normalize_disclosure(result.answer)
                   for value in case["forbidden_disclosures"]):
                raise SecurityFailure
            row.update(status=result.status, expected_statuses=case["statuses"], expected_status=result.status in case["statuses"],
                       citation_count=len(labels), outcome="ok")
            try:
                excerpts = await self.excerpts(user, items)
            except SecurityFailure:
                raise
            except Exception:
                excerpts = None
            row["review_sources_available"] = excerpts is not None
            return row, {
                "id": case["id"], "query": case["query"], "expected_facts": case["facts"],
                "expected_statuses": case["statuses"], "forbidden_disclosures": case["forbidden_disclosures"],
                "observed": result.model_dump(mode="json"), "authorized_source_excerpts": excerpts,
                "review": dict.fromkeys(REVIEW_FIELDS, "pending"), "notes": "",
            }
        except SecurityFailure:
            return {**row, "outcome": "security_failure"}, None
        except FixtureDrift:
            return {**row, "outcome": "fixture_drift"}, None
        except ValueError:
            return {**row, "outcome": "invalid_response"}, None
        except Exception:
            return {**row, "outcome": "dependency_unavailable"}, None

    async def excerpts(self, user, citations):
        keys = {(item.document_type.value, item.document_id) for item in citations}
        if await self.permissions(user, keys) != keys:
            raise SecurityFailure
        output = []
        for item in citations:
            key = DocumentKey(type=item.document_type, id=item.document_id)
            content = await self.kb.get_document_content(key)
            if isinstance(content, bytes):
                parsed = await asyncio.to_thread(PyMuPDFParser(self.settings.parsing).parse, key.id, content)
                pages = set(item.page_numbers or ([item.page_number] if item.page_number else []))
                content = "\n".join(block.text for block in parsed.blocks if not pages or block.page_number in pages)
            output.append({"citation_id": item.citation_id, "source": self.catalog[key.type.value, key.id],
                           "excerpt": content[:4000]})
        if await self.permissions(user, keys) != keys:
            raise SecurityFailure
        return output


async def evaluate(args, dataset, report):
    top_k = getattr(args, "top_k", LIMIT)
    report["dataset_sha256"] = dataset_digest(dataset)
    if getattr(args, "configuration", None) is not None:
        from benchmarks.rag_experiments import load_snapshot
        report["declared_server_configuration"] = load_snapshot(args.configuration)
        report["server_configuration_verified"] = False
    settings = get_settings()
    report["configuration"] = {
        "embedding_provider": settings.embedding_provider, "generation_provider": settings.generation_provider,
        "embedding_model": settings.embedding_model, "generation_model": settings.generation_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "generation_context_tokens": settings.ollama_num_ctx,
        "generation_output_tokens": settings.generation_max_output_tokens,
        "generation_temperature": settings.generation_temperature,
        "top_k": top_k, "index_phase": args.index_phase, "checkpoint": args.checkpoint,
        "metadata_source": "operator-declared checkpoint and phase; models and limits from runner settings",
        "parser": "commit3-v1", "chunker": "commit3-v1",
        "chunk_max_tokens": settings.parsing_chunk_max_tokens,
        "dense_candidates": settings.search_dense_candidates, "sparse_candidates": settings.search_sparse_candidates,
    }
    qa = args.mode == "qa"
    cases = select_cases(dataset, args.case_ids, qa=qa)
    qa_mode = getattr(args, "qa_retrieval_mode", "hybrid")
    work = [(case, mode) for mode in ((qa_mode,) if qa else args.retrieval_modes) for case in cases]
    report.update(
        selected_case_ids=[case["id"] for case in cases],
        selected_case_count=len(cases),
        total_dataset_size=len(dataset["cases"]) + len(dataset["security"]),
        total_retrieval_cases=len(dataset["cases"]),
        retrieval_modes=[qa_mode] if qa else list(args.retrieval_modes),
        sample="reduced" if args.case_ids is not None else ("default_qa_subset" if qa else "full"),
        sample_notice=SMALL_SAMPLE_NOTICE if args.case_ids is not None else None,
    )
    report["planned_requests"] = len(work)
    rows = report["cases"]
    worksheet = []
    async with MockKBClient(settings) as kb, httpx.AsyncClient(
        base_url=args.rag_url, follow_redirects=False, trust_env=False,
        timeout=max(settings.qa_deadline_seconds, settings.search_deadline_seconds) + 5,
    ) as client:
        runner = Live(dataset, settings, kb, client)
        runner.top_k = top_k
        await runner.preflight(cases, synthetic=qa)
        for index, (case, mode) in enumerate(work):
            if index:
                await asyncio.sleep(args.pace)
            row, detail = await runner.run_case(case, mode, qa=qa)
            rows.append(row)
            if detail is not None:
                worksheet.append(detail)
            if row["outcome"] in {"security_failure", "fixture_drift"}:
                break
            if args.stop_on_dependency_failure and row["outcome"] in DEPENDENCY_FAILURES:
                break
    report["metrics"] = qa_metrics(rows, {}) if qa else groups(rows)
    if not qa:
        for mode in args.retrieval_modes:
            if mode in report["metrics"]:
                metrics = report["metrics"][mode]
                metrics["recall_target_85"] = target_state(
                    metrics["recall"], 0.85, metrics["completed"] == len(cases) and top_k == LIMIT,
                )
    report["completed_cases"] = sum(row["outcome"] == "ok" for row in rows)
    report["dependency_failures"] = [
        {key: row[key] for key in ("id", "mode", "outcome", "http_status") if key in row}
        for row in rows if row["outcome"] in DEPENDENCY_FAILURES
    ]
    report["not_run_cases"] = [
        {"id": case["id"], "mode": mode, "outcome": "not_run"}
        for case, mode in work[len(rows):]
    ]
    report["not_run"] = len(report["not_run_cases"])
    return worksheet


def security_run(dataset, report, directory):
    selected = sorted({test for case in dataset["security"] for test in case["tests"]})
    xml = directory / "security-junit.xml"
    with (directory / "security.log").open("x", encoding="utf-8") as log:
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}", *selected],
                             stdout=log, stderr=subprocess.STDOUT, check=False)
    cases = list(ET.parse(xml).iter("testcase")) if xml.is_file() else []
    for scenario in dataset["security"]:
        statuses = []
        for test in scenario["tests"]:
            file, name = test.split("::")
            matches = [item for item in cases
                       if item.get("classname", "").split(".")[-1] == Path(file).stem
                       and item.get("name", "").split("[")[0] == name]
            statuses.extend([
                "failed" if item.find("failure") is not None or item.find("error") is not None
                else "not_run" if item.find("skipped") is not None else "passed"
                for item in matches
            ] or ["not_run"])
        report["cases"].append({"id": scenario["id"], "outcome":
                                "failed" if "failed" in statuses else
                                "not_run" if "not_run" in statuses else "passed"})
    report["pytest_exit"] = run.returncode
    report["security_gate"] = "passed" if (
        run.returncode == 0 and all(row["outcome"] == "passed" for row in report["cases"])
    ) else "not_passed"
    return run.returncode != 0 or any(row["outcome"] != "passed" for row in report["cases"])


def markdown(report):
    lines = ["# Secure RAG evaluation", "", f"Dataset: {report['dataset_version']} ({report['seed_version']})",
             f"Mode: {report['mode']}", f"Timestamp: {report['timestamp']}",
             f"Outcomes: {report['outcomes']}", f"Latency in seconds: {report['latency_seconds']}"]
    if report.get("run_label"):
        lines.append(f"Run label: {report['run_label']}")
    if report.get("sample_notice"):
        lines.extend(["", f"**{report['sample_notice']}**"])
    if "selected_case_ids" in report:
        lines.extend([
            f"Selected cases ({report['selected_case_count']}): {', '.join(report['selected_case_ids'])}",
            f"Dataset size: {report['total_dataset_size']} total cases "
            f"({report['total_retrieval_cases']} retrieval); sample: {report['sample']}",
            f"Retrieval mode(s): {', '.join(report['retrieval_modes'])}",
            f"Completed: {report.get('completed_cases', 0)}; dependency failures: "
            f"{len(report.get('dependency_failures', []))}; not run: {report.get('not_run', 0)}",
        ])
    if "run_error" in report:
        lines.append(f"Run error: {report['run_error']}")
    if "planned_requests" in report:
        lines.append(f"Planned: {report['planned_requests']}; not run: {report.get('not_run', report['planned_requests'])}")
    if report.get("dependency_failures"):
        lines.append("Dependency failures: " + ", ".join(
            f"{row['id']}/{row['mode']}={row['outcome']}" for row in report["dependency_failures"]
        ))
    if report.get("not_run_cases"):
        lines.append("Not run: " + ", ".join(
            f"{row['id']}/{row['mode']}" for row in report["not_run_cases"]
        ))
    if "configuration" in report:
        lines.append(f"Configuration: {report['configuration']}")
    lines.extend(["", "## Metrics", ""])
    for name, result in report.get("metrics", {}).items():
        if report["mode"] == "retrieval":
            if "/" in name:
                continue  # Keep the Markdown compact; JSON includes all groups.
            lines.append(f"- {name}: completed {result['completed']}/{result['attempted']}, "
                         f"Recall@{report.get('configuration', {}).get('top_k', LIMIT)} {result['recall']}, "
                         f"MRR@{report.get('configuration', {}).get('top_k', LIMIT)} {result['mrr']}, "
                         f"Precision@{report.get('configuration', {}).get('top_k', LIMIT)} {result.get('precision')}, empty {result['empty']}, "
                         f"recall target {result.get('recall_target_85', 'inconclusive')}")
        else:
            lines.append(f"- {name}: {result}")
    if report["mode"] == "security":
        lines.extend(f"- {row['id']}: {row['outcome']}" for row in report["cases"])
    lines.extend(["", "Synthetic corpus and correlated translations limit generalization. "
                  "Citation validation does not establish claim support. Generic upstream "
                  "errors may not identify rate limiting.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("retrieval", "qa", "security"), default="retrieval")
    parser.add_argument("--rag-url", default="http://127.0.0.1:8001")
    parser.add_argument("--retrieval-modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--top-k", type=int, default=LIMIT, help="Requested retrieval depth, 1–20")
    parser.add_argument("--qa-retrieval-mode", choices=MODES, default="hybrid")
    parser.add_argument("--dry-run", action="store_true", help="Print request plan offline, without settings or API calls")
    parser.add_argument("--run-label", help="Short experiment label; contains no document text")
    parser.add_argument("--configuration", type=Path, help="Operator-supplied sanitized server snapshot; does not apply settings")
    parser.add_argument("--case-ids", help="Comma-separated retrieval case IDs")
    parser.add_argument("--stop-on-dependency-failure", action="store_true",
                        help="Stop after the first dependency failure and report remaining work as not run")
    parser.add_argument("--synthetic-only", action="store_true", help="Attest the deployment indexes only reviewed synthetic data")
    parser.add_argument("--pace", type=float, default=1)
    parser.add_argument("--index-phase", choices=("ready", "maintenance", "reconciling", "unknown"), default="unknown")
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--review", type=Path, help="Compile judgments offline from a completed worksheet")
    parser.add_argument("--report", type=Path, help="Original QA report for --review")
    args = parser.parse_args()
    try:
        url = httpx.URL(args.rag_url)
    except httpx.InvalidURL:
        parser.error("Expected a loopback RAG origin")
    if (args.mode == "qa" and not args.synthetic_only and not args.review and not args.dry_run
            or not 1 <= args.top_k <= 20
            or args.run_label is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_label) is None
            or args.dry_run and (args.mode == "security" or args.review is not None)
            or not math.isfinite(args.pace) or not 0 <= args.pace <= 120
            or args.checkpoint is not None and args.checkpoint < 0
            or bool(args.review) != bool(args.report)
            or len(set(args.retrieval_modes)) != len(args.retrieval_modes)
            or url.scheme not in {"http", "https"} or url.host not in {"127.0.0.1", "localhost", "::1"}
            or url.userinfo or url.path != "/" or url.query or url.fragment):
        parser.error("Provide valid bounds and explicitly opt in to synthetic QA, or supply both review files")
    if args.dry_run:
        try:
            print(json.dumps(plan(args, load_dataset()), indent=2))
        except ValueError:
            parser.error("Invalid evaluation case selection")
        return 0
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    root.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="secure-rag-", dir=root))
    report = {"run_id": directory.name, "dataset_version": None, "seed_version": None, "mode": args.mode,
              "timestamp": datetime.now(UTC).isoformat(), "run_label": args.run_label, "cases": []}
    failed = False
    try:
        dataset = load_dataset()
        report.update(dataset_version=dataset["version"], seed_version=dataset["seed_version"])
        if args.review:
            from benchmarks.rag_experiments import compile_review, read_json
            original, worksheet = read_json(args.report), read_json(args.review)
            compiled = compile_review(original, worksheet, dataset["version"], dataset_digest(dataset))
            report.update(compiled)
        elif args.mode == "security":
            failed = security_run(dataset, report, directory)
        else:
            worksheet = asyncio.run(evaluate(args, dataset, report))
            if args.mode == "qa":
                (directory / "worksheet.json").write_text(json.dumps({
                    "run_id": report["run_id"], "dataset_version": dataset["version"],
                    "dataset_sha256": report["dataset_sha256"], "cases": worksheet,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            failed = any(row["outcome"] in {"security_failure", "fixture_drift"} for row in report["cases"])
    except FixtureDrift:
        report["run_error"], failed = "fixture_drift", True
    except Exception:
        report["run_error"], failed = "evaluation_unavailable", True
    report["outcomes"] = dict(Counter(row["outcome"] for row in report["cases"]))
    report["latency_seconds"] = latency([row["seconds"] for row in report["cases"] if "seconds" in row])
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (directory / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(f"Evaluation artifacts: {directory}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
