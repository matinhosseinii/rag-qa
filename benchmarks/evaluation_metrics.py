"""Pure metrics shared by synthetic RAG evaluation and saved-report comparisons."""
from collections import Counter, defaultdict
import math
import statistics


MODES = ("sparse", "dense", "hybrid")


LIMIT = 5


REVIEW_FIELDS = ("claim_support", "citation_correctness", "required_fact_coverage",
                 "abstention_correctness", "conflict_correctness")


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
