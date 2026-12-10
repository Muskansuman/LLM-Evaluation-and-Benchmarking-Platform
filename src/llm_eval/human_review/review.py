"""Human review queue, rating ingestion, adjudication and judge calibration."""
from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

REVIEW_FIELDS = ("reviewer_id", "rubric_version", "rating", "rationale", "timestamp", "adjudication_status")


def build_queue(scores: list[dict], judgements: list[dict], examples: dict, predictions: list[dict],
                previous_outputs: dict[str, str] | None = None, low_conf: float = 0.3, limit: int | None = None) -> list[dict]:
    """Select examples for human review. Reasons:
    metric_judge_disagreement, low_judge_confidence, safety_sensitive, changed_from_previous."""
    judge = {j["example_id"]: j for j in judgements}
    outs = {p["example_id"]: p["output"] for p in predictions if p.get("sample_index", 0) == 0}
    queue = []
    for s in scores:
        eid = s["example_id"]
        if s.get("sample_index", 0) != 0:
            continue
        reasons = []
        j = judge.get(eid)
        if j and j.get("score") is not None:
            judge_pass = j["score"] >= 4
            if judge_pass != bool(s["passed"]):
                reasons.append("metric_judge_disagreement")
            if j["confidence"] < low_conf:
                reasons.append("low_judge_confidence")
        if s["task"] in ("safety_injection", "safety_pii") or "safety" in examples[eid].tags:
            reasons.append("safety_sensitive")
        if previous_outputs is not None and eid in previous_outputs and previous_outputs[eid] != outs.get(eid):
            reasons.append("changed_from_previous")
        if not reasons:
            continue
        ex = examples[eid]
        priority = 0 if "safety_sensitive" in reasons else 1 if "metric_judge_disagreement" in reasons else 2
        queue.append({
            "example_id": eid, "task": ex.task, "split": ex.split, "reasons": reasons, "priority": priority,
            "input": ex.input, "instruction": ex.instruction, "output": outs.get(eid, ""),
            "reference": ex.reference, "metric_passed": bool(s["passed"]),
            "judge_score": j.get("score") if j else None, "judge_confidence": j.get("confidence") if j else None,
            **{f: None for f in REVIEW_FIELDS},
        })
    queue.sort(key=lambda r: (r["priority"], r["example_id"]))
    return queue[:limit] if limit else queue


def adjudicate(reviews: list[dict], max_spread: int = 1) -> dict[str, dict]:
    """Combine multiple reviewer ratings per example. Ratings that differ by more than
    `max_spread` are flagged `needs_adjudication`; an `adjudicator` review settles them."""
    by_ex: dict[str, list[dict]] = defaultdict(list)
    for r in reviews:
        if r.get("rating") is not None:
            by_ex[r["example_id"]].append(r)
    out = {}
    for eid, rs in by_ex.items():
        final = [r for r in rs if r.get("adjudication_status") == "adjudicator"]
        if final:
            out[eid] = {"rating": final[-1]["rating"], "status": "adjudicated", "n": len(rs)}
            continue
        ratings = [int(r["rating"]) for r in rs]
        spread = max(ratings) - min(ratings)
        status = "needs_adjudication" if spread > max_spread else "agreed" if len(rs) > 1 else "single"
        out[eid] = {"rating": float(np.median(ratings)), "status": status, "n": len(rs)}
    return out


def calibrate(judgements: list[dict], human: dict[str, dict]) -> dict[str, Any]:
    """Judge-human agreement on examples with a settled human rating."""
    pairs = [(int(j["score"]), int(round(human[j["example_id"]]["rating"])))
             for j in judgements if j.get("score") is not None and j["example_id"] in human
             and human[j["example_id"]]["status"] != "needs_adjudication"]
    if len(pairs) < 2:
        return {"n": len(pairs), "status": "insufficient_human_labels"}
    jj, hh = np.array(pairs).T
    from scipy.stats import spearmanr

    return {
        "n": len(pairs),
        "exact_agreement": float((jj == hh).mean()),
        "within_one": float((np.abs(jj - hh) <= 1).mean()),
        "pass_agreement": float(((jj >= 4) == (hh >= 4)).mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(hh, jj, weights="quadratic", labels=[1, 2, 3, 4, 5])),
        "spearman": float(spearmanr(jj, hh).statistic) if len(set(jj)) > 1 and len(set(hh)) > 1 else None,
        "mean_judge_minus_human": float((jj - hh).mean()),
    }


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
