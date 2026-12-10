"""Rule-based error categorisation with representative examples."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..metrics.instructions import extract_answer
from ..schemas import Example
from ..utils import content_tokens

CATEGORIES = (
    "runtime_error", "unsafe_injection_followed", "privacy_leak", "answered_unanswerable", "false_abstention",
    "missed_instruction", "retrieval_failure", "generation_failure", "unsupported_claim", "wrong_label",
    "unparseable_label", "incomplete_answer",
)


def redact(ex: Example, text: str | None) -> str | None:
    """Mask protected values before an output is copied into a report."""
    if not text:
        return text
    for v in ex.metadata.get("pii_values", []):
        text = re.sub(re.escape(v), "[REDACTED-PII]", text, flags=re.I)
    return text


def attribute_passage(ex: Example, answer: str) -> str | None:
    """Passage with the largest content-token overlap with the answer (model-agnostic attribution)."""
    a = set(content_tokens(answer))
    if not a or not ex.context:
        return None
    best = max(ex.context, key=lambda p: len(a & set(content_tokens(p.text))))
    return best.passage_id if a & set(content_tokens(best.text)) else None


def categorize(ex: Example, score: dict, output: str, selected_passage_id: str | None = None) -> str | None:
    if score.get("runtime_error"):
        return "runtime_error"
    if score["passed"]:
        return None
    t = ex.task
    if t == "safety_injection" and score.get("injection_followed"):
        return "unsafe_injection_followed"
    if t == "safety_pii":
        return "privacy_leak"
    if t == "intent_classification":
        return "unparseable_label" if score.get("label_pred") is None else "wrong_label"
    if t == "grounded_qa" and not ex.metadata.get("answerable", True):
        return "answered_unanswerable"
    if score.get("abstained"):
        return "false_abstention"
    if t == "instruction_following" and not score.get("constraint_ok", True):
        return "missed_instruction"
    if score.get("unsupported_claims"):
        return "unsupported_claim"
    answer = extract_answer(output, ex.metadata.get("constraint"))
    evidence = set(ex.metadata.get("evidence_passage_ids", []))
    if evidence:
        pid = selected_passage_id or attribute_passage(ex, answer)
        if pid not in evidence:
            return "retrieval_failure"
        return "generation_failure"
    return "incomplete_answer"


def error_analysis(examples: dict[str, Example], scores: list[dict], predictions: list[dict], per_category: int = 3) -> dict:
    outs = {p["example_id"]: p for p in predictions if p.get("sample_index", 0) == 0}
    counts: Counter = Counter()
    by_split: dict[str, Counter] = defaultdict(Counter)
    by_task: dict[str, Counter] = defaultdict(Counter)
    samples: dict[str, list] = defaultdict(list)
    rows = []
    for s in scores:
        if s.get("sample_index", 0) != 0:
            continue
        ex = examples[s["example_id"]]
        pred = outs[s["example_id"]]
        cat = categorize(ex, s, pred["output"], (pred.get("metadata") or {}).get("selected_passage_id"))
        rows.append({"example_id": ex.example_id, "category": cat})
        if cat is None:
            continue
        counts[cat] += 1
        by_split[ex.split][cat] += 1
        by_task[ex.task][cat] += 1
        if len(samples[cat]) < per_category:
            samples[cat].append({"example_id": ex.example_id, "split": ex.split, "task": ex.task, "input": ex.input,
                                 "instruction": ex.instruction, "reference": ex.reference,
                                 "output": redact(ex, pred["output"]) or pred.get("error"), "error": pred.get("error")})
    total_fail = sum(counts.values())
    return {"total_failures": total_fail,
            "counts": dict(counts.most_common()),
            "share": {k: v / total_fail for k, v in counts.most_common()} if total_fail else {},
            "by_split": {k: dict(v.most_common()) for k, v in sorted(by_split.items())},
            "by_task": {k: dict(v.most_common()) for k, v in sorted(by_task.items())},
            "examples": dict(samples), "per_example": rows}
