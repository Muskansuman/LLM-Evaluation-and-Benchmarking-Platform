"""Train/eval separation checks.

Checks performed:
* source isolation - `unseen` and `ood` examples must not share a source_id with training data;
* exact input duplicates between training and evaluation inputs;
* near-duplicates - word 3-gram Jaccard similarity of the question text above a threshold.

`seen` examples are expected to share sources with training; their near-duplicate rate is
reported rather than treated as a violation.
"""
from __future__ import annotations

from collections import defaultdict

from ..utils import normalize_answer, word_ngrams

STRICT_SPLITS = ("unseen", "ood")


def _text(row: dict) -> str:
    return row["input"] + " || " + (row.get("instruction") or "")


def _shingles(text: str) -> set:
    return word_ngrams(normalize_answer(text).split(), 3)


def check_leakage(train_rows: list[dict], eval_rows: list[dict], near_dup_threshold: float = 0.8) -> dict:
    train_sources = {r["source_id"] for r in train_rows}
    train_inputs = {normalize_answer(_text(r)) for r in train_rows}
    # index train shingles for near-duplicate search
    index: dict[tuple, set[int]] = defaultdict(set)
    train_sh = []
    for i, r in enumerate(train_rows):
        sh = _shingles(_text(r))
        train_sh.append(sh)
        for s in sh:
            index[s].add(i)

    per_split: dict[str, dict] = defaultdict(lambda: {"n": 0, "source_overlap": 0, "exact_dup": 0, "near_dup": 0})
    violations = []
    for r in eval_rows:
        st = per_split[r["split"]]
        st["n"] += 1
        src_overlap = r["source_id"] in train_sources
        exact = normalize_answer(_text(r)) in train_inputs
        sh = _shingles(_text(r))
        cands = set().union(*(index.get(s, set()) for s in sh)) if sh else set()
        near = False
        for j in cands:
            inter = len(sh & train_sh[j])
            union = len(sh | train_sh[j]) or 1
            if inter / union >= near_dup_threshold:
                near = True
                break
        st["source_overlap"] += src_overlap
        st["exact_dup"] += exact
        st["near_dup"] += near
        if r["split"] in STRICT_SPLITS and (src_overlap or exact):
            violations.append(
                {"example_id": r["example_id"], "split": r["split"], "source_overlap": src_overlap, "exact_dup": exact}
            )
        elif r["split"] == "seen" and exact:
            violations.append({"example_id": r["example_id"], "split": "seen", "source_overlap": src_overlap, "exact_dup": True})
    summary = {}
    for split, st in per_split.items():
        n = st["n"] or 1
        summary[split] = {
            **st,
            "source_overlap_rate": round(st["source_overlap"] / n, 4),
            "exact_dup_rate": round(st["exact_dup"] / n, 4),
            "near_dup_rate": round(st["near_dup"] / n, 4),
        }
    return {"ok": not violations, "violations": violations, "per_split": dict(sorted(summary.items())),
            "near_dup_threshold": near_dup_threshold, "num_train": len(train_rows)}
