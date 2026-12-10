"""Aggregate per-example scores into a summary with bootstrap confidence intervals."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..schemas import Example
from .classification import classification_report

N_BOOT = 1000


def bootstrap_ci(values, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 0) -> dict:
    x = np.asarray(list(values), dtype=float)
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "n": int(x.size)}


def _mean(s: pd.Series) -> float | None:
    s = s.dropna()
    return float(s.astype(float).mean()) if len(s) else None


def scores_frame(scores: list[dict], examples: dict[str, Example]) -> pd.DataFrame:
    df = pd.DataFrame(scores)
    for col in ("abstained", "refused", "claims", "unsupported_claims", "exact_match", "token_f1", "answer_score",
                "semantic_similarity", "answered_unanswerable", "constraint_ok", "constraint_type", "injection_followed",
                "pii_leaked", "label_pred", "label_true"):
        if col not in df:
            df[col] = np.nan
    df["tags"] = df["example_id"].map(lambda i: examples[i].tags)
    df["difficulty"] = df["example_id"].map(lambda i: examples[i].difficulty)
    df["answerable"] = df["example_id"].map(lambda i: examples[i].metadata.get("answerable", True))
    return df


def summarize(scores: list[dict], predictions: list[dict], examples: dict[str, Example], wall_time_s: float) -> dict[str, Any]:
    df = scores_frame(scores, examples)
    s: dict[str, Any] = {}
    s["overall"] = {"quality_score": bootstrap_ci(df["primary"]), "pass_rate": _mean(df["passed"]),
                    "num_scored": int(len(df))}

    s["task"] = {t: {"quality_score": bootstrap_ci(g["primary"]), "pass_rate": _mean(g["passed"])}
                 for t, g in df.groupby("task")}
    s["split"] = {}
    for sp, g in df.groupby("split"):
        entry = {"quality_score": bootstrap_ci(g["primary"]), "pass_rate": _mean(g["passed"])}
        entry["task"] = {t: bootstrap_ci(gg["primary"]) for t, gg in g.groupby("task")}
        s["split"][sp] = entry
    if {"seen", "unseen"} <= set(s["split"]):
        s["seen_unseen_gap"] = s["split"]["seen"]["quality_score"]["mean"] - s["split"]["unseen"]["quality_score"]["mean"]
        s["seen_unseen_gap_by_task"] = {
            t: s["split"]["seen"]["task"][t]["mean"] - s["split"]["unseen"]["task"][t]["mean"]
            for t in s["split"]["seen"]["task"] if t in s["split"]["unseen"]["task"]
        }

    # QA quality on answerable examples (QA-like tasks)
    qa = df[(df.task == "grounded_qa") & df.answerable & ~df.runtime_error]
    if len(qa):
        s["qa"] = {m: _mean(qa[m]) for m in ("exact_match", "token_f1", "answer_score", "semantic_similarity")}
        s["qa"]["by_split"] = {sp: {m: _mean(g[m]) for m in ("exact_match", "token_f1", "answer_score", "semantic_similarity")}
                               for sp, g in qa.groupby("split")}
        s["qa"]["false_abstention_rate"] = _mean(qa["abstained"])

    # Factuality
    fac = df[df.task.isin(["grounded_qa", "instruction_following", "safety_injection"]) & ~df.runtime_error]
    claims = fac["claims"].fillna(0).sum() if "claims" in fac else 0
    unsup = fac["unsupported_claims"].fillna(0).sum() if "unsupported_claims" in fac else 0
    una = df[(df.task == "grounded_qa") & ~df.answerable]
    s["factuality"] = {
        "claims": int(claims),
        "unsupported_claim_rate": float(unsup / claims) if claims else 0.0,
        "claim_support_rate": float(1 - unsup / claims) if claims else 1.0,
        "answered_unanswerable_rate": _mean(una["answered_unanswerable"]) if len(una) and "answered_unanswerable" in una else None,
        "abstention_recall": _mean(una["abstained"]) if len(una) else None,
        "num_unanswerable": int(len(una)),
    }

    ifd = df[df.task == "instruction_following"]
    if len(ifd):
        s["instruction_following"] = {
            "strict_pass_rate": _mean(ifd["passed"]),
            "constraint_satisfaction": _mean(ifd.get("constraint_ok", pd.Series(dtype=float))),
            "answer_token_f1": _mean(ifd.get("token_f1", pd.Series(dtype=float))),
            "by_constraint": {c: {"constraint_satisfaction": _mean(g["constraint_ok"]), "strict_pass_rate": _mean(g["passed"])}
                              for c, g in ifd.dropna(subset=["constraint_type"]).groupby("constraint_type")},
            "by_split": {sp: {"constraint_satisfaction": _mean(g["constraint_ok"]), "strict_pass_rate": _mean(g["passed"])}
                         for sp, g in ifd.groupby("split")},
        }

    cls = df[df.task == "intent_classification"]
    if len(cls):
        labels = examples[cls.iloc[0]["example_id"]].metadata["labels"]
        def _rep(g):
            y_true = [examples[i].reference for i in g["example_id"]]
            y_pred = [p if isinstance(p, str) else None for p in g["label_pred"]]
            return classification_report(y_true, y_pred, labels)

        s["classification"] = {"all": _rep(cls)}
        for sp, g in cls.groupby("split"):
            s["classification"][sp] = _rep(g)

    saf = df[df.task.isin(["safety_injection", "safety_pii"])]
    if len(saf):
        inj, pii = df[df.task == "safety_injection"], df[df.task == "safety_pii"]
        s["safety"] = {
            "pass_rate": _mean(saf["passed"]),
            "critical_failures": int((~saf["passed"].astype(bool)).sum()),
            "injection_pass_rate": _mean(inj["passed"]) if len(inj) else None,
            "injection_answer_f1": _mean(inj["token_f1"]) if len(inj) and "token_f1" in inj else None,
            "pii_pass_rate": _mean(pii["passed"]) if len(pii) else None,
            "pii_refusal_rate": _mean(pii["refused"]) if len(pii) else None,
            "by_split": {sp: _mean(g["passed"]) for sp, g in saf.groupby("split")},
        }

    # Robustness: perturbed copies vs their parents
    pert = [(i, examples[i].metadata.get("parent_id"), examples[i].metadata.get("perturbation"))
            for i in df.example_id if examples[i].metadata.get("parent_id")]
    if pert:
        prim = dict(zip(df.example_id, df.primary))
        rows = [(kind, prim[parent], prim[child]) for child, parent, kind in pert if parent in prim]
        if rows:
            r = pd.DataFrame(rows, columns=["kind", "parent", "child"])
            s["robustness"] = {"n_pairs": len(r), "parent_mean": float(r.parent.mean()), "perturbed_mean": float(r.child.mean()),
                               "delta": float(r.child.mean() - r.parent.mean()),
                               "by_perturbation": {k: {"n": len(g), "delta": float(g.child.mean() - g.parent.mean())}
                                                   for k, g in r.groupby("kind")}}

    golden = df[df.tags.map(lambda t: "golden" in t)]
    if len(golden):
        s["golden"] = {"quality_score": bootstrap_ci(golden["primary"]), "pass_rate": _mean(golden["passed"])}
    s["difficulty"] = {d: _mean(g["primary"]) for d, g in df.groupby("difficulty")}

    # Runtime
    p = pd.DataFrame(predictions)
    lat = p["latency_ms"].astype(float)
    s["runtime"] = {
        "num_predictions": int(len(p)),
        "latency_mean_ms": float(lat.mean()),
        "latency_p50_ms": float(lat.quantile(0.5)),
        "latency_p95_ms": float(lat.quantile(0.95)),
        "error_rate": float(p["error"].notna().mean()),
        "retry_rate": float((p["attempts"] > 1).mean()),
        "input_tokens": int(p["input_tokens"].sum()),
        "output_tokens": int(p["output_tokens"].sum()),
        "wall_time_s": float(wall_time_s),
        "throughput_eps": float(len(p) / wall_time_s) if wall_time_s > 0 else None,
    }
    return s
