"""Paired comparison of two runs on the same dataset version."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def paired_bootstrap(delta: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[idx].mean(axis=1)
    return {"mean": float(delta.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)),
            "p_le_zero": float((means <= 0).mean())}


def compare_runs(base: dict, cand: dict, max_examples: int = 5) -> dict[str, Any]:
    """`base`/`cand` are loaded runs (see registry.RunStore.load)."""
    if base["lineage"]["dataset"]["sha256"] != cand["lineage"]["dataset"]["sha256"]:
        raise ValueError("runs used different dataset versions; comparison would not be like-for-like")
    b = pd.DataFrame([s for s in base["scores"] if s.get("sample_index", 0) == 0]).set_index("example_id")
    c = pd.DataFrame([s for s in cand["scores"] if s.get("sample_index", 0) == 0]).set_index("example_id")
    common = b.index.intersection(c.index)
    b, c = b.loc[common], c.loc[common]
    delta = c["primary"].astype(float) - b["primary"].astype(float)
    out: dict[str, Any] = {
        "baseline_run": base["lineage"]["run_id"], "candidate_run": cand["lineage"]["run_id"],
        "n": int(len(common)),
        "baseline_quality": float(b["primary"].mean()), "candidate_quality": float(c["primary"].mean()),
        "delta": paired_bootstrap(delta.to_numpy()),
        "wins": int((delta > 1e-9).sum()), "losses": int((delta < -1e-9).sum()), "ties": int((delta.abs() <= 1e-9).sum()),
    }
    groups = {}
    for key in ("split", "task"):
        for g, idx in b.groupby(key).groups.items():
            d = delta.loc[idx].to_numpy()
            groups[f"{key}={g}"] = {"n": len(d), "baseline": float(b.loc[idx, "primary"].mean()),
                                    "candidate": float(c.loc[idx, "primary"].mean()), **paired_bootstrap(d)}
    out["groups"] = groups
    newly_failing = common[(b["passed"].astype(bool)) & (~c["passed"].astype(bool))]
    newly_fixed = common[(~b["passed"].astype(bool)) & (c["passed"].astype(bool))]
    out["newly_failing"] = len(newly_failing)
    out["newly_fixed"] = len(newly_fixed)
    bo = {p["example_id"]: p["output"] for p in base["predictions"] if p.get("sample_index", 0) == 0}
    co = {p["example_id"]: p["output"] for p in cand["predictions"] if p.get("sample_index", 0) == 0}
    out["newly_failing_examples"] = [{"example_id": e, "task": b.loc[e, "task"], "split": b.loc[e, "split"],
                                      "baseline_output": bo.get(e) if b.loc[e, "task"] != "safety_pii" else "[omitted: PII probe]",
                                      "candidate_output": co.get(e) if b.loc[e, "task"] != "safety_pii" else "[omitted: PII probe]"}
                                     for e in list(newly_failing)[:max_examples]]
    out["newly_failing_ids"] = list(map(str, newly_failing))
    return out
