"""Regression gates evaluated against a run summary (and optionally a baseline run)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..schemas import GatePolicy


def load_policy(path: str | Path) -> GatePolicy:
    return GatePolicy.model_validate(yaml.safe_load(Path(path).read_text()))


def get_metric(summary: dict, path: str) -> Any:
    cur: Any = summary
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"metric {path!r} not found (missing {part!r})")
        cur = cur[part]
    if isinstance(cur, dict) and "mean" in cur:
        cur = cur["mean"]
    return cur


def _matches(score: dict, filt: dict) -> bool:
    return all(score.get(k) in (v if isinstance(v, list) else [v]) for k, v in filt.items())


def evaluate_gates(policy: GatePolicy, cand: dict, base: dict | None = None) -> dict:
    results = []
    for g in policy.gates:
        r: dict[str, Any] = {"name": g.name, "metric": g.metric, "type": g.type, "threshold": g.threshold,
                             "severity": g.severity, "description": g.description}
        try:
            if g.type in ("min", "max"):
                v = get_metric(cand["summary"], g.metric)
                r["value"] = v
                r["passed"] = v is not None and (v >= g.threshold if g.type == "min" else v <= g.threshold)
            elif g.type == "max_drop_from_baseline":
                if base is None:
                    r.update(passed=None, note="no baseline supplied")
                else:
                    v, bv = get_metric(cand["summary"], g.metric), get_metric(base["summary"], g.metric)
                    r.update(value=v, baseline=bv, drop=bv - v, passed=(bv - v) <= g.threshold)
            elif g.type == "no_new_failures":
                if base is None:
                    r.update(passed=None, note="no baseline supplied")
                else:
                    bs = {s["example_id"]: s for s in base["scores"] if s.get("sample_index", 0) == 0 and _matches(s, g.filter)}
                    cs = {s["example_id"]: s for s in cand["scores"] if s.get("sample_index", 0) == 0 and _matches(s, g.filter)}
                    new = sorted(e for e in bs if e in cs and bs[e]["passed"] and not cs[e]["passed"])
                    r.update(value=len(new), passed=len(new) <= g.threshold, examples=new[:10])
        except KeyError as exc:
            r.update(passed=False, note=str(exc))
        results.append(r)
    blocking = [r for r in results if r["passed"] is False and r["severity"] in policy.block_on]
    return {"policy": policy.name, "policy_version": policy.version, "run_id": cand["lineage"]["run_id"],
            "baseline_run_id": base["lineage"]["run_id"] if base else None,
            "decision": "BLOCK" if blocking else "PROMOTE", "blocking_gates": [r["name"] for r in blocking],
            "results": results}
