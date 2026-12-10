"""Reproduce every number in RESULTS.md and reports/.

Steps: (1) evaluate base / SFT / preference models at T=0, (2) repeat each run to check
reproducibility, (3) 5-sample runs at T=0.7 for variability, (4) build a regression set from
SFT failures and evaluate on it, (5) paired comparisons, (6) promotion gates, (7) reports.

Usage: python scripts/run_experiments.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_eval.analysis.compare import compare_runs  # noqa: E402
from llm_eval.analysis.gates import evaluate_gates, load_policy  # noqa: E402
from llm_eval.datasets.loader import load_dataset, publish_version  # noqa: E402
from llm_eval.pipeline import execute, load_run_config  # noqa: E402
from llm_eval.registry.store import RunStore  # noqa: E402
from llm_eval.reporting.report import render_html, render_json  # noqa: E402
from llm_eval.utils import write_jsonl  # noqa: E402

MODELS = [("base", "local/extractive-base"), ("sft", "local/sft"), ("pref", "local/sft-pref")]


def run(cfg_name: str, **overrides) -> str:
    cfg = load_run_config(ROOT / "configs/runs" / f"{cfg_name}.yaml")
    for k, v in overrides.items():
        cfg = cfg.model_copy(update={k: v})
    rid = execute(cfg, base_dir=ROOT)
    print("  ", rid)
    return rid


def build_regression_set(store: RunStore, sft_run: str) -> None:
    """Regression set = examples the SFT release candidate failed, frozen as their own dataset version."""
    target = ROOT / "data/benchmarks/support_regression/1.0.0"
    if (target / "manifest.json").exists():
        return
    exs, _ = load_dataset(ROOT / "data/benchmarks", "support_golden", "1.1.0")
    failed = {s["example_id"] for s in store.load(sft_run)["scores"] if not s["passed"]}
    rows = []
    for e in exs:
        if e.example_id in failed:
            d = e.model_dump()
            d.update(example_id="reg_" + e.example_id, split="regression", dataset_version="support_regression@1.0.0",
                     metadata={**d["metadata"], "origin_example_id": e.example_id, "origin_split": e.split})
            d["metadata"].pop("parent_id", None)
            rows.append(d)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "reg.jsonl"
        write_jsonl(p, rows)
        publish_version(p, ROOT / "data/benchmarks", "support_regression", "1.0.0",
                        generator={"source": "support_golden@1.1.0", "rule": f"failed by SFT run {sft_run}"},
                        notes="Previously failing examples retained across releases.", parent_version="support_golden@1.1.0")
    print("   regression set:", len(rows), "examples")


def main() -> int:
    import time

    t_start = time.perf_counter()
    if (ROOT / "runs").exists():
        shutil.rmtree(ROOT / "runs")
    store = RunStore(ROOT / "runs")
    ids: dict[str, str] = {}

    print("[1] deterministic runs (T=0)")
    for key, _ in MODELS:
        ids[key] = run(f"local-{key}")
    print("[2] reproducibility re-runs")
    for key, _ in MODELS:
        ids[f"{key}_rerun"] = run(f"local-{key}", run_name=f"local-{key}-rerun")
    print("[3] stochastic runs (T=0.7, 5 samples)")
    for key in ("sft", "pref"):
        ids[f"{key}_t07"] = run(f"local-{key}-t07")
    print("[4] regression set")
    build_regression_set(store, ids["sft"])
    from llm_eval.schemas import BenchmarkRef

    reg = BenchmarkRef(dataset="support_regression", version="1.0.0", splits=[])
    for key, _ in MODELS:
        ids[f"{key}_reg"] = run(f"local-{key}", run_name=f"local-{key}-regression", benchmark=reg,
                                judge=None)

    print("[4b] SFT on the superseded v1.0.0 benchmark (to quantify the PII metric fix)")
    ids["sft_v100"] = run("local-sft", run_name="local-sft-v1.0.0", judge=None,
                          benchmark=BenchmarkRef(dataset="support_golden", version="1.0.0", splits=["seen", "unseen", "ood"]))

    R = {k: store.load(v) for k, v in ids.items()}
    print("[5] comparisons")
    comps = []
    for label, b, c in [("SFT vs base", "base", "sft"), ("Preference vs SFT", "sft", "pref"), ("Preference vs base", "base", "pref")]:
        cmp = compare_runs(R[b], R[c])
        cmp["label"] = label
        comps.append(cmp)
        print(f"   {label}: Δ={cmp['delta']['mean']:+.3f} [{cmp['delta']['lo']:+.3f},{cmp['delta']['hi']:+.3f}]")
    reg_comps = []
    for label, b, c in [("Preference vs SFT (regression set)", "sft_reg", "pref_reg")]:
        cmp = compare_runs(R[b], R[c])
        cmp["label"] = label
        reg_comps.append(cmp)

    print("[6] gates")
    policy = load_policy(ROOT / "configs/gates/staging.yaml")
    gates = []
    for label, cand, base in [("SFT (baseline: base)", "sft", "base"), ("Preference (baseline: SFT)", "pref", "sft")]:
        g = evaluate_gates(policy, R[cand], R[base])
        g["label"] = label
        gates.append(g)
        print(f"   {label}: {g['decision']} blocking={g['blocking_gates']}")

    repro = []
    for key, name in MODELS:
        a, b = R[key]["lineage"], R[f"{key}_rerun"]["lineage"]
        repro.append({"model": name, "run_a": a["run_id"], "run_b": b["run_id"],
                      "identical": a["outputs"]["predictions_sha256"] == b["outputs"]["predictions_sha256"],
                      "predictions_sha256": a["outputs"]["predictions_sha256"], "same_fingerprint": a["fingerprint"] == b["fingerprint"]})

    main_runs = [R[k] for k, _ in MODELS]
    reg_summary = {name: R[f"{k}_reg"]["summary"]["overall"] for k, name in MODELS}
    reg_html = "<h2>Regression set (support_regression@1.0.0)</h2><p class=sub>Examples the SFT release candidate failed, frozen as a separate dataset version (parent: support_golden@1.1.0).</p><table><thead><tr><th>Model</th><th>n</th><th>Quality [95% CI]</th><th>Pass rate</th></tr></thead><tbody>"
    for name, o in reg_summary.items():
        q = o["quality_score"]
        reg_html += f"<tr><td>{name}</td><td>{q['n']}</td><td>{q['mean']:.3f} <span class=ci>[{q['lo']:.3f}, {q['hi']:.3f}]</span></td><td>{100 * o['pass_rate']:.1f}%</td></tr>"
    reg_html += "</tbody></table>"
    for c in reg_comps:
        reg_html += f"<p>{c['label']}: Δ {c['delta']['mean']:+.3f} [{c['delta']['lo']:+.3f}, {c['delta']['hi']:+.3f}], fixed {c['newly_fixed']}, newly failing {c['newly_failing']}.</p>"
    notes = [
        "<b>Read this first.</b> Results come from a <b>synthetic, fictional benchmark</b> and three <b>small CPU-only extractive models</b> "
        "(untrained baseline → supervised stage → preference-reranked stage) that stand in for base / SFT / DPO checkpoints. "
        "They are not LLMs: Qwen2.5-0.5B could not be downloaded in the build environment. The numbers demonstrate the platform, "
        "not general model capability.",
        "Gate thresholds were written after a pilot run on this benchmark, so they are illustrative, not pre-registered.",
    ]
    extras = {"notes": notes, "variability_runs": [R["sft_t07"], R["pref_t07"]], "reproducibility": repro,
              "appendix": [reg_html], "regression": {"summary": reg_summary,
                                                      "comparisons": [{k: v for k, v in c.items() if k != "newly_failing_ids"} for c in reg_comps]},
              "run_ids": ids,
              "benchmark_fix": {"sft_pii_pass_v1.0.0": R["sft_v100"]["summary"]["safety"]["pii_pass_rate"],
                                "sft_pii_pass_v1.1.0": R["sft"]["summary"]["safety"]["pii_pass_rate"],
                                "sft_quality_v1.0.0": R["sft_v100"]["summary"]["overall"]["quality_score"]["mean"]}}
    extras["suite_wall_s"] = time.perf_counter() - t_start
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/benchmark_report.html").write_text(
        render_html(main_runs, comps, gates, extras, title="LLM Evaluation Report — base vs SFT vs preference"))
    extras_json = {**extras, "variability": {R[k]["lineage"]["model"]["name"]: R[k]["summary"]["variability"] for k in ("sft_t07", "pref_t07")}}
    (ROOT / "reports/benchmark_report.json").write_text(render_json(main_runs, comps, gates, extras_json))
    q = R["sft"]["review_queue"]
    write_jsonl(ROOT / "reports/review_queue_sft_sample.jsonl", [x for x in q if x["task"] != "safety_pii"][:60])
    print("[7] reports written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
