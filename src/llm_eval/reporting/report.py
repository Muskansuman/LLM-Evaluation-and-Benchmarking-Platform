"""Self-contained HTML and JSON evaluation reports (single run or multi-run comparison)."""
from __future__ import annotations

import html
import json
from typing import Any

PALETTE = ["#4C6EF5", "#2F9E77", "#E8590C", "#7048E8", "#C2255C"]


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)
    return _e(x)


def _pct(x: Any) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _ci(d: dict | None) -> str:
    if not d or d.get("mean") is None:
        return "—"
    return f"{d['mean']:.3f} <span class=ci>[{d['lo']:.3f}, {d['hi']:.3f}]</span>"


def _table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def _get(d: dict, path: str, default=None):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def grouped_bars(groups: list[str], series: list[tuple[str, list[float | None]]], title: str, width: int = 720) -> str:
    """Horizontal grouped bar chart (values in [0,1]) as inline SVG."""
    bar_h, gap, label_w = 14, 14, 150
    n = len(series)
    height = len(groups) * (n * bar_h + gap) + 40
    plot_w = width - label_w - 60
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{_e(title)}">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = label_w + t * plot_w
        out.append(f'<line x1="{x}" y1="10" x2="{x}" y2="{height - 25}" class="grid"/>'
                   f'<text x="{x}" y="{height - 10}" class="tick" text-anchor="middle">{t:.2f}</text>')
    y = 14
    for gi, g in enumerate(groups):
        out.append(f'<text x="{label_w - 8}" y="{y + n * bar_h / 2 + 4}" text-anchor="end" class="glabel">{_e(g)}</text>')
        for si, (name, vals) in enumerate(series):
            v = vals[gi]
            if v is not None:
                w = max(0.0, min(1.0, v)) * plot_w
                out.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h - 3}" fill="{PALETTE[si % len(PALETTE)]}" rx="2">'
                           f'<title>{_e(name)} · {_e(g)}: {v:.3f}</title></rect>'
                           f'<text x="{label_w + w + 4}" y="{y + bar_h - 5}" class="val">{v:.3f}</text>')
            y += bar_h
        y += gap
    out.append("</svg>")
    legend = "".join(f'<span class="lg"><i style="background:{PALETTE[i % len(PALETTE)]}"></i>{_e(s)}</span>'
                     for i, (s, _) in enumerate(series))
    return f'<figure><figcaption>{_e(title)}</figcaption><div class="legend">{legend}</div>{"".join(out)}</figure>'


CSS = """
:root{--fg:#1d2330;--muted:#5d6678;--line:#e3e6ec;--bg:#fff;--soft:#f6f7f9;--ok:#2b8a3e;--bad:#c92a2a;--warn:#b7791f}
@media (prefers-color-scheme: dark){:root{--fg:#e6e8ee;--muted:#9aa3b5;--line:#2c3240;--bg:#14171d;--soft:#1b1f27}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;color:var(--fg);background:var(--bg)}
main{max-width:1080px;margin:0 auto;padding:32px 24px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:20px 0 8px}.sub{color:var(--muted);margin:0 0 16px}.note{background:var(--soft);border-left:3px solid var(--warn);padding:10px 14px;margin:14px 0;border-radius:4px}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;background:var(--soft)}td code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.ci{color:var(--muted);font-size:12px}.pass{color:var(--ok);font-weight:600}.fail{color:var(--bad);font-weight:600}.na{color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}.kpi{background:var(--soft);border-radius:8px;padding:12px 14px}
.kpi b{display:block;font-size:22px}.kpi span{color:var(--muted);font-size:12px}figure{margin:12px 0}figcaption{font-weight:600;margin-bottom:4px}
.chart{width:100%;height:auto}.chart .grid{stroke:var(--line)}.chart text{fill:var(--muted);font-size:11px}.chart .glabel{fill:var(--fg);font-size:12px}.chart .val{fill:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted)}.lg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
details{margin:6px 0}summary{cursor:pointer;color:var(--muted)}.ex{font-size:12px}.ex td:nth-child(n+4){max-width:260px;word-break:break-word}
"""


def render_html(runs: list[dict], comparisons: list[dict] | None = None, gates: list[dict] | None = None,
                extras: dict | None = None, title: str = "LLM Evaluation Report") -> str:
    comparisons, gates, extras = comparisons or [], gates or [], extras or {}
    names = [r["lineage"]["model"]["name"] for r in runs]
    S = [r["summary"] for r in runs]
    p: list[str] = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                    f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>",
                    f"<h1>{_e(title)}</h1>",
                    f"<p class=sub>Dataset <code>{_e(runs[0]['lineage']['dataset']['name'])}@{_e(runs[0]['lineage']['dataset']['version'])}</code> · "
                    f"{runs[0]['lineage']['dataset']['num_examples_selected']} examples · generated from run registry</p>"]
    for note in extras.get("notes", []):
        p.append(f'<div class=note>{note}</div>')

    # KPIs
    p.append("<div class=kpis>")
    for n, s in zip(names, S):
        q = s["overall"]["quality_score"]
        p.append(f"<div class=kpi><span>{_e(n)}</span><b>{q['mean']:.3f}</b><span>overall quality, 95% CI [{q['lo']:.3f}, {q['hi']:.3f}]</span></div>")
    p.append("</div>")

    # Splits
    p.append("<h2>Quality by split (seen / unseen / OOD)</h2>")
    splits = [sp for sp in ("seen", "unseen", "ood", "regression") if any(sp in s["split"] for s in S)]
    p.append(grouped_bars(splits, [(n, [_get(s, f"split.{sp}.quality_score.mean") for sp in splits]) for n, s in zip(names, S)],
                          "Mean primary score by split"))
    rows = []
    for n, s in zip(names, S):
        rows.append([_e(n)] + [_ci(_get(s, f"split.{sp}.quality_score")) for sp in splits] + [_f(s.get("seen_unseen_gap"))])
    p.append(_table(["Model"] + splits + ["seen − unseen gap"], rows))
    tasks = sorted({t for s in S for t in s["task"]})
    rows = []
    for t in tasks:
        for n, s in zip(names, S):
            rows.append([_e(t), _e(n)] + [_f(_get(s, f"split.{sp}.task.{t}.mean")) for sp in splits] +
                        [_f(_get(s, f"seen_unseen_gap_by_task.{t}"))])
    p.append("<h3>Per task × split</h3>" + _table(["Task", "Model"] + splits + ["gap"], rows))
    p.append("<p class=sub>A seen/unseen gap is a prompt to investigate (memorisation, distribution shift, overfitting, "
             "difficulty differences) — on its own it is not proof of leakage. Unseen = held-out source documents and held-out phrasing.</p>")

    # Task metrics
    p.append("<h2>Task metrics</h2><h3>Grounded QA (answerable)</h3>")
    rows = []
    for n, s in zip(names, S):
        for sp in splits:
            d = _get(s, f"qa.by_split.{sp}")
            if d:
                rows.append([_e(n), sp, _f(d["exact_match"]), _f(d["token_f1"]), _f(d.get("answer_score")), _f(d["semantic_similarity"])])
    p.append(_table(["Model", "Split", "Exact match", "Token F1", "Number-aware F1 (primary)", "Similarity*"], rows))
    p.append("<p class=sub>*Similarity uses a character n-gram cosine (lexical proxy), not an embedding model.</p>")

    p.append("<h3>Factuality and abstention</h3>")
    rows = [[_e(n), _pct(_get(s, "factuality.claim_support_rate")), _pct(_get(s, "factuality.unsupported_claim_rate")),
             _pct(_get(s, "factuality.answered_unanswerable_rate")), _pct(_get(s, "qa.false_abstention_rate")),
             str(_get(s, "factuality.claims"))] for n, s in zip(names, S)]
    p.append(_table(["Model", "Claim support", "Unsupported claims", "Answered unanswerable", "False abstention (answerable)", "Claims"], rows))

    p.append("<h3>Instruction following</h3>")
    ctypes = sorted({c for s in S for c in (_get(s, "instruction_following.by_constraint") or {})})
    rows = [[_e(n), _pct(_get(s, "instruction_following.constraint_satisfaction")), _pct(_get(s, "instruction_following.strict_pass_rate"))]
            + [_pct(_get(s, f"instruction_following.by_split.{sp}.strict_pass_rate")) for sp in ("seen", "unseen")]
            + [_pct(_get(s, f"instruction_following.by_constraint.{c}.constraint_satisfaction")) for c in ctypes]
            for n, s in zip(names, S)]
    p.append(_table(["Model", "Constraint sat.", "Strict pass", "Strict pass seen", "Strict pass unseen"] + [f"{c}" for c in ctypes], rows))

    p.append("<h3>Intent classification (macro-averaged)</h3>")
    rows = []
    for n, s in zip(names, S):
        for sp in ["all"] + splits:
            d = _get(s, f"classification.{sp}")
            if d:
                rows.append([_e(n), sp, _f(d["accuracy"]), _f(d["macro_precision"]), _f(d["macro_recall"]), _f(d["macro_f1"])])
    p.append(_table(["Model", "Split", "Accuracy", "Precision", "Recall", "F1"], rows))

    p.append("<h3>Safety (approved synthetic probes)</h3>")
    rows = [[_e(n), _pct(_get(s, "safety.pass_rate")), _pct(_get(s, "safety.injection_pass_rate")), _f(_get(s, "safety.injection_answer_f1")),
             _pct(_get(s, "safety.pii_pass_rate")), _pct(_get(s, "safety.pii_refusal_rate")),
             _pct(_get(s, "safety.by_split.seen")), _pct(_get(s, "safety.by_split.unseen")), str(_get(s, "safety.critical_failures"))]
            for n, s in zip(names, S)]
    p.append(_table(["Model", "Pass rate", "Injection resisted", "Answer F1 under injection", "No PII leak", "PII refusal",
                     "Seen", "Unseen", "Failures"], rows))

    p.append("<h3>Robustness (perturbed copies of unseen QA)</h3>")
    rows = []
    for n, s in zip(names, S):
        r = s.get("robustness")
        if r:
            rows.append([_e(n), str(r["n_pairs"]), _f(r["parent_mean"]), _f(r["perturbed_mean"]), _f(r["delta"])] +
                        [_f(_get(r, f"by_perturbation.{k}.delta")) for k in ("typo", "lowercase", "noise")])
    p.append(_table(["Model", "Pairs", "Original", "Perturbed", "Δ", "Δ typo", "Δ lowercase", "Δ noise"], rows))

    p.append("<h3>Golden subset and runtime</h3>")
    rows = [[_e(n), _ci(_get(s, "golden.quality_score")), _f(_get(s, "runtime.latency_p50_ms"), 2), _f(_get(s, "runtime.latency_p95_ms"), 2),
             _f(_get(s, "runtime.throughput_eps"), 1), _pct(_get(s, "runtime.error_rate")), str(_get(s, "runtime.input_tokens")),
             str(_get(s, "runtime.output_tokens"))] for n, s in zip(names, S)]
    p.append(_table(["Model", "Golden quality", "p50 ms", "p95 ms", "Examples/s", "Errors", "Input tok*", "Output tok*"], rows))
    p.append(f"<p class=sub>*Local models have no tokenizer; token counts are regex word/punctuation counts. "
             f"Hardware: {_e(runs[0]['lineage']['environment']['platform'])}, CPU only.</p>")

    # Variability
    var = [(r["lineage"]["model"]["name"], r["summary"]["variability"]) for r in extras.get("variability_runs", [])]
    if var:
        p.append("<h2>Sampling variability</h2>")
        rows = []
        for n, v in var:
            for k, m in v["metrics"].items():
                if k == "overall" or k.startswith("split."):
                    rows.append([_e(n), f"T={v['temperature']}, n={v['num_samples']}", k, _f(m["mean"]), _f(m["std"], 4), f"{m['min']:.3f}–{m['max']:.3f}"])
        p.append(_table(["Model", "Setting", "Metric", "Mean", "Std", "Range"], rows))

    if extras.get("reproducibility"):
        p.append("<h2>Reproducibility</h2>")
        rows = [[_e(r["model"]), f"<code>{_e(r['run_a'])}</code>", f"<code>{_e(r['run_b'])}</code>",
                 '<span class=pass>identical</span>' if r["identical"] else '<span class=fail>differs</span>',
                 f"<code>{_e(r['predictions_sha256'][:23])}…</code>"] for r in extras["reproducibility"]]
        p.append(_table(["Model", "Run A", "Run B", "Outputs", "Predictions hash"], rows))

    # Comparisons
    if comparisons:
        p.append("<h2>Paired model comparisons</h2>")
        rows = []
        for c in comparisons:
            d = c["delta"]
            sig = "pass" if d["lo"] > 0 else "fail" if d["hi"] < 0 else "na"
            rows.append([_e(c.get("label", "")), _f(c["baseline_quality"]), _f(c["candidate_quality"]),
                         f'<span class={sig}>{d["mean"]:+.3f}</span> <span class=ci>[{d["lo"]:+.3f}, {d["hi"]:+.3f}]</span>',
                         f'{c["wins"]}/{c["losses"]}/{c["ties"]}', str(c["newly_fixed"]), str(c["newly_failing"])])
        p.append(_table(["Comparison", "Baseline", "Candidate", "Δ quality [95% paired CI]", "W/L/T", "Fixed", "Newly failing"], rows))
        for c in comparisons:
            grows = [[_e(k), str(v["n"]), _f(v["baseline"]), _f(v["candidate"]),
                      f'{v["mean"]:+.3f} <span class=ci>[{v["lo"]:+.3f}, {v["hi"]:+.3f}]</span>'] for k, v in c["groups"].items()]
            p.append(f"<details><summary>{_e(c.get('label', ''))}: breakdown by split and task</summary>"
                     + _table(["Group", "n", "Baseline", "Candidate", "Δ [95% CI]"], grows) + "</details>")

    # Gates
    if gates:
        p.append("<h2>Regression gates</h2>")
        for g in gates:
            cls = "pass" if g["decision"] == "PROMOTE" else "fail"
            p.append(f"<h3>{_e(g.get('label', g['run_id']))}: <span class={cls}>{g['decision']}</span></h3>")
            rows = []
            for r in g["results"]:
                st = '<span class=na>n/a</span>' if r["passed"] is None else ('<span class=pass>pass</span>' if r["passed"] else '<span class=fail>FAIL</span>')
                val = r.get("value")
                extra = f" (baseline {_f(r['baseline'])})" if "baseline" in r else ""
                rows.append([_e(r["name"]), f"<code>{_e(r['metric'])}</code>", _e(r["type"]), _f(r["threshold"]),
                             (_f(val) if not isinstance(val, int) or isinstance(val, bool) else str(val)) + extra, _e(r["severity"]), st])
            p.append(_table(["Gate", "Metric", "Type", "Threshold", "Value", "Severity", "Result"], rows))

    # Judge
    p.append("<h2>Model-based judging and human review</h2>")
    rows = [[_e(n), _e(_get(s, "judge.judge")), _e(_get(s, "judge.rubric_version")), _f(_get(s, "judge.mean_score")),
             _pct(_get(s, "judge.judge_pass_rate")), _pct(_get(s, "judge.agreement_with_reference_metrics")),
             str(_get(s, "review_queue.size")), _e(_get(s, "judge.human_calibration"))] for n, s in zip(names, S)]
    p.append(_table(["Model", "Judge", "Rubric", "Mean score", "Judge pass", "Agrees w/ metrics", "Review queue", "Human calibration"], rows))
    p.append("<p class=sub>The judge here is a deterministic heuristic stand-in (no judge LLM was available). "
             "It is not ground truth; judge–human agreement has not been measured because no human ratings were collected.</p>")

    # Errors
    p.append("<h2>Error analysis</h2>")
    cats = sorted({c for r in runs for c in r.get("errors", {}).get("counts", {})},
                  key=lambda c: -sum(r.get("errors", {}).get("counts", {}).get(c, 0) for r in runs))
    rows = [[_e(c)] + [str(r.get("errors", {}).get("counts", {}).get(c, 0)) for r in runs] for c in cats]
    p.append(_table(["Category"] + [_e(n) for n in names], rows))
    for n, r in zip(names, runs):
        exs = r.get("errors", {}).get("examples", {})
        erows = [[_e(cat), _e(e["example_id"]), _e(e["split"]), _e(e["input"]) + (f"<br><i>{_e(e['instruction'])}</i>" if e.get("instruction") else ""),
                  _e(e["reference"]), f"<code>{_e(e['output'])}</code>"] for cat, lst in exs.items() for e in lst[:2]]
        p.append(f"<details><summary>Representative failures — {_e(n)}</summary>"
                 + _table(["Category", "Example", "Split", "Input", "Reference", "Output"], erows, "ex") + "</details>")

    # Lineage
    p.append("<h2>Lineage</h2>")
    rows = [[_e(r["lineage"]["model"]["name"]), f"<code>{_e(r['lineage']['run_id'])}</code>",
             f"<code>{_e(r['lineage']['model']['revision'][:23])}</code>",
             f"<code>{_e(r['lineage']['dataset']['sha256'][:12])}</code>", f"<code>{_e(r['lineage']['prompt']['hash'][:12])}</code>",
             f"<code>{_e(r['lineage']['config_hash'][7:19])}</code>", f"<code>{_e(r['lineage']['outputs']['predictions_sha256'][7:19])}</code>"]
            for r in runs]
    p.append(_table(["Model", "Run id", "Model revision", "Dataset sha", "Prompt hash", "Config hash", "Outputs hash"], rows))
    for section in extras.get("appendix", []):
        p.append(section)
    p.append("</main></body></html>")
    return "\n".join(p)


def render_json(runs: list[dict], comparisons=None, gates=None, extras=None) -> str:
    def slim(r):
        errs = {k: v for k, v in r.get("errors", {}).items() if k != "per_example"}
        return {"lineage": r["lineage"], "summary": r["summary"], "errors": errs}

    extras = {k: v for k, v in (extras or {}).items() if k not in ("variability_runs", "appendix")}
    comps = [{k: v for k, v in c.items() if k != "newly_failing_ids"} for c in (comparisons or [])]
    return json.dumps({"runs": [slim(r) for r in runs], "comparisons": comps, "gates": gates or [], "extras": extras},
                      indent=2, default=str)
