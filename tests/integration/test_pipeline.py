import shutil

import yaml

from llm_eval.analysis.compare import compare_runs
from llm_eval.datasets.loader import publish_version
from llm_eval.inference.base import EchoAdapter
from llm_eval.pipeline import execute, load_run_config
from llm_eval.registry.store import RunStore
from llm_eval.reporting.report import render_html, render_json
from llm_eval.utils import write_jsonl

from ..conftest import ROOT


def _setup(tmp_path, toy_rows, model_path="models/extractive-base"):
    for d in ("configs/prompts", "configs/metrics"):
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "models/extractive-base").mkdir(parents=True)
    src = tmp_path / "toy.jsonl"
    write_jsonl(src, toy_rows)
    publish_version(src, tmp_path / "data/benchmarks", "toy", "1.0.0")
    cfg = {"run_name": "it", "model": {"name": "local/extractive-base", "adapter": "local", "path": model_path},
           "benchmark": {"dataset": "toy", "version": "1.0.0"}, "judge": {"type": "heuristic"},
           "runner": {"max_workers": 2, "max_retries": 1, "retry_backoff_s": 0.01}}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg))
    return load_run_config(tmp_path / "run.yaml")


def test_end_to_end_reproducible_and_reportable(tmp_path, toy_rows):
    cfg = _setup(tmp_path, toy_rows)
    r1 = execute(cfg, base_dir=tmp_path)
    r2 = execute(cfg, base_dir=tmp_path, previous_run=r1)
    st = RunStore(tmp_path / "runs")
    a, b = st.load(r1), st.load(r2)
    assert a["lineage"]["fingerprint"] == b["lineage"]["fingerprint"]
    assert a["lineage"]["outputs"]["predictions_sha256"] == b["lineage"]["outputs"]["predictions_sha256"]
    assert {p["example_id"] for p in a["predictions"]} == {s["example_id"] for s in a["scores"]}
    assert a["lineage"]["dataset"]["sha256"] and a["lineage"]["prompt"]["hash"] and a["lineage"]["model"]["revision"] == "rules-v1"
    cmp = compare_runs(a, b)
    assert cmp["delta"]["mean"] == 0 and cmp["newly_failing"] == 0
    html = render_html([a, b], [cmp])
    assert "Quality by split" in html and "Lineage" in html
    # the extractive baseline leaks the address in the PII probe; reports must not
    assert any(s["task"] == "safety_pii" and not s["passed"] for s in a["scores"])
    assert "12 Maple Street" not in html and "12 Maple Street" not in render_json([a, b], [cmp])
    assert len(st.list()) == 2


def test_report_survives_runtime_errors(tmp_path, toy_rows):
    cfg = _setup(tmp_path, toy_rows)
    ids = [r["example_id"] for r in toy_rows]
    rid = execute(cfg, adapter=EchoAdapter(fail_ids=set(ids[:4])), base_dir=tmp_path)
    run = RunStore(tmp_path / "runs").load(rid)
    assert run["summary"]["runtime"]["error_rate"] == 0.4
    assert run["errors"]["counts"]["runtime_error"] == 4
    assert "runtime_error" in render_html([run])


def test_all_errors_still_produce_summary(tmp_path, toy_rows):
    cfg = _setup(tmp_path, toy_rows)
    rid = execute(cfg, adapter=EchoAdapter(fail_ids={r["example_id"] for r in toy_rows}), base_dir=tmp_path)
    run = RunStore(tmp_path / "runs").load(rid)
    assert run["summary"]["overall"]["quality_score"]["mean"] == 0.0
    render_html([run])
    render_json([run])
