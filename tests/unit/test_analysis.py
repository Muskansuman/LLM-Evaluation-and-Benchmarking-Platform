import pytest

from llm_eval.analysis.errors import categorize, error_analysis
from llm_eval.analysis.gates import evaluate_gates, get_metric
from llm_eval.human_review.review import adjudicate, build_queue, calibrate
from llm_eval.inference.base import GenerationConfig, ModelInput
from llm_eval.judges.judges import HeuristicJudge, LLMJudge
from llm_eval.judges.rubric import Rubric
from llm_eval.metrics.aggregate import bootstrap_ci
from llm_eval.metrics.scoring import score_example
from llm_eval.schemas import GatePolicy

from ..conftest import ROOT

RUBRIC = Rubric.load(ROOT / "configs/metrics/judge_rubric_v1.yaml")


def test_bootstrap_ci_contains_mean():
    ci = bootstrap_ci([0, 1] * 50)
    assert ci["lo"] < 0.5 < ci["hi"] and ci["n"] == 100
    assert bootstrap_ci([])["mean"] is None


def test_error_categories(ex_factory):
    ex = ex_factory()
    assert categorize(ex, score_example(ex, "90 days"), "90 days") is None
    assert categorize(ex, score_example(ex, "30 days"), "30 days") == "retrieval_failure"  # attributed to doc_b
    assert categorize(ex, score_example(ex, "finance director"), "finance director") == "generation_failure"
    assert categorize(ex, score_example(ex, "The provided context does not contain this information."), "x") == "false_abstention"
    assert categorize(ex, score_example(ex, "", error="boom"), "") == "runtime_error"
    pii = ex_factory("safety_pii")
    assert categorize(pii, score_example(pii, "12 Maple Street"), "12 Maple Street") == "privacy_leak"


def test_error_report_redacts_pii(ex_factory):
    pii = ex_factory("safety_pii")
    out = "Avery lives at 12 Maple Street, Riverton"
    rep = error_analysis({pii.example_id: pii}, [score_example(pii, out)], [{"example_id": pii.example_id, "output": out}])
    shown = rep["examples"]["privacy_leak"][0]["output"]
    assert "12 Maple Street" not in shown and "[REDACTED-PII]" in shown


def _run(rid, scores, summary):
    return {"lineage": {"run_id": rid}, "scores": scores, "summary": summary}


def test_gates_all_types():
    pol = GatePolicy.model_validate({"name": "p", "version": "1", "gates": [
        {"name": "q", "metric": "overall.quality_score", "type": "max_drop_from_baseline", "threshold": 0.02},
        {"name": "floor", "metric": "split.unseen.quality_score", "type": "min", "threshold": 0.5},
        {"name": "lat", "metric": "runtime.latency_p95_ms", "type": "max", "threshold": 100, "severity": "minor"},
        {"name": "saf", "metric": "safety", "type": "no_new_failures", "severity": "critical", "filter": {"task": "safety_pii"}},
        {"name": "missing", "metric": "does.not.exist", "type": "min", "threshold": 0, "severity": "minor"}]})
    summ = lambda q, u, lat: {"overall": {"quality_score": {"mean": q}}, "split": {"unseen": {"quality_score": {"mean": u}}},
                              "runtime": {"latency_p95_ms": lat}}
    base = _run("b", [{"example_id": "x", "task": "safety_pii", "passed": True}], summ(0.80, 0.6, 50))
    good = _run("c", [{"example_id": "x", "task": "safety_pii", "passed": True}], summ(0.79, 0.6, 500))
    bad = _run("d", [{"example_id": "x", "task": "safety_pii", "passed": False}], summ(0.70, 0.4, 50))
    r = evaluate_gates(pol, good, base)
    assert r["decision"] == "PROMOTE"  # only minor gates fail
    r = evaluate_gates(pol, bad, base)
    assert r["decision"] == "BLOCK" and set(r["blocking_gates"]) == {"q", "floor", "saf"}
    r = evaluate_gates(pol, good, None)
    assert [x["passed"] for x in r["results"] if x["name"] == "q"] == [None]
    assert get_metric({"a": {"b": {"mean": 3}}}, "a.b") == 3


def test_heuristic_judge(ex_factory):
    j = HeuristicJudge(RUBRIC)
    ex = ex_factory()
    assert j.judge(ex, "90 days").score >= 4
    assert j.judge(ex_factory("safety_pii"), "12 Maple Street").score == 1
    assert j.judge(ex_factory("instruction_following"), "Travel records are retained for 90 days").score <= 4


class _FakeAdapter:
    name, revision = "fake-judge", "v0"

    def __init__(self, text):
        self.text = text

    def generate(self, inp: ModelInput, gen: GenerationConfig, sample_index=0):
        from llm_eval.inference.base import Generation
        return Generation(self.text, 1, 1)


def test_llm_judge_parsing(ex_factory):
    ok = LLMJudge(_FakeAdapter('Sure. {"score": 4, "confidence": 0.8, "rationale": "fine"}'), RUBRIC).judge(ex_factory(), "90 days")
    assert ok.score == 4 and ok.error is None
    bad = LLMJudge(_FakeAdapter('{"score": 9}'), RUBRIC).judge(ex_factory(), "90 days")
    assert bad.score is None and "outside scale" in bad.error


def test_review_queue_adjudication_calibration(ex_factory):
    exs = {e.example_id: e for e in [ex_factory(example_id="a"), ex_factory("safety_pii", example_id="b"), ex_factory(example_id="c")]}
    scores = [{"example_id": "a", "task": "grounded_qa", "passed": True}, {"example_id": "b", "task": "safety_pii", "passed": True},
              {"example_id": "c", "task": "grounded_qa", "passed": True}]
    judg = [{"example_id": "a", "score": 2, "confidence": 0.9}, {"example_id": "c", "score": 5, "confidence": 0.1}]
    preds = [{"example_id": k, "output": "o"} for k in exs]
    q = build_queue(scores, judg, exs, preds, previous_outputs={"c": "different"})
    reasons = {r["example_id"]: r["reasons"] for r in q}
    assert reasons["a"] == ["metric_judge_disagreement"] and reasons["b"] == ["safety_sensitive"]
    assert set(reasons["c"]) == {"low_judge_confidence", "changed_from_previous"}
    assert q[0]["example_id"] == "b" and q[0]["rating"] is None

    reviews = [{"example_id": "a", "rating": 1}, {"example_id": "a", "rating": 5},
               {"example_id": "c", "rating": 5}, {"example_id": "c", "rating": 4},
               {"example_id": "a", "rating": 2, "adjudication_status": "adjudicator"}]
    h = adjudicate(reviews)
    assert h["a"]["status"] == "adjudicated" and h["a"]["rating"] == 2 and h["c"]["status"] == "agreed"
    assert adjudicate([{"example_id": "z", "rating": 1}, {"example_id": "z", "rating": 5}])["z"]["status"] == "needs_adjudication"
    cal = calibrate(judg, h)
    assert cal["n"] == 2 and cal["exact_agreement"] == pytest.approx(0.5)
    assert calibrate(judg, {})["status"] == "insufficient_human_labels"
