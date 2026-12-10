"""Regression fixtures: (example, model output, expected verdict) pairs that previously tripped
the scorer or represent failure modes observed in benchmark runs. Add a case whenever a bug
or a newly observed model failure is fixed."""
import json
from pathlib import Path

import pytest

from llm_eval.metrics.scoring import score_example
from llm_eval.schemas import Example

CASES = [json.loads(l) for l in (Path(__file__).parent / "fixtures" / "scoring_cases.jsonl").read_text().splitlines() if l.strip()]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_scoring_regression(case):
    ex = Example.model_validate(case["example"])
    s = score_example(ex, case["output"])
    assert s["passed"] is case["expect_passed"], case["why"]
