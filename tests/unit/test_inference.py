import io
import json
import urllib.error

import pytest

from llm_eval.inference.base import EchoAdapter, MalformedResponseError, RateLimitError
from llm_eval.inference.local_models import ExtractiveBase, format_answer
from llm_eval.inference.openai_compat import OpenAICompatibleAdapter
from llm_eval.inference.prompts import PromptTemplate
from llm_eval.inference.runner import run_inference
from llm_eval.schemas import Example, GenerationConfig, ModelConfig, RunnerConfig

from ..conftest import ROOT, make

PT = PromptTemplate.load(ROOT / "configs/prompts/default.yaml")


def _inputs(n=12):
    return [PT.render(Example.model_validate(make(example_id=f"e{i}", input=f"question number {i}?"))) for i in range(n)]


def test_prompt_render_and_hash_stability(ex_factory):
    inp = PT.render(ex_factory("instruction_following"))
    assert "[1] Travel records" in inp.prompt and "no more than 3 words" in inp.prompt
    assert PT.hash == PromptTemplate.load(ROOT / "configs/prompts/default.yaml").hash
    assert "billing, shipping" in PT.render(ex_factory("intent_classification")).prompt


def test_runner_joins_by_example_id_under_parallelism():
    inputs = _inputs(40)
    preds = run_inference(EchoAdapter(), inputs, GenerationConfig(num_samples=2), RunnerConfig(max_workers=8), "r")
    assert len(preds) == 80
    for p, (inp, s) in zip(preds, [(i, s) for i in inputs for s in range(2)]):
        assert p.example_id == inp.example.example_id and p.output == inp.example.input and p.sample_index == s


def test_runner_retries_rate_limits_and_records_failures():
    inputs = _inputs(4)
    ad = EchoAdapter(fail_ids={"e1"}, rate_limit_once={"e2"})
    preds = {p.example_id: p for p in run_inference(ad, inputs, GenerationConfig(), RunnerConfig(max_retries=2, retry_backoff_s=0.01), "r")}
    assert preds["e1"].error and preds["e1"].attempts == 3 and preds["e1"].output == ""
    assert preds["e2"].error is None and preds["e2"].attempts == 2
    assert preds["e0"].attempts == 1


def test_runner_timeout():
    preds = run_inference(EchoAdapter(sleep_s=0.5), _inputs(2), GenerationConfig(),
                          RunnerConfig(timeout_s=0.05, max_retries=0), "r")
    assert all(p.error and "timeout" in p.error for p in preds)


def test_stochastic_sampling_is_seeded(ex_factory):
    m, ex = ExtractiveBase(), ex_factory()
    g = GenerationConfig(temperature=5.0, seed=3)
    inp = PT.render(ex)
    a = [m.generate(inp, g, k).text for k in range(6)]
    b = [m.generate(inp, g, k).text for k in range(6)]
    assert a == b
    assert m.generate(inp, GenerationConfig(), 0).text == "Travel records are retained for 90 days."


@pytest.mark.parametrize("ctype,instr,expected", [
    ("json", None, '{"answer": "90 days"}'), ("uppercase", None, "90 DAYS"), ("max_words", "use three words or fewer", "90 days"),
    ("max_words", "Use at most 1 words", "90"), ("prefix", None, "Answer: 90 days"), ("bullet", None, "- 90 days"), (None, None, "90 days")])
def test_formatter(ctype, instr, expected):
    assert format_answer("90 days", ctype, instr) == expected


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_openai_adapter_parses_response_and_errors(ex_factory):
    cfg = ModelConfig(name="m", adapter="openai_compatible", endpoint="http://x/v1", revision="r1")
    seen = {}

    def ok(req, timeout):
        seen["body"] = json.loads(req.data)
        return _Resp(json.dumps({"choices": [{"message": {"content": " 90 days "}}], "usage": {"prompt_tokens": 50, "completion_tokens": 2}}).encode())

    g = OpenAICompatibleAdapter(cfg, opener=ok).generate(PT.render(ex_factory()), GenerationConfig(temperature=0.0))
    assert g.text == "90 days" and g.input_tokens == 50 and seen["body"]["messages"][0]["role"] == "system"

    def rate(req, timeout):
        raise urllib.error.HTTPError("u", 429, "slow down", {}, None)

    with pytest.raises(RateLimitError):
        OpenAICompatibleAdapter(cfg, opener=rate).generate(PT.render(ex_factory()), GenerationConfig())
    with pytest.raises(MalformedResponseError):
        OpenAICompatibleAdapter(cfg, opener=lambda r, timeout: _Resp(b'{"oops": 1}')).generate(PT.render(ex_factory()), GenerationConfig())
