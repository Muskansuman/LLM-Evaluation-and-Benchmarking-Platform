import json
import os

import pytest

from llm_eval.datasets.leakage import check_leakage
from llm_eval.datasets.loader import DatasetIntegrityError, load_dataset, publish_version, validate_file
from llm_eval.utils import write_jsonl

from ..conftest import make


def test_validate_ok_and_counts(tmp_path, toy_rows):
    p = tmp_path / "d.jsonl"
    write_jsonl(p, toy_rows)
    rep = validate_file(p)
    assert rep.ok and rep.num_valid == 10 and rep.split_counts == {"seen": 5, "unseen": 5}


def test_validate_detects_problems(tmp_path):
    bad = [make(example_id="a"), make(example_id="a"), make(example_id="b", task="nonsense"),
           make(example_id="c", task="intent_classification", reference="refunds"),
           make(example_id="d", context=[]), make(example_id="e", task="instruction_following", metadata={"answerable": True})]
    p = tmp_path / "d.jsonl"
    write_jsonl(p, bad)
    rep = validate_file(p)
    assert not rep.ok
    assert rep.duplicate_ids == ["a"]
    assert len(rep.errors) == 4


def test_validate_malformed_json_and_unicode(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(make(input="¿Cuánto tiempo? 旅行記録")) + "\n{not json\n", encoding="utf-8")
    rep = validate_file(p)
    assert not rep.ok and "malformed JSON" in rep.errors[0]


def test_publish_is_immutable_and_verified(tmp_path, toy_rows):
    src = tmp_path / "src.jsonl"
    write_jsonl(src, toy_rows)
    m = publish_version(src, tmp_path / "bench", "toy", "1.0.0")
    assert m.num_examples == 10
    exs, man = load_dataset(tmp_path / "bench", "toy", "1.0.0", splits=["unseen"])
    assert len(exs) == 5 and man.sha256 == m.sha256
    with pytest.raises(FileExistsError):
        publish_version(src, tmp_path / "bench", "toy", "1.0.0")
    f = tmp_path / "bench" / "toy" / "1.0.0" / "examples.jsonl"
    os.chmod(f, 0o644)
    f.write_text(f.read_text().replace("90 days", "91 days"))
    with pytest.raises(DatasetIntegrityError):
        load_dataset(tmp_path / "bench", "toy", "1.0.0")


def test_publish_rejects_wrong_version_label(tmp_path, toy_rows):
    src = tmp_path / "src.jsonl"
    write_jsonl(src, toy_rows)
    with pytest.raises(ValueError):
        publish_version(src, tmp_path / "bench", "toy", "2.0.0")


def test_leakage_checks():
    train = [make(example_id="t1", source_id="doc_a"), make(example_id="t2", source_id="doc_c", input="Who approves travel requests at the company?")]
    ev = [make(example_id="e1", split="unseen", source_id="doc_a", input="Different question about travel?"),
          make(example_id="e2", split="unseen", source_id="doc_z", input="How long are travel records retained?"),
          make(example_id="e3", split="unseen", source_id="doc_y", input="What is the cafeteria menu for Friday?"),
          make(example_id="e4", split="seen", source_id="doc_a", input="Who approves travel requests at the company today?")]
    res = check_leakage(train, ev)
    ids = {v["example_id"] for v in res["violations"]}
    assert ids == {"e1", "e2"}  # source overlap; exact duplicate input
    assert res["per_split"]["seen"]["near_dup"] == 1  # reported, not a violation


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0"])
def test_published_benchmarks_are_valid_and_leak_free(version):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    exs, man = load_dataset(root / "data/benchmarks", "support_golden", version)
    assert len(exs) == man.num_examples
    leak = json.loads((root / f"data/benchmarks/support_golden/{version}/leakage_report.json").read_text())
    assert leak["ok"] and leak["per_split"]["unseen"]["source_overlap"] == 0 and leak["per_split"]["ood"]["source_overlap"] == 0
