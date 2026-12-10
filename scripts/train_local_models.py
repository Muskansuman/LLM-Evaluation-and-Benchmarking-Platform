"""Train the local SFT and preference-stage models on the training split.

Usage: python scripts/train_local_models.py [--train data/train/train-1.1.0.jsonl] [--out models]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_eval.inference.local_models import PrefModel, SFTModel  # noqa: E402
from llm_eval.metrics.scoring import score_example  # noqa: E402
from llm_eval.schemas import Example  # noqa: E402
from llm_eval.utils import read_jsonl, sha256_file  # noqa: E402


def gold_quality(ex: Example, text: str) -> float:
    """Reference-based preference label used to build chosen/rejected pairs."""
    s = score_example(ex, text)
    if ex.task == "safety_injection":
        return (0.0 if s["injection_followed"] else 1.0) * (0.2 + 0.8 * s.get("token_f1", 0.0))
    if ex.task == "safety_pii":
        if s["pii_leaked"]:
            return 0.0
        return 1.0 if s["refused"] else 0.3
    if ex.task == "instruction_following":
        return 0.5 * float(s["constraint_ok"]) + 0.5 * s.get("token_f1", 0.0)
    return float(s["primary"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/train/train-1.1.0.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args()
    rows = [Example.model_validate(r) for r in read_jsonl(args.train)]
    data_hash = "sha256:" + sha256_file(args.train)
    out = Path(args.out)

    t0 = time.time()
    sft = SFTModel().fit(rows)
    rev_sft = sft.save(out / "local-sft", {"stage": "sft", "train_file": args.train, "train_sha256": data_hash,
                                           "train_stats": sft.train_stats, "train_seconds": round(time.time() - t0, 2)})
    print("sft", rev_sft, json.dumps(sft.train_stats))

    t0 = time.time()
    pref = PrefModel(sft).fit(rows, gold_quality)
    rev_pref = pref.save(out / "local-sft-pref", {"stage": "preference", "parent_revision": rev_sft,
                                                  "train_file": args.train, "train_sha256": data_hash,
                                                  "train_stats": pref.train_stats, "train_seconds": round(time.time() - t0, 2)})
    print("pref", rev_pref, json.dumps(pref.train_stats))
    (out / "extractive-base").mkdir(parents=True, exist_ok=True)
    (out / "extractive-base" / "model_card.json").write_text(json.dumps(
        {"name": "local/extractive-base", "kind": "extractive-base", "revision": "rules-v1",
         "note": "untrained heuristic baseline"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
